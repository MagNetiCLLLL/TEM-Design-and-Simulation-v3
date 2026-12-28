"""Illumination controls for the FEM ray diagram.

Use a Larmor pencil only to propose settings. The same signed winding
currents must subsequently be scored by full, clipped Lorentz transport.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares

from temsim.physics.fei_tip_transport import REST_EV

LENSES = {
    "C1": "condenser_lens_1", "C2": "condenser_lens_2", "C3": "condenser_lens_3",
    "ADL": "adapter_lens", "TL22": "probe_tl22_lens", "TL21": "probe_tl21_lens",
    "TL12": "probe_tl12_lens", "Mini": "mini_condenser", "OL": "objective_lens",
}
MODE_REPORT = {
    "nano_probe": "relative_crossovers",
    "nano_probe_large_angle": "large_angle_crossovers",
    "micro_probe": "microprobe_crossovers",
}


def split_defaults(mode):
    """Design starting points for the reference gun and downstream relay."""
    if mode == "micro_probe":
        return 590., None, None
    if mode == "nano_probe_large_angle":
        return 550., 35., 36.
    if mode == "nano_probe":
        return 590., None, 26.
    raise ValueError("Unknown illumination mode")


def restrict_aperture(mesh, foil, diameter_um):
    """Apply a concentric insert at the two C2 faces, preserving upstream stops."""
    from temsim.physics.fem_column_geometry import foil_intervals
    installed = 2.e6 * foil["inner_m"]
    diameter = installed if diameter_um is None else diameter_um
    if not np.isfinite(diameter) or not 0 < diameter <= installed+1.e-9:
        raise ValueError("C2 insert must fit the solved foil opening")
    spans = foil_intervals(mesh["z"], foil)
    mesh["radius"][spans] = np.minimum(mesh["radius"][spans], .5e-6*diameter)
    return diameter


def compose_field(study, values, split=None, *, round_only=False):
    """Assemble the installed or trial geometry, isolating m=0 for round illumination."""
    if split is None:
        trial = study.compose(values)
    else:
        lens_values = read_lenses(values)
        adjusted = study.compose(set_lenses(values, dict(C1=0., C2=0.)))
        trial = split.apply(adjusted, lens_values["C1"], lens_values["C2"])
    if round_only:
        import hashlib
        from temsim.fem.symmetry import single_order
        if any(value and key.partition("/")[0] not in LENSES.values()
               for key, value in (study.currents | values).items()):
            raise ValueError("Cannot remove powered multipoles in an installed or split design")
        # The reference basis retains multipole orders in overlapping relay
        # windows even for round windings. This design assumes axial symmetry.
        field = trial["polar_field_T"]
        for j in range(0, len(field), 128):
            field[j:j+128] = single_order(field[j:j+128], 0)
        digest = hashlib.sha256((str(trial["field_sha"])+":round-only-v1").encode()).hexdigest()
        trial["field_sha"] = np.array(digest)
    return trial


def packs(currents, lens):
    keys = [k for k in currents if k.partition("/")[0] == LENSES[lens]]
    if not keys or len({currents[k] for k in keys}) != 1:
        raise ValueError(f"Missing or inconsistent series winding for {lens}")
    return keys


def read_lenses(currents):
    return {name: currents[packs(currents, name)[0]] for name in LENSES}


def set_lenses(currents, changes):
    """Return a new physical winding map. Never change just half the objective."""
    updated = dict(currents)
    for name, value in changes.items():
        if name not in LENSES or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("Unknown lens or invalid excitation")
        for key in packs(currents, name):
            updated[key] = float(value)
    return updated


def effective_source_mm(exits):
    """Fit the paraxial gun-exit conjugate. It differs from the real gun waist."""
    r = exits[:, :2] * 1000.
    slope = exits[:, 3:5] / exits[:, 5:6]
    speed2 = np.sum(slope**2, axis=1)
    use = (speed2 > 0.) & (np.linalg.norm(r, axis=1) < .05)
    if use.sum() < 3 or not np.isfinite(exits).all():
        raise ValueError("Insufficient angular support at the gun exit")
    z = exits[use, 2] * 1000. - np.sum(r[use] * slope[use], axis=1) / speed2[use]
    return float(np.median(z))


@njit(cache=True)
def _pencil(z, strength, currents, slope):
    """Exact constant-field step at each midpoint in mm and radians."""
    path = np.empty((len(z), 2))
    y = 1.
    path[0, 0], path[0, 1] = y, slope
    for i in range(len(z)-1):
        k = 0.
        for j in range(len(currents)):
            k += strength[i, j] * currents[j]
        h = z[i+1]-z[i]
        if abs(h*k) >= np.pi / 2:
            raise ValueError("Unresolved magnetic phase advance")
        a = np.cos(h*k)
        # Subnormal spline tails can underflow h*k and shorten a free drift.
        b = np.sin(h*k)/k if abs(h*k) > 1.e-8 else h
        y, slope = a*y+b*slope, a*slope-k*k*b*y
        path[i+1, 0], path[i+1, 1] = y, slope
    return path


class Condenser:
    """Paraxial pencil at the gun energy and the measured source conjugate."""

    def __init__(self, study, table, split, source_mm, *, energy_ev, foil_mm, surface_mm, radius_mm):
        z = table["z_m"] * 1000.
        if not (source_mm < z[0] < foil_mm < surface_mm <= z[-1] + 1.e-8 and
                energy_ev > 0 and 0 < radius_mm and np.isfinite([source_mm, energy_ev, radius_mm]).all()):
            raise ValueError("Invalid illumination planes, foil radius or gun energy")
        self.nominal = read_lenses(study.currents)
        empty = dict.fromkeys(study.currents, 0.)
        # Only the m=0 winding contributions enter the first-order pencil.
        self.installed = split is None
        fields = [] if self.installed else [split.axial(1., 0.), split.axial(0., 1.)]
        for name in list(LENSES)[len(fields):]:
            fields.append(study.axial(set_lenses(empty, {name: 1.})))
        pair_grid = np.arange(510., 590., .0625) if self.installed else []
        self.z = grid = np.unique(np.r_[z[z < surface_mm], surface_mm, foil_mm, pair_grid])
        mid = .5 * (grid[:-1]+grid[1:])
        scale = 1.e-3*c/(2*np.sqrt(energy_ev*(energy_ev+2*REST_EV)))
        self.strength = np.ascontiguousarray(scale * CubicSpline(z, np.array(fields).T)(mid))
        self.start = 1. / (grid[0] - source_mm)
        self.foil = int(np.searchsorted(grid, foil_mm))
        self.radius = radius_mm

    def path(self, settings):
        amps = np.array([settings[k] for k in LENSES], dtype=float)
        return _pencil(self.z, self.strength, amps, self.start)

    def predict(self, settings):
        from temsim.physics.condenser_response import _crossings_mm
        path = self.path(settings)
        height, slope = path[-1]
        if abs(path[self.foil, 0]) < 1.e-10:
            raise ValueError("Singular C2 aperture image")
        crossings = _crossings_mm(self.z*.001, path[:, 0])
        return dict(crossings_mm=[z for z in crossings if z < self.z[-1]-1.e-8],
                    edge_mrad=np.arctan(abs(slope*self.radius/path[self.foil, 0]))*1000.,
                    diameter_um=2.e3*abs(height*self.radius/path[self.foil, 0]),
                    focus_offset_nm=-height/slope*1.e6 if abs(slope) > 1.e-12 else None,
                    aperture_gain=abs(path[self.foil, 0]))

    def _focus(self, settings, lens, target, *, order=1):
        """Find the selected focus branch without assuming thin-lens distances."""
        def height(value):
            path = self.path(dict(settings, **{lens: value}))
            return np.interp(target, self.z, path[:, 0])
        sign = -1. if self.nominal[lens] <= 0. else 1.
        magnitude = max(abs(self.nominal[lens]), 4.)
        last, previous = 0., height(0.)
        for value in sign*magnitude*np.arange(1, 141)/24.:
            now = height(value)
            if np.signbit(previous) != np.signbit(now):
                order -= 1
                if not order:
                    settings[lens] = float(brentq(height, last, value))
                    return
            last, previous = value, now
        raise ValueError(f"Cannot form the requested image at {target:g} mm with {lens}")

    def propose(self, mode, *, spot_mm=590., angle_mrad=None):
        """Design coordinates are model choices, not manufacturer current calibrations."""
        if self.installed:
            raise ValueError("Use coordinated currents for the installed shared gap")
        if mode not in MODE_REPORT or not 550 <= spot_mm <= 620:
            raise ValueError("Choose a supported mode and first image between 550 and 620 mm")
        s = self.nominal.copy()
        s["C2"] = 0.
        self._focus(s, "C1", spot_mm)
        if mode == "micro_probe":
            self._focus(s, "C2", 709.)
        elif mode == "nano_probe_large_angle":
            self._focus(s, "C2", 808.)
        self.relay(s, mode)
        if mode == "micro_probe" and angle_mrad is not None:
            raise ValueError("Microprobe uses parallel illumination, not a probe zoom target")
        if angle_mrad is not None:
            s = self.zoom(s, angle_mrad)
        return s

    def relay(self, s, mode):
        """Set downstream conjugates after C1/C2 have been fixed."""
        if mode == "micro_probe":
            # Collimate with the Mini, keeping the objective at its installed excitation.
            s.update(C3=-3.3, ADL=0., TL22=0., TL12=0.)
            self._focus(s, "ADL", 1179.)
            self._focus(s, "TL21", 1339.)
            s["TL12"] = -171.
            s["Mini"] = float(brentq(lambda x: self.path(dict(s, Mini=x))[-1, 1], 750., 900.))
        else:
            if self.installed and mode == "nano_probe_large_angle":
                # Increase angular magnification for the narrower accepted bundle.
                # Fit the objective again with the new TL12/Mini excitations.
                s.update(TL12=-160.6, Mini=10.)
            self._focus(s, "C3", 1010.)
            self._focus(s, "OL", self.z[-1])

    def zoom(self, settings, edge_mrad):
        """Damped centred-difference C2/C3 zoom at fixed specimen focus.

        Following the digital twin, scale the edge ray at the actual C2 foil.
        A pupil-edge ray is not a current percentile or a transmitted current.
        """
        if not np.isfinite(edge_mrad) or edge_mrad <= 0:
            raise ValueError("Specify a positive geometric pupil semi-angle")
        x0 = np.array([settings["C2"], settings["C3"]])
        large = x0[0] != 0
        start = x0.copy()
        if not large:
            # C2 is almost off for Normal. The leading focusing term is
            # quadratic, so a derivative taken exactly at zero stalls.
            start[0] = -2.
        def trial(x):
            return dict(settings, C2=float(x[0]), C3=float(x[1]))
        def residual(x):
            p = self.predict(trial(x))
            return np.r_[(p["edge_mrad"]-edge_mrad)/edge_mrad, p["focus_offset_nm"]/1.e4,
                         1.e-5*(x-x0)]
        bounds = (x0-1., x0+1.) if large else ([-5.5, -6.], [0., -1.])
        result = least_squares(residual, start, jac="3-point", bounds=bounds,
                               loss="soft_l1", f_scale=.05, max_nfev=80)
        if not result.success or np.max(abs(result.fun[:2])) > 1.e-3:
            raise ValueError("C2/C3 zoom cannot reach this angle on the local focus branch")
        adjusted = trial(result.x)
        roots = self.predict(adjusted)["crossings_mm"]
        if sum(self.z[self.foil] < root < 830. for root in roots) != int(large):
            raise ValueError("C2/C3 zoom would leave the selected crossover branch")
        return adjusted
