"""Relativistic transport in the post-column energy selector.

Coordinates follow the mechanical reference arc. X points toward increasing
bend radius, Y is up. Thus (X,Y,S) is left handed. Mechanical u,v below
are the transverse direction cosines, not paraxial slopes. Fields come from
the solved magnet cross sections, continued with finite axial envelopes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import tomllib

import numpy as np
from numba import njit, prange
from scipy.constants import c
from scipy.optimize import brentq

from temsim.paths import project_root
from temsim.physics.fei_tip_transport import REST_EV
from .eels_magnets import solve_magnet


# Stop classes are mutually exclusive. A ray outside the validated field
# expansion is not scored as a mechanical loss.
EVENTS = (
    "detected",
    "entrance",
    "m12_bore",
    "prism_wall",
    "slit",
    "transfer_bore",
    "electrode",
    "off_strip",
    "field_domain",
    "turned",
)


def rigidity(energy_ev):
    """Positive p/e in T mm."""
    e = np.asarray(energy_ev, dtype=float)
    return np.sqrt(e * (e + 2 * REST_EV)) * 1000 / c


def parts():
    path = project_root() / "configs/subassemblies/energy_filter.toml"
    return {
        p["key"].removeprefix("energy_filter_"): p
        for p in tomllib.loads(path.read_text(encoding="utf8"))["parts"]
    }


@dataclass(frozen=True)
class Layout:
    s: np.ndarray
    steps: np.ndarray
    stations: list
    prism_end: int
    aperture_mm: float
    slit_height_mm: float
    max_gap_mm: float
    pitch_mm: float
    pixels: int
    height_mm: float
    radius: float
    half_gap: float
    taper: float
    prism_clear: float


def _envelope(z, left, right, edge):
    """Compact raised-cosine fringe, sampled on both sides of each RK interval."""
    t = np.minimum(z - left, right - z)
    phi = np.clip(t / edge, 0.0, 1.0) * np.pi
    return 0.5 - 0.5 * np.cos(phi), np.where(
        (t > 0.0) & (t < edge), np.sign(0.5 * (left + right) - z) * (0.5 * np.pi / edge) * np.sin(phi), 0.0
    )


def layout(step_mm=0.5):
    p = parts()
    prism, slit, sensor = p["tapered_prism"], p["slit"], p["zebra"]
    start = prism["path_entrance_mm"]
    radius = prism["prism_radius_mm"]
    end = start + radius * math.radians(prism["bend_angle_deg"])
    fringe = prism["fringe_length_mm"]
    zlast = end + sensor["path_center_mm"]
    zslit = end + slit["path_center_mm"]
    dz = 0.5 * slit["blade_thickness_mm"]
    stations = [[0.0, "EA"], [start, "Prism in"], [end, "Prism out"], [zslit, "Slit"], [zlast, "EELS"]]
    fields = [(0, start - fringe / 2, end + fringe / 2, fringe)]
    limits = [(zslit - dz, zslit + dz, 4, 0.0)]
    for k in range(1, 11):
        body = p[f"multipole_{k:02d}"]
        z = body["path_center_mm"] + (end if body["path_reference"] == "prism_exit" else 0.0)
        l = body["magnetic_support_length_mm"] / 2
        h = body["housing_length_mm"] / 2
        if body["exit_soft_edge_mm"] != body["entrance_soft_edge_mm"] or h < l:
            raise ValueError("Incompatible multipole axial supports")
        fields.append((k, z - l, z + l, body["entrance_soft_edge_mm"]))
        limits.append((z - h, z + h, 2, body["mechanical_bore_radius_mm"]))
        stations.append([z, f"M{k:02d}"])
    for name in ("dynamic_focus_electrostatic_quadrupole", "bias_tube", "shutter", "camera_deflector"):
        part = p[name]
        z = end + part["path_center_mm"]
        if "electrode_gap_mm" in part:
            h, event, r = part["electrode_length_mm"] / 2, 6, part["electrode_gap_mm"] / 2
        else:
            h, event, r = part["housing_length_mm"] / 2, 5, part["clear_bore_diameter_mm"] / 2
        limits.append((z - h, z + h, event, r))
    cuts = {0.0, start, end, zslit, zlast}
    for _, left, right, edge in fields:
        if not 0 < edge <= (right - left) / 2:
            raise ValueError("Invalid fringe length")
        cuts.update((left, left + edge, right - edge, right))
    for left, right, *_ in limits:
        cuts.update((left, right))
    cuts = sorted(cuts)
    if cuts[0] != 0.0 or cuts[-1] != zlast or not 0.05 <= step_mm <= 1.0:
        raise ValueError("Invalid filter path bounds")
    s = np.r_[
        0.0,
        np.concatenate(
            [np.linspace(a, b, math.ceil((b - a) / step_mm) + 1)[1:] for a, b in zip(cuts, cuts[1:])]
        ),
    ]
    mid = (s[1:] + s[:-1]) * 0.5
    steps = np.zeros((len(mid), 13))
    steps[:, 0] = np.diff(s)
    steps[:, 1] = np.where((mid > start) & (mid < end), 1.0 / radius, 0.0)
    steps[:, 2] = -1
    for channel, left, right, edge in fields:
        sel = (mid > left) & (mid < right)
        if np.any(steps[sel, 2] >= 0):
            raise ValueError("Overlapping EELS field supports")
        steps[sel, 2] = channel
        for j, z in enumerate((s[:-1], mid, s[1:])):
            shape, derivative = _envelope(z[sel], left, right, edge)
            steps[sel, 3 + 2 * j] = shape
            steps[sel, 4 + 2 * j] = derivative
    for left, right, event, width in limits:
        sel = (mid > left) & (mid < right)
        if np.any(steps[sel, 9]):
            raise ValueError("Overlapping EELS stops")
        steps[sel, 9:11] = event, width
    steps[:, 11] = s[1:] == zslit - dz
    steps[:, 12] = s[1:] == zslit
    return Layout(
        s,
        steps,
        sorted(stations),
        np.searchsorted(s, end + fringe / 2),
        p["entrance_aperture"]["reference_operating_diameter_mm"],
        slit["clear_height_mm"],
        slit["maximum_gap_mm"],
        sensor["strip_pixel_pitch_um"] * 0.001,
        sensor["pixels_per_strip"],
        sensor["strip_active_height_mm"],
        radius,
        prism["pole_gap_mm"] / 2,
        prism["prism_radial_field_index"] / radius,
        prism["radial_clear_half_width_mm"],
    )


@njit(inline="always")
def _rhs(x, y, u, v, h, inv, coeff, env, derivative):
    """Lorentz equation in the rotating frame with ds/dl = w/(1+h*x)."""
    w = math.sqrt(max(1.0 - u * u - v * v, 1.0e-20))
    metric = 1.0 + h * x
    # Harmonic continuation of FE Az. The imaginary part of the integral
    # gives the magnetic scalar potential for the longitudinal fringe.
    z = complex(x, y)
    b = complex(0.0)
    potential = complex(0.0)
    for k in range(len(coeff) - 1, -1, -1):
        b = b * z + coeff[k]
        if derivative:
            potential = potential * z + coeff[k] / (k + 1)
    by, bx = b.real * env, b.imag * env
    bs = derivative * (potential * z).imag / metric
    factor = inv * metric / w
    return u * metric / w, v * metric / w, h * w + factor * (v * bs - w * by), factor * (w * bx - u * bs)


@njit(cache=True)
def _advance(x, y, u, v, row, inv, coeff):
    ds, h = row[0], row[1]
    if row[2] < 0:
        t = ds / math.sqrt(1.0 - u * u - v * v)
        return x + t * u, y + t * v, u, v
    d = ds * 0.5
    a, b, c1, f = _rhs(x, y, u, v, h, inv, coeff, row[3], row[4])
    i, j, k, l = _rhs(x + d * a, y + d * b, u + d * c1, v + d * f, h, inv, coeff, row[5], row[6])
    m, n, o, p = _rhs(x + d * i, y + d * j, u + d * k, v + d * l, h, inv, coeff, row[5], row[6])
    r, t, w, q = _rhs(x + ds * m, y + ds * n, u + ds * o, v + ds * p, h, inv, coeff, row[7], row[8])
    return (
        x + (ds / 6) * (a + 2 * (i + m) + r),
        y + (ds / 6) * (b + 2 * (j + n) + t),
        u + (ds / 6) * (c1 + 2 * (k + o) + w),
        v + (ds / 6) * (f + 2 * (l + p) + q),
    )


@njit(inline="always")
def _stop(x, y, row, hardware, blade):
    r2 = x * x + y * y
    if row[2] == 0:
        if abs(x) > hardware[1] or abs(y) > hardware[2] * (1 + hardware[3] * x):
            return 3
        if r2 >= hardware[4] ** 2:
            return 8
    if row[9] == 4 and (abs(y) > hardware[6] or x < blade[0] or x > blade[1]):
        return 4
    if row[9] == 6 and abs(y) > row[10]:
        return 6
    if (row[9] == 2 or row[9] == 5) and r2 > row[10] ** 2:
        return int(row[9])
    if row[2] > 0 and r2 >= hardware[5] ** 2:
        return 8
    return 0


@njit(cache=True)
def _particle(state, inv, steps, coeff, hardware, blade, path, record):
    x, y, tx, ty = state
    scale = 1.0 / math.sqrt(1.0 + tx * tx + ty * ty)
    u, v = tx * scale, ty * scale
    front = slit = np.nan
    if record:
        path[0, 0], path[0, 1] = x, y
    if x * x + y * y > hardware[0] ** 2:
        return 1, 0, front, slit, np.nan, np.nan, u, v
    for k in range(len(steps)):
        row = steps[k]
        code = _stop(x, y, row, hardware, blade)
        if code:
            return code, k, front, slit, np.nan, np.nan, u, v
        x, y, u, v = _advance(x, y, u, v, row, inv, coeff[max(0, int(row[2]))])
        if not (u * u + v * v < 1.0 and math.isfinite(x + y)):
            return 9, k + 1, front, slit, np.nan, np.nan, u, v
        if record:
            path[k + 1, 0], path[k + 1, 1] = x, y
        if row[11]:
            front = x
        if row[12]:
            slit = x
        code = _stop(x, y, row, hardware, blade)
        if code:
            return code, k + 1, front, slit, np.nan, np.nan, u, v
    return 0, len(steps), front, slit, x, y, u, v


@njit(parallel=True, cache=True)
def _trace(states, inv, steps, coeff, hardware, blade, keep):
    paths = np.full((max(1, keep), len(steps) + 1, 2), np.nan)
    ends = np.empty((len(states), 8))
    for i in prange(len(states)):
        code, last, front, slit, x, y, u, v = _particle(
            states[i], inv[i], steps, coeff, hardware, blade, paths[np.int64(i) if i < keep else 0], i < keep
        )
        ends[i, 0], ends[i, 1], ends[i, 2], ends[i, 3] = code, last, front, slit
        ends[i, 4], ends[i, 5], ends[i, 6], ends[i, 7] = x, y, u, v
    return ends, paths[:keep]


@dataclass(frozen=True)
class Spectrometer:
    geometry: Layout
    energy_ev: float
    coefficients: np.ndarray
    hardware: np.ndarray
    magnets: tuple
    currents: dict

    def magnet_report(self):
        return dict(
            prism_current_a=self.currents["prism_a"],
            prism_field_mt=self.coefficients[0, 0] * 1000,
            quad_currents_a=self.currents["quad_a"],
            magnets=[m.report() for m in self.magnets],
        )

    def trace(self, states, energy_ev, *, blade=None, keep=0):
        """Launch [outward mm, vertical mm, dx/ds, dy/ds] at the entrance.

        Returns rows of event, final step, front/slit x, terminal x and y,
        final u and v plus the local position histories of the first keep rays.
        Detector pixelation and active-area checks follow this propagation.
        """
        states = np.ascontiguousarray(states, dtype=float)
        energies = np.broadcast_to(np.asarray(energy_ev, dtype=float), (len(states),))
        if (
            states.shape != (len(states), 4)
            or not np.isfinite(states).all()
            or not np.isfinite(energies).all()
            or np.any(energies <= 0)
            or not 0 <= keep <= len(states)
        ):
            raise ValueError("Invalid electron input to EELS")
        if blade is None:
            blade = (-self.geometry.max_gap_mm / 2, self.geometry.max_gap_mm / 2)
        if (
            not np.isfinite(blade).all()
            or blade[1] < blade[0]
            or max(map(abs, blade)) > self.geometry.max_gap_mm / 2
        ):
            raise ValueError("Invalid physical EELS slit limits")
        return _trace(
            states,
            1.0 / rigidity(energies),
            self.geometry.steps,
            self.coefficients,
            self.hardware,
            np.asarray(blade, float),
            keep,
        )


def _raw(beam, last, state, ev):
    return np.asarray(
        _particle(
            np.asarray(state, float),
            float(1 / rigidity(ev)),
            beam.geometry.steps[:last],
            beam.coefficients,
            beam.hardware,
            np.array([-0.5, 0.5]) * beam.geometry.max_gap_mm,
            np.empty((1, 2)),
            False,
        )
    )


def _tune(beam):
    """Tune the exiting tangent and two horizontal angular foci by actual transport."""
    g, e = beam.geometry, beam.energy_ev
    a = beam.coefficients
    seed = a.copy()
    axis = np.zeros(4)

    def tangent(scale):
        a[0] = seed[0] * scale
        return _raw(beam, g.prism_end, axis, e)[6]

    scale = brentq(tangent, 0.995, 1.005, xtol=1.0e-14)
    tangent(scale)
    beam.currents["prism_a"] *= scale
    for k, column in ((3, 3), (9, 4)):

        def focus(offset):
            a[k] = seed[k] * (1.0 + offset)
            left, right = [_raw(beam, len(g.steps), [0.0, 0.0, t, 0.0], e) for t in (-1.0e-6, 1.0e-6)]
            return (right[column] - left[column]) / 2.0e-6

        offset = brentq(focus, -0.1, 0.1, xtol=1.0e-12)
        focus(offset)
        beam.currents["quad_a"][k - 1] *= 1 + offset


def build(voltage_kv=300.0, *, refine=False, step_mm=None):
    if not 30.0 <= voltage_kv <= 300.0:
        raise ValueError("EELS calibration requires 30 to 300 kV")
    geometry = layout((0.25 if refine else 0.5) if step_mm is None else step_mm)
    magnets = tuple(solve_magnet(k, int(refine)) for k in ("prism", "quad"))
    p, m = magnets
    e = voltage_kv * 1000.0
    br = float(rigidity(e))
    recipe = tomllib.loads((project_root() / "configs/physics/eels_magnets.toml").read_text(encoding="utf8"))
    q = np.asarray(recipe["calibration"]["gradient_seed"], dtype=float)
    if q.shape != (10,) or not np.isfinite(q).all() or not q[2] or not q[8]:
        raise ValueError("Ten EELS winding gradients with tunable M03 and M09 are required")
    currents = dict(
        prism_a=br / geometry.radius / p.coeff_t_per_a[0], quad_a=list(-q * 0.001 * br / m.coeff_t_per_a[1])
    )
    # M12 transverse X is inward, opposite the outward sector coordinate.
    coeff = np.vstack(
        (
            p.coeff_t_per_a * currents["prism_a"],
            np.outer(currents["quad_a"], m.coeff_t_per_a * (-1.0) ** np.arange(len(m.coeff_t_per_a))),
        )
    )
    hardware = np.array(
        [
            geometry.aperture_mm / 2,
            geometry.prism_clear,
            geometry.half_gap,
            geometry.taper,
            p.report()["expansion_radius_mm"],
            m.report()["expansion_radius_mm"],
            geometry.slit_height_mm / 2,
        ]
    )
    beam = Spectrometer(geometry, e, coeff, hardware, magnets, currents)
    _tune(beam)
    return beam
