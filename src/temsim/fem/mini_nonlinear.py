"""Design trials of the joint Mini / objective circuit in the FEM column.

The instrument keeps its original isolated linear winding responses. For a
trial, remove both of those responses, solve the two neighbouring lenses at
once with their own B-H curves and give the bore the union of their windows.
No result of a nonlinear solve is scaled to a different current.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np
from matplotlib.path import Path
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from temsim.fem.illumination import LENSES, _pencil
from temsim.fem.profiles import input_file, load_profile
from temsim.fem.projector_field import _axis, _extract
from temsim.fem.window_study import _number
from temsim.physics.condenser_geometry_study import Pack
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.hard_edge_lens import window_mask
from temsim.physics.nonlinear_magnetostatics import solve_nonlinear


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _trial_pack(pack, section):
    """Keep the installed gap, bore and centre. Use a thicker, longer return.

    This is a candidate envelope inside the objective inner tube. The winding
    has 12 radial by 18 axial cells at a 1 mm pitch, including insulation.
    Wire area and steady-state thermal feasibility remain unspecified.
    """
    if (pack.turns != 17 or not np.allclose(
            [pack.start, pack.stop, pack.inner, pack.outer],
            [1063.5, 1081.5, 17., 25.5], atol=1.e-7, rtol=0)):
        raise ValueError("This redesign requires the selected 17-turn Mini envelope")
    trial = Pack(pack.start, pack.stop, 14.5, 26.5, 216)
    for name, row in section.items():
        if name.startswith("mini_condenser_"):
            for point in row["zr_mm"]:
                point[0] = {1062.5: 1061.5, 1082.5: 1083.5}.get(point[0], point[0])
                point[1] = {16.: 14., 28.: 30.}.get(point[1], point[1])
    return trial


def _check_geometry(section, pack, origin, window, request):
    mini = {k: np.array(v["zr_mm"]) for k, v in section.items() if k.startswith("mini_condenser_")}
    body = np.vstack(list(mini.values()))
    inlet, outlet = body[:, 0].min(), body[:, 0].max()
    inner, outer = body[:, 1].min(), body[:, 1].max()
    tip = [mini["mini_condenser_upper_pole/body"][:, 0].max(),
           mini["mini_condenser_lower_pole/body"][:, 0].min()]
    if (len(mini) != 5 or not np.allclose(np.add(tip, origin), window["gap_from_tip_mm"])
            or not np.isclose(inner, window["bore_radius_mm"])
            or not inlet < pack.start < pack.stop < outlet
            or not inner < pack.inner < pack.outer < outer):
        raise ValueError("Mini working faces or winding envelope changed")
    tube = np.array(section["objective_inner_tubes/upper"]["zr_mm"])
    pole = np.array(section["objective_upper_pole/body"]["zr_mm"])
    liner = max(s["outer_m"]*1000 for s in request["rings"]
                if s["start_m"]*1000 < outlet+origin and s["stop_m"]*1000 > inlet+origin)
    clearance = dict(tube_radial=tube[:, 1].min()-outer,
                     pole_axial=pole[:, 0].min()-outlet, liner_radial=inner-liner)
    if min(clearance.values()) <= 0 or not tube[:, 0].min() < inlet < outlet < tube[:, 0].max():
        raise ValueError("Mini intersects the objective or electrode envelope")
    return clearance


@dataclass(frozen=True)
class MiniField:
    """One signed current pair and its sampled Bz, indexed [z, r]."""

    z_m: np.ndarray
    radii_m: np.ndarray
    bz_t: np.ndarray
    support: np.ndarray
    metadata: dict

    def apply(self, table):
        """Insert the round field only in an empty magnetic support."""
        if not (np.array_equal(self.z_m, table["z_m"]) and np.array_equal(self.radii_m, table["radii_m"])):
            raise ValueError("Mini / objective field grid differs from the column")
        samples = table["polar_field_T"]
        if (samples.ndim != 4 or samples.shape[:2] != self.bz_t.shape or samples.shape[-1] != 3
                or samples.shape[2] < 1 or not np.issubdtype(samples.dtype, np.floating)):
            raise ValueError("Expected a floating Cartesian polar-field table")
        if np.any(samples[self.support]):
            raise ValueError("Remove the two linear lens fields before inserting their joint solution")
        # Compute Br from -dA_phi/dz including both window edges. The Lorentz
        # interpolation will reconstruct radial flux from the same Bz table.
        s = self.radii_m**2
        integ = CubicSpline(s, self.bz_t, axis=1).antiderivative()
        a_phi = (integ(s)-integ(s[:1]))*.5
        a_phi[:, 1:] /= self.radii_m[None, 1:]
        br = -np.gradient(a_phi, self.z_m, axis=0)
        field = samples.copy()
        theta = np.arange(field.shape[2])*2*np.pi/field.shape[2]
        field[self.support, :, :, 0] = br[self.support, :, None]*np.cos(theta)
        field[self.support, :, :, 1] = br[self.support, :, None]*np.sin(theta)
        field[self.support, :, :, 2] = self.bz_t[self.support, :, None]
        identity = _digest([str(table["field_sha"]), self.metadata])
        return dict(table, polar_field_T=field, field_sha=np.array(identity))


class MiniObjective:
    """Axisymmetric coupled model with a choice of Mini iron and winding."""

    def __init__(self, profile, *, redesign=False, pitch_mm=1.25, padding_mm=150.):
        if not (.5 <= pitch_mm <= 3. and 100 <= padding_mm <= 500 and isinstance(redesign, bool)):
            raise ValueError("Invalid Mini design, mesh or padding")
        origin, _, windows, edge, payload = _extract(profile)
        spec = json.loads(payload)
        recipe = load_profile(input_file(profile, "geometry_recipe"))["recipe"]
        request = load_profile(input_file(profile, "electrodes"))["request"]
        key, = (k for k in recipe["sources"] if k.startswith("mini_condenser/"))
        mini, = (w for w in edge["windows"] if w["source"] == key)
        self.windows = [mini, windows["OL"]]
        self.origin_mm = origin
        self.edge = edge
        section = {k: row for k, row in spec["iron"].items()
                   if k.startswith(("mini_condenser_", "objective_"))}
        winding = recipe["sources"][key]
        interval, = winding["intervals"]
        pack = Pack(*interval, winding["inner"], winding["outer"], winding["turns"])
        if redesign:
            pack = _trial_pack(pack, section)
        self.packs = [pack, *(Pack(**p) for p in spec["packs"]["OL"])]
        clearance = _check_geometry(section, pack, origin, mini, request)
        self.materials = []
        names = sorted({row["material"] for row in section.values()})
        for name in names:
            curve = next(s["curve"] for s in recipe["solids"] if s["material"] == name)
            if _digest(curve) != profile["constitutive_curves"][name]["sha256"]:
                raise ValueError(f"Unexpected B-H curve for {name}")
            self.materials.append(curve)
        self.sections = [(Path(np.asarray(row["zr_mm"])*.001), names.index(row["material"]))
                         for row in section.values()]
        zr = np.vstack([v["zr_mm"] for v in section.values()])
        radial = [0., *zr[:, 1], *(x for p in self.packs for x in (p.inner, p.outer))]
        axial = [*zr[:, 0], *(x for p in self.packs for x in (p.start, p.stop))]
        self.r = _axis(radial, [(0., 30., pitch_mm), (0., 4., pitch_mm/3.)], 4*pitch_mm, padding_mm)
        bands = []
        for w, h in zip(self.windows, (pitch_mm, pitch_mm/3.)):
            lo, hi = w["gap_from_tip_mm"]
            guard = max(9.5, 1.65*w["bore_radius_mm"])
            bands.append((lo-origin-guard, hi-origin+guard, h))
        self.z = _axis(axial, bands, 5*pitch_mm, padding_mm)
        self.recipe = dict(schema="joint-nonlinear-mini-objective-v1", redesign=redesign,
                           origin_mm=origin, section_local_zr_mm=section, windows=self.windows,
                           clearances_mm=clearance, winding_packs_mm=[asdict(p) for p in self.packs],
                           bh_sha256={n: _digest(curve) for n, curve in zip(names, self.materials)},
                           pitch_mm=pitch_mm, padding_mm=padding_mm, nodes=[len(self.r), len(self.z)])

    def material_ids(self, r, z):
        labels = np.full(len(r), -1)
        points = np.column_stack((z, r))
        for contour, index in self.sections:
            inside = contour.contains_points(points)
            if np.any(inside & (labels >= 0)):
                raise ValueError("Overlapping iron bodies in Mini / objective assembly")
            labels[inside] = index
        if any(np.any((labels >= 0) & (p.density(r, z) > 0)) for p in self.packs):
            raise ValueError("Winding intersects Mini / objective iron")
        return labels

    def solve(self, table, mini_a, objective_a):
        mini_a, objective_a = _number(mini_a), _number(objective_a)
        z, r = table["z_m"], table["radii_m"]
        if (z.ndim != 1 or r.ndim != 1 or len(z) < 2 or len(r) < 2 or r[0] != 0.
                or np.any(np.diff(z) <= 0.) or np.any(np.diff(r) <= 0.) or not np.isfinite(np.r_[z, r]).all()
                or r[-1]*1000 > min(w["bore_radius_mm"] for w in self.windows)+1.e-6):
            raise ValueError("Invalid sampling grid for Mini / objective bore")

        def current(r, z):
            return (mini_a*self.packs[0].density(r, z)
                    + objective_a*sum(pack.density(r, z) for pack in self.packs[1:]))

        result = solve_nonlinear(self.r, self.z, self.material_ids, current, self.materials)
        union = window_mask(z, self.windows, self.edge["shield_planes_from_tip_mm"],
                            self.edge["edge_smoothing_mm"])
        use = union > 0
        radial = CubicSpline(self.r**2, result.bz_t, axis=0, extrapolate=False)(r**2)
        bz = np.zeros((z.size, r.size))
        bz[use] = (CubicSpline(self.z, radial.T, axis=0, extrapolate=False)(z[use]-self.origin_mm*.001)
                   * union[use, None])
        if not np.isfinite(bz).all() or not np.any(use):
            raise ValueError("Invalid Mini / objective bore solution")
        maxima = {}
        for name, window in zip(("Mini", "OL"), self.windows):
            lo, hi = window["window_from_tip_mm"]
            keep = np.flatnonzero((z*1000 >= lo) & (z*1000 <= hi))
            if not len(keep):
                raise ValueError(f"Grid misses the {name} window")
            i = keep[np.argmax(abs(bz[keep, 0]))]
            maxima[name] = dict(z_mm=1000*z[i], bz_t=bz[i, 0])
        pack = self.packs[0]
        area = (pack.stop-pack.start)*(pack.outer-pack.inner)
        info = dict(recipe_sha256=_digest(self.recipe), mini_a=float(mini_a), objective_a=float(objective_a),
                    mini_turns=pack.turns, mini_ampere_turns=pack.turns*mini_a,
                    mini_gross_a_mm2=pack.turns*abs(mini_a)/area,
                    iterations=result.iterations, relative_residual=result.relative_residual,
                    peak_iron_t=result.peak_material_t, peaks=maxima,
                    bz_sha256=hashlib.sha256(bz.tobytes()).hexdigest())
        support = use | (np.gradient(union, z) != 0)
        return MiniField(z.copy(), r.copy(), bz, support, info)


def calibrate_tl12(condenser, currents, solved, energy_ev):
    """Return all local collimating TL12 roots and their full pencil waists.

    Append the already solved joint field to the linear upstream columns.
    In particular, both OL and Mini have zero weight in the archived basis.
    """
    if not math.isfinite(energy_ev) or energy_ev <= 0:
        raise ValueError("Invalid beam energy")
    z = condenser.z
    mid = (z[:-1]+z[1:])*.5
    scale = 1.e-3*c/(2*np.sqrt(energy_ev*(energy_ev+2*REST_EV)))
    axial = CubicSpline(solved.z_m*1000, solved.bz_t[:, 0], extrapolate=False)(mid)
    strength = np.ascontiguousarray(np.column_stack((condenser.strength, axial*scale)))
    weights = np.array([currents[k] if k not in ("Mini", "OL") else 0. for k in LENSES]+[1.])
    index = list(LENSES).index("TL12")

    def trace(amp):
        weights[index] = amp
        return _pencil(z, strength, weights, condenser.start)

    path = _pencil(z[::-1].copy(), (axial[::-1]*scale)[:, None], np.ones(1), 0.)
    start = np.flatnonzero(solved.support)[0]
    backward = [x for x in _crossings(z, path[::-1, 0]) if x >= solved.z_m[start]*1000]
    bracket = np.linspace(0., -300., 61)
    slopes = np.array([trace(i)[-1, 1] for i in bracket])
    roots = []
    for i in np.flatnonzero(np.diff(np.signbit(slopes))):
        tl12 = brentq(lambda amp: trace(amp)[-1, 1], bracket[i+1], bracket[i])
        path = trace(tl12)
        gain = abs(path[condenser.foil, 0])
        roots.append(dict(tl12_a=tl12, crossings_mm=_crossings(z, path[:, 0]),
                          diameter_um=float(2e3*abs(path[-1, 0])*condenser.radius/gain),
                          edge_mrad=float(1e3*math.atan(abs(path[-1, 1])*condenser.radius/gain))))
    return dict(joint_window_crossings_mm=backward, candidates=roots)


def _crossings(z, y):
    return [float(z[i]-y[i]*(z[i+1]-z[i])/(y[i+1]-y[i])) for i in np.flatnonzero(np.diff(np.signbit(y)))]
