"""Insert a linear two-gap axisymmetric FEM design ahead of the C2 foil."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.window_study import WindowStudy, _number
from temsim.fem.condenser_study import study
from temsim.paths import project_root
from temsim.physics.condenser_geometry_study import Pack, mesh_axes, solve_pair_maps
from temsim.physics.hard_edge_lens import decay_length_mm, window_mask, window_support


def dual_gap_configuration(path=None):
    """Return signed C1/C2 drives and optional absolute downstream winding currents."""
    path = project_root() / "configs/physics/dual_gap.json" if path is None else Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config.get("schema") != "c12-dual-gap-v1"
            or config.keys() - {"schema", "current_A", "relay_current_A"}
            or not isinstance(config.get("relay_current_A", {}), dict)
            or not isinstance(config.get("current_A"), dict) or set(config["current_A"]) != {"C1", "C2"}):
        raise ValueError("Invalid dual-gap condenser drive configuration")
    pair = {name: _number(value) for name, value in config["current_A"].items()}
    relay = {key: _number(value) for key, value in config.get("relay_current_A", {}).items()}
    return pair, relay


def dual_gap_currents():
    """Signed B drives at the standard 0.5 mm mesh, independent of the Tecnai preset."""
    return dual_gap_configuration()[0]


class SplitCondenser:
    """Keep both gaps in each 1 A solve so mutual magnetic coupling survives."""

    def __init__(self, profile, table, *, pitch_mm=1., return_plate=True, retain_native=False,
                 session=None, keep_study=False):
        if not isinstance(return_plate, bool) or not .5 <= _number(pitch_mm) <= 2.:
            raise ValueError("Choose a boolean return flag and a mesh pitch between 0.5 and 2 mm")
        verified = WindowStudy(profile, table, session=session)
        # A live column also needs the verified winding windows for downstream
        # edits. Share this very instance rather than decompressing the entire
        # basis twice. Ordinary solves can still release it after assembly.
        if keep_study:
            self.study = verified
        data = study(profile, meshes=())
        sections = data["sections_local_zr_mm"]
        packs = [Pack(**p) for p in data["packs_mm"]]
        padding_mm = 170.
        axes = mesh_axes(sections, packs, pitch_mm, padding_mm)
        if return_plate and pitch_mm == .5:
            from .illumination_mesh import check_split
            check_split(data, axes, pitch_mm, padding_mm)
        section = sections["split_return" if return_plate else "split"]
        if session is not None and return_plate and pitch_mm == .5 and not retain_native:
            from .illumination_session import split_maps
            maps = split_maps(session, axes, section, packs, data["relative_permeability"], solve_pair_maps)
        else:
            maps = solve_pair_maps(axes, section, packs, data["relative_permeability"])
        if retain_native:
            self.native_maps = maps
        self.z = table["z_m"].copy()
        self.r = table["radii_m"].copy()
        self.shape = table["polar_field_T"].shape
        origin = data["exit_mm"]
        edge = profile["refinement"]["hard_edge"]
        gaps = np.array(data["trial_gaps_local_mm"]) + origin
        # Only the outer edges are tapered. Both responses span the FULL
        # cartridge, including each other's gap and the shared return.
        radii = [min(r for _, r in section[k]) for k in ("pole1_entry", "pole2_exit")]
        lengths = [decay_length_mm(r, edge["residual_fraction"]) for r in radii]
        bounds = np.array([gaps[0, 0] - lengths[0], gaps[-1, 1] + lengths[1]])
        window = dict(source="split C1/C2", gap_from_tip_mm=[gaps[0, 0], gaps[-1, 1]],
                      window_from_tip_mm=bounds.tolist())
        mask = window_mask(self.z, [window], edge["shield_planes_from_tip_mm"], edge["edge_smoothing_mm"])
        lo, hi, _ = window_support(mask, self.z)
        if (self.r[-1]*1000 >= min(r for pts in section.values() for _, r in pts)
                or self.z[hi-1]*1000 >= data["foil_mm"]):
            raise ValueError("Invalid split design support")
        self.span = slice(lo, hi)
        self.upstream = slice(np.searchsorted(self.z, origin*.001), np.searchsorted(self.z, data["foil_mm"]*.001))
        for key, other in verified.windows.items():
            if key.partition("/")[0] in ("condenser_lens_1", "condenser_lens_2"):
                continue
            if other["window_from_tip_mm"][0] <= data["foil_mm"]:
                raise ValueError(f"Another winding overlaps the proposed condenser: {key}")

        # Integrate the radial spline of Bz over s=r² to get A_theta. RoundFlux
        # will reproduce its axial derivative at the actual Lorentz RK nodes.
        s = self.r**2
        integral = CubicSpline(s, np.eye(len(s))).antiderivative()
        flux = integral(s) - integral(0.)
        flux[1:] /= 2*self.r[1:, None]
        phi = np.arange(self.shape[2])*(2*np.pi/self.shape[2])
        self.units = []
        peaks = []
        for f in maps:
            bz = CubicSpline(f.r_m**2, f.bz_t, axis=0, extrapolate=False)(s)
            bz = CubicSpline(f.z_m, bz.T, axis=0, extrapolate=False)(self.z[self.span]-origin*.001)
            bz *= mask[self.span, None]
            br = -np.gradient(bz @ flux.T, self.z[self.span], axis=0)
            br[[0, -1]] *= .5  # The next sample outside the retained edge is zero.
            if not np.isfinite(br).all() or not np.any(bz) or not f.relative_residual < 1.e-7:
                raise ValueError("Invalid split condenser field solution")
            field = np.empty((*bz.shape, len(phi), 3))
            field[..., 0] = br[..., None]*np.cos(phi)
            field[..., 1] = br[..., None]*np.sin(phi)
            field[..., 2] = bz[..., None]
            self.units.append(field)
            peaks.append(float(1000*self.z[lo+np.argmax(abs(bz[:, 0]))]))
        self.meta = dict(schema="split-condenser-v2", gaps_from_tip_mm=gaps.tolist(),
                         bore_radii_mm=radii,
                         scope="Isolated linear C1/C2 design with installed downstream magnetic responses",
                         return_plate=return_plate, pitch_mm=pitch_mm, section_local_zr_mm=section,
                         packs_mm=data["packs_mm"], relative_permeability=data["relative_permeability"],
                         reference=verified.summary()["reference"], window=window, peaks_mm=peaks,
                         residuals=[float(f.relative_residual) for f in maps],
                         basis_sha256=[hashlib.sha256(f.tobytes()).hexdigest() for f in self.units])

    def summary(self):
        return deepcopy(self.meta)

    def axial(self, c1_a, c2_a):
        a, b = _number(c1_a), _number(c2_a)
        out = np.zeros_like(self.z)
        out[self.span] = a*self.units[0][:, 0, 0, 2] + b*self.units[1][:, 0, 0, 2]
        return out

    def apply(self, table, c1_a, c2_a):
        a, b = _number(c1_a), _number(c2_a)
        field = table["polar_field_T"]
        if (field.shape != self.shape or not np.array_equal(self.z, table["z_m"])
                or not np.array_equal(self.r, table["radii_m"])):
            raise ValueError("Incompatible split condenser grid")
        if np.any(field[self.upstream]):
            raise ValueError("Zero both installed C1/C2 before composing downstream changes")
        out = field.copy()
        out[self.span] = a*self.units[0] + b*self.units[1]
        identity = json.dumps([str(table["field_sha"]), self.meta, a, b], sort_keys=True, allow_nan=False)
        return dict(table, polar_field_T=out, field_sha=np.array(hashlib.sha256(identity.encode()).hexdigest()))
