"""Insert a linear two-gap axisymmetric FEM design ahead of the C2 foil."""
from copy import deepcopy
import hashlib
import json

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.window_study import WindowStudy, _number
from temsim.fem.condenser_study import study
from temsim.physics.condenser_geometry_study import Pack, mesh_axes, solve_pair_maps
from temsim.physics.hard_edge_lens import window_mask, window_support


class SplitCondenser:
    """Keep both gaps in each 1 A solve so mutual magnetic coupling survives."""

    def __init__(self, profile, table, *, pitch_mm=1., return_plate=True):
        if not isinstance(return_plate, bool) or not .25 <= _number(pitch_mm) <= 2.:
            raise ValueError("Choose a boolean return flag and a mesh pitch between 0.25 and 2 mm")
        verified = WindowStudy(profile, table)
        data = study(profile, meshes=())
        sections = data["sections_local_zr_mm"]
        packs = [Pack(**p) for p in data["packs_mm"]]
        axes = mesh_axes(sections, packs, pitch_mm, 170.)
        section = sections["split_return" if return_plate else "split"]
        maps = solve_pair_maps(axes, section, packs, data["relative_permeability"])
        self.z = table["z_m"].copy()
        self.r = table["radii_m"].copy()
        self.shape = table["polar_field_T"].shape
        origin = data["exit_mm"]
        edge = profile["refinement"]["hard_edge"]
        bounds = np.asarray(data["window_mm"]) + origin
        gaps = np.array(data["trial_gaps_local_mm"]) + origin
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
        self.meta = dict(schema="split-condenser-v1",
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
