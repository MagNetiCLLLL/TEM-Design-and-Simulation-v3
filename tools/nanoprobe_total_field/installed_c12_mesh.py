"""Independent fixed-permeability RZ checks of the installed, shared-gap C1/C2 pair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from temsim.fem.condenser_study import study
from temsim.fem.illumination import _pencil, packs, set_lenses
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import reference
from temsim.fem.resources import limit_worker
from temsim.fem.window_study import WindowStudy
from temsim.physics.condenser_geometry_study import Pack, mesh_axes, solve_pair
from temsim.physics.condenser_response import _crossings_mm, paraxial_response
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.hard_edge_lens import window_mask

TARGET_MM = 709.
DRIVES = {"low_drive": (-10.934, -19.57),
          "opposed_drive": (1500., (-46.1654-1500.)*.55836983359)}


def residual_mode(fields):
    """Remove the projection of the C1 response onto the C2 response."""
    a, b = fields
    ratio = -float(a @ b / (b @ b))
    return ratio, a + ratio*b


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)))


def coupling(z, fields, reference_fields):
    singular = np.linalg.svd(fields, compute_uv=False)
    ratio, weak = residual_mode(fields)
    ref_ratio, ref_weak = residual_mode(reference_fields)
    strength = np.linalg.norm(weak)
    probe = np.arange(515., 586., 5.)
    return dict(field_singular_values_T_per_A=singular.tolist(),
                sampled_field_rank=int(np.linalg.matrix_rank(fields)),
                field_condition_number=float(singular[0]/singular[1]),
                winding_shape_cosine=cosine(*fields),
                winding_abs_peak_T_per_A=np.max(abs(fields), axis=1).tolist(),
                winding_relative_l2_error_vs_3d=(np.linalg.norm(fields-reference_fields, axis=1)
                                                 / np.linalg.norm(reference_fields, axis=1)).tolist(),
                c2_A_per_c1_A_at_minimum_field_norm=ratio,
                weak_l2_fraction_of_c1=float(strength/np.linalg.norm(fields[0])),
                weak_peak_T_per_c1_A=float(np.max(abs(weak))),
                weak_shape_cosine_vs_3d=cosine(weak, ref_weak),
                weak_l2_ratio_vs_3d=float(strength/np.linalg.norm(ref_weak)),
                fixed_compensation_relative_l2_error_vs_3d=float(
                    np.linalg.norm(fields[0]+ref_ratio*fields[1]-ref_weak)/np.linalg.norm(ref_weak)),
                weak_profile_z_mm=probe.tolist(),
                weak_profile_T_per_c1_A=np.interp(probe, z, weak).tolist())


def focus_test(z, fields, energy_ev, source_mm):
    """Apply equal physical drive pairs on every grid, then retune C2 only."""
    scale = 1.e-3*c/(2*np.sqrt(energy_ev*(energy_ev+2*REST_EV)))
    basis = np.ascontiguousarray(scale*CubicSpline(z, fields.T)(.5*(z[1:]+z[:-1])))
    slope = 1./(z[0]-source_mm)

    def path(a, b):
        return _pencil(z, basis, np.asarray([a, b]), slope)

    def sample(a, b):
        ray = path(a, b)
        return dict(currents_A=[a, b], crossings_mm=_crossings_mm(z*.001, ray[:, 0]),
                    foil_height_per_unit_exit_height=float(ray[-1, 0]),
                    foil_slope_per_mm_exit_height=float(ray[-1, 1]),
                    peak_abs_bz_T=float(np.max(abs(a*fields[0]+b*fields[1]))))

    rows = {}
    for name, (a, b) in DRIVES.items():
        def error(current):
            return np.interp(TARGET_MM, z, path(a, current)[:, 0])
        fitted = float(brentq(error, b-.5, b+.5, xtol=1.e-11))
        tuned = sample(a, fitted)
        if (len(tuned["crossings_mm"]) != 2
                or abs(tuned["crossings_mm"][1]-TARGET_MM) > 1.e-6):
            raise ValueError("The optical branch changed during the mesh comparison")
        rows[name] = dict(fixed=sample(a, b), c2_retuned=tuned)
    response = paraxial_response(z*.001, -10.*fields[0], fields, energy_ev)
    rows["aperture_row_derivative_at_minus10_and_0_A"] = {
        k: response[k] for k in ("jacobian_per_A", "singular_values_per_A", "condition_number")}
    return rows


def check(proposal):
    profile = load_profile(default_fem_profile())
    if proposal["reference"] != reference(profile) or proposal["geometry"] != "installed":
        raise ValueError("Supply a fresh installed FEM illumination proposal")
    source = float(proposal["effective_source_mm"])
    data = study(profile, meshes=())
    section = data["sections_local_zr_mm"]["installed"]
    coils = [Pack(**p) for p in data["packs_mm"]]
    table = load_bore_table(profile, "column")
    model = WindowStudy(profile, table)
    keys = []
    for name in ("C1", "C2"):
        key, = packs(model.currents, name)
        keys.append(key)
    w, v = [model.windows[key] for key in keys]
    if any(w[k] != v[k] for k in ("window_from_tip_mm", "gap_from_tip_mm", "bore_radius_mm")):
        raise ValueError("The two installed winding windows differ")
    z_mm = table["z_m"]*1000.
    start, stop = data["exit_mm"], data["foil_mm"]
    span = (z_mm >= start-1.e-8) & (z_mm <= stop+1.e-8)
    z = z_mm[span]
    if (not source < start or not np.allclose(z[[0,-1]], [start, stop], atol=1.e-8, rtol=0.)
            or not np.allclose(np.diff(z), z[1]-z[0], atol=1.e-8, rtol=0.)):
        raise ValueError("A uniform grid from gun exit to C2 foil is required")
    edge = profile["refinement"]["hard_edge"]
    mask = window_mask(z*.001, [w], edge["shield_planes_from_tip_mm"], edge["edge_smoothing_mm"])
    zero = dict.fromkeys(model.currents, 0.)
    fields = np.array([model.axial(set_lenses(zero, {k:1.}), residual_fraction=edge["residual_fraction"],
                                   smoothing_mm=edge["edge_smoothing_mm"])[span] for k in ("C1", "C2")])
    if np.any(fields[:, mask == 0]):
        raise ValueError("Installed field escapes the verified window")
    energy = data["energy_ev"]
    result = dict(schema="installed-c12-mesh-v1", reference=model.summary()["reference"],
                  scope="Linear local axisymmetric check of both installed winding packs in the same "
                        "eight iron sections. Other column parts are excluded from RZ. "
                        "No changes to installed assembly, delivered fields or excitations.",
                  measurement="Euclidean norms on the uniform hard-edge axial grid. The weak response is "
                              "C1 plus its least-squares cancelling C2 drive. The optical comparison uses "
                              "a paraxial pencil from the fitted effective gun conjugate, with no clipping.",
                  energy_eV=energy, exit_mm=start, foil_mm=stop, effective_source_mm=source,
                  source_launches=proposal["count"], source_seed=proposal["seed"],
                  source_foil_um=proposal["foil_diameter_um"], target_second_crossing_mm=TARGET_MM,
                  relative_permeability=data["relative_permeability"], windings=keys,
                  packs_local_mm=data["packs_mm"], sections_local_zr_mm=section,
                  common_gap_mm=w["gap_from_tip_mm"], common_window_mm=w["window_from_tip_mm"],
                  axial_step_mm=float(z[1]-z[0]), window_samples=int(np.count_nonzero(mask)),
                  installed_3d=dict(coupling=coupling(z, fields, fields),
                                    paraxial=focus_test(z, fields, energy, source)), rz=[])
    for pitch, padding in ((1., 170.), (.5, 170.), (.5, 340.), (.25, 170.)):
        # Bisect the 0.5 mm mesh, keeping rectangular boundaries and tapered pole vertices fixed.
        axes = mesh_axes({"installed":section}, coils, max(pitch, .5), padding)
        if pitch < .5:
            axes = tuple(np.sort(np.r_[a, .5*(a[1:]+a[:-1])]) for a in axes)
        native, residuals = solve_pair(axes, section, coils, data["relative_permeability"])
        samples = CubicSpline(axes[1], native, axis=1, extrapolate=False)((z-start)*.001) * mask
        metrics = coupling(z, samples, fields)
        test = focus_test(z, samples, energy, source)
        result["rz"].append(dict(pitch_mm=pitch, padding_mm=padding, nodes_rz=list(map(len, axes)),
                                 relative_residuals=residuals, coupling=metrics, paraxial=test))
        print(pitch, padding, metrics["field_condition_number"], metrics["weak_shape_cosine_vs_3d"],
              test["opposed_drive"]["fixed"]["crossings_mm"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path, help="Installed illumination proposal.json including a fitted gun")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result file")
    limit_worker()
    result = check(load_profile(args.proposal))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
