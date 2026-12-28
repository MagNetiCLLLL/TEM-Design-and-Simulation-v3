"""Diametric single electrons and magnetic support on the installed FEM grid."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile
from temsim.fem.single_electron import Emission, trace_electrons
from temsim.module_manifest import read_document
from temsim.physics.bore_symmetry import symmetrize
from temsim.physics.hard_edge_lens import installed_column_parts, lens_windows, window_mask, window_support


ORDERS = {"round": 0, "quadrupole": 2, "hexapole": 3}


def single_order(values, order):
    """Select one cylindrical harmonic before mixing this winding with neighbours."""
    theta = np.arange(values.shape[2]) * (2*np.pi/values.shape[2])
    c, s = np.cos(theta), np.sin(theta)
    mode = np.exp(1j * order * theta)

    def project(v):
        coefficient = np.mean(v * mode.conj(), axis=2, keepdims=True)
        return (1 if order == 0 else 2) * (coefficient * mode).real

    x, y, z = np.moveaxis(values, -1, 0)
    br = project(x*c + y*s)
    bt = project(y*c - x*s) if order else 0.
    result = np.stack((br*c - bt*s, br*s + bt*c, project(z)), axis=-1)
    result[:, 0, :, :2] = 0.
    if order:
        result[:, 0, :, 2] = 0.
    return result


def _reconstruct(profile, kind, table, projected=False):
    receipt = validate_active_fem_profile(profile)
    edge = receipt["hard_edge_lens"]
    recipe = load_profile(input_file(profile, "geometry_recipe"))
    if recipe["current_A"] != profile["current_A"]:
        raise ValueError("The magnetic recipe and FEM currents differ")
    sources = {k: dict(row, current_A=profile["current_A"][k]) for k, row in recipe["recipe"]["sources"].items()}
    parts = installed_column_parts(*(read_document(input_file(profile, k)) for k in ("column_manifest", "recording_manifest")))
    windows = lens_windows(parts, sources, profile["gun_exit_z_mm"], edge["residual_fraction"])
    if (windows != edge["windows"] or {w["source"] for w in windows} != edge["contributions"].keys()
            or any(edge[k] != v for k, v in profile["refinement"]["hard_edge"].items() if k != "enabled")):
        raise ValueError("Check pole gaps, bores, shield planes and winding extents, then rebuild the FEM tables")
    z = table["z_m"]
    total = np.zeros_like(table["polar_field_T"])
    rows = []
    with np.load(input_file(profile, "winding_basis"), allow_pickle=False) as basis:
        for window in windows:
            key = window["source"]
            item = edge["contributions"][key]
            if item["current_a"] != profile["current_A"][key]:
                raise ValueError(f"Wrong basis current for {key}")
            mask = window_mask(z, [window], edge["shield_planes_from_tip_mm"], edge["edge_smoothing_mm"])
            support = window_support(mask, z)
            row = item.get(kind)
            if support is None and row is None:
                continue
            if support is None or row is None or support[:2] != (row["start"], row["stop"]):
                raise ValueError(f"{kind}: incorrect axial support for {key}")
            lo, hi, slope = support
            values = basis[row["key"]]
            if (values.shape != total[lo:hi].shape or not np.isfinite(values).all()
                    or np.any(values[(mask[lo:hi] == 0) & (slope[lo:hi] == 0)])):
                raise ValueError(f"{kind}: invalid or leaking winding {key}")
            order = ORDERS[sources[key]["kind"]]
            pure = single_order(values, order)
            total[lo:hi] += pure if projected else values
            rows.append(dict(winding=key, order=order, current_A=item["current_a"],
                             support_mm=(1000*z[[lo, hi-1]]).tolist(), peak_T=float(np.max(abs(values))),
                             other_orders_peak_T=float(np.max(abs(values - pure)))))
    return total, rows


def audit_field(profile):
    """Compare the actual tracking field with independently bounded winding contributions."""
    receipt = validate_active_fem_profile(profile)
    solution = load_profile(input_file(profile, "solution_receipt"))
    mesh = load_profile(input_file(profile, "mesh_recipe"))
    for key in ("mesh", "solution", *profile["constitutive_curves"]):
        input_file(profile, key)
    if not (solution["material_model"] == "linear" and receipt["round_lens_symmetry"]
            and solution["solution_sha256"] == profile["solution_sha256"] == profile["assets"]["solution"]["sha256"]
            and solution["mesh_sha256"] == mesh["sha256"] == profile["assets"]["mesh"]["sha256"]
            and receipt["recipe_sha256"] == mesh["input_sha256"] == profile["assets"]["geometry_recipe"]["sha256"]):
        raise ValueError("Need a matching linear magnetic solve, mesh, geometry and symmetric bore tables")
    windows = receipt["round_lens_symmetry"]["multipole_windows_m"]
    odd = [lo*1000 for lo, _, m in windows if m % 2]
    report = dict(relative_permeability=solution["linear_relative_permeability"],
                  first_odd_window_mm=min(odd, default=None), windings=[], max_forbidden_T=0.)
    for kind in ("gun", "column"):
        table = load_bore_table(profile, kind)
        total, rows = _reconstruct(profile, kind, table)
        if not np.array_equal(table["polar_field_T"], total):
            raise ValueError(f"The {kind} table differs from its bounded winding contributions")
        report["windings"].extend(rows)
        a = np.arange(total.shape[2]) * (2*np.pi / total.shape[2])
        for j in range(0, len(total), 128):
            block = total[j:j+128]
            allowed = symmetrize(table["z_m"][j:j+128], a, block, windows)
            report["max_forbidden_T"] = max(report["max_forbidden_T"], float(np.max(abs(block - allowed))))
    return report


def rotate_table(table):
    values = table["polar_field_T"]
    if values.shape[2] % 2:
        raise ValueError("Diametric control requires an even angular grid")
    values = np.roll(values, values.shape[2]//2, axis=2)
    values[..., :2] *= -1
    digest = hashlib.sha256((str(table["field_sha"]) + ":rotated").encode()).hexdigest()
    result = dict(table, polar_field_T=values, field_sha=np.array(digest))
    if "objective_field" in table:
        # The extra field is rotationally symmetric. Rotate the signed
        # background separately since it includes all multipole windings.
        winding = np.roll(table["winding_only_T"], values.shape[2]//2, axis=2)
        winding[..., :2] *= -1
        result["winding_only_T"] = winding
    return result


def diagnostic_table(profile, kind, diagnostic):
    """Rotate the whole field through pi, including multipole content in round coils."""
    if diagnostic not in ("rotated", "projected", "projected-rotated"):
        raise ValueError("Unknown single-electron field control")
    table = load_bore_table(profile, kind)
    values = table["polar_field_T"]
    if diagnostic.startswith("projected"):
        values, _ = _reconstruct(profile, kind, table, projected=True)
        digest = hashlib.sha256((profile["solution_sha256"] + ":projected").encode()).hexdigest()
        table = dict(table, polar_field_T=values, field_sha=np.array(digest))
    return rotate_table(table) if diagnostic.endswith("rotated") else table


def trial_fields(profile, plan):
    from temsim.fem.illumination import compose_field, read_lenses
    from temsim.fem.relay import reference
    from temsim.fem.split_condenser import SplitCondenser
    from temsim.fem.window_study import WindowStudy

    if (plan["schema"] != "fem-illumination-v1" or plan["reference"] != reference(profile)
            or not 0 < plan["foil_diameter_um"] <= profile["c2_aperture_um"] + 1.e-9
            or plan["lenses_A"] != read_lenses(plan["current_A"])):
        raise ValueError("Trial reference, aperture or winding currents differ")
    table = load_bore_table(profile, "column")
    study = WindowStudy(profile, table)
    split = None
    if plan["geometry"] in ("split", "split_return"):
        spec = plan["split"]
        if plan["geometry"] == "split_return" and spec.get("return_plate") is not True:
            raise ValueError("The dual-gap return is missing from the supplied field")
        split = SplitCondenser(profile, table, pitch_mm=spec["pitch_mm"], return_plate=spec["return_plate"])
        if split.summary()["basis_sha256"] != spec["basis_sha256"]:
            raise ValueError("Split field basis changed since population trace")
    elif plan["geometry"] != "installed":
        raise ValueError("Unknown illumination geometry")
    trial = compose_field(study, plan["current_A"], split, round_only=plan["round_only"])
    if "objective_field" in plan:
        from temsim.fem.objective_field import apply_target
        if (split is not None or plan["round_only"] or plan["mode"] != "nano_probe_large_angle"
                or plan.get("split") is not None):
            raise ValueError("Objective field design requires the full Large Angle column")
        from temsim.fem.objective_coil import SCHEMA, apply_coils
        spec = plan["objective_field"]
        if isinstance(spec, dict) and spec.get("schema") == SCHEMA:
            trial = apply_coils(study, plan["current_A"], spec)
        else:
            trial = apply_target(study, trial, spec)
    if str(trial["field_sha"]) != plan["field_sha256"]:
        raise ValueError("Reconstructed field differs from population trace")
    if "c1_diameter_um" in plan:
        trial["c1_diameter_um"] = plan["c1_diameter_um"]
    return trial, plan["foil_diameter_um"]


def pair_error(a, b, until_mm=None):
    """Compare opposite launches on every common accepted z step."""
    if until_mm is not None:
        a = a[a[:, 2] < until_mm]
        b = b[b[:, 2] < until_mm]
    if (not len(a) or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.allclose(a[:, 2], b[:, 2], atol=1e-9, rtol=0)):
        raise ValueError("Different or invalid integration steps for opposite launches")
    error = np.hypot(a[:, 0]+b[:, 0], a[:, 1]+b[:, 1]) * 1e6
    i = np.argmax(error)
    return dict(max_nm=float(error[i]), z_mm=float(a[i, 2]))


def check_symmetry(profile=None, *, stage=None, projected=False, proposal=None):
    profile = load_profile(default_fem_profile()) if profile is None else profile
    field = audit_field(profile)
    if projected and proposal:
        raise ValueError("Use a recorded illumination trial or a projected control separately")
    illumination = trial_fields(profile, proposal) if proposal else None
    until = None if proposal and proposal["round_only"] else field["first_odd_window_mm"]
    issues, pairs = [], []
    if field["max_forbidden_T"] > 1e-10:
        issues.append("Magnetic harmonics outside the allowed round and multipole orders")
    plan = [Emission(0., 0., .3, 0., 0.)]
    for polar, bearing in ((.1, 0), (.1, 90), (1., 45), (1., 135), (2., 0), (2., 90), (4., 0), (4., 90)):
        plan.extend(Emission(0., 0., .3, polar, bearing+d) for d in (0, 180))
    rays = trace_electrons(plan, profile=profile, stage=stage, illumination=illumination,
                           diagnostic="projected" if projected else None)
    control = trace_electrons(plan[1:], profile=profile, stage=stage, illumination=illumination,
                              diagnostic="projected-rotated" if projected else "rotated")
    centre, info = rays[0]
    if np.max(abs(centre[:, :2])) > 1e-9 or info["outcome"] != "reached_specimen":
        issues.append("Axial electron displaced or intercepted")
    for (a, ma), (b, mb), (c, mc), (d, md) in zip(
            rays[1::2], rays[2::2], control[1::2], control[::2], strict=True):
        emission = ma["emission"]
        name = f"polar {emission['polar_deg']:g} azimuth {emission['azimuth_deg']:g}"
        row = dict(launch=name, endpoints=[ma["component"], mb["component"]],
                   specimen_xy_nm=[(v[-1, :2]*1e6).tolist() if m["outcome"] == "reached_specimen" else None
                                   for v, m in ((a, ma), (b, mb))])
        pairs.append(row)
        try:
            early = row["before_odd"] = pair_error(a, b, until)
            full = row["rotated_control"] = max(pair_error(a, c), pair_error(b, d),
                                                key=lambda item: item["max_nm"])
            row["energy_error_eV"] = max(abs(ma["final_energy_ev"] - mc["final_energy_ev"]),
                                         abs(mb["final_energy_ev"] - md["final_energy_ev"]))
            if max(early["max_nm"], full["max_nm"]) > 1e-3:
                issues.append(f"{name}: position residual above 1 pm")
            if (ma["component"] != mc["component"] or mb["component"] != md["component"]
                    or row["energy_error_eV"] > 1e-5):
                issues.append(f"{name}: endpoint or energy mismatch under rotation")
            if ma["component"] != mb["component"]:
                issues.append(f"{name}: asymmetric interception, inspect multipole optics")
        except ValueError as exc:
            issues.append(f"{name}: {exc}")
    arrivals = sum(m["outcome"] == "reached_specimen" for _, m in rays[1:])
    if not arrivals:
        issues.append("No off-axis specimen coverage")
    worst = max(field["windings"], key=lambda w: w["other_orders_peak_T"], default=None)
    summary = f"{'Review' if issues else 'Pass'} · {len(pairs)} pairs · {arrivals}/{len(plan)-1} off-axis arrivals"
    if issues:
        summary += " · " + issues[0]
    if worst and worst["other_orders_peak_T"] > 1e-10 and not (proposal or projected):
        summary += f" · Mixed orders in basis: {worst['winding']} {worst['other_orders_peak_T']*1000:.3g} mT peak"
    return dict(passed=not issues, summary=summary, projected=projected, field=field, issues=issues, pairs=pairs,
                trial_mode=proposal["mode"] if proposal else None, field_sha256=info["field_sha256"],
                foil_diameter_um=proposal["foil_diameter_um"] if proposal else profile["c2_aperture_um"],
                solution_sha256=profile["solution_sha256"], electrode_request_sha256=profile["electrode_request_sha256"])


def main():
    from temsim.fem.resources import limit_worker
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projected", action="store_true", help="Diagnostic single-order response for each winding")
    parser.add_argument("--proposal", type=Path, help="Repeat the check using an illumination proposal.json")
    args = parser.parse_args()
    limit_worker()
    report = check_symmetry(load_profile(args.profile), projected=args.projected,
                            proposal=load_profile(args.proposal) if args.proposal else None)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["summary"])


if __name__ == "__main__":
    main()
