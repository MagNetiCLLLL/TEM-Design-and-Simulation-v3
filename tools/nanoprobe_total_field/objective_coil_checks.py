"""Separate objective transport-step, magnetostatic mesh and focus sensitivities.

Use the same independent emission and the same specimen surface for every
comparison. Reuse the traced prefix only up to a drift above the objective.
Refocus a changed magnetic mesh with one series current after reporting the
unadjusted paraxial error. No change of current is made in the step test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem import objective_coil as coil
from temsim.fem.illumination import restrict_aperture
from temsim.fem.large_angle_wave import reconstruct
from temsim.fem.objective_grid import refine_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.paths import bundled_root
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import column_inputs

if __package__:
    from .cc_measure import _paraxial
    from .flux_fit import _with_pencils
    from .large_angle_aperture import incident
    from .objective_phase_audit import _backward
else:
    from cc_measure import _paraxial
    from flux_fit import _with_pencils
    from large_angle_aperture import incident
    from objective_phase_audit import _backward


def prefix(mesh, rays, field, split):
    augmented, shape = _with_pencils(rays, mesh["z"][0])
    exits, ids, weights, _ = augmented
    initial, energy, b, scales, ep, r2, factor, polar = column_inputs(mesh, field, exits)
    if not polar or np.any(ep):
        raise ValueError("Use the magnetic-only column")
    z = mesh["z"][:split+1]
    left, right = np.searchsorted(z, [.775, .860])
    section = slice(None, 2*split+1)
    obs = np.array([left, right, split])
    state, loss, history = trace_batch(initial, energy, z, mesh["radius"][:split], obs,
                                       b[section], scales, ep[section], r2, factor, polar,
                                       None, inner_coefficients(b[section]))
    keep = loss == -1
    if min(loss) < -1 or not np.all(keep[weights[ids] == 0.]):
        raise ValueError("Failed prefix or paraxial probe interception")
    before = history[keep & (weights[ids] > 0.)].astype(float)
    slope = (before[:, 1]-before[:, 0])/(z[right]-z[left])
    entrance = np.column_stack([before[:, 0]+(.860-z[left])*slope, slope])
    selected = ids[keep & (weights[ids] > 0.)]
    return state[keep], energy[keep], selected, entrance, shape


def segment(mesh, split, n, table):
    grid = refine_mesh(mesh, dict(rk_substeps=n))
    section = slice(2*split, None)
    tail = dict(grid, z=grid["z"][split:], radius=grid["radius"][split:],
                **{name: grid[name][section] for name in ("electric_index", "electric_dz", "electric_fraction")})
    _, _, field, r, ep, r2, factor, polar = column_inputs(tail, table, np.empty((0, 10)))
    return tail["z"], tail["radius"], field, r, ep, r2, factor, polar


def diagnose(incident_beam, mesh, split, table, n, weights, bins, *, other=None, target=None):
    state, energy, ids, entrance, shape = incident_beam
    z, stops, field, r, ep, r2, factor, polar = segment(mesh, split, n, table)
    if np.any(ep) or not polar:
        raise ValueError("Expected only magnetic fields")
    count = len(ids)
    obs = np.array([0, len(stops)])
    inner = inner_coefficients(field)
    original = None
    trim = 0.
    def trace(start=0):
        end, loss, _ = trace_batch(state[start:], energy[start:], z, stops, obs, field, r, ep,
                                    r2, factor, polar, None, inner)
        if np.any(loss != -1):
            raise ValueError("The objective changed transmission")
        return end[:count-start], _paraxial(end[count-start:].reshape(shape), .25)

    if other is not None:
        basis = coil.read_basis(other)
        spec = table["objective_field"]
        diff = basis @ np.r_[spec["main_A"], spec["coil_at"]]-table["coil_spectrum"]
        nodes = np.sort(np.r_[z, .5*(z[:-1]+z[1:])])
        j = np.searchsorted(nodes, .001*coil.START_MM)
        args = nodes[j:], r, field.shape[2]
        field[j:] += coil.component(*args, diff)
        derivative = coil.component(*args, basis[:, 0])
        def offset(delta):
            field[j:] += derivative*delta
            inner[j:] = inner_coefficients(field[j:])
            return trace(count)[1]
        original = point = offset(0.)
        for _ in range(5):
            error = target-point["paraxial_focus_offset_nm"]
            if abs(error) < .00001:
                break
            change = offset(1.e-5)["paraxial_focus_offset_nm"]-point["paraxial_focus_offset_nm"]
            amount = error*1.e-5/change
            point = offset(amount-1.e-5)
            trim += amount
        if abs(point["paraxial_focus_offset_nm"]-target) > .0001:
            raise ValueError("Could not restore reference focus on the new mesh")
    end, pencil = trace()
    data = dict(end=end, energy_eV=energy[:count], current_uA=weights[ids],
                entrance=entrance, axial_field_T=field[-1, 0, 0, 2])
    wave, _ = reconstruct(data, energy_bins=bins)
    keys = ("modes", "d50_nm", "d95_nm", "alpha95_mrad", "phase_residual_rms_nm",
            "third_harmonic_fraction", "outside_05_fraction", "outside_10_fraction",
            "sample_pA", "warnings")
    row = dict(substeps=n, steps_from_drift=len(z)-1, cc_mm=pencil["cc_mm"],
               focus_nm=pencil["paraxial_focus_offset_nm"], backward_pm=_backward(z, inner, r[1], factor),
               wave={k: wave[k] for k in keys})
    if other is not None:
        with np.load(other) as a:
            m = json.loads(str(a["metadata"]))
        row.update(basis_sha256=hashlib.sha256(other.read_bytes()).hexdigest(), pitch_mm=m["pitch_mm"],
                   padding_mm=m["padding_mm"], nodes=m["nodes"], raw_cc_mm=original["cc_mm"],
                   raw_focus_nm=original["paraxial_focus_offset_nm"], series_trim_A=trim)
    print(row, flush=True)
    return row


def check(cache, other, *, count=65536, seed=19271, bins=16):
    profile = load_profile(default_fem_profile())
    root = bundled_root() / "docs/nanoprobe/data"
    old, new = [load_profile(root / f"large_angle_coil/{tag}.json") for tag in ("reference", "proposal")]
    if (old["field_sha256"] != new["cc_correction"]["baseline_field_sha256"]
            or any(old[k] != new[k] for k in ("c1_diameter_um", "foil_diameter_um"))
            or any(old["lenses_A"][k] != new["lenses_A"][k] for k in ("C1", "C2"))):
        raise ValueError("Check the paired proposal identities first")
    mesh, _, rays, _ = incident(profile, cache, count, seed, old["c1_diameter_um"])
    foil, = [f for f in load_profile(input_file(profile, "electrodes"))["request"]["rings"]
             if f["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, old["foil_diameter_um"])
    split = int(np.searchsorted(mesh["z"], 1.575))
    report = dict(schema="objective-coil-controls-v1", count=count, seed=seed, bins=bins,
                  split_mm=1000.*mesh["z"][split], fixed_aperture_um=old["foil_diameter_um"])
    matched = None
    for side, plan in (("before", old), ("after", new)):
        table, _ = trial_fields(profile, plan)
        beam = prefix(mesh, rays, table, split)
        if matched is None:
            matched = beam[1:4]
        elif any(not np.array_equal(a, b) for a, b in zip(matched, beam[1:4])):
            raise ValueError("Trajectories, energies or entrance directions differ between cases")
        report[side] = dict(field_sha256=plan["field_sha256"], arrivals=len(beam[2]), steps=[
            diagnose(beam, mesh, split, table, n, rays[2], bins) for n in (1, 4, 8, 16)])
    spec = new["objective_field"]
    n = spec["rk_substeps"]
    ref, = [row for row in report["after"]["steps"] if row["substeps"] == n]
    report["mesh_checks"] = [diagnose(beam, mesh, split, table, n, rays[2], bins, other=path,
                                      target=ref["focus_nm"]) for path in other]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--other", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused file")
    limit_worker()
    result = check(args.gun_cache, args.other)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
