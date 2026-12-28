"""Independent opposite launches in the linear incident and installed projector fields."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.probe_aberrations import check_pairs, symmetry_plan
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.relay import reference, trial_table
from temsim.fem.resources import limit_worker
from temsim.fem.single_electron import trace_electrons
from temsim.fem.symmetry import pair_error, trial_fields
from temsim.fem.tem_camera import bundled_illumination


def relay_pairs(profile, design):
    field = trial_table(profile, load_bore_table(profile, "column"), design["relay"])
    if str(field["field_sha"]) != design["field_sha256"] or design["reference"] != reference(profile):
        raise ValueError("Relay and active instrument disagree")
    result = check_pairs(profile, field, 60.)
    rows = result.pop("records")
    result["endpoint_pairs"] = dict(Counter(r["endpoints"][0] for r in rows))
    result["unmatched_pairs"] = sum(r["endpoints"][0] != r["endpoints"][1] for r in rows)
    result["scope"] = ("Both electrons launched in the unchanged relay. Before the first odd field the "
                       "direct position sum tests inversion. A separate integration rotates launch and "
                       "field together through pi to include the hexapoles. The direct specimen sum "
                       "can contain physical hexapole displacements.")
    if not result["passed"]:
        raise ValueError(result["issues"])
    return result


def round_pairs(profile, plan):
    if not plan["round_only"]:
        raise ValueError("The TEM direct inversion check requires round fields")
    field, aperture = trial_fields(profile, plan)
    rays = trace_electrons(symmetry_plan(), profile=profile, illumination=(field, aperture))
    endpoints = Counter()
    residual, energy, unmatched = 0., 0., 0
    for (a, left), (b, right) in zip(rays[::2], rays[1::2], strict=True):
        unmatched += int(left["component"] != right["component"])
        endpoints[left["component"]] += 1
        residual = max(residual, pair_error(a, b)["max_nm"]*1000)
        energy = max(energy, abs(left["final_energy_ev"] - right["final_energy_ev"]))
    arrived = sum(r[1]["outcome"] == "reached_specimen" for r in rays[::2])
    if not arrived or unmatched or residual > 1. or energy > 1.e-5:
        raise ValueError(f"Review TEM symmetric launches {arrived=} {unmatched=} {residual=} {energy=}")
    return dict(pairs=len(rays)//2, arrived_pairs=arrived, unmatched_pairs=unmatched,
                endpoint_pairs=dict(endpoints), max_direct_pm=residual, max_energy_error_eV=energy,
                field_sha256=str(field["field_sha"]), aperture_um=aperture, passed=True,
                scope="Direct inversion at common integration steps through the round TEM illumination.")


# These are specimen-plane diagnostics in canonical coordinates, separate from the gun launches.
GRID = dict(xy_nm=[[0., 0.], [3., -2.]], alpha_mrad=[.1, 6., 10., 12., 15., 25., 39., 45., 70., 100., 150.],
            azimuth_deg=[0., 30., 60., 90., 120., 150.], energy_offset_ev=[0., .55])


def projector_pairs(profile, incident, mode, detector, target, aperture=None):
    tracer, receipt = solve_projector(profile, incident, mode, detector, target=target, objective_um=aperture)
    cal, field = receipt["calibration"], receipt["field"]
    if field["material_model"] != "linear" or field["compact"]:
        raise ValueError("Expected the original linear projector")
    points, energies = [], []
    for (x, y), angle, az, delta in product(*GRID.values()):
        u = np.sin(.001*angle)
        phi = np.deg2rad(az)
        points.append([1.e-6*x, 1.e-6*y, u*np.cos(phi), u*np.sin(phi)])
        energies.append(cal["energy_ev"]+delta)
    states = np.vstack([points, -np.asarray(points)])
    result = tracer.trace(states, np.tile(energies, 2), canonical=True, keep=len(states))
    n = len(points)
    unpaired = ((result.hit[:n] != result.hit[n:]) |
                (result.stop_index[:n] != result.stop_index[n:]) |
                (result.stop_z_mm[:n] != result.stop_z_mm[n:]))
    stopped = result.stop_index[:n] >= 0
    hits = result.hit[:n]
    finite = np.isfinite(result.xy_mm).all(axis=2)
    if (unpaired.any() or not np.array_equal(finite[:n], finite[n:]) or not hits.any()
            or not stopped.any() or not np.array_equal(np.isfinite(result.final_mm).all(axis=1),
                                                       result.stop_index < 0)):
        raise ValueError("Unmatched projector pair or insufficient hit and interception coverage")
    position = result.xy_mm[:n]+result.xy_mm[n:]
    path_pm = float(np.max(np.linalg.norm(position[finite[:n]], axis=-1))*1.e9)
    landing = result.final_mm[:n]+result.final_mm[n:]
    end_pm = float(np.max(np.linalg.norm(landing[~stopped], axis=-1))*1.e9)
    if max(path_pm, end_pm) > 1.:
        raise ValueError("Opposite projector trajectories differ by more than 1 pm")
    stops = Counter(tracer.geometry.stops[i][3] for i in result.stop_index[:n][stopped])
    return dict(pairs=n, hit_pairs=int(hits.sum()), missed_pairs=int((~hits & ~stopped).sum()),
                blocked_pairs=dict(stops), unmatched_pairs=int(unpaired.sum()), max_path_sum_pm=path_pm,
                max_endpoint_sum_pm=end_pm, observed_planes=len(result.z_mm), passed=True,
                objective_um=aperture, mode=mode, detector=detector, target=target,
                energy_ev=cal["energy_ev"], currents_a=cal["currents_a"],
                incident_sha256=receipt["incident_sha256"], radial_basis_sha256=field["radial_basis_sha256"],
                a_norm=receipt["validation"]["a_norm"], b_norm_mm=receipt["validation"]["b_norm_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    limit_worker()
    path = default_fem_profile()
    profile = load_profile(path)
    design = load_profile(path.with_name("plate-design.json"))
    tem, _ = trial_trace(bundled_illumination(), profile)
    stem = dict(reference(profile), field_sha256=design["field_sha256"],
                current_A=design["excitation"]["static_currents_A"])
    result = dict(schema="installed-linear-pairs-v1", reference=reference(profile), grid=GRID,
                  scope="Gun launches test incident illumination. Separate finite specimen-plane pairs "
                        "test installed optics at both signs of (x,y,px,py). The path residual uses "
                        "sampled planes before interception. These are unweighted geometry diagnostics "
                        "without Si scattering, separate from detector count exposures.")
    result["stem_incident"] = relay_pairs(profile, design)
    print("STEM incident", result["stem_incident"], flush=True)
    result["tem_incident"] = round_pairs(profile, tem["illumination"])
    print("TEM incident", result["tem_incident"], flush=True)
    for key, settings in (("tem_imaging", (tem, "imaging", "camera", 400000., 30.)),
                          ("tem_diffraction", (tem, "diffraction", "camera", 500.)),
                          ("haadf", (stem, "diffraction", "haadf", 50.))):
        result[key] = projector_pairs(profile, *settings)
        print(key, result[key], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
