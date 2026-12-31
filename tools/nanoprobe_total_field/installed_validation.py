"""Verify independent installed lens profiles, calibrated scales and counted Si [110] images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.detector_counts import audit_channels
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_options import check_projector_model
from temsim.fem.resources import limit_worker
from temsim.fem.tem_camera import digest, load_camera
from temsim.paths import bundled_root


def compare_arrays(first, second, keys=None):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        if keys is None and set(a.files) != set(b.files):
            raise ValueError("Different event archive columns")
        for key in keys or a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=f"Mismatch in {key} of {first.name}")


def optical_check(profile, report, record):
    projection = record["projection"]
    check_projector_model(projection, "linear")
    cal = projection["calibration"]
    settings = dict(target=cal["target"], objective_um=30. if cal["mode"] == "imaging" else None)
    results = []
    for pitch in (.5, .375):
        _, pr = solve_projector(profile, report, cal["mode"], cal["detector"], pitch_mm=pitch,
                                include_profiles=True, experimental_mesh=pitch != .5, **settings)
        if pitch == .5 and any(projection[k] != pr[k] for k in
                                ("calibration", "geometry", "field", "validation", "incident_sha256")):
            raise ValueError("Rebuilt nominal lens model or calibration differs from exposure")
        if pr["field"].get("compact") or pr["field"].get("shape_normalization"):
            raise ValueError("Only the original pole and coil geometry is admissible")
        profiles = {k:{n:v for n,v in row.items() if n not in ("z_mm", "bz_t")}
                    for k,row in pr["lens_profiles"].items()}
        results.append(dict(pitch_mm=pitch, lenses=profiles, mesh=pr["field"]["mesh"],
                            section_sha256=pr["field"]["section_sha256"],
                            basis_sha256=pr["field"]["basis_sha256"],
                            validation=pr["validation"], calibration=pr["calibration"]))
    return dict(counts=record["counts"], meshes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("illumination", "tem", "scan", "open_beam", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    tem, _ = trial_trace(args.illumination, profile)
    base = bundled_root() / "docs/nanoprobe/data"
    summary = dict(schema="installed-projector-validation-v1", scope="Original DL, IL, P1 and P2. "
                   "TEM uses split Microprobe illumination. STEM uses the full-bandwidth 60 um relay.",
                   tem_arrivals=tem["sample"], tem_landings_sha256=tem["landings_sha256"])
    compare_arrays(args.illumination/"landings.npz", base/"tem_illumination/landings.npz")
    exit_waves = set()
    for mode in ("imaging", "diffraction"):
        path = args.tem/mode
        _, record = load_camera(path, profile, repeat_draw=True)
        if record["source_sha256"] != tem["landings_sha256"]:
            raise ValueError("TEM input differs from the freshly traced illumination")
        exit_waves.add(record["exit_wave_sha256"])
        for name in ("camera.npz", "transfer.npz"):
            compare_arrays(path/name, base/("tem_"+mode)/name)
        print("Recalibrating", mode, flush=True)
        result = optical_check(profile, tem, record)
        result.update(events_and_transfer_equal=True, reflections=record.get("reflections", []))
        summary[mode] = result
    if len(exit_waves) != 1:
        raise ValueError("The camera frames use different exit waves")
    summary["exit_wave_sha256"] = exit_waves.pop()
    scan = args.scan
    relay = load_profile(scan/"particles.json")
    meta = load_profile(scan/"si110.json")
    if relay["landings_sha256"] != digest(scan/"landings.npz") or meta["counts"] != audit_channels(scan)["counts"]:
        raise ValueError("HAADF trace or channel recount differs")
    for file in ("landings.npz", "channels/mode-1.npz", "channels/mode-2.npz", "channels/mode-3.npz"):
        compare_arrays(scan/file, base/"si110_hits_relay"/file)
    compare_arrays(scan/"si110.npz", base/"si110_hits_relay/si110.npz", ("x_nm", "y_nm", "detected"))
    print("Recalibrating HAADF", flush=True)
    summary["haadf"] = optical_check(profile, relay, meta)
    from temsim.fem.si110 import contrast
    with np.load(scan / "si110.npz", allow_pickle=False) as raw:
        shape = contrast(raw["detected"])
    summary["haadf"].update(landings_and_channels_equal=True, detector_mrad=meta["detector_mrad"],
                            arrivals=relay["sample"], dip=shape["midpoint_dip_relative_to_weaker_column"],
                            two_local_maxima=shape["nominal_columns_both_local_maxima"])
    bundle = load_profile(args.open_beam/"projection.json")
    if (bundle["path_sha256"] != digest(args.open_beam/"paths.npz")
            or bundle["incident_sha256"] != tem["field_sha256"]
            or bundle["calibration"] != summary["imaging"]["meshes"][0]["calibration"]):
        raise ValueError("Open beam is inconsistent with the TEM imaging calibration")
    if sum(bundle[k] for k in ("missed", "blocked", "turned", "detector_rays")) != tem["sample"]:
        raise ValueError("Incomplete trajectory count")
    total = sum(bundle[k+"_pA"] for k in ("missed", "blocked", "turned", "detector"))
    np.testing.assert_allclose(total, bundle["sample_pA"], rtol=1.e-11)
    summary["open_beam"] = {k:bundle[k] for k in ("blocked", "missed", "turned", "detector_rays",
        "sample_pA", "detector_pA", "turned_pA", "blocked_pA", "missed_pA", "turn_checks")}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(summary, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print("PASS", args.output)


if __name__ == "__main__":
    main()
