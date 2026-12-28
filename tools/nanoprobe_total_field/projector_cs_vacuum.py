"""Compare freshly counted Si exposures with an independent matched vacuum dose.

Keep the same exit-plane position, propagation, source quadrature and
projector. Only the scattering potential is removed. Use a different shot
seed for the blank. Never subtract a flat background from a camera image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from temsim.fem.camera_counts import count_camera, audit_camera
from temsim.fem.normal_camera import project_normal
from temsim.fem.profiles import load_profile, default_fem_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.tem_camera import digest, load_camera
from temsim.fem.tem_field_camera import sensor


def regions(frame, mode, projection):
    mid = len(frame)//2
    if mode == "imaging":
        return dict(central_four=int(frame[mid-1:mid+1, mid-1:mid+1].sum()))
    y, x = np.nonzero(frame)
    radius_mm = np.hypot(x+.5-mid, y+.5-mid)*projection["geometry"]["pitch_um"]*.001
    return dict(beyond_35_mrad=int(frame[y, x][radius_mm > 50.*np.sin(.035)].sum()))


def reference(illumination, camera, output, *, paired_transfer=False, wait_seconds=0.):
    profile = load_profile(default_fem_profile())
    report, rays = trial_trace(illumination, profile)
    data = dict(schema="normal-b-vacuum-check-v1", landings_sha256=report["landings_sha256"],
                scope="Independent Poisson exposures with the same mean dose. Imaging counts use "
                "the four central pixels. Diffraction counts use centres outside the nominal "
                "35 mrad radius of a 50 mm camera. This is a scattering control only.")
    data["paired_transfer"] = paired_transfer
    for mode in ("imaging", "diffraction"):
        deadline = time.monotonic()+wait_seconds
        while not (camera/mode/"camera.json").exists() and time.monotonic() < deadline:
            time.sleep(1.)
        image, meta = load_camera(camera/mode, profile, repeat_draw=True)
        calibration = meta["projection"]["calibration"]
        branch = calibration.get("branch")
        if (meta["source_sha256"] != report["landings_sha256"] or meta["mode"] != mode
                or meta["projection"]["incident_sha256"] != report["field_sha256"]
                or branch not in ("normal-b-projection-v2", "normal-b-projection-v3")):
            raise ValueError("Choose the matched corrected Si camera trial")
        original = branch == "normal-b-projection-v3" and calibration["image_corrector"].get("revision") is None
        prior = branch == "normal-b-projection-v3" and not original and not calibration.get("band_optimized")
        tables = None
        if paired_transfer:
            # Use only the rays of this verified exposure, never the Si
            # intensity, wave or detections for the vacuum calculation.
            tr, projection = None, meta["projection"]
            with np.load(camera/mode/"transfer.npz", allow_pickle=False) as saved:
                tables = dict(saved)
        else:
            tr, projection = solve_projector(profile, report, mode, "camera", target=meta["target"],
                                             objective_um=meta["objective_um"],
                                             equivalent=branch == "normal-b-projection-v2",
                                             original_insert=original, prior_joint=prior)
            sensor(tr, projection, meta["projection"]["geometry"]["pitch_um"])
            if (projection["calibration"] != meta["projection"]["calibration"]
                    or projection["field"]["radial_basis_sha256"] != meta["projection"]["field"]["radial_basis_sha256"]):
                raise ValueError("Projection calibration changed")
        prob, loss, transfer, _, source, blank, wave_hash = project_normal(
            tr, projection, rays, meta["cells"], meta["underfocus_nm"], meta["specimen"]["cif_sha256"],
            vacuum=True, paired_tables=tables)
        if (not blank["vacuum"] or wave_hash == meta["exit_wave_sha256"] or source != meta["source_density"]
                or blank["thickness_nm"] != meta["thickness_nm"]
                or transfer["pupil_mrad"] != meta["transfer"]["pupil_mrad"]):
            raise ValueError("Unmatched vacuum control")
        seed = meta["seed"]+1
        frame, events, stats = count_camera(prob, current_pa=meta["current_pa"],
                                            exposure_ms=meta["exposure_ms"], seed=seed, **loss)
        audit = audit_camera(frame, events, stats)
        path = output/(mode+".npz")
        np.savez_compressed(path, detected=frame, probability=prob, **events)
        data[mode] = dict(seed=seed, shot_ms=meta["exposure_ms"], current_pa=meta["current_pa"],
                          vacuum_wave_sha256=wave_hash, si_wave_sha256=meta["exit_wave_sha256"],
                          blank_file_sha256=digest(path), transfer_sha256=meta["files"]["transfer.npz"],
                          audit=audit, dose=stats,
                          blank_counts=regions(frame, mode, projection), si_counts=regions(image, mode, projection),
                          si_dose=meta["counts"])
        print(mode, data[mode]["blank_counts"], data[mode]["si_counts"], flush=True)
    return data


def verify_reference(camera, output):
    """Recount landing records from disk, then replay the independent dose draws."""
    profile = load_profile(default_fem_profile())
    report = json.loads((output/"comparison.json").read_text(encoding="utf-8"))
    if any(report["imaging"][k] != report["diffraction"][k]
           for k in ("vacuum_wave_sha256", "si_wave_sha256", "seed", "shot_ms", "current_pa")):
        raise ValueError("Imaging and diffraction used different reference waves or doses")
    for mode in ("imaging", "diffraction"):
        image, meta = load_camera(camera/mode, profile, repeat_draw=True)
        row = report[mode]
        stats = row["dose"]
        path = output/(mode+".npz")
        if (report["landings_sha256"] != meta["source_sha256"]
                or (report.get("paired_transfer") and row["transfer_sha256"] != meta["files"]["transfer.npz"])
                or digest(path) != row["blank_file_sha256"] or meta["mode"] != mode
                or row["si_wave_sha256"] != meta["exit_wave_sha256"]
                or row["vacuum_wave_sha256"] == row["si_wave_sha256"]
                or row["current_pa"] != meta["current_pa"] or row["shot_ms"] != meta["exposure_ms"]
                or row["seed"] != meta["seed"]+1 or row["si_dose"] != meta["counts"]
                or row["si_counts"] != regions(image, mode, meta["projection"])):
            raise ValueError("Unmatched camera and vacuum records")
        with np.load(path, allow_pickle=False) as data:
            recorded = data["detected"]
            events = {k: data[k] for k in ("pixel_id", "multiplicity", "losses")}
            repeated, _, dose = count_camera(data["probability"], current_pa=row["current_pa"],
                exposure_ms=row["shot_ms"], seed=row["seed"],
                **{k: stats["probability"][k] for k in ("unresolved", "blocked", "missed")})
            if (audit_camera(recorded, events, stats) != row["audit"]
                    or dose["counts"] != stats["counts"] or not np.array_equal(repeated, recorded)
                    or row["blank_counts"] != regions(recorded, mode, meta["projection"])):
                raise ValueError("Vacuum landing records disagree with the recorded dose")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("illumination", "camera", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--paired-transfer", action="store_true",
                        help="Use the verified Si exposure's FEM transfer for the matched vacuum waves")
    parser.add_argument("--wait-seconds", type=float, default=0.,
                        help="Wait for each Si camera record when collecting paired frames concurrently")
    args = parser.parse_args()
    limit_worker()
    args.output.mkdir(parents=True, exist_ok=False)
    result = reference(args.illumination, args.camera, args.output, paired_transfer=args.paired_transfer,
                       wait_seconds=args.wait_seconds)
    (args.output/"comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    verify_reference(args.camera, args.output)


if __name__ == "__main__":
    main()
