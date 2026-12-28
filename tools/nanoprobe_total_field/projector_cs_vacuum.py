"""Compare freshly counted Si exposures with an independent matched vacuum dose.

Keep the same exit-plane position, propagation, source quadrature and
projector. Only the scattering potential is removed. Use a different shot
seed for the blank. Never subtract a flat background from a camera image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.camera_counts import count_camera, audit_camera
from temsim.fem.normal_camera import project_normal
from temsim.fem.profiles import load_profile, default_fem_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.tem_camera import digest, load_camera


def regions(frame, mode, projection):
    mid = len(frame)//2
    if mode == "imaging":
        return dict(central_four=int(frame[mid-1:mid+1, mid-1:mid+1].sum()))
    y, x = np.nonzero(frame)
    radius_mm = np.hypot(x+.5-mid, y+.5-mid)*projection["geometry"]["pitch_um"]*.001
    return dict(beyond_35_mrad=int(frame[y, x][radius_mm > 50.*np.sin(.035)].sum()))


def reference(illumination, camera, output):
    profile = load_profile(default_fem_profile())
    report, rays = trial_trace(illumination, profile)
    data = dict(schema="normal-b-vacuum-check-v1", landings_sha256=report["landings_sha256"],
                scope="Independent Poisson exposures with the same mean dose. Imaging counts use "
                "the four central pixels. Diffraction counts use centres outside the nominal "
                "35 mrad radius of a 50 mm camera. This is a scattering control only.")
    for mode in ("imaging", "diffraction"):
        image, meta = load_camera(camera/mode, profile, repeat_draw=True)
        if (meta["source_sha256"] != report["landings_sha256"] or meta["mode"] != mode
                or meta["projection"]["calibration"].get("branch") != "normal-b-projection-v2"):
            raise ValueError("Choose the matched corrected Si camera trial")
        tr, projection = solve_projector(profile, report, mode, "camera", target=meta["target"],
                                         objective_um=meta["objective_um"])
        if (projection["calibration"] != meta["projection"]["calibration"]
                or projection["field"]["radial_basis_sha256"] != meta["projection"]["field"]["radial_basis_sha256"]):
            raise ValueError("Projection calibration changed")
        prob, loss, transfer, _, source, blank, wave_hash = project_normal(
            tr, projection, rays, meta["cells"], meta["underfocus_nm"], meta["specimen"]["cif_sha256"],
            vacuum=True)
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
                          blank_file_sha256=digest(path), audit=audit, dose=stats,
                          blank_counts=regions(frame, mode, projection), si_counts=regions(image, mode, projection),
                          si_dose=meta["counts"])
        print(mode, data[mode]["blank_counts"], data[mode]["si_counts"], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("illumination", "camera", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    limit_worker()
    args.output.mkdir(parents=True, exist_ok=False)
    result = reference(args.illumination, args.camera, args.output)
    (args.output/"comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
