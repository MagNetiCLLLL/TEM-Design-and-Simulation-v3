"""Double the lateral Si patch at fixed sampling for one coherent image state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.normal_camera import _waves, source_nodes
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.si110 import _scan_source
from temsim.fem.tem_camera import load_camera
from temsim.fem.tem_exit import silicon_110_unit
from temsim.fem.tem_transfer import transfer_wave, wide_image_map


def state(rays, meta, radial, pixels):
    """Generate the middle-energy translated wave again at the requested patch size."""
    import abtem
    spec = meta["specimen"]
    pitch = spec["pitch_nm"]
    modes, atoms, thickness, _, _, _, metrics = _scan_source(
        rays, silicon_110_unit, 17, 3, pixels, pitch, register_peak=True)
    pupil, info, residual, weights = modes[1]
    shifts, _ = source_nodes(residual, weights, 8)
    if info["energy_eV"] != spec["energy_eV"]:
        raise ValueError("The energy grouping changed")
    period = thickness/2.
    atoms = atoms[atoms.positions[:, 2] < period]
    atoms.cell[2, 2] = period
    with abtem.config.set({"fft": "numpy", "device": "cpu", "precision": "float64",
                           "diagnostics.progress_bar": False}):
        potential = abtem.Potential(atoms, gpts=(pixels, pixels), slice_thickness=(period/2.,)*2,
                                    parametrization="lobato", projection="infinite",
                                    periodic=False, device="cpu").build(lazy=False)
        wave, cutoff = next(_waves(pupil, info["energy_eV"], pitch, shifts[:1], potential, spec["cells"]))
    channel = dict(spec, pixels=pixels, illumination_radius_nm=pixels*pitch/2.,
                   cutoff_mrad=cutoff, transmitted_fraction=float(np.vdot(wave, wave).real))
    projection = meta["projection"]
    focus = meta["underfocus_nm"]
    mapping = wide_image_map(radial, projection["calibration"], channel, focus)
    frame, _, _ = transfer_wave(wave, channel, projection, radial, underfocus_nm=focus,
                                subdivisions=meta["transfer"]["subdivisions"], image_map=mapping)
    mid = len(frame)//2
    x = (np.arange(len(frame))+.5-mid)*meta["transfer"]["object_pixel_nm"]
    radius = np.hypot(x[:, None], x)
    result = dict(pixels=pixels, pitch_nm=pitch, patch_nm=pixels*pitch,
                  registration_nm=metrics["scan_registration"]["applied_shift_xy_nm"],
                  translation_nm=shifts[0].tolist(), detected=float(frame.sum()),
                  centre_2x2=float(frame[mid-1:mid+1, mid-1:mid+1].sum()),
                  outside_1nm=float(frame[radius>1.].sum()), outside_2nm=float(frame[radius>2.].sum()))
    return frame, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("imaging", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    trial, rays = trial_trace(args.illumination, profile)
    _, meta = load_camera(args.imaging, profile, repeat_draw=True)
    if (meta["source_sha256"] != trial["landings_sha256"] or meta["mode"] != "imaging"
            or meta["projection"]["calibration"].get("branch") not in ("normal-b-projection-v2",
                                                                        "normal-b-projection-v3")):
        raise ValueError("Supply the matching corrected Normal B imaging run")
    with np.load(args.imaging/"transfer.npz", allow_pickle=False) as file:
        radial = {k: file[k] for k in file if not k.startswith("group_")}
    size = meta["specimen"]["pixels"]
    small, nominal = state(rays, meta, radial, size)
    reference = meta["transfer"]["sampling_check"]["nominal"]
    if any(abs(nominal[key]-reference[key]) > 1.e-9 for key in ("detected", "centre_2x2")):
        raise ValueError("The representative source state differs from the exposure")
    large, doubled = state(rays, meta, radial, 2*size)
    report = dict(scope="Single middle-energy source state, first translation. Absolute probabilities per incident "
                        "electron. Reconstruct the pupil and vacuum peak on each grid and hold the angular map "
                        "and camera sampling fixed. This tests lateral support before drawing the dose.",
                  source_sha256=meta["source_sha256"], energy_eV=meta["specimen"]["energy_eV"],
                  nominal=nominal, doubled=doubled, l1=float(np.abs(small-large).sum()))
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(report)


if __name__ == "__main__":
    main()
