"""Export and re-read unprocessed TEM integer stacks and cross-check the incident energy ledger."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile

from temsim.fem.tem_camera import digest
from temsim.fem.tem_scan import BINS, LABELS, frame_table, verify_scan


def match(meta,audit):
    """Ensure the optical study and camera frames use the same source, energy and supported drives."""
    if (meta["source_sha256"]!=audit["incident_landings_sha256"]
            or meta["field_sha256"]!=audit["field_sha256"]
            or meta["specimen_rays"]!=audit["sample"]
            or not np.isclose(meta["current_pa"],audit["specimen_pA"],rtol=1.e-10)):
        raise ValueError("The exposure does not use the optical audit beam")
    channels = meta["channels"]
    energy = np.array([g["energy_eV"] for g in channels])
    weights = np.array([g["current_uA"] for g in channels])
    if (energy.shape!=(BINS,) or not np.allclose(energy,audit["energy_eV"],rtol=0.,atol=2.e-8)
            or not np.allclose(weights/weights.sum(),audit["mass"],rtol=1.e-10,atol=0.)):
        raise ValueError("The camera and ray audit energy partitions differ")
    optics = meta["projection"]["imaging"]["calibration"]
    tested = audit["new"]["calibration"]
    physical = bool(optics.get("physical_objective"))
    if (physical != bool(tested.get("physical_objective"))
            or physical == bool(optics.get("chromatic_trim"))
            or physical == bool(tested.get("chromatic_trim"))
            or physical and (not optics["image_corrector"].get("cartridge_A")
                             or not optics["image_corrector"].get("joint_sha256"))
            or optics["image_corrector"]!=tested["image_corrector"]
            or optics["energy_ev"]!=tested["energy_ev"]
            or optics["currents_a"].keys()!=tested["currents_a"].keys()
            or any(abs(optics["currents_a"][k]-a)>1.e-6 for k,a in tested["currents_a"].items())):
        raise ValueError("The image corrector or camera drives differ")
    return float(np.max(np.abs(energy-audit["energy_eV"])))


def export(folder,audit):
    meta,frames = verify_scan(folder)
    maximum = match(meta,audit)
    rows = frame_table(meta)
    result = dict(schema="tem-raw-stacks-v1",scan_sha256=digest(folder/"scan.json"),
                  maximum_energy_mismatch_eV=maximum,files={})
    paths = [folder/(k+".tif") for k in ("si","vacuum","diffraction","blank_diffraction")]
    if any(p.exists() for p in [*paths,folder/"exposures.csv",folder/"native.json"]):
        raise FileExistsError("Choose a fresh scan folder")
    for path in paths:
        pixels = frames[path.stem]
        tifffile.imwrite(path,pixels,photometric="minisblack",compression="deflate",maxworkers=1,
                         metadata=dict(axes="QYX" if pixels.ndim==3 else "YX",unit="electrons",
                                       row_zero="negative camera Y",order="stage order in exposures.csv"))
        with tifffile.TiffFile(path) as tf:
            original = pixels if pixels.ndim==3 else pixels[None]
            if len(tf.pages)!=len(original) or any(not np.array_equal(page.asarray(),image)
                                                   for page,image in zip(tf.pages,original,strict=True)):
                raise ValueError("Native TIFF export changed a count")
        result["files"][path.name] = dict(sha256=digest(path),shape=list(pixels.shape),detected=int(pixels.sum()))
    with (folder/"exposures.csv").open("x",newline="",encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["stack","page_1_based","stage_x_nm","stage_y_nm","shift_x_px","shift_y_px",
                         "seed","time_ms",*LABELS])
        i = 0
        for path in paths:
            data = frames[path.stem]
            for page in range(1,1+(len(data) if data.ndim==3 else 1)):
                row = rows[i]
                writer.writerow([path.name,page,*row["shift_nm"],*row["shift_px"],row["seed"],
                                 meta["exposure_ms"],*[row["counts"][k] for k in LABELS]])
                i += 1
    result["exposures_sha256"] = digest(folder/"exposures.csv")
    with (folder/"native.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera",type=Path)
    parser.add_argument("audit",type=Path)
    args = parser.parse_args()
    print(export(args.camera,json.loads(args.audit.read_bytes())))
