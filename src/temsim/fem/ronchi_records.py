"""Native Ronchigram exposures. Derived displays never enter the count archive."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

from .camera_counts import audit_camera
from .ronchigram import digest, channels


def write_json(path, record):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def save_frame(folder, index, image, events, stats, *, name=None):
    census = audit_camera(image, events, stats)
    name = name or f"camera-{index:02d}"
    file, raw = folder/(name+".npz"), folder/(name+".tif")
    np.savez_compressed(file, detected=image, **events)
    dtype = np.uint32 if image.max() <= np.iinfo(np.uint32).max else np.uint64
    tifffile.imwrite(raw, image.astype(dtype), photometric="minisblack", compression="deflate",
                     metadata={"axes": "YX", "unit": "electron", "row_zero": "negative y"})
    return dict(index=index, stats=stats, recount=census, event_sha256=digest(file), tif_sha256=digest(raw))


def load_frame(folder, record, *, name=None):
    """Validate both the pixel-address ledger and exported native TIFF."""
    name = name or f"camera-{record['index']:02d}"
    file, raw = folder/(name+".npz"), folder/(name+".tif")
    if digest(file) != record["event_sha256"] or digest(raw) != record["tif_sha256"]:
        raise ValueError("The measured camera frame changed")
    with np.load(file, allow_pickle=False) as a:
        image = a["detected"]
        if (audit_camera(image, a, record["stats"]) != record["recount"]
                or not np.array_equal(image, tifffile.imread(raw))):
            raise ValueError("The recorded camera pixels disagree with the arrival ledger")
    return image


def acquire(folder, wave, report, camera, *, exposure_ms, seed):
    """Use the same projector and entrance current for all exposures including vacuum."""
    from .ronchi_camera import expose

    folder = Path(folder)
    if (json.loads((folder/"wave.json").read_text(encoding="utf8")) != json.loads(json.dumps(wave, allow_nan=False))
            or wave["landings_sha256"] != report["landings_sha256"]
            or wave["field_sha256"] != report["field_sha256"]
            or wave["mesh"] != report["illumination"]["mesh_lock"]
            or digest(folder/"carbon.npy") != wave["positions_sha256"]
            or not np.isclose(wave["pupil"]["axial_field_T"], camera.bz_t, rtol=1.e-6, atol=1.e-9)
            or not np.isclose(wave["pupil"]["sample_pA"], report["sample_nA"]*1000., rtol=1.e-10, atol=0)):
        raise ValueError("Source, film, specimen current or objective field changed")
    frames = []
    for index, setting in enumerate(wave["settings"]):
        print(f"Counting camera arrivals {index+1}/{len(wave['settings'])}", flush=True)
        image, events, stats = expose(
            camera, channels(folder, wave, index), pitch_nm=wave["film"]["pitch_nm"],
            current_pa=wave["pupil"]["sample_pA"], exposure_ms=exposure_ms, seed=seed+index)
        record = save_frame(folder, index, image, events, stats)
        frames.append(dict(record, setting=setting))
        print(stats["counts"], flush=True)
    result = dict(schema="temsim-fem-ronchigram-v1", landings_sha256=wave["landings_sha256"],
                  field_sha256=wave["field_sha256"], wave_sha256=digest(folder/"wave.json"),
                  emitted=report["emitted"], specimen=report["sample"], camera=camera.receipt,
                  frames=frames, scope="Counts from coherent diffraction within each source mode. "
                  "Incoherent sum across energies and translations. Ideal integrating camera with shot noise. "
                  "Defocus and astigmatism increments modify only the incident wave for diagnostics.")
    write_json(folder/"exposures.json", result)
    return result


def read_exposure(folder, report):
    folder = Path(folder)
    record = json.loads((folder/"exposures.json").read_text(encoding="utf8"))
    wave = json.loads((folder/"wave.json").read_text(encoding="utf8"))
    frames = record["frames"]
    camera = record["camera"]
    if (record["schema"] != "temsim-fem-ronchigram-v1" or wave["schema"] != "temsim-ronchi-wave-v1"
            or camera["geometry"]["detector"] != "camera" or camera["calibration"]["mode"] != "diffraction"
            or camera["validation"]["status"] != "PASS"
            or digest(folder/"wave.json") != record["wave_sha256"]
            or digest(folder/"carbon.npy") != wave["positions_sha256"]
            or any(record[k] != report[k] or wave[k] != report[k] for k in ("landings_sha256", "field_sha256"))
            or camera["incident_landings_sha256"] != report["landings_sha256"]
            or wave["mesh"] != report["illumination"]["mesh_lock"]
            or record["emitted"] != report["emitted"] or record["specimen"] != report["sample"]
            or not np.isclose(wave["pupil"]["sample_pA"], report["sample_nA"]*1000., rtol=1.e-10, atol=0)
            or any(frame["stats"]["current_pa"] != wave["pupil"]["sample_pA"]
                   or frame["stats"]["exposure_ms"] != frames[0]["stats"]["exposure_ms"] for frame in frames)
            or len(frames) < 2 or [r["index"] for r in frames] != list(range(len(frames)))
            or [r["setting"] for r in frames] != wave["settings"]
            or frames[0]["setting"] != {"vacuum": True}):
        raise ValueError("Ronchigram does not match the current illumination or camera")
    return wave, record


def view_data(image, vacuum, camera, *, relative=False):
    """Return a native-pixel crop and square radius. Raw mode is a view of integer counts."""
    pitch = camera["geometry"]["pitch_um"]
    scale = abs(camera["calibration"]["camera_length_mm"])/pitch
    mid = len(image)//2
    half = min(mid, int(np.ceil(38.*scale)))
    region = np.s_[mid-half:mid+half, mid-half:mid+half]
    if not relative:
        return image[region], half/scale
    signal, ref = image[region], vacuum[region]
    # Keep shadowed or weakly sampled pixels undefined. Display only, no smoothing.
    valid = ref >= max(25., .02*ref.max())
    return np.divide(signal, ref, out=np.full(signal.shape, np.nan), where=valid), half/scale


def diagnostics(image, vacuum, camera):
    """Descriptive intensity metrics for independent, equal-dose exposures.

    Return fractions. Pixel-centre radii use the paraxial camera length.
    No metric enters wave propagation or the detector ledger. The angular
    harmonic of intensity does not determine a wave-aberration coefficient.
    """
    raw, half = view_data(image, vacuum, camera)
    ref, _ = view_data(vacuum, vacuum, camera)
    y, x = np.ogrid[:len(raw), :len(raw)]
    x, y = x+.5-len(raw)/2., y+.5-len(raw)/2.
    radius = np.hypot(x, y)*half*2./len(raw)
    centre = radius <= 25.
    a, b = raw[centre].astype(float), ref[centre].astype(float)
    den = (b*b-b).sum()
    rms = None
    if den > 0 and image is not vacuum and half >= 25.:
        rms = float(np.sqrt(max(0., ((a-b)**2-a-b).sum()/den)))
    rim = (radius > 25.) & (radius <= 30.)
    six = ratio = None
    if half >= 30. and np.any(rim):
        intensity = raw[rim].astype(float)
        weight = np.exp(6j*np.arctan2(y, x)[rim])
        if intensity.sum() > 0:
            six = float(2.*abs(np.sum(weight*intensity))/intensity.sum())
            if np.min(ref[rim]) >= max(25., .02*ref.max()):
                relative = intensity/ref[rim]
                ratio = float(2.*abs(np.sum(weight*relative))/relative.sum())
    return dict(rms_fraction_25_mrad=rms, raw_sixfold_25_30=six, ratio_sixfold_25_30=ratio)


def caption(setting):
    if setting.get("vacuum"):
        return "Vacuum"
    title = f"Carbon  ·  ΔC10 {setting['defocus_nm']:+g} nm"
    if setting["astig_nm"]:
        title += f"  ·  ΔC12 {setting['astig_nm']:+g} nm at {setting['phi_deg']:g}°"
    return title
