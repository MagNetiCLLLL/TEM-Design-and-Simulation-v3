"""Parallel TEM angular presets and least-change transfers between camera modes."""
from functools import lru_cache
import math

import numpy as np

from temsim.paths import project_root
from .camera_adapter import validate_adapter
from .profiles import load_profile
from .projector_zoom import (ANGLE_DEG, MULTIPOLES, PROJECTORS, ROUND, TARGETS,
                             TOLERANCE_DEG, setting as imaging_setting)
from .sa_mount import validate_mount
from .sa_plane import validate_sa
from .zoom_survey import _axis


LENGTHS = (50, 100, 200, 300, 500, 800, 1000, 1500, 2000, 3000, 5000)


@lru_cache(maxsize=1)
def _table():
    data = load_profile(project_root()/"configs/physics/tem_diffraction_zoom.json")
    if (data["schema"] != "tem-b-diffraction-v1" or data["orientation_deg"] != ANGLE_DEG
            or set(data["camera"]) != {str(v) for v in LENGTHS}):
        raise ValueError("Incomplete TEM diffraction series")
    for row in [*data["camera"].values(), data["screen_50mm"]]:
        if (set(row) != set(ROUND + PROJECTORS)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in row.values())):
            raise ValueError("Invalid TEM diffraction currents")
    return data


def setting(reference, target, detector="camera"):
    """Use the imaging column including all winding angles and the same fixed DPA."""
    if ((reference["mode"], reference["detector"], reference["target"]) != ("imaging", "camera", 100000)
            or not (detector == "camera" and target in LENGTHS or detector == "flu_screen" and target == 50)):
        raise ValueError("Unsupported TEM diffraction preset")
    table = _table()
    row = table["camera"][str(int(target))] if detector == "camera" else table["screen_50mm"]
    return dict(reference, target=target, detector=detector, mode="diffraction",
                insert_A={**{k: row[k] for k in ROUND}, **dict.fromkeys(MULTIPOLES, 0.)},
                drives_A={k: row[k] for k in PROJECTORS}, camera_adapter=True, wide_exit=True,
                diffraction_zoom=True)


@lru_cache(maxsize=1)
def _reference():
    data = load_profile(project_root()/"configs/physics/normal_projector_cartridge.json")
    entry, = (e for e in data["branches"] if (e["mode"], e["detector"], e["target"])
              == ("imaging", "camera", 100000))
    return entry


def current_vector(mode, target):
    """Signed amperes per independent supply. The common main OL is constant."""
    if mode == "imaging":
        entry = imaging_setting(_reference(), target, illumination_mode="micro_probe")
    elif mode == "diffraction":
        entry = setting(_reference(), target)
    else:
        raise ValueError("Expected a TEM camera mode")
    return np.array([value for group in ("insert_A", "drives_A", "cartridge_A")
                     for _, value in sorted(entry[group].items())])


def nearest(mode, target):
    """Minimise the Euclidean norm of signed current changes over all opposite presets."""
    source = current_vector(mode, target)
    other, choices = ("diffraction", LENGTHS) if mode == "imaging" else ("imaging", TARGETS)
    distance, match = min((float(np.linalg.norm(current_vector(other, key)-source)), key) for key in choices)
    return match, distance


def readout(cal, validation):
    """Measure the signed angular block from independent X and Y input pencils."""
    target = cal["target"]
    entry = setting(_reference(), target, cal["detector"])
    stage = cal["image_corrector"]
    rotations = dict(HP1=0., HP2=entry["hp2_rad"], DP=entry["dp_rad"], **entry["trim_rad"])
    if (cal["mode"] != "diffraction" or validation["status"] != "PASS"
            or stage["currents_a"] != entry["insert_A"] or stage["cartridge_A"] != entry["cartridge_A"]
            or stage["rotation_rad"] != rotations
            or any(not abs(cal["currents_a"][k]-entry["drives_A"][k]) <= .5 for k in PROJECTORS)):
        raise ValueError("The diffraction relay differs from the installed TEM setting")
    blocks = np.asarray(validation["xy_blocks"], float)
    if (blocks.shape != (4, 2) or not np.isfinite(blocks).all()
            or np.linalg.norm(blocks[:2], ord=2) > cal["validation"]["tolerance"]):
        raise ValueError("Invalid TEM diffraction conjugacy")
    axis = _axis(dict(xy_blocks=blocks[2:]), ANGLE_DEG)
    if (abs(axis["angle_error_deg"]) > TOLERANCE_DEG
            or max(abs(axis[k]/target-1.) for k in ("magnification", "min_magnification")) > .001):
        raise ValueError("TEM camera length or diffraction orientation outside tolerance")
    return dict(target_rotation_deg=ANGLE_DEG, rotation_deg=axis["rotation_deg"],
                angle_error_deg=axis["angle_error_deg"], camera_length_mm=axis["magnification"],
                min_camera_length_mm=axis["min_magnification"])


def validate_diffraction(receipt):
    """Check an archived calibrated projection against the live TEM tables and stops."""
    cal = receipt["calibration"]
    from .projection_state import family_of
    if (family_of(receipt) != "wide" or cal["detector"] != receipt["geometry"]["detector"]
            or cal.get("diffraction_zoom") != readout(cal, receipt["validation"])):
        raise ValueError("Recalibrate diffraction with the shared TEM column")
    validate_adapter(receipt)
    validate_mount(receipt)
    validate_sa(cal, receipt["geometry"]["planes_mm"])
    if survey := receipt.get("diffraction_survey"):
        if (survey["target_mm"] != cal["target"] or survey["rotation_deg"] != cal["diffraction_zoom"]["rotation_deg"]
                or survey["diameter95_nm"] != receipt["illumination_d95_nm"]
                or survey["energy_ev"] != cal["energy_ev"]
                or survey["alpha95_mrad"] != receipt["illumination_alpha95_mrad"]):
            raise ValueError("Diffraction field survey belongs to another setting")
