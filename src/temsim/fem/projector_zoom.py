"""Rotation-locked Normal B imaging presets for the installed, linear FEM column."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from temsim.paths import project_root
from .profiles import load_profile
from .zoom_survey import _axis


BANDS = {"LM": (100, 200, 500), "Mi": (1000, 2000, 5000),
         "SA": (10000, 20000, 50000), "Mh": (100000,)}
TARGETS = {m: band for band, values in BANDS.items() for m in values}
ANGLE_DEG = -105.3373595
TOLERANCE_DEG = .01
ROUND = ("TL11", "TL12", "TL21", "TL22", "ADL")
PROJECTORS = ("DL", "IL", "P1", "P2")
MULTIPOLES = ("HX1", "HX2", "HP1", "HP2", "DP")


@lru_cache(maxsize=2)
def _table(illumination_mode="nano_probe"):
    from .image_cartridge import COILS
    config = load_profile(project_root()/"configs/physics/normal_projector_zoom.json")
    if illumination_mode not in ("micro_probe", "nano_probe"):
        raise ValueError("Unsupported B illumination for imaging")
    rows = config["settings"]
    micro = config["microprobe_settings"]
    if (set(micro) != {str(m) for m in (*BANDS["SA"], *BANDS["Mh"])}
            or any(row.get("multipoles_enabled") is not False for row in micro.values())):
        raise ValueError("Incomplete small-angle Microprobe correction")
    if illumination_mode == "micro_probe":
        rows = rows | micro
    lm = config["lm_cartridge_A"]
    if set(lm) != set(COILS) or not np.isfinite(list(lm.values())).all():
        raise ValueError("Invalid LM post-objective currents")
    if (config["schema"] != "normal-b-zoom-v5" or config["orientation_deg"] != ANGLE_DEG
            or set(rows) != {str(m) for m in TARGETS}):
        raise ValueError("Incomplete Normal B magnification series")
    for mag, band in TARGETS.items():
        row = rows[str(mag)]
        if (band == "SA" and row["multipoles_enabled"]) or "multipoles_A" in row:
            poles = row.get("multipoles_A")
            if (band != "SA" or not row["multipoles_enabled"] or not isinstance(poles, dict)
                    or set(poles) != set(MULTIPOLES)
                    or not all(type(v) in (float, int) and np.isfinite(v) and v != 0 for v in poles.values())):
                raise ValueError(f"Invalid multipole drives at {mag}x")
        if (row["band"] != band or type(row["multipoles_enabled"]) is not bool
                or set(row["currents_A"]) != set(ROUND + PROJECTORS)
                or not np.all(np.isfinite(list(row["currents_A"].values())))):
            raise ValueError(f"Invalid {band} preset at {mag}x")
    return rows, lm


def setting(reference, target, *, illumination_mode="nano_probe"):
    """Keep the main OL fixed. Only LM retunes the post-specimen coils."""
    if (reference["mode"], reference["detector"], reference["target"]) != ("imaging", "camera", 100000):
        raise ValueError("Expected the physical Normal B imaging reference")
    if target not in TARGETS:
        raise ValueError("Unsupported imaging magnification")
    rows, lm = _table(illumination_mode)
    row = rows[str(int(target))]
    currents = row["currents_A"]
    insert = dict(reference["insert_A"])
    insert.update({k: currents[k] for k in ROUND})
    if "multipoles_A" in row:
        insert.update(row["multipoles_A"])
    elif not row["multipoles_enabled"]:
        insert.update(dict.fromkeys(MULTIPOLES, 0.))
    return dict(reference, target=target, insert_A=insert, zoom_band=row["band"],
                cartridge_A=dict(lm if row["band"] == "LM" else reference["cartridge_A"]),
                camera_adapter=True, wide_exit=illumination_mode == "micro_probe",
                multipoles_enabled=row["multipoles_enabled"],
                drives_A={k: currents[k] for k in PROJECTORS})


def readout(calibration, validation, *, illumination_mode="nano_probe"):
    """Check the signed two-dimensional mapping before any display rotation."""
    target = calibration["target"]
    if (calibration["mode"] != "imaging" or calibration["detector"] != "camera"
            or target not in TARGETS or validation["status"] != "PASS"):
        raise ValueError("Invalid Normal B zoom calibration")
    axis = _axis(validation, ANGLE_DEG)
    if (abs(axis["angle_error_deg"]) > TOLERANCE_DEG
            or max(abs(axis[k]/target-1.) for k in ("magnification", "min_magnification")) > .001):
        raise ValueError("Imaging orientation or scale outside the calibrated range")
    drives = calibration["image_corrector"]["currents_a"]
    rows, lm = _table(illumination_mode)
    row = rows[str(int(target))]
    if row["band"] == "LM" and calibration["image_corrector"]["cartridge_A"] != lm:
        raise ValueError("Mismatched post-objective currents")
    active = row["multipoles_enabled"]
    if (not np.isfinite(list(drives.values())).all()
            or any((drives[k] != 0.) != active for k in MULTIPOLES)
            or any(drives[k] != v for k, v in row.get("multipoles_A", {}).items())
            or any(drives[k] != row["currents_A"][k] for k in ROUND)):
        raise ValueError("Image relay does not match the selected magnification")
    # The mesh refinement may move only the four downstream windings.
    if not all(abs(calibration["currents_a"][k] - row["currents_A"][k]) <= .5
               for k in PROJECTORS):
        raise ValueError("Projector drives outside the selected calibration branch")
    return dict(band=TARGETS[target], target_rotation_deg=ANGLE_DEG,
                rotation_deg=axis["rotation_deg"], angle_error_deg=axis["angle_error_deg"],
                multipoles_enabled=active)
