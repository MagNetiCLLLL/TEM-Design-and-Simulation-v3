"""Projection controls and signed drives independent of the incident beam."""
from __future__ import annotations

import hashlib
import json
import math

from .projector_options import recorded_model

FAMILIES = {"standard": "Standard relay", "wide": "Wide-field relay"}
DRIVES = ("OL", "DL", "IL", "P1", "P2")


def initial_family(mode):
    """Startup defaults and legacy records only. An active relay never follows the source."""
    return "wide" if mode == "micro_probe" else "standard"


def family_of(receipt):
    family = receipt.get("projection_family", initial_family(receipt.get("illumination_mode")))
    if family not in FAMILIES:
        raise ValueError("Unknown projection relay")
    return family


def table_for(family):
    """Translate an independent optical assembly to the existing calibration table names."""
    return {"standard": "nano_probe", "wide": "micro_probe"}[family]


def on_b_column(report, profile):
    """Check the common hardware, independently of condenser currents and beam quality."""
    from .normal_default import check_dual_gap, _check_insert
    from .relay import reference

    plan = report.get("illumination") or {}
    if (plan.get("geometry") not in ("split_return", "split")
            or plan.get("mode") not in ("micro_probe", "nano_probe")
            or not plan.get("field_sha256") or plan["field_sha256"] != report.get("field_sha256")
            or plan.get("objective_field")):
        return False
    try:
        if plan["geometry"] == "split_return":
            check_dual_gap(plan)
        else:
            _check_insert(plan.get("split"))
        return plan["reference"] == reference(profile)
    except (ValueError, TypeError, KeyError):
        return False


def freeze_projection(receipt):
    """Retain only physical settings. No old beam, ray, survey or detector data."""
    cal = receipt["calibration"]
    manual = receipt.get("manual_projector") is True
    if manual:
        if (receipt["validation"]["status"] != "MEASURED" or cal["validation"]["status"] != "MEASURED"
                or not receipt.get("held_projector") or recorded_model(receipt) != "linear"
                or cal.get("branch") != "normal-b-projection-v3" or not cal.get("physical_objective")
                or cal["detector"] not in ("camera", "flu_screen")
                or any(key in cal for key in ("zoom", "diffraction_zoom", "sa_plane",
                                              "probe_screen", "fixed_image_insert"))):
            raise ValueError("Manual projector currents require a measured installed B relay")
    elif receipt["validation"]["status"] != "PASS":
        raise ValueError("Only a validated projection can supply operating currents")
    drives = cal["currents_a"]
    if set(drives) != set(DRIVES) or not all(math.isfinite(v) for v in drives.values()):
        raise ValueError("Incomplete projector excitation")
    # A changed physical insert or mount cannot silently replace the calibrated one.
    insert = cal.get("image_corrector") or {}
    fixed = dict(geometry=receipt["geometry"], adapter=receipt.get("camera_adapter"),
                 mount=receipt.get("sa_mount"), branch=cal.get("branch"),
                 insert={key: insert.get(key) for key in ("z_mm", "currents_a", "rotation_rad", "cartridge_A")},
                 coils=cal.get("coil_currents_a"), equivalent=cal.get("cs_corrector"))
    image = None
    if cal.get("physical_objective") and insert.get("cartridge_A"):
        from .image_drives import read

        image = read(insert)
        # Only HP1/HP2 have mechanically clocked pole shoes. HX and DP
        # phases follow their two independent normal and skew currents.
        fixed["insert"].pop("currents_a")
        fixed["insert"]["rotation_rad"] = {k: insert["rotation_rad"][k] for k in ("HP1", "HP2")}
    signature = hashlib.sha256(json.dumps(fixed, sort_keys=True, allow_nan=False).encode()).hexdigest()
    setting = dict(family=family_of(receipt), model=recorded_model(receipt),
                   mode=cal["mode"], detector=cal["detector"], target=cal["target"],
                   energy_ev=cal["energy_ev"], currents_a=dict(drives), geometry_sha256=signature)
    if image is not None:
        setting["image_currents_a"] = image
    if manual:
        setting["manual_projector"] = True
    return setting


def live_drives(setting):
    """Flat view of held main and image currents. OL is one physical supply."""
    drives = dict(setting["currents_a"])
    if "image_currents_a" in setting:
        from .image_drives import LABELS, check

        image = setting["image_currents_a"]
        check(image)
        drives.update({label: image[key] for key, label in LABELS.items()})
    return drives


def edit_drives(setting, edits):
    """Apply only requested winding changes without moving a pole or fitting a preset."""
    drives = live_drives(setting)
    if (not isinstance(edits, dict) or not edits or not edits.keys() <= drives.keys()
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in edits.values())):
        raise ValueError("Unknown or non-finite manual projector drive")
    drives.update(edits)
    if not drives["OL"]:
        raise ValueError("The installed transfer model requires a powered series objective")
    edited = dict(setting, manual_projector=True, currents_a={k: drives[k] for k in DRIVES})
    if "image_currents_a" in setting:
        from .image_drives import LABELS

        edited["image_currents_a"] = {k: drives[label] for k, label in LABELS.items()}
    return edited


def receiver_transfer_supported(receipt):
    """A manual relay needs independent conjugacy checks before a wave observation."""
    measured = receipt["validation"]
    if not receipt.get("manual_projector"):
        return measured["status"] == "PASS"
    from temsim.physics.scan_geometry import (
        DIFFRACTION_CONJUGACY_TOLERANCE, IMAGE_CONJUGACY_TOLERANCE_M_PER_RAD,
    )
    cal = receipt["calibration"]
    check = cal["validation"]
    diffraction = cal["mode"] == "diffraction"
    tolerance = DIFFRACTION_CONJUGACY_TOLERANCE if diffraction else 1000.*IMAGE_CONJUGACY_TOLERANCE_M_PER_RAD
    return (measured["status"] == check["status"] == "MEASURED"
            and abs(check["a"] if diffraction else check["b_mm"]) <= tolerance
            and abs(measured["a_norm"] if diffraction else measured["b_norm_mm"]) <= tolerance)


def held_currents(setting, *, mode, detector, target, family, energy, ol):
    """Reject incompatible inputs before constructing a projector at the held currents."""
    try:
        drives = setting["currents_a"]
        if ((mode, detector, target, family, energy, ol) ==
                (setting["mode"], setting["detector"], setting["target"], setting["family"],
                 setting["energy_ev"], drives["OL"])
                and set(drives) == set(DRIVES)
                and all(type(v) in (int, float) and math.isfinite(v) for v in drives.values())):
            return [drives[key] for key in DRIVES]
    except (TypeError, KeyError):
        pass
    raise ValueError("The objective, energy or projection no longer matches the held lens currents")
