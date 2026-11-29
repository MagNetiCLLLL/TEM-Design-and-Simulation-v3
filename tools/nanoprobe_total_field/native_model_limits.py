"""Inputs shared with the archived source and the fixed column electrostatic domain."""

import hashlib
import json

from native_paths import ROOT
from temsim.module_manifest import read_document


MODULES = ("gun/FEG.toml", "column/C3_ProbeCorrector.toml",
           "project_and_recording_system/NoEnergyFilter.toml")


def signature(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def fixed_part(part, magnetic_parts):
    key = part["key"]
    hardware = key in magnetic_parts or part.get("mechanical_profile") == "magnetic_excitation_coil"
    fixed = {}
    for name, value in part.items():
        if name == "parameter_metadata":
            continue
        if key == "feg_c1_aperture" and name == "opening_diameter_mm":
            continue
        if key == "feg_accelerator" and (name.startswith(("accelerator_", "sleeve_"))
                                       or name == "material_regions"):
            continue
        if hardware:
            if name == "material_regions" or name.startswith("winding_"):
                continue
            if name.endswith("_mm") and not any(token in name for token in
                    ("offset", "rotation", "local_", "length_mm", "reference",
                     "vacuum", "aperture", "origin", "plane", "calibration")):
                continue
            if name.endswith(("_turn_count_per_coil", "_wire_cross_section_mm2")):
                continue
        fixed[name] = value
    return fixed


def locked_inputs(magnetic_parts):
    locked = {}
    for module in MODULES:
        doc = read_document(ROOT / "configs/instruments" / module)
        locked[module] = signature({k: v for k, v in doc.items() if k != "parts"})
        for part in doc["parts"]:
            locked[f"{module}/{part['key']}"] = signature(fixed_part(part, magnetic_parts))
    return locked


def validate_installed_model():
    data = json.loads((ROOT / "configs/physics/nanoprobe_fixed_inputs.json").read_text(encoding="utf-8"))
    active = locked_inputs(set(data["magnetic_parts"]))
    expected = data["fixed_input_sha256"]
    changed = sorted(k for k in active.keys() | expected.keys() if expected.get(k) != active.get(k))
    if changed:
        raise ValueError("Edited inputs exceed the native seven-ring source and column model: "
                         + ", ".join(changed))
