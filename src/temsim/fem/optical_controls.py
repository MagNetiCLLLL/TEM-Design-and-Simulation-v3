"""Terminal names for the installed FEM bore and axial projector responses."""

import hashlib
import json
import math
import os
from tempfile import NamedTemporaryFile

PROJECTOR_CONTROLS = {
    "d": "diffraction_lens", "i": "intermediate_lens",
    "p1": "projector_lens_1", "p2": "projector_lens_2",
}

# Each control drives every physical pack of the named element in series.
# The solver also checks that the loaded basis actually supports each edit.
ELEMENTS = {
    "c1": "condenser_lens_1", "c2": "condenser_lens_2", "c3": "condenser_lens_3",
    "mini": "mini_condenser", "ol": "objective_lens", "adl": "adapter_lens",
    "tl22": "probe_tl22_lens", "tl21": "probe_tl21_lens", "tl12": "probe_tl12_lens",
    "hp1": "probe_hp1_hexapole", "hp2": "probe_hp2_hexapole",
    "hpcx": "probe_hpc_hexapole_x", "hpcy": "probe_hpc_hexapole_y",
    "hpolx": "probe_hpol_hexapole_x", "hpoly": "probe_hpol_hexapole_y",
    "qpolx": "qpolx", "qpoly": "qpoly",
    **PROJECTOR_CONTROLS,
}


def windings(currents, name):
    element = ELEMENTS.get(name.lower())
    keys = [k for k in currents if k.split("/")[0] == element]
    if not keys:
        raise ValueError(f"Unknown FEM control {name}. Use get for the installed controls.")
    return keys


def read_controls(currents):
    settings = {}
    for name, element in ELEMENTS.items():
        values = {value for key, value in currents.items() if key.split("/")[0] == element}
        if len(values) == 1:
            settings[name] = values.pop()
    return settings


def load_defaults(manifest, point):
    """Apply only signed currents tied to this exact field installation."""
    path = manifest.with_name("terminal-currents.json")
    if not path.is_file():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        return {}
    values = record["currents_A"]
    for name, value in values.items():
        windings(point["current_A"], name)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid current in {path.name}")
    return values


def save_defaults(manifest, manifest_digest, currents):
    """Keep the FEM solution immutable. Never persist a particle population or run metadata."""
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != manifest_digest:
        raise ValueError("The installed field definition changed. Select the FEM mode again.")
    path = manifest.with_name("terminal-currents.json")
    record = dict(manifest_sha256=manifest_digest, currents_A=currents)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write((json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    os.replace(stream.name, path)
    return path
