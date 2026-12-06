"""Installed gun exit datum and linked edits to the seven-ring accelerating stack."""
import math
from numbers import Real

from temsim.gun_accelerator_geometry import SLEEVE_PROFILES


def is_linked_accelerator(part):
    return (part.get("key") == "feg_accelerator"
            and part.get("accelerator_guard_geometry") in SLEEVE_PROFILES
            and part.get("model_3d", {}).get("base", {}).get("kind", "existing") == "existing")


def installed_gun_exit_mm(document=None):
    """Return the exit position measured downstream from the gun entrance."""
    if document is None:
        from temsim.module_manifest import read_document
        from temsim.paths import INSTRUMENT_CONFIG_ROOT
        document = read_document(INSTRUMENT_CONFIG_ROOT / "gun" / "FEG.toml")
    ports = document["ports"]
    length = float(ports["exit"]["local_z_mm"]) - float(ports["entrance"]["local_z_mm"])
    if not math.isfinite(length) or length <= 0 or not math.isclose(
        length, float(document["geometry"]["length_mm"]), rel_tol=0., abs_tol=1e-9
    ):
        raise ValueError("The installed gun entrance, exit and axial length must agree.")
    return length


def gun_length_updates(document, edits):
    """Resize the installed stack at its downstream end and carry its exit train."""
    parts = document.get("parts", ())
    stack = next((p for p in parts if is_linked_accelerator(p)), None)
    if stack is None:
        return {}
    prefix = ("parts", stack["key"])
    gun_length = ("geometry", "length_mm")
    port = ("ports", "exit", "local_z_mm")
    stack_length = prefix + ("length_mm",)
    old_length = stack["length_mm"]
    controls = {stack_length: old_length, gun_length: document["geometry"]["length_mm"],
                port: document["ports"]["exit"]["local_z_mm"]}
    changes = []
    for path, old in controls.items():
        if path in edits:
            value = edits[path]
            if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError("Gun and accelerator lengths must be finite numbers.")
            changes.append(float(value) - old)
    if not changes:
        return {}
    delta = changes[0]
    if any(not math.isclose(d, delta, rel_tol=0., abs_tol=1e-9) for d in changes[1:]):
        raise ValueError("The gun exit, gun length and accelerating-stack length must move together.")
    if delta == 0:
        return {}
    start, end = stack["local_start_z_mm"], stack["local_end_z_mm"]
    centers = stack["stage_centers_z_mm"]
    first, last = centers[0], centers[-1]
    pitch_ratio = (last - first + delta) / (last - first)
    target = dict(length_mm=old_length + delta, local_start_z_mm=start,
                  local_center_z_mm=(start + end + delta) / 2, local_end_z_mm=end + delta,
                  sleeve_stop_local_z_mm=stack["sleeve_stop_local_z_mm"] + delta,
                  stage_centers_z_mm=[first + (z - first) * pitch_ratio for z in centers])
    from temsim.gun_accelerator_geometry import accelerator_outer_annuli
    accelerator_outer_annuli({**stack, **target})
    from temsim.component_operations import translated_component
    new = {gun_length: controls[gun_length] + delta, port: controls[port] + delta,
           ("geometry", "parts_end_z_mm"): document["geometry"]["parts_end_z_mm"] + delta}
    new.update({prefix + (field,): value for field, value in target.items()})
    for part in parts:
        if part["local_start_z_mm"] >= end and part["key"] != stack["key"]:
            shifted = translated_component(part, delta)
            new.update({("parts", part["key"], k): v for k, v in shifted.items() if part[k] != v})
    return new
