"""Capture the immutable tip seeds and the mechanical/current recipe for paired traces."""

from common import BASE_PROFILE, OUT, excitation_file, read, write
import hashlib
import json
from shutil import copyfile
from temsim.fem.profiles import input_file


def capture_gun_geometry(source):
    """Refresh the active gun magnetic shapes without transplanting a solved field."""
    from temsim.magnetic_materials import reference_materials
    from temsim.gun_module_length import installed_gun_exit_mm

    from installed_cad import installed_gun_magnetic_regions, installed_cad

    snapshot = read(source)
    recipe = snapshot["recipe"]
    names = snapshot["region_names"]
    if (
        hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        != snapshot["geometry_sha256"]
    ):
        raise ValueError("The starting column material recipe hash changed")
    prior = {s["material"]: s["curve"] for s in recipe["solids"]}
    available = {m["key"]: m for m in reference_materials()}
    for key, curve in prior.items():
        library = available.get(key)
        if library is None or library["source_sha256"] != curve["source_sha256"] or any(
            curve[field][:len(library[field])] != library[field] for field in ("b_t", "h_a_per_m")
        ):
            raise ValueError(f"The source B-H curve has changed for {key}; verify the material before solving.")
    # Keep stable numerical IDs when regenerating from a previously published gun.
    recipe["solids"] = [
        s
        for s in recipe["solids"]
        if not s.get("field_region", "").startswith("feg_accelerator/")
    ]
    gun_exit = installed_gun_exit_mm()
    if gun_exit == 450.0:
        recipe.pop("gun_exit_from_tip_mm", None)
    else:
        recipe["gun_exit_from_tip_mm"] = gun_exit
    for region, (material, shape) in installed_gun_magnetic_regions().items():
        if region not in names:
            names.append(region)
        recipe["solids"].append(
            dict(
                name=f"s{names.index(region)}",
                material=material,
                curve=prior.get(material, available[material]),
                shape=shape,
                field_region=region,
            )
        )
    snapshot["current_A"] = read(excitation_file())["static_currents_A"]
    snapshot["installed_geometry"] = installed_cad(recipe, names, refresh=True)
    if snapshot["installed_geometry"]["additional_CAD_BH_or_soft_magnetic_regions"]:
        raise ValueError(
            "The captured full-column recipe omits installed magnetic regions"
        )
    snapshot["geometry_sha256"] = hashlib.sha256(
        json.dumps(recipe, sort_keys=True).encode()
    ).hexdigest()
    # CAD providers use tuples; serialized recipes use JSON arrays.
    return json.loads(json.dumps(snapshot, allow_nan=False))


def capture():
    """Start a new solve from verified source seeds and winding/material definitions."""
    from native_model_limits import validate_installed_model

    validate_installed_model()
    point = read(BASE_PROFILE)
    geometry = capture_gun_geometry(input_file(point, "geometry_recipe"))
    write("magnetic-input.json", geometry)
    for key in ("original_source", "source_profile"):
        src = input_file(point, key)
        copyfile(src, OUT / src.name)


if __name__ == "__main__":
    capture()
