"""Construct lens scans by superposing linear FEM fields on one transport grid."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from temsim.branding import application_cache_root
from temsim.fem.profiles import input_file, load_profile
from temsim.paths import project_root

C2_RESPONSE = "independent-c2-unit-field-v1"


def c2_reference(profile):
    """Bind a magnetic response to the original circuit, settings and transport tables.

    Aperture-specific electrode tables remain with the selected working point.
    """
    return {key: profile["assets"][key]["sha256"] for key in (
        "geometry_recipe", "starting_refinement", "solution_receipt", "table_receipt",
        "gun_table", "column_table", "column_manifest", "gun_manifest", "recording_manifest",
    )}


def _c2_response(profile, recipe_path):
    receipt = recipe_path.with_name("c2-unit-field.json")
    if not receipt.is_file():
        return None
    unit = load_profile(receipt)
    if unit["schema"] != C2_RESPONSE or unit["reference"] != c2_reference(profile):
        return None
    key = unit["winding"]
    row = unit["contribution"]
    if (key.split("/")[0] != "condenser_lens_2" or profile["current_A"][key] != 0
            or row["current_a"] != 1. or "gun" in row or "column" not in row
            or unit["window"]["source"] != key
            or not 0 <= row["column"]["start"] < row["column"]["stop"]
            or not 0 <= unit["relative_residual"] < profile["refinement"]["magnetic"]["relative_residual"]):
        raise ValueError("Invalid C2 unit-current field metadata")
    with receipt.with_suffix(".npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != unit["basis_sha256"]:
            raise ValueError("C2 unit-current field checksum mismatch")
    return unit


def default_scan_cache():
    """Share the checkout's solved points with its GUI, or use the installed user's cache."""
    root = project_root()
    local = root / "tmp" / "lens-scan-fields"
    if (root / "pyproject.toml").is_file() and (root / "src" / "temsim").is_dir():
        try:
            local.mkdir(parents=True, exist_ok=True)
            if os.access(local, os.W_OK):
                return local
        except OSError:
            pass
    return Path(application_cache_root("single-electron-fields"))


def lens_currents(profile):
    """Include a zero-current C2 only when a compatible +1 A solution exists."""
    path = input_file(profile, "geometry_recipe")
    snapshot = load_profile(path)
    if snapshot["current_A"] != profile["current_A"]:
        raise ValueError("The working point and magnetic recipe disagree on winding currents")
    groups = {}
    for winding, source in snapshot["recipe"]["sources"].items():
        current = snapshot["current_A"][winding]
        if source["kind"] == "round":
            lens = winding.split("/")[0]
            groups.setdefault(lens, set()).add(current)
    adjustable = {lens: next(iter(currents)) for lens, currents in groups.items()
                  if len(currents) == 1 and 0. not in currents}
    if groups.get("condenser_lens_2") == {0.}:
        try:
            if _c2_response(profile, path) is not None:
                adjustable["condenser_lens_2"] = 0.
        except (KeyError, OSError, TypeError, ValueError):
            # A damaged optional supplement must not disable the nominal winding basis.
            pass
    return adjustable


def load_bore_table(profile, kind):
    """Load a transport table belonging to the selected finite element solution."""
    if kind not in ("gun", "column"):
        raise ValueError("Select the gun or column field table")
    with np.load(input_file(profile, kind + "_table"), allow_pickle=False) as arrays:
        if str(arrays["field_sha"]) != profile["solution_sha256"]:
            raise ValueError("The bore field and working point differ")
        table = {key: arrays[key] for key in arrays.files}
    if kind == "column":
        from temsim.physics.bore_interpolation import identify_column
        table = identify_column(table, profile["assets"]["column_table"]["sha256"])
    return table


def current_scan_field(profile, lens, current):
    initial = lens_currents(profile).get(lens)
    if initial is None or not math.isfinite(current):
        raise ValueError("Select an adjustable lens and a finite series current")
    solution = load_profile(input_file(profile, "solution_receipt"))
    identity = profile["solution_sha256"]
    nominal = current == initial
    extra = {}
    if not nominal:
        inputs = (identity, profile["assets"]["winding_basis"]["sha256"], lens, current)
        if initial == 0:
            unit = _c2_response(profile, input_file(profile, "geometry_recipe"))
            if unit is None:
                raise ValueError("The selected working point needs its own C2 unit-current field")
            extra["unit_response"] = unit
            inputs += (unit,)
        identity = hashlib.sha256(json.dumps(inputs, allow_nan=False).encode()).hexdigest()
    return dict(solution_sha256=identity, relative_residual=solution["relative_residual"] if nominal else None,
                mesh_sha256=solution["mesh_sha256"], lens=lens, current_a=current, baseline_a=initial, **extra)


def retune_table(profile, field, kind):
    table = load_bore_table(profile, kind)
    if field["current_a"] == field["baseline_a"]:
        return table
    if field["baseline_a"] == 0:
        path = input_file(profile, "geometry_recipe")
        unit = _c2_response(profile, path)
        if field["lens"] != "condenser_lens_2" or unit is None or unit != field.get("unit_response"):
            raise ValueError("Missing or incompatible independent C2 solution")
        if kind == "column":
            row = unit["contribution"]["column"]
            target = table["polar_field_T"][row["start"]:row["stop"]]
            with np.load(path.with_name("c2-unit-field.npz"), allow_pickle=False) as basis:
                response = basis[row["key"]]
                if (response.shape != target.shape or not np.isfinite(response).all()
                        or not np.any(response)):
                    raise ValueError("Invalid C2 response on the selected column grid")
                target += field["current_a"] * response
        table["field_sha"] = np.array(field["solution_sha256"])
        return table
    edge = load_profile(input_file(profile, "table_receipt"))["hard_edge_lens"]
    contributions = edge["contributions"]
    selected = {key: source for key, source in contributions.items()
                if key.split("/")[0] == field["lens"]}
    if not selected:
        raise ValueError("No independently solved winding for this lens")
    delta = field["current_a"] / field["baseline_a"] - 1.
    with np.load(input_file(profile, "winding_basis"), allow_pickle=False) as basis:
        for key, source in selected.items():
            if source["current_a"] != field["baseline_a"] or profile["current_A"][key] != source["current_a"]:
                raise ValueError("The winding basis does not match the recorded current")
            if kind in source:
                row = source[kind]
                table["polar_field_T"][row["start"]:row["stop"]] += delta * basis[row["key"]]
    table["field_sha"] = np.array(field["solution_sha256"])
    return table
