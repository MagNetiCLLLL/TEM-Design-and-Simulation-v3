"""Inputs and resource limits for the Nanoprobe total-field calculation."""

import hashlib
import argparse
import json
import os
import sys
import tomllib
from pathlib import Path

from native_paths import ROOT
from temsim.branding import application_cache_root
from temsim.fem.resources import limit_worker

cpus, memory_budget = limit_worker()
# A solver cannot page tens of additional GB onto the user's desktop.
if os.name == "nt":
    import win32job
    import win32api

    memory_job = win32job.CreateJobObject(None, f"NanoprobeField{os.getpid()}")
    limits = win32job.QueryInformationJobObject(
        memory_job, win32job.JobObjectExtendedLimitInformation
    )
    # Independent launchers already have separate parent jobs on Windows.
    # Allocate at most one solver, one transport and one report concurrently.
    allowance = {
        "magnetic.py": 10**6,
        "winding_parity_solve.py": 16,
        "projector_fields.py": 10**6,
        "gun_refinement.py": 10**6,
        "gun_shield_field.py": 10**6,
        "shared_pole_field.py": 10**6,
        "shared_pole_section_p2.py": 10**6,
        "pole_piece_field.py": 10**6,
        "lens_scan_field.py": 10**6,
        "excitation_field.py": 10**6,
        "electric.py": 12,
        "mesh.py": 6,
        "trial.py": 12,
        "replay.py": 12,
        "single_fan.py": 6,
        "paired_study.py": 12,
        "pair_alignment.py": 10,
        "order_alignment.py": 10,
        "energy_pairs.py": 10,
        "threefold_response.py": 10,
        "energy_alignment.py": 10,
        "edge_alignment.py": 10,
        "precision_beam.py": 12,
        "tip_cell_check.py": 6,
        "bore.py": 12,
        "field_check.py": 7,
        # Angular quadrature retains the full live history of up to 100k
        # rays for the weighted diagnostics and intercept accounting.
        "report.py": 8,
    }.get(Path(sys.argv[0]).name, 3)
    limits["BasicLimitInformation"][
        "LimitFlags"
    ] |= win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits["ProcessMemoryLimit"] = min(
        allowance * 2**30, memory_budget
    )
    win32job.SetInformationJobObject(
        memory_job, win32job.JobObjectExtendedLimitInformation, limits
    )
    win32job.AssignProcessToJobObject(memory_job, win32api.GetCurrentProcess())

REFERENCE = ROOT / "configs/operating_modes/nanoprobe_total_field"
REFINEMENT = ROOT / "configs/physics/nanoprobe_total_field.toml"
with REFINEMENT.open("rb") as stream:
    DEFAULTS = tomllib.load(stream)
OUT = Path(
    os.environ.get(
        "TEMSIM_NANOPROBE_FEM_OUTPUT", application_cache_root("nanoprobe-total-field")
    )
).resolve()
OUT.mkdir(parents=True, exist_ok=True)
BASE_PROFILE = Path(os.environ.get("TEMSIM_NANOPROBE_FEM_PROFILE", REFERENCE / "working-point.json")).resolve()


def excitation_file():
    local = OUT / "excitation.json"
    if local.is_file():
        return local
    from temsim.fem.profiles import input_file
    return input_file(read(BASE_PROFILE), "excitation")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def refinement_arguments(include_order=True):
    parser = argparse.ArgumentParser()
    settings = DEFAULTS["magnetic"]
    parser.add_argument(
        "level", type=int, nargs="?", choices=(1, 2), default=settings["mesh_level"]
    )
    if include_order:
        parser.add_argument(
            "order", type=int, nargs="?", choices=(1, 2), default=settings["order"]
        )
    return parser.parse_args()


def write(name, value):
    temporary = OUT / (name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(OUT / name)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    snapshot = read(OUT / "magnetic-input.json")
    recipe = snapshot["recipe"]
    if (
        hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        != snapshot["geometry_sha256"]
    ):
        raise ValueError("The captured winding and material recipe has changed")
    wp = read(excitation_file())
    q = wp["static_currents_A"]
    if q != snapshot["current_A"]:
        raise ValueError(
            "The current excitation differs from the captured geometry and drives"
        )
    assert len(q) == 30 and set(q) == set(recipe["sources"])
    assert all(a == 0 for k, a in q.items() if k.startswith(("entrance", "ac/")))
    assert wp["source_count"] == 100000
    return recipe, q
