"""Reversible, joint downstream excitation trials on a verified linear FEM basis."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from temsim.fem.profiles import APERTURE_ELECTRODES, input_file, load_profile, validate_active_fem_profile


SCHEMA = "nanoprobe-relay-trial-v1"
RELAY = frozenset({
    "probe_tl12_lens", "mini_condenser", "objective_lens",
    "qpolx", "qpoly", "probe_hp1_hexapole", "probe_hp2_hexapole",
    "probe_hpol_hexapole_x", "probe_hpol_hexapole_y",
    "probe_hpc_hexapole_x", "probe_hpc_hexapole_y",
})


def reference(profile):
    """Include the aperture and source identities even for a shared magnetic solution."""
    from temsim.physics.joint_fem_column import POLAR_INTERPOLATION
    if profile.get("inputs_only") is True and "result" not in profile["assets"]:
        raise ValueError("A source reference requires a new trace. Use mode fem, run and wait in the optics terminal.")
    return dict(solution_sha256=profile["solution_sha256"],
                basis_sha256=profile["assets"]["winding_basis"]["sha256"],
                electrode_request_sha256=profile["electrode_request_sha256"],
                source_sha256=profile.get("seed_source_sha256", profile["source_phase_current_sha256"]),
                column_interpolation=POLAR_INTERPOLATION)


def trial_currents(profile, trial):
    """Validate a trial before importing it in the editor or evaluating its fields."""
    if (not isinstance(trial, dict) or trial.get("schema") != SCHEMA
            or trial.get("reference") != reference(profile)):
        raise ValueError("The relay trial belongs to a different working point or interpolation")
    if trial.keys() & {"gun_lens_voltage_kv", *APERTURE_ELECTRODES}:
        raise ValueError("A relay trial requires the original gun voltage and aperture openings.")
    nominal = profile["current_A"]
    updates = trial.get("current_A")
    if not isinstance(updates, dict) or not updates:
        raise ValueError("A relay trial needs winding currents")
    for key, value in updates.items():
        if (key not in nominal or key.split("/")[0] not in RELAY or type(value) not in (float, int)
                or not math.isfinite(value)):
            raise ValueError(f"Invalid relay winding or current for {key}")
    for lens in {key.split("/")[0] for key in updates}:
        members = {key for key in nominal if key.split("/")[0] == lens}
        if not members <= updates.keys() or len({updates[key] for key in members}) != 1:
            raise ValueError(f"Change all series windings of {lens} together")
    return dict(updates)


def trial_table(profile, table, trial):
    """Apply all signed current differences to one copy of the nominal column."""
    updates = trial_currents(profile, trial)
    if (profile["refinement"]["magnetic"]["material_model"] != "linear"
            or str(table["field_sha"]) != profile["solution_sha256"]):
        raise ValueError("A relay trial requires the original linear magnetic field")
    edge = validate_active_fem_profile(profile)["hard_edge_lens"]
    recipe = load_profile(input_file(profile, "geometry_recipe"))
    if recipe["current_A"] != profile["current_A"]:
        raise ValueError("The recorded winding currents and geometry recipe differ")
    samples = table["polar_field_T"].copy()
    with np.load(input_file(profile, "winding_basis"), allow_pickle=False) as basis:
        for key in sorted(updates):
            contribution = edge["contributions"].get(key, {})
            initial = profile["current_A"][key]
            if (not initial or contribution.get("current_a") != initial
                    or "gun" in contribution or "column" not in contribution):
                raise ValueError(f"No independent column-only response for {key}")
            row = contribution["column"]
            lo, hi = row["start"], row["stop"]
            part = basis[row["key"]]
            if (not 0 <= lo < hi <= len(samples) or part.shape != samples[lo:hi].shape
                    or not np.isfinite(part).all()):
                raise ValueError(f"Invalid transport grid for {key}")
            samples[lo:hi] += (updates[key] / initial - 1.) * part
    identity = json.dumps([reference(profile), updates], sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return dict(table, polar_field_T=samples, field_sha=np.array(digest))
