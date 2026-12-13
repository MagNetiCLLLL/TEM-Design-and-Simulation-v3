"""Per-ampere magnetic responses on the live column integrator's RK nodes."""

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.optical_controls import windings
from temsim.fem.profiles import input_file, load_profile
from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.joint_fem_column import RoundFlux


def _response(table, nodes, basis, contributions, keys, signs=None):
    knots = table["z_m"]
    packs = []
    for key in keys:
        row = contributions.get(key, {})
        if "column" not in row or "gun" in row:
            raise ValueError(f"Missing independent column winding response for {key}")
        grid = row["column"]
        start, stop = grid["start"], grid["stop"]
        # The stored field includes the sign and magnitude of the original
        # solve. The live series current may have changed or even be zero.
        reference = float(row["current_a"])
        if not (0 <= start < stop <= len(knots) and np.isfinite(reference) and reference):
            raise ValueError(f"Invalid winding support or reference current for {key}")
        packs.append((start, stop, grid["key"], reference, key))

    # Include the sampled radial edge impulses and 32 further zero knots
    # on each side. On this uniform grid the cubic spline tail decays as
    # (2 - sqrt(3))**n. Retain the actual end condition at either table end.
    lo = max(0, min(pack[0] for pack in packs) - 32)
    hi = min(len(knots), max(pack[1] for pack in packs) + 32)
    z = knots[lo:hi]
    first = int(np.searchsorted(nodes, z[0]))
    local = nodes[first:np.searchsorted(nodes, z[-1], side="right")]
    if not len(local):
        raise ValueError(f"No live RK nodes in the support of {keys}")

    samples = np.zeros((len(z), *table["polar_field_T"].shape[1:]), dtype=np.float64)
    for start, stop, name, reference, key in packs:
        target = samples[start-lo:stop-lo]
        part = basis[name]
        if signs is not None:
            from temsim.physics.bore_symmetry import project_winding
            part = project_winding(part, signs[key])
        if part.shape != target.shape or not np.isfinite(part).all() or not np.any(part):
            raise ValueError(f"Invalid magnetic samples for {name}")
        # A one-ampere series increment acts on every pack, including both
        # halves of OL. Only the local scratch buffer is modified.
        target += np.divide(part, reference, dtype=np.float64)
        del part, target

    # All four transport operations are linear in the sampled field. Keep
    # absolute z so the gun continuation boundary stays at its physical plane.
    samples = column_samples(dict(table, z_m=z, polar_field_T=samples))
    field = CubicSpline(z, samples, axis=0)(local)
    RoundFlux(z, table["radii_m"], samples).apply(local, field)
    field = np.ascontiguousarray(field, dtype=np.float64)
    inner = np.ascontiguousarray(inner_coefficients(field), dtype=np.float64)
    return first, field, inner


def winding_derivatives(profile, table, nodes, controls):
    """Return (first RK index, polar grid, near-axis coefficients) per control.

    Responses are in T/A, ordered like controls, and zero outside their local
    slices. The input table is the verified magnetic column of this live job.
    """
    receipt = load_profile(input_file(profile, "table_receipt"))
    edge = receipt["hard_edge_lens"]
    if (profile["refinement"]["magnetic"]["material_model"] != "linear"
            or str(table["field_sha"]) != profile["solution_sha256"]
            or receipt["solution_sha256"] != profile["solution_sha256"]
            or receipt["column_table_sha256"] != profile["assets"]["column_table"]["sha256"]
            or edge["decomposition"] != "linear-winding-superposition-v1"
            or edge["basis_sha256"] != profile["assets"]["winding_basis"]["sha256"]):
        raise ValueError("The live column and linear winding basis must match")
    if receipt.get("linear_composition", {}).get("edge_taper"):
        raise ValueError("Winding derivatives require the original hard-edge windows")
    parity = receipt.get("linear_composition", {}).get("reference", {}).get("winding_half_turn")
    if parity is not None:
        from temsim.physics.bore_symmetry import PARITY_SCHEMA
        if parity["schema"] != PARITY_SCHEMA:
            raise ValueError("Unknown winding symmetry convention")
    signs = parity["signs"] if parity is not None else None

    nodes = np.asarray(nodes, dtype=np.float64)
    knots = table["z_m"]
    if (nodes.ndim != 1 or not len(nodes) or not np.isfinite(nodes).all()
            or np.any(np.diff(nodes) <= 0) or nodes[0] < knots[0] or nodes[-1] > knots[-1]
            or not np.allclose(np.diff(knots), knots[1]-knots[0], rtol=1e-8, atol=1e-12)):
        raise ValueError("Expected ordered RK nodes inside a uniform column bore grid")

    # Reading an NpzFile member decompresses it again on every access.
    table = {k: table[k] for k in ("z_m", "radii_m", "polar_field_T", "gun_exit_m",
                                  "cylinder_stencil") if k in table}
    with np.load(input_file(profile, "winding_basis"), allow_pickle=False) as basis:
        return [_response(table, nodes, basis, edge["contributions"],
                          windings(profile["current_A"], name), signs) for name in controls]
