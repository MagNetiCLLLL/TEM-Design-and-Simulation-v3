"""Assess downstream excursions of the measured C2 current at recorded planes."""

import numpy as np


def assess_post_c2(trace, *, radius_um: float) -> dict:
    """Count a transmitted primary's original current once if it exceeds the radius.

    The horizontal and vertical origin is the fixed optical axis. The signed
    loss index is the first intercepted integration interval. Its entrance is
    the last grid point at which the integrator can record that primary.
    """
    radius_um = float(radius_um)
    if not np.isfinite(radius_um) or radius_um <= 0:
        raise ValueError("Expected a positive finite observation radius")

    grid = np.asarray(trace["grid"], dtype=float)
    z = np.asarray(trace["z"], dtype=float)
    for axis in (grid, z):
        if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
            raise ValueError("Trace planes must be finite and strictly increasing")
    last = np.asarray(trace["last_foil"])
    if last.ndim != 0 or not np.issubdtype(last.dtype, np.integer) or not 0 <= int(last) < len(grid) - 2:
        raise ValueError("Invalid C2 exit interval")
    exit_index = int(last) + 1
    first = np.searchsorted(z, grid[exit_index])
    if first == len(z) or z[first] != grid[exit_index] or z[-1] != grid[-1]:
        raise ValueError("The observations must include the C2 exit and the specimen")
    if "sample_z_m" in trace and float(trace["sample_z_m"]) != grid[-1]:
        raise ValueError("The integration grid must end at the specimen upper surface")
    after_c2 = z[first:]
    observed_indices = np.searchsorted(grid, after_c2)
    if not np.array_equal(grid[observed_indices], after_c2):
        raise ValueError("The observations must coincide with integration grid points")

    ids = np.asarray(trace["ids"])
    loss = np.asarray(trace["loss"])
    weights = np.asarray(trace["weights"], dtype=float)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or weights.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(weights))
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Expected distinct original source IDs with corresponding current weights")
    if (loss.shape != ids.shape or not np.issubdtype(loss.dtype, np.integer)
            or np.any(loss < -1) or np.any(loss >= len(grid) - 1)):
        raise ValueError("Invalid physical loss interval")
    current = weights[ids] * 1000.0  # Source archive uses µA, reports use nA.
    if not np.isfinite(current).all() or np.any(current < 0):
        raise ValueError("Primary currents must be finite and nonnegative")
    xy = trace["xy"]
    if xy.shape != (len(ids), len(z), 2):
        raise ValueError("Unexpected transverse position array shape")
    selected = np.flatnonzero(((loss == -1) | (loss >= exit_index)) & (current > 0))
    total = float(current[selected].sum())
    result = dict(radius_um=radius_um,
                  transmitted_count=len(selected), transmitted_nA=total,
                  c2_exit_z_mm=float(after_c2[0] * 1000), specimen_z_mm=float(after_c2[-1] * 1000),
                  observation_planes=len(after_c2), outside_count=0, outside_nA=0.0,
                  outside_fraction=None, first_exceedance_z_mm=None, max_radius_um=None,
                  max_radius_z_mm=None, max_radius_source_id=None)
    if not len(selected):
        return result

    # Bound temporary storage for a broad transmitted beam. NaNs are intentional
    # only after a physical interception. Missing data on a live path cannot pass.
    outside = np.zeros(len(selected), dtype=bool)
    earliest = len(after_c2)
    peak = -1.0
    for start in range(0, len(selected), 128):
        block = selected[start:start + 128]
        points = xy[block, first:, :]
        live = (loss[block, None] == -1) | (observed_indices <= loss[block, None])
        if (not np.isfinite(points[live]).all() or not np.isnan(points[~live]).all()):
            raise ValueError("Incomplete or inconsistent trajectory at a post-C2 observation plane")
        r = np.hypot(points[..., 0], points[..., 1], dtype=np.float64) * 1e6
        r[~live] = -1.0
        crossed = r > radius_um
        outside[start:start + len(block)] = np.any(crossed, axis=1)
        planes = np.flatnonzero(np.any(crossed, axis=0))
        if planes.size:
            earliest = min(earliest, int(planes[0]))
        ray, plane = np.unravel_index(r.argmax(), r.shape)
        if r[ray, plane] > peak:
            peak = float(r[ray, plane])
            result.update(max_radius_um=peak, max_radius_z_mm=float(after_c2[plane] * 1000),
                          max_radius_source_id=int(ids[block[ray]]))

    outside_nA = float(current[selected[outside]].sum())
    fraction = outside_nA / total
    result.update(outside_count=int(outside.sum()), outside_nA=outside_nA,
                  outside_fraction=fraction)
    if earliest < len(after_c2):
        result["first_exceedance_z_mm"] = float(after_c2[earliest] * 1000)
    return result
