"""Explicit numerical studies; reports do not tune or certify the microscope."""

from copy import copy, deepcopy
import numpy as np



def compare_refinements(values, levels, *, unit, absolute_floor, relative_target=.01):
    """Per-component bounds prevent a large C5 from concealing an A1 failure."""
    arrays = np.asarray(values, float)
    floors = np.asarray(absolute_floor, float)
    if (arrays.ndim < 1 or len(arrays) < 3 or len(levels) != len(arrays)
            or not np.isfinite(arrays).all() or not np.isfinite(floors).all()
            or np.any(floors < 0) or not np.isfinite(relative_target) or relative_target < 0):
        raise ValueError("Convergence requires at least three finite cases and nonnegative tolerances")
    rows = []
    for level, previous, current in zip(levels[1:], arrays, arrays[1:]):
        delta = np.abs(current-previous)
        bound = floors + relative_target*np.abs(current)
        rows.append({"level": level, "absolute_change": delta.tolist(), "acceptance_bound": bound.tolist(),
                     "status": "PASS" if np.all(delta <= bound) else "FAIL"})
    return {"unit": unit, "levels": list(levels), "values": arrays.tolist(),
            "absolute_floor": floors.tolist(), "relative_target": relative_target, "comparisons": rows,
            "status": "PASS" if all(row["status"] == "PASS" for row in rows[-2:]) else "INCONCLUSIVE"}


def _control_snapshot(state):
    """Copy physical objects together to retain aliases, without State.from_dict.

    Immutable field maps / assembly bindings can be shared; private solver and
    transfer caches are discarded. No preset application or initialization.
    """
    result = copy(state)
    names = ("lenses", "corrector_elements", "stigmators", "deflectors", "sample", "electron_gun")
    memo = {id(state): result}
    assembly = getattr(state, "_resolved_assembly", None)
    if assembly is not None:
        memo[id(assembly)] = assembly
    objects = deepcopy({name: getattr(state, name) for name in names if hasattr(state, name)}, memo)
    for name in list(vars(result)):
        value = getattr(result, name)
        if name.startswith("_") and ("cache" in name or "propagation_plan" in name or name == "_field_provider_diagnostics"):
            delattr(result, name)
        elif name.startswith("_") and (id(value) in memo or type(value).__module__.startswith("temsim.optics.")):
            setattr(result, name, deepcopy(value, memo))
    for name, value in objects.items():
        setattr(result, name, value)
    result.lens_field_map_descriptors = deepcopy(getattr(state, "lens_field_map_descriptors", {}))
    result._lens_field_map_bindings = dict(getattr(state, "_lens_field_map_bindings", {}))
    return result
