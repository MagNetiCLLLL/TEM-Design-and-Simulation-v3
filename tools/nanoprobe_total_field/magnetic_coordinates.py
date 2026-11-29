"""Axial frame of the archived magnetic CAD; the column inlet is local z=0."""

import math


def exit_from_tip_mm(recipe):
    # Older recipes use the original 450 mm gun, including their saved meshes.
    value = float(recipe.get("gun_exit_from_tip_mm", 450.0))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid archived magnetic gun exit")
    return value


def gun_continuation_end(exit_m, dz):
    return math.ceil((exit_m + 0.03) / dz - 1e-10) * dz
