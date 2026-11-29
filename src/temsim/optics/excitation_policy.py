"""Shared headroom policy for calibrated magnetic-lens operating points."""

from __future__ import annotations

import math


DEFAULT_OPERATING_TARGET_PERCENT = 60.0
SATURATION_PERCENT = 100.0


def is_saturated_excitation(
    percent: float,
    maximum_percent: float = SATURATION_PERCENT,
) -> bool:
    """Return whether an operating point has reached its configured limit."""

    return float(percent) >= float(maximum_percent) - 1.0e-9


def rebase_peak_field(
    maximum_peak_field_t: float,
    solved_percent: float,
    target_percent: float = DEFAULT_OPERATING_TARGET_PERCENT,
) -> tuple[float, float]:
    """Re-express the same peak field at the requested drive percentage."""

    maximum_peak_field_t = float(maximum_peak_field_t)
    solved_percent = float(solved_percent)
    target_percent = float(target_percent)
    if not math.isfinite(maximum_peak_field_t) or maximum_peak_field_t < 0.0:
        raise ValueError("Maximum peak field must be finite and non-negative.")
    if not math.isfinite(solved_percent) or solved_percent < 0.0:
        raise ValueError("Solved excitation must be finite and non-negative.")
    if not 0.0 < target_percent <= SATURATION_PERCENT:
        raise ValueError("The rebasing percentage must be in (0, 100].")
    return (
        maximum_peak_field_t * solved_percent / target_percent,
        target_percent,
    )
