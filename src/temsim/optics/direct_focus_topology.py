"""Observed crossover count between the Mini Condenser and the specimen surface."""
from __future__ import annotations

import math
import numpy as np

from temsim.optics.relative_crossovers import checkpoint_relative_crossover_report, state_regions

REQUIREMENT = "no_intermediate_waist_between_mini_and_specimen"
MAXIMUM_SPACING_MM = .5


def required_for_state(state):
    from temsim.operating_modes import condenser_mode_key, is_nanoprobe_mode
    return (is_nanoprobe_mode(condenser_mode_key(state)) and
            any(part.key == "probe_tl22_lens" and getattr(part, "installed", True) for part in state.lenses))


def bounds_for_state(state):
    return tuple(state_regions(state)["mini_to_specimen"]["bounds_mm"])


def requested_capture_planes(state, *, maximum_spacing_mm=MAXIMUM_SPACING_MM):
    if not required_for_state(state):
        return ()
    left, right = bounds_for_state(state)
    if not math.isfinite(maximum_spacing_mm) or maximum_spacing_mm <= 0:
        raise ValueError("Invalid observation spacing")
    count = max(2, math.ceil((right - left)/maximum_spacing_mm))
    if count > 20000:
        raise ValueError("Requested more than 20000 scan-to-specimen observations")
    return tuple(map(float, np.linspace(left, right, count + 1)))


def evaluate(checkpoints, masks, weights, *, lower_z_mm, surface_z_mm,
             maximum_spacing_mm=MAXIMUM_SPACING_MM, surface_focus_tolerance_nm=None,
             waist_detector=None, source_ids=None, known_interceptions=()):
    region = dict(bounds_mm=[lower_z_mm, surface_z_mm], expected_count=0)
    report = checkpoint_relative_crossover_report(checkpoints, masks, weights,
        regions={"mini_to_specimen": region}, maximum_spacing_mm=maximum_spacing_mm)
    return dict(report, passed=report["status"] == "PASS", refinement_planes_mm=[])


def evaluate_for_state(state, checkpoints, masks, weights, **kwargs):
    lower, upper = bounds_for_state(state)
    return evaluate(checkpoints, masks, weights, lower_z_mm=lower, surface_z_mm=upper, **kwargs)
