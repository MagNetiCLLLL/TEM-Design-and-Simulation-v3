"""Executed, bounded-sampling evidence for nanoprobe condenser ray paths.

Both ranges require a two-dimensional waist between C3 and ADL. Normal range
forbids a waist between C2 and C3 (C2 is almost off and its source image is
virtual); large-angle range requires one, as in the Titan probe-mode large
range. This gate neither fits lens strengths nor qualifies the independent
specimen focus. These are declared simulator requirements, not OEM mode
qualification.
"""
from __future__ import annotations

import math

import numpy as np


REQUIREMENT = "c3_adl_waist_no_c2_c3_waist"
LARGE_ANGLE_REQUIREMENT = "c2_c3_waist_and_c3_adl_waist"
_KEYS = ("condenser_lens_2", "condenser_lens_3", "adapter_lens")


def requirement_for_state(state):
    """Select the branch, including legacy lightweight mode observers."""
    explicit_large = str(getattr(state, "probe_mode", "")).lower() == "nano_probe_large_angle"
    selected = getattr(state, "nanoprobe_range", "large_angle" if explicit_large else "normal")
    if explicit_large and selected != "large_angle":
        raise ValueError("Conflicting Nanoprobe range and probe mode")
    if selected == "normal":
        return REQUIREMENT
    if selected == "large_angle":
        return LARGE_ANGLE_REQUIREMENT
    raise ValueError(f"Unknown Nanoprobe range: {selected!r}")


def _boundaries(state):
    lenses = {}
    for lens in state.lenses:
        if lens.key in _KEYS:
            if lens.key in lenses:
                raise ValueError("Duplicate condenser topology component")
            lenses[lens.key] = lens
    if any(key not in lenses or not getattr(lenses[key], "installed", True) for key in _KEYS):
        raise ValueError("Condenser topology requires installed C2, C3 and ADL")
    z = tuple(float(lenses[key].z_mm) for key in _KEYS)
    if not np.all(np.isfinite(z)) or not z[0] < z[1] < z[2]:
        raise ValueError("Condenser topology requires finite, ordered C2, C3 and ADL planes")
    return z


def inter_lens_gaps_mm(state):
    """Open mechanical gaps in the installed finite-length illumination column."""
    components = {lens.key: lens for lens in state.lenses if lens.key in _KEYS}
    centers = _boundaries(state)
    edges = []
    for key, optical_center in zip(_KEYS, centers):
        # In an assembled column the C2/C3 operating records carry the
        # optical reference, while their owning components carry the faces.
        lens = getattr(state, key, components[key])
        center = float(lens.mechanical_center_from_tip_mm)
        length = float(lens.mechanical_length_mm)
        left, right = center - length / 2, center + length / 2
        if not np.isfinite([left, right]).all() or not left < optical_center < right:
            raise ValueError(f"Invalid installed mechanical span or optical reference for {key}")
        edges.append((left, right))
    gaps = ((edges[0][1], edges[1][0]), (edges[1][1], edges[2][0]))
    if any(left >= right for left, right in gaps):
        raise ValueError("C2, C3 and ADL require two open inter-lens gaps")
    return gaps


def is_applicable(state):
    """Whether all three devices are installed in this assembly.

    Invalid coordinates or ordering must still reach ``evaluate`` and fail;
    geometry mistakes must never silently disable an otherwise applicable gate.
    """
    try:
        return all(any(lens.key == key and getattr(lens, "installed", True) for lens in state.lenses)
                   for key in _KEYS)
    except (AttributeError, TypeError):
        return False


def _qualifying_regions(state):
    from temsim.optics.relative_crossovers import state_regions
    if any(lens.key.startswith("probe_tl") and getattr(lens, "installed", True) for lens in state.lenses):
        return state_regions(state)
    large = requirement_for_state(state) == LARGE_ANGLE_REQUIREMENT
    if getattr(state, "simulation_mode", None) == "ideal_thin":
        stored = getattr(state, "thin_lens_planes", {})
        installed = {part.key: part for part in state.lenses}
        c2, c3, adl = (float(stored.get(key, {}).get("z_mm", installed[key].z_mm)) for key in _KEYS)
        gaps = ((c2, c3), (c3, adl))
    else:
        gaps = inter_lens_gaps_mm(state)
    return {key: dict(bounds_mm=list(bounds), expected_count=count)
            for key, bounds, count in zip(("c2_to_c3", "c3_to_adl"), gaps, (int(large), 1))}


def requested_capture_planes(state, *, maximum_spacing_mm=1.0):
    """Capture the named intervals, including the exact hardware faces."""
    spacing = float(maximum_spacing_mm)
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("The observation spacing must be finite and positive")
    edges = sorted({edge for region in _qualifying_regions(state).values() for edge in region["bounds_mm"]})
    counts = [max(2, math.ceil((b-a)/spacing)) for a,b in zip(edges, edges[1:])]
    if sum(counts) > 20000:
        raise ValueError("Requested more than 20000 topology checkpoints")
    return tuple(map(float, np.unique(np.concatenate([
        np.linspace(a, b, n+1) for a,b,n in zip(edges, edges[1:], counts)]))))


def _strict_spatial_minima(checkpoints, weights, candidates):
    """Reject a flat direction hidden by eigenvalue ordering changes.

    Sorting the two principal variances independently at neighbouring planes
    can swap their physical directions. A fixed-width Y beam and an X line
    focus can then appear to shrink both sorted values. Positive-definite
    covariance growth on each side requires shrinking in every transverse
    direction, and is invariant under a common rotation of the coordinates.
    """
    w = weights / weights.sum()
    accepted = []
    for row in candidates:
        index = int(np.searchsorted(checkpoints.z_mm, row["z_mm"]))
        xy = np.stack((checkpoints.x_m[index-1:index+2],
                       checkpoints.y_m[index-1:index+2]), axis=1)
        xy -= (xy @ w)[:, :, None]
        covariance = np.einsum("zir,zjr,r->zij", xy, xy, w)
        noise = 64*np.finfo(float).eps * np.max(np.abs(covariance))
        growth = np.array([np.linalg.eigvalsh(covariance[side]-covariance[1])
                           for side in (0, 2)])
        if np.all(growth > noise):
            accepted.append(dict(row, bracket_covariance_growth_m2=growth.tolist()))
    return accepted


def evaluate(state, checkpoints, masks, weights, *, maximum_spacing_mm=1.0,
             waist_detector=None, source_ids=None):
    """Evaluate each specified open interval using executed particle histories."""
    from temsim.optics.relative_crossovers import checkpoint_relative_crossover_report
    try:
        if source_ids is not None:
            ids = np.asarray(source_ids)
            if ids.shape != np.shape(weights) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
                raise ValueError("Particle IDs must uniquely identify each source weight")
        if not np.isfinite(maximum_spacing_mm) or maximum_spacing_mm <= 0:
            raise ValueError("Invalid topology observation spacing")
        report = checkpoint_relative_crossover_report(checkpoints, masks, weights,
            regions=_qualifying_regions(state), maximum_spacing_mm=maximum_spacing_mm)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as error:
        report = dict(status="UNRESOLVED", intervals={}, message=str(error))
    return dict(report, passed=report["status"] == "PASS", refinement_planes_mm=[],
                failures=[key for key,row in report["intervals"].items() if row["status"] != "PASS"])


def validate(state, *, step_mm=.05, maximum_spacing_mm=1.0):
    """Trace the active source once with full checkpoints for every named interval."""
    from temsim.optics.beam_path_audit import incident_checkpoints
    try:
        planes = requested_capture_planes(state, maximum_spacing_mm=maximum_spacing_mm)
        if not math.isfinite(step_mm) or step_mm <= 0:
            raise ValueError("Condenser topology integration step must be finite and positive")
        gun, cp, masks = incident_checkpoints(state, planes, step_mm=step_mm)
        report = evaluate(state, cp, masks, gun.exit_bundle.weight, maximum_spacing_mm=maximum_spacing_mm,
                          source_ids=getattr(gun.exit_bundle, "ray_id", None))
        return dict(report, integration_step_mm=float(step_mm), executions=1)
    except (AttributeError, TypeError, ValueError, FloatingPointError) as error:
        return dict(status="UNRESOLVED", passed=False, intervals={}, failures=["execution_failed"],
                    refinement_planes_mm=[], message=str(error))
