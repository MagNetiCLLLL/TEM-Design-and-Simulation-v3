"""Numerical specimen-plane screen for one weighted FEM population trace."""

import math

from temsim.fem.profiles import fem_beam_condition, fem_illumination_mode, load_profile


_CROSSOVERS = {
    "nano_probe": "relative_crossovers",
    "nano_probe_large_angle": "large_angle_crossovers",
    "micro_probe": "microprobe_crossovers",
}


def _number(value, *, signed=False):
    if type(value) in (int, float) and math.isfinite(value) and (signed or value >= 0):
        return value
    return None


def _criterion(value, minimum, maximum):
    status = "UNRESOLVED" if value is None or maximum is None else "PASS" if minimum <= value <= maximum else "FAIL"
    return dict(value=value, minimum=minimum, maximum=maximum, status=status)


def _combined(*statuses):
    if "FAIL" in statuses:
        return "FAIL"
    return "PASS" if all(s == "PASS" for s in statuses) else "UNRESOLVED"


def _status(record):
    status = record.get("status") if isinstance(record, dict) else None
    return status if status in ("PASS", "FAIL") else "UNRESOLVED"


def _consistent_current(report, probe):
    """A populated plane needs positive current. Check both units when present."""
    pa = _number(probe.get("sample_pA"))
    if not pa:
        return False
    if "sample_nA" in report:
        na = _number(report["sample_nA"])
        if not na or not math.isclose(na * 1000., pa, rel_tol=1.e-12):
            return False
    return True


def _plane_matches(plane, report, count):
    # Older reports may give the measured positions without a status or hash.
    if not isinstance(plane, dict) or plane.get("status", "MEASURED") not in ("MEASURED", "PASS"):
        return False
    if "particles" in plane and (type(plane["particles"]) is not int or plane["particles"] != count):
        return False
    if "field_sha256" in plane and "field_sha256" in report and plane["field_sha256"] != report["field_sha256"]:
        return False
    if "specimen_z_mm" in plane and "sample_z_mm" in report:
        surface = _number(plane["specimen_z_mm"], signed=True)
        sample = _number(report["sample_z_mm"], signed=True)
        return (surface is not None and sample is not None
                and math.isclose(surface, sample, rel_tol=0., abs_tol=1.e-8))
    return True


def load_targets(path):
    """An omitted path inherits limits. An explicit empty object clears them."""
    if path is None:
        return None
    limits = load_profile(path)
    if not isinstance(limits, dict):
        raise ValueError("Expected a JSON object of illumination limits")
    return limits


def validate_targets(condition, targets):
    """Validate supplied limits for the selected beam condition, leaving missing ones unset."""
    if condition == "parallel":
        limits = {"max_front_focal_plane_error_mm", "max_abs_curvature_per_m", "max_alpha95_mrad"}
    elif condition == "focused":
        limits = {"max_d95_nm"}
    else:
        raise ValueError(f"Unknown FEM beam condition {condition!r}")
    if targets is None:
        return {}
    if (not isinstance(targets, dict) or not targets.keys() <= limits
            or any(_number(v) is None for v in targets.values())):
        raise ValueError(f"Supply finite nonnegative {condition} limits from {sorted(limits)}")
    return dict(targets)


def screen(report, mode=None, *, beam_condition=None, targets=None, si_screen=False):
    """Evaluate a population against explicit numerical limits.

    Parallel illumination requires two independent measurements. Supply the
    physical front focal plane and incident waist in the same axial coordinates
    in report["front_focal_plane"] as z_mm and waist_z_mm, plus the signed
    radial_wavefront_curvature_per_m at the specimen in geometric_probe.
    Use targets max_front_focal_plane_error_mm and max_abs_curvature_per_m.
    Supply max_alpha95_mrad to constrain angular spread independently of curvature.
    Focused illumination uses the specimen D95 and target max_d95_nm.

    Missing limits leave acceptance unresolved. Crossovers only describe the
    trace. The historical Si geometric screen is a separate explicit option
    for focused Nanoprobe Normal and retains its archived output format.
    """
    if not isinstance(report, dict) or report.get("schema") not in (
            "temsim-population-trace-v1", "temsim-fem-trace-v1"):
        report = {}
    if mode is None:
        mode = fem_illumination_mode(report)
    if not isinstance(mode, str) or mode not in _CROSSOVERS:
        raise ValueError(f"Unknown FEM illumination mode {mode!r}")
    selection = dict(illumination_mode=mode)
    if beam_condition is not None or "beam_condition" in report:
        selection["beam_condition"] = report.get("beam_condition") if beam_condition is None else beam_condition
    condition = fem_beam_condition(selection)
    if targets is not None and (report.get("illumination_mode", mode) != mode
                                or report.get("beam_condition", condition) != condition):
        raise ValueError("Acceptance limits must be applied to the recorded probe and beam condition.")
    if type(si_screen) is not bool:
        raise ValueError("si_screen must be an explicit boolean")
    if si_screen and (mode != "nano_probe" or condition != "focused"
                      or report.get("illumination_mode", mode) != mode
                      or report.get("beam_condition", condition) != condition or targets is not None):
        raise ValueError("The Si screen requires focused Nanoprobe Normal without other targets")
    probe = report.get("geometric_probe")
    if not isinstance(probe, dict):
        probe = {}
    emitted = report.get("emitted")
    if type(emitted) is not int or emitted < 0:
        emitted = None
    sample = report.get("sample")
    if (type(sample) is not int or type(probe.get("sample")) is not int or sample < 0 or sample != probe.get("sample")
            or emitted is None or sample > emitted or (sample and not _consistent_current(report, probe))):
        sample = None

    # No arrivals means no probe measurement, including when a stale metric
    # is still present in a partial report. Effective counts are descriptive.
    measured = probe if sample else {}
    gun = _status(report.get("gun_crossovers"))
    if report.get("schema") == "temsim-fem-trace-v1":
        # A rebuild records just the selected column's crossover diagnostic.
        column = _status(report.get("relative_crossovers")) if fem_illumination_mode(report) == mode else "UNRESOLVED"
    else:
        column = _status(report.get(_CROSSOVERS[mode]))
    topology = _combined(gun, column)
    stats = {name: _number(probe.get(name)) for name in ("sample_pA", "effective_rays", "effective_source_pairs")}
    result = dict(
        schema="temsim-probe-screen-v1", mode=mode,
        statistics=dict(sample=sample, **stats),
        gun_status=gun, column_status=column, topology_status=topology,
        conjugacy_status="UNRESOLVED", imaging_status="UNRESOLVED",
    )
    if si_screen:
        return _si_screen(result, emitted, measured)

    targets = validate_targets(condition, targets)
    if condition == "parallel":
        plane = report.get("front_focal_plane")
        plane = plane if sample and _plane_matches(plane, report, sample) else {}
        z = _number(plane.get("z_mm"), signed=True)
        waist = _number(plane.get("waist_z_mm"), signed=True)
        error = _number(abs(waist - z)) if z is not None and waist is not None else None
        curvature = _number(measured.get("radial_wavefront_curvature_per_m"), signed=True)
        criteria = dict(
            front_focal_plane_error_mm=_criterion(error, 0., targets.get("max_front_focal_plane_error_mm")),
            abs_curvature_per_m=_criterion(abs(curvature) if curvature is not None else None, 0.,
                                           targets.get("max_abs_curvature_per_m")),
        )
        result["front_focal_plane_status"] = criteria["front_focal_plane_error_mm"]["status"]
        result["parallelism_status"] = criteria["abs_curvature_per_m"]["status"]
        if "max_alpha95_mrad" in targets:
            spread = _criterion(_number(measured.get("alpha95_mrad")), 0., targets["max_alpha95_mrad"])
            criteria["alpha95_mrad"] = spread
            components = [result["parallelism_status"], spread["status"]]
            result["parallelism_status"] = ("UNRESOLVED" if "UNRESOLVED" in components
                                            else _combined(*components))
    else:
        criteria = dict(d95_nm=_criterion(_number(measured.get("d95_nm")), 0., targets.get("max_d95_nm")))
    statuses = [row["status"] for row in criteria.values()]
    return dict(
        result, beam_condition=condition, criteria=criteria, topology_role="diagnostic_only",
        status="UNRESOLVED" if "UNRESOLVED" in statuses else _combined(*statuses),
        scope="Only the selected beam condition and explicitly supplied limits determine acceptance. "
              "Missing limits or measurements leave it unresolved. Crossovers are diagnostic only. "
              "Imaging resolution requires independent verification.",
    )


def _si_screen(result, emitted, measured):
    """Replay the historical Nanoprobe Normal specimen-plane criteria."""
    criteria = dict(
        emitted=_criterion(emitted, 100_000, 100_000),
        d95_nm=_criterion(_number(measured.get("d95_nm")), 0., .136),
        rms_radius_nm=_criterion(_number(measured.get("rms_radius_nm")), 0., .068),
        alpha95_mrad=_criterion(_number(measured.get("alpha95_mrad")), 27., 33.),
    )
    return dict(
        result, status=_combined(*(row["status"] for row in criteria.values())), criteria=criteria,
        scope="Status covers the emitted population and current-weighted geometric probe at the "
              "specimen only. Crossover checks are separate. Conjugacy, physical probe size and "
              "imaging resolution require independent verification.",
    )
