"""Separate illumination measurements from detector-specific qualification."""

import math


_CROSSOVERS = {
    "nano_probe": "relative_crossovers",
    "nano_probe_large_angle": "large_angle_crossovers",
    "micro_probe": "microprobe_crossovers",
}


def _number(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


def _criterion(value, minimum, maximum):
    status = "UNRESOLVED" if value is None else "PASS" if minimum <= value <= maximum else "FAIL"
    return dict(value=value, minimum=minimum, maximum=maximum, status=status)


def _combined(*statuses):
    if "FAIL" in statuses:
        return "FAIL"
    return "PASS" if all(s == "PASS" for s in statuses) else "UNRESOLVED"


def _status(record):
    status = record.get("status") if isinstance(record, dict) else None
    return status if status in ("PASS", "FAIL") else "UNRESOLVED"


def legacy_screen(report, mode="nano_probe"):
    """Reproduce a v1 receipt solely to authenticate historical population files.

    The mode selects the column crossover rules only. Angular quadrature can
    provide a specimen measurement without recording a gun crossing history.
    The linear-focus projection is never substituted for the specimen plane.
    """
    if mode not in _CROSSOVERS:
        raise ValueError(f"Unknown FEM illumination mode {mode!r}")
    if not isinstance(report, dict) or report.get("schema") != "temsim-population-trace-v1":
        report = {}
    probe = report.get("geometric_probe")
    if not isinstance(probe, dict):
        probe = {}
    emitted = report.get("emitted")
    if type(emitted) is not int or emitted < 0:
        emitted = None
    sample = report.get("sample")
    if (type(sample) is not int or sample < 0 or sample != probe.get("sample")
            or (emitted is not None and sample > emitted)):
        sample = None

    # No arrivals means no probe measurement, including when a stale metric
    # is still present in a partial report. Effective counts are descriptive.
    measured = probe if sample else {}
    criteria = dict(
        emitted=_criterion(emitted, 100_000, 100_000),
        d95_nm=_criterion(_number(measured.get("d95_nm")), 0., .136),
        rms_radius_nm=_criterion(_number(measured.get("rms_radius_nm")), 0., .068),
        alpha95_mrad=_criterion(_number(measured.get("alpha95_mrad")), 27., 33.),
    )
    gun = _status(report.get("gun_crossovers"))
    column = _status(report.get(_CROSSOVERS[mode]))
    stats = {name: _number(probe.get(name)) for name in ("sample_pA", "effective_rays", "effective_source_pairs")}
    return dict(
        schema="temsim-probe-screen-v1", mode=mode,
        status=_combined(*(row["status"] for row in criteria.values())), criteria=criteria,
        statistics=dict(sample=sample, **stats),
        gun_status=gun, column_status=column, topology_status=_combined(gun, column),
        conjugacy_status="UNRESOLVED", imaging_status="UNRESOLVED",
        scope="Status covers the emitted population and current-weighted geometric probe at the "
              "specimen only. Crossover checks are separate. Conjugacy, physical probe size and "
              "imaging resolution require independent verification.",
    )


def screen(report, mode=None):
    """Describe a measured illumination independently of any future projection.

    A single population can be used for vacuum, EELS, imaging and diffraction.
    A probe diameter never establishes or vetoes specimen resolution.
    """
    report = report if isinstance(report, dict) else {}
    plan = report.get("illumination")
    mode = mode or (plan.get("mode") if isinstance(plan, dict) else None) or "nano_probe"
    if report.get("schema") != "temsim-population-trace-v1":
        report = {}
    if mode not in _CROSSOVERS:
        raise ValueError(f"Unknown FEM illumination mode {mode!r}")
    probe = report.get("geometric_probe")
    probe = probe if isinstance(probe, dict) else {}
    sample, emitted = report.get("sample"), report.get("emitted")
    if not (type(emitted) is int and type(sample) is int and 0 < sample <= emitted
            and sample == probe.get("sample")):
        sample, probe = None, {}
    stats = {name: _number(probe.get(name)) for name in (
        "sample_pA", "effective_rays", "effective_source_pairs",
        "d50_nm", "d95_nm", "rms_radius_nm", "alpha95_mrad")}
    measured = sample and stats["sample_pA"] and stats["alpha95_mrad"] is not None
    gun = _status(report.get("gun_crossovers"))
    column = _status(report.get(_CROSSOVERS[mode]))
    return dict(schema="temsim-illumination-measurement-v2", mode=mode,
                status="MEASURED" if measured else "UNRESOLVED",
                statistics=dict(sample=sample, **stats), gun_status=gun, column_status=column,
                topology_status=_combined(gun, column), imaging_status="UNRESOLVED",
                scope="Illumination only. Detector evidence is evaluated for the selected projection.")


def verify_screen(report, mode):
    """Check stored measurements without importing legacy size gates into new assessments."""
    stored = report.get("geometric_screen")
    if not isinstance(stored, dict):
        return False
    reader = legacy_screen if stored.get("schema") == "temsim-probe-screen-v1" else screen
    return stored == reader(report, mode)


def incident_cone(end, current_uA):
    """Measure the outermost positive-current ray separately from the 95% cone."""
    import numpy as np
    from temsim.optics.mode_checks import MICROPROBE_ANGLE_REFERENCE_MRAD, microprobe_angle_status
    from temsim.physics.fem_source_sampling import _weighted_quantile

    end, w = np.asarray(end, float), np.asarray(current_uA, float)
    if (w.ndim != 1 or end.shape != (w.size, 4) or np.any(w < 0.)
            or not np.isfinite(w).all() or not np.isfinite(end).all()):
        raise ValueError("Expected finite specimen coordinates and nonnegative currents")
    use = w > 0.
    if use.sum() < 2:
        return dict(status="UNRESOLVED", alpha_max_mrad=None)
    slopes, w = end[use, 2:], w[use]
    w = w/w.sum()
    slopes -= slopes[0].copy()
    angles = np.arctan(np.linalg.norm(slopes-w@slopes, axis=1))*1.e3
    maximum = float(angles.max())
    outside = angles >= MICROPROBE_ANGLE_REFERENCE_MRAD
    return dict(status=microprobe_angle_status(maximum), alpha_max_mrad=maximum,
                alpha95_mrad=_weighted_quantile(angles, w, .95),
                alpha99_mrad=_weighted_quantile(angles, w, .99),
                reference_mrad=MICROPROBE_ANGLE_REFERENCE_MRAD,
                outside=int(outside.sum()), outside_current_fraction=float(w[outside].sum()))


def assessment(report, projection, detector=None):
    """Return the evidence required for the active open beam, never a specimen verdict."""
    from temsim.optics.mode_checks import microprobe_angle_status

    measured = screen(report)
    mode = measured["mode"]
    if projection not in (None, "imaging", "diffraction"):
        raise ValueError("Unknown projection mode")
    result = dict(illumination=mode, projection=projection, detector=detector, status="UNRESOLVED")
    if projection is None:
        return dict(result, task="illumination", status=measured["status"])
    if mode == "micro_probe":
        if projection == "imaging":
            return dict(result, task="hrtem")
        stats = measured["statistics"]
        resolved = (measured["status"] == "MEASURED" and stats["sample"] >= 2
                    and (stats["effective_rays"] is None or stats["effective_rays"] > 1.))
        alpha = stats["alpha95_mrad"] if resolved else None
        cone = report.get("incident_cone") or {}
        edge = cone.get("alpha_max_mrad") if resolved else None
        return dict(result, task="diffraction_spots", alpha95_mrad=alpha, alpha_max_mrad=edge,
                    angle_status=microprobe_angle_status(edge), alpha95_status=microprobe_angle_status(alpha))
    if projection == "imaging":
        return dict(result, task="vacuum_probe", specimen_required=False)
    return dict(result, task="nanoprobe_diffraction", specimen_required=False)
