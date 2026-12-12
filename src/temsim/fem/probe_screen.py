"""Numerical specimen-plane screen for one weighted FEM population trace."""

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


def screen(report, mode="nano_probe"):
    """Score the emitted count and the three measured geometric probe metrics.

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
