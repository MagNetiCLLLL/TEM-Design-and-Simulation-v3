"""Mode-specific optical checks shared by all column solvers."""

from math import isfinite
from numbers import Real

MICROPROBE_ANGLE_REFERENCE_MRAD = 0.5


def microprobe_angle_status(alpha_mrad):
    """Report measurement availability. The reference angle never qualifies an exposure."""
    if isinstance(alpha_mrad, bool) or not isinstance(alpha_mrad, Real):
        return "UNRESOLVED"
    if not isfinite(alpha_mrad) or alpha_mrad < 0:
        return "UNRESOLVED"
    return "MEASURED"


def measured_cone(cone):
    """Translate a legacy angle verdict in memory. Keep the measured values intact."""
    if cone and "limit_mrad" in cone and "reference_mrad" not in cone:
        cone = dict(cone)
        cone["reference_mrad"] = cone.pop("limit_mrad")
        if cone.get("status") in ("PASS", "FAIL"):
            cone["status"] = microprobe_angle_status(cone.get("alpha_max_mrad"))
    return cone


def microprobe_cone_summary(maximum, cone):
    """Describe the full measured cone and reference current without a pass/fail gate."""
    measured = "unknown" if maximum is None else f"{maximum:.5g} mrad"
    reference = cone.get("reference_mrad", cone.get("limit_mrad", MICROPROBE_ANGLE_REFERENCE_MRAD))
    summary = f"maximum α {measured} · reference {reference:g} mrad"
    if "outside_current_fraction" in cone:
        summary += f" · {cone['outside_current_fraction']:.3%} of current at or above reference"
    return summary


def _maximum_angle_mrad(arrays):
    """Reuse the chief-direction convention, excluding blocked and zero-weight probes."""
    import numpy as np
    from temsim.physics.beam_statistics import transverse_beam_statistics

    weights = np.asarray(arrays["weight"], dtype=float)
    live = np.asarray(arrays["alive"], dtype=bool) & (weights > 0.)
    if np.count_nonzero(live) < 2:
        return None
    stats = transverse_beam_statistics(
        arrays["x_m"], arrays["y_m"], arrays["tx_rad"], arrays["ty_rad"],
        alive=live, weights=weights,
    )
    return stats.convergence_edge_rad * 1e3


def diffraction_angle_metrics(state, alpha95_mrad, *, transmitted, current, arrays=None,
                              incident=None, sampled_maximum_rad=None):
    """Use the captured beam at the object. A single ray cannot measure a cone."""
    if getattr(state, "illumination_mode", None) != "TEM" or getattr(state, "projector_mode", None) != "diffraction":
        return {}
    measurable = transmitted >= 2 and current is not None and current > 0
    status = microprobe_angle_status(alpha95_mrad if measurable else None)
    maximum = None
    if status == "MEASURED":
        # Reuse an angle only from these same positive-current rays. Some tuning
        # branches also contain zero-current support probes in their statistics.
        if incident is not None:
            if sampled_maximum_rad is not None and (incident.alive & (incident.ray_weight == 0.)).any():
                sampled_maximum_rad = None
            if sampled_maximum_rad is None:
                arrays = dict(x_m=incident.x[-1], y_m=incident.y[-1], tx_rad=incident.tx[-1],
                              ty_rad=incident.ty[-1], alive=incident.alive, weight=incident.ray_weight)
        if sampled_maximum_rad is not None:
            maximum = sampled_maximum_rad * 1.e3
        elif arrays is not None:
            maximum = _maximum_angle_mrad(arrays)
    return dict(
        diffraction_alpha95_status=status,
        diffraction_angle_reference_mrad=MICROPROBE_ANGLE_REFERENCE_MRAD,
        diffraction_alpha_max_mrad=maximum,
        diffraction_alpha_max_status=microprobe_angle_status(maximum),
    )
