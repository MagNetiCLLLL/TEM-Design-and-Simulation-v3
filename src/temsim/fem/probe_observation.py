"""Vacuum imaging diagnostics on the measured population, in physical coordinates."""

import numpy as np

from temsim.physics.fem_source_sampling import _weighted_quantile


def direct_spot(final_mm, hit, current_uA):
    """Open-beam spot size in the selected diffraction plane, before specimen scattering."""
    xy = np.asarray(final_mm)[hit, :2]*1.e3
    w = np.asarray(current_uA)[hit]
    if not len(w) or w.sum() <= 0.:
        return dict(status="UNRESOLVED", hits=len(w))
    w = w / w.sum()
    centre = w @ xy
    radius = np.linalg.norm(xy-centre, axis=1)
    return dict(status="MEASURED", hits=len(w), centre_um=centre.tolist(),
                d95_um=2*_weighted_quantile(radius, w, .95), rms_um=float(np.sqrt(w @ (radius**2))),
                scope="Direct beam only. Diffracted spots require an exposure.")


def vacuum_probe(states_mm, final_mm, hit, current_uA, validation):
    """Compare rays with the same IDs both before and after image projection.

    The measured signed A block includes image rotation. Its inverse maps the
    observed spot back into the object coordinates. This does not remove
    aberrations. The residual includes finite-angle, defocus and energy effects.
    """
    if validation.get("status") != "PASS":
        raise ValueError("Calibrate the projection before interpreting a vacuum spot")
    a = np.asarray(validation["xy_blocks"], dtype=float)[:2]
    if a.shape != (2, 2) or not np.isfinite(a).all() or np.linalg.cond(a) > 1.e6:
        raise ValueError("Invalid image magnification matrix")
    weights = np.asarray(current_uA)[hit]
    if not len(weights) or weights.sum() <= 0.:
        return dict(status="UNRESOLVED", hits=len(weights))
    if (weights < 0.).any() or not np.isfinite(weights).all():
        raise ValueError("Invalid landed current")
    weights = weights / weights.sum()
    specimen = np.asarray(states_mm)[hit, :2]
    screen = np.asarray(final_mm)[hit, :2]
    if not np.isfinite([specimen, screen]).all():
        raise ValueError("Missing position of recorded image ray")
    back = screen @ np.linalg.inv(a)

    def diameters(xy):
        radius = np.linalg.norm(xy-weights@xy, axis=1)
        return dict(d50=2*_weighted_quantile(radius, weights, .5),
                    d95=2*_weighted_quantile(radius, weights, .95),
                    rms_radius=float(np.sqrt(weights@(radius**2))))

    delta = (back-specimen)*1.e6
    return dict(status="MEASURED", hits=len(weights), receiver_um=diameters(screen*1.e3),
                common_object_nm=diameters(specimen*1.e6), back_projected_nm=diameters(back*1.e6),
                projection_rms_nm=float(np.sqrt(weights @ np.sum(delta*delta, axis=1))),
                scope="Vacuum, common hits, geometric image. RMS residual includes all downstream errors. "
                      "Tune illumination at the object plane and verify the image relay separately.")


def observation_summary(record):
    if record.get("status") != "MEASURED":
        return "No weighted vacuum image at the receiver."
    obj = record["common_object_nm"]
    spot = record["receiver_um"]
    back = record["back_projected_nm"]
    return (f"Vacuum D50 / D95 · object (common hits) {obj['d50']:.4g} / {obj['d95']:.4g} nm"
            f" · receiver {spot['d50']:.4g} / {spot['d95']:.4g} µm"
            f" · back-projected {back['d50']:.4g} / {back['d95']:.4g} nm"
            f" · projection RMS error {record['projection_rms_nm']:.4g} nm")
