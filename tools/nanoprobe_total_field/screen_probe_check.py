"""Vacuum probe imaging with the installed Normal B projector.

Compare inserting the phosphor under camera drives with an independent
fluorescent-plane calibration. No field, mesh or illumination changes are
made for this diagnostic. Angles use object-space sine coordinates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import illumination_mesh, normal_default, projector as pj, projector_mesh
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker


def near_axis(tracer, energy):
    """Measure A and B with symmetric Cartesian pencils. Matrices act on row vectors."""
    h = 1.e-8
    pair = np.vstack((np.eye(4), -np.eye(4))) * h
    result = tracer.trace(pair, energy, canonical=True, keep=0)
    if not np.all(result.hit):
        raise ValueError("Reference pencil did not reach receiver")
    matrix = (result.final_mm[:4] - result.final_mm[4:]) / (2*h)
    return matrix[:2], matrix[2:]


def pupil(tracer, energy):
    """Separate the linear angle term, cubic radial term and higher-order residual."""
    a, b = near_axis(tracer, energy)
    inv = np.linalg.inv(a)
    angles = np.array([2., 3., 4., 5., 6., 7., 8., 9., 10., 12., 15., 20., 25., 30.])
    sine = np.sin(angles * .001)
    phi = np.arange(24) * (np.pi/12.)
    directions = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    momentum = sine[:, None, None] * directions[None]
    states = np.zeros((len(angles)*len(phi), 4))
    states[:, 2:] = momentum.reshape(-1, 2)
    out = tracer.trace(states, energy, canonical=True, keep=0)
    if not np.all(out.hit):
        raise ValueError("Calibration pupil clipped before receiver")
    mapped_nm = out.final_mm.reshape(momentum.shape) @ inv * 1.e6
    linear_nm = momentum @ b @ inv * 1.e6
    nonlinear_nm = mapped_nm - linear_nm
    radial_nm = np.sum(nonlinear_nm * directions, axis=-1).mean(axis=1)

    def cubic(limit):
        # Estimate the limit of mean radial displacement / sin(alpha)^3.
        # Fit two additional powers on a small interval to avoid letting
        # the outer pupil alias fifth and seventh order into the cubic term.
        s = sine[:limit]
        x = (s / s[-1])**2
        coeff = np.polynomial.polynomial.polyfit(x, radial_nm[:limit]/(s**3*1.e6), 2)
        return float(coeff[0])

    def rms(x):
        return float(np.sqrt(np.mean(np.sum(x**2, axis=1))))

    cs = cubic(9)
    edge = cs * sine[-1]**3 * 1.e6
    return inv, dict(
        reference_eV=energy, magnification_singular_values=np.linalg.svd(a, compute_uv=False).tolist(),
        a_xy=a.tolist(), b_xy_mm=b.tolist(), b_norm_mm=float(np.linalg.norm(b, 2)),
        signed_radial_cubic_mm=cs, signed_radial_cubic_inner_fit_mm=cubic(6),
        radial_cubic_extrapolated_to_30_mrad_nm=float(edge),
        measured_30_mrad_nm=dict(total_rms=rms(mapped_nm[-1]), linear_rms=rms(linear_nm[-1]),
                                 nonlinear_rms=rms(nonlinear_nm[-1]),
                                 mean_radial_nonlinear=float(radial_nm[-1]),
                                 after_ideal_cubic_subtraction_rms=rms(nonlinear_nm[-1] - edge*directions)))


def spot(xy, current):
    """Current-weighted geometric diameters, centred on the transmitted beam."""
    weights = current / current.sum()
    radius = np.linalg.norm(xy - weights @ xy, axis=1)
    order = np.argsort(radius)
    quantiles = np.searchsorted(np.cumsum(weights[order]), [.5, .95])
    d50, d95 = 2. * radius[order[quantiles]]
    return dict(d50=float(d50), d95=float(d95), rms_radius=float(np.sqrt(weights @ radius**2)))


def measure(tracer, rays, energy):
    inv, data = pupil(tracer, energy)
    initial = rays["end"].copy()
    initial[:, :2] *= 1000.
    result = tracer.trace(initial, rays["energy_eV"], keep=0)
    hit = result.hit
    if not hit.any():
        raise ValueError("No detector arrivals")
    current = rays["current_uA"][hit]
    source_nm = initial[hit, :2]*1.e6
    receiver = result.final_mm[hit]
    mapped_nm = receiver @ inv * 1.e6
    err_nm = mapped_nm - source_nm
    data.update(receiver=tracer.geometry.detector, z_mm=tracer.geometry.detector_z_mm,
                hits=int(hit.sum()), current_pA=float(current.sum()*1.e6),
                object_nm=spot(source_nm, current), receiver_um=spot(receiver*1.e3, current),
                inferred_object_nm=spot(mapped_nm, current),
                rms_mapping_error_nm=float(np.sqrt(np.average(
                    np.sum(err_nm**2, axis=1), weights=current))))
    data["cubic_focus_test"] = cubic_bias(source_nm, mapped_nm, initial[hit, 2:], current)
    return data


def cubic_bias(object_xy_nm, mapped_xy_nm, slopes, current):
    """Illustrate tuning bias with a virtual radial cubic displacement at the object.

    This derivative assumes a fixed angular distribution and first-order image
    gain for the small virtual displacement. It is a diagnostic, not a fitted
    winding current or an assertion that a real corrector is purely cubic.
    """
    w = current / current.sum()
    s = slopes / np.sqrt(1. + np.sum(slopes**2, axis=1, keepdims=True)) / np.sin(.03)
    cubic = s*np.sum(s**2, axis=1, keepdims=True)
    cubic -= w @ cubic
    d = w @ np.sum(cubic**2, axis=1)
    if d <= 0.:
        raise ValueError("No angular leverage for a cubic correction test")

    def best(xy):
        return -float(w @ np.sum(cubic*(xy - w @ xy), axis=1) / d)

    c_obj, c_scr = best(object_xy_nm), best(mapped_xy_nm)
    return dict(object_optimum_nm_at_30mrad=c_obj, apparent_optimum_nm_at_30mrad=c_scr,
                bias_nm_at_30mrad=c_scr - c_obj,
                object_rms_at_object_optimum_nm=spot(object_xy_nm + c_obj*cubic, current)["rms_radius"],
                object_rms_at_apparent_optimum_nm=spot(object_xy_nm + c_scr*cubic, current)["rms_radius"])


def compare(beam, target):
    """Use only newly validated input rays and the currently installed FEM meshes."""
    from temsim.fem import image_column
    profile = load_profile(default_fem_profile())
    lock = illumination_mesh.verify_inputs(profile)
    source, rays = pj.trial_trace(beam, profile)
    if (source["illumination"].get("mesh_lock") != lock
            or source["illumination"].get("mode") != normal_default.MODE):
        raise ValueError("Expected the installed Normal B illumination mesh")
    normal_default.verify(beam, profile, dual_gap=True, emitted=source["emitted"],
                          seed=source["illumination"]["seed"], mg_feg=True)
    camera, ref = pj.solve_projector(profile, source, "imaging", "camera", target=100000.)
    screen, actual = pj.solve_projector(profile, source, "imaging", "flu_screen", target=target)
    for frame in (ref, actual):
        projector_mesh.verify_receipt(frame)
    setting = ref["calibration"]
    energy = setting["energy_ev"]
    if actual["calibration"]["energy_ev"] != energy:
        raise ValueError("Use the same reference energy on both planes")

    # Physically insert the screen under the original camera drive settings.
    # Re-evaluate the field up to the screen face including all physical stops.
    ol = setting["currents_a"]["OL"]
    _, row = pj._normal_settings(profile, source, "imaging", "camera", 100000., ol,
                                   setting["high_tension_V"])
    field, insert = image_column.assemble(profile, screen.geometry, ol, row)
    if (insert != setting["image_corrector"] or field.meta["mesh"] != ref["field"]["mesh"]
            or insert["joint_sha256"] != ref["field"]["transfer_fem"]["bore_sha256"]):
        raise ValueError("Unmatched screen and camera fields")
    inserted = pj.ProjectorTransport(field, screen.geometry, setting["currents_a"], subdivide=2)
    return dict(emitted=source["emitted"], seed=source["illumination"]["seed"],
                object_arrivals=source["sample"], nominal_energy_eV=energy,
                scope="Normal B regulated Cold FEG. Paired geometric vacuum trajectories. "
                      "Ideal screen interception, without phosphor or display blur. "
                      "The cubic test is a virtual fixed-angle perturbation only.",
                illumination_mesh=lock, round_mesh=ref["field"]["mesh"],
                insert_mesh=ref["field"]["transfer_fem"]["mesh"],
                camera_drives_A=setting["currents_a"],
                screen_drives_A=actual["calibration"]["currents_a"],
                screen_camera_drives=measure(inserted, rays, energy),
                camera=measure(camera, rays, energy),
                calibrated_screen=measure(screen, rays, energy),
                calibrated_screen_mono=measure(screen, dict(rays, energy_eV=energy), energy))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", type=float, default=50000.)
    args = parser.parse_args()
    limit_worker()
    args.output.mkdir(parents=True, exist_ok=False)
    from tools.nanoprobe_total_field.illumination import run_dual_gap
    beam = args.output / "illumination"
    run_dual_gap(beam, default_fem_profile(), count=4096, seed=23767, mg_feg=True)
    record = compare(beam, args.target)
    (args.output / "probe.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n",
                                            encoding="utf8", newline="\n")
