"""Paired projector checks for a single Normal B specimen population.

Use independent nonlinear laboratory-frame pencils at fixed design energy.
Each comparison holds the incident field and physical apertures unchanged.
A geometry change or a different receiver requires a new calibration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import objective_current, solve_projector, trial_trace
from temsim.fem.resources import limit_worker

if __package__:
    from .projector_planes import trace_pencils
else:
    from projector_planes import trace_pencils


MODES = (("imaging", "camera", 100000.), ("diffraction", "camera", 50.),
         ("diffraction", "flu_screen", 50.))


def angular_error(cal, u, xy_mm):
    """Camera position error in the co-rotating frame, preserving parity."""
    point = (xy_mm[..., 0]+1j*xy_mm[..., 1])*np.exp(-1j*cal["rotation_rad"])
    if cal["mode"] == "imaging":
        return point*1.e6/cal["a"]
    return (point*np.sign(cal["b_mm"])-cal["target"]*u)*1000.


def measure(tracer, result, *, save_curve):
    cal = result["calibration"]
    img = cal["mode"] == "imaging"
    # Retain the former comparison at u=.030 and also trace the literal
    # 30 mrad ray. At the specimen centre u = sin(theta) for either azimuth.
    u = np.arange(1, 301 if img else 1001)*.0001
    samples = np.r_[u, np.sin(.030)]
    states = np.zeros((len(samples), 4))
    states[:, 2] = samples
    rays = tracer.trace(states, cal["energy_ev"], canonical=True, keep=0)
    if not rays.hit.all():
        raise ValueError("An open-beam test pencil failed to reach the requested receiver")
    error = angular_error(cal, samples, rays.final_mm)
    absolute = np.abs(error)
    peak = np.argmax(absolute[:300])
    reference = trace_pencils(tracer, cal)
    key = "object_error_nm" if img else "detector_error_um"
    data = dict(calibration=cal, pencils=reference, lab_validation=result["validation"],
                metric=key, canonical_30=float(absolute[299]), physical_30=float(absolute[-1]),
                physical_30_hit_mm=rays.final_mm[-1].tolist(),
                max_through_30=float(absolute[peak]), max_at_canonical_mrad=float(u[peak]*1000.),
                lens_centres_mm=result["field"]["peak_z_mm"])
    if not img:
        data["max_through_100"] = float(absolute[:-1].max())
        data["radial_30_um"] = float(1000.*(np.linalg.norm(rays.final_mm[299])-1.5))
        data["monotone_radius"] = bool(np.all(np.diff(np.linalg.norm(rays.final_mm[:-1], axis=1)) > 0.))
    if save_curve:
        data["curve"] = dict(canonical_mrad=(u*1000.).tolist(), error=absolute[:-1].tolist())
    return data


def first_image(tracer, cal):
    """Isolate the fixed objective by observing the first specimen image in air."""
    first = cal["intermediate_planes"]["images"][0]
    z0 = first["z_mm"]
    states = np.array([[0., 0., .03, 0.], [0., 0., -.03, 0.]])
    rays = tracer.trace(states, cal["energy_ev"], canonical=True, keep=2)
    idx = np.searchsorted(rays.z_mm, z0)
    if not 0 < idx < len(rays.z_mm):
        raise ValueError("First image is outside the observed path")
    pair = rays.xy_mm[0]-rays.xy_mm[1]
    xy = np.array([np.interp(z0, rays.z_mm, component) for component in pair.T])/2.
    return dict(z_mm=z0, magnification=abs(first["a"]),
                equivalent_object_radius_nm=float(np.linalg.norm(xy)*1.e6/abs(first["a"])))


def audit(profile, report, step, pitch, save_curve):
    ol = objective_current(profile, report)
    checks = {}
    for mode, detector, target in MODES:
        name = mode+"_"+detector
        checks[name] = pair = {}
        for tag in ("before", "after"):
            tracer, receipt = solve_projector(profile, report, mode, detector, target=target,
                                               step_mm=step, pitch_mm=pitch, baseline=tag=="before",
                                               previous=tag=="after", experimental_mesh=pitch != .5)
            cal = receipt["calibration"]
            if (cal["currents_a"]["OL"] != ol or cal["target"] != target
                    or (cal.get("branch") == "normal-b-projection-v1") != (tag == "after")):
                raise ValueError("Unmatched projection settings")
            data = measure(tracer, receipt, save_curve=save_curve)
            if mode == "imaging":
                data["first_image"] = first_image(tracer, cal)
            pair[tag] = data
            print(step, pitch, name, tag, data["metric"], data["canonical_30"], flush=True)
            del tracer
    return dict(step_mm=step, pitch_mm=pitch, checks=checks)


def plot(checks, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 7), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    fig.suptitle("Normal B   /   Projector error at 300 kV", fontsize=16, weight="bold")
    for i, (name, title, unit) in enumerate((
            ("imaging_camera", "Imaging camera   ·   100,000×", "Object displacement (nm)"),
            ("imaging_camera", "Change at the specimen", "Retuned minus initial (pm)"),
            ("diffraction_camera", "Diffraction camera   ·   50 mm", "Position error (µm)"),
            ("diffraction_flu_screen", "Fluorescent screen   ·   50 mm", "Position error (µm)"))):
        ax = axes[i]
        pair = checks[name]
        x = np.array(pair["before"]["curve"]["canonical_mrad"][:300])
        a, b = [np.array(pair[k]["curve"]["error"][:300]) for k in ("before", "after")]
        ax.set_title(title, loc="left", fontsize=12)
        if i == 1:
            ax.plot(x, (b-a)*1000., color="#7440a1", lw=2.)
            ax.axhline(0., lw=.7, color="#64748b")
        else:
            ax.plot(x, a, color="#64748b", lw=3., label="Initial")
            ax.plot(x, b, color="#007b72", lw=1.8, label="Retuned", ls="--" if not i else "-")
            ax.legend(frameon=False)
        ax.set(xlabel="Normalized transverse momentum (mrad)", ylabel=unit, xlim=(0., 30.))
        ax.grid(alpha=.22)
    fig.savefig(path, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the paired audit")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    report, _ = trial_trace(args.illumination, profile)
    if not normal_default.matches_relay(report, profile) or report["illumination"]["geometry"] != "split_return":
        raise ValueError("Replay Normal B before auditing its projection")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [audit(profile, report, step, pitch, step == .05 and pitch == .5)
            for pitch in (.5, .375) for step in (.05, .025)]
    data = dict(schema="normal-b-projector-audit-v1", field_sha256=report["field_sha256"],
                landings_sha256=report["landings_sha256"], sample_pA=report["sample_nA"]*1000.,
                scope="Fixed incident illumination and OL. At each mesh the initial paraxial search "
                      "and the selected branch are calibrated separately. Diffraction error is the "
                      "vector displacement from the paraxial mapping. No extra stops on these pencils.",
                meshes=rows)
    (args.output/"audit.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    plot(rows[0]["checks"], args.output/"angles.png")


if __name__ == "__main__":
    main()
