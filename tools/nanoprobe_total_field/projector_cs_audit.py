"""Paired transport from a fresh Normal B launch, with fixed corrector excitations.

Evaluate the 30 mrad object displacement at design energy and with the
measured energy distribution. Compare v1, trim alone and the complete map.
Numerical convergence is tested without refitting the nonlinear strengths.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import normal_default, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.resources import limit_worker

if __package__:
    from .normal_projection_audit import MODES, angular_error, measure
else:
    from normal_projection_audit import MODES, angular_error, measure


def energy_quadrature(rays, n=64):
    """Sort actual arrivals by energy and retain the full current of each bin."""
    energy, w = rays["energy_eV"], rays["current_uA"]
    order = np.argsort(energy)
    parts = np.array_split(order, min(n, len(order)))
    masses = np.array([w[p].sum() for p in parts])
    centres = np.array([np.average(energy[p], weights=w[p]) for p in parts])
    return centres, masses/masses.sum()


def radial(tracer, cal, u, energy):
    initial = np.zeros((len(u), 4))
    initial[:, 2] = u
    rays = tracer.trace(initial, energy, canonical=True, keep=0)
    if not rays.hit.all():
        raise ValueError("A validation ray was rejected")
    return angular_error(cal, u, rays.final_mm)


def inspect_imaging(tracer, cal, energies):
    """Measure a fixed angular pencil at all energies without refocusing."""
    group, mass = energies
    test = np.sin(.030)
    values = radial(tracer, cal, np.full_like(group, test), group)
    norm = abs(values)
    order = np.argsort(norm)
    q = np.searchsorted(np.cumsum(mass[order]), [.50, .95])
    u = np.arange(1, 361)*.0001
    error = radial(tracer, cal, u, cal["energy_ev"])
    # Include the linear term so residual defocus is not folded into Cs.
    basis = (u[:, None]/.036)**np.array([1, 3, 5, 7])
    fit = np.linalg.lstsq(basis, error.real, rcond=None)[0]
    coefficients = fit*1.e-6/.036**np.array([1, 3, 5, 7])
    return dict(energy_30_rms_nm=float(np.sqrt(mass @ norm**2)),
                energy_30_median_nm=float(norm[order[q[0]]]), energy_30_p95_nm=float(norm[order[q[1]]]),
                energy_30_nm=norm.tolist(), radial_fit_mm=dict(zip(("C1", "C3", "C5", "C7"),
                                                                     coefficients.tolist())),
                residual_rms_nm=float(np.mean((basis @ fit-error.real)**2)**.5),
                max_through_36_nm=float(abs(error).max()))


def sensitivity(tracer, cal):
    """Pencil displacement for fractional changes of the installed strengths."""
    reference, *strengths = tracer.excitation
    assert reference > 0.
    scan = []
    try:
        for factor in (.99, .999, 1., 1.001, 1.01):
            tracer.set_corrector(cal["energy_ev"], np.array(strengths)*factor)
            vector = radial(tracer, cal, np.array([np.sin(.030)]), cal["energy_ev"])
            scan.append(dict(factor=factor, error_nm=float(abs(vector[0]))))
    finally:
        tracer.set_corrector(cal["energy_ev"], strengths)
    return scan


def inspect_mesh(profile, report, energies, pitch, step, curves):
    checks = {}
    for mode, detector, target in MODES:
        blocks = checks[mode+"_"+detector] = {}
        for tag in ("previous", "corrected"):
            tr, record = pj.solve_projector(profile, report, mode, detector, target=target,
                previous=tag=="previous", equivalent=tag=="corrected", pitch_mm=pitch, step_mm=step,
                experimental_mesh=pitch != .5)
            cal = record["calibration"]
            if (cal["branch"] != ("normal-b-projection-v1" if tag=="previous" else "normal-b-projection-v2")
                    or cal["currents_a"]["OL"] != pj.objective_current(profile, report)
                    or (mode=="imaging" and len(cal["intermediate_planes"]["images"]) != 4)):
                raise ValueError("Unmatched post-objective trial")
            data = blocks[tag] = measure(tr, record, save_curve=curves)
            if mode == "imaging":
                data.update(inspect_imaging(tr, cal, energies))
                if tag == "corrected":
                    data["excitation_scan"] = sensitivity(tr, cal)
                    tr.set_corrector(cal["energy_ev"], [0., 0., 0.])
                    uncorrected = dict(cal)
                    uncorrected["cs_corrector"] = dict(cal["cs_corrector"], strengths=[0., 0., 0.])
                    off = blocks["trim_only"] = measure(tr, dict(record, calibration=uncorrected),
                                                        save_curve=curves)
                    off.update(inspect_imaging(tr, cal, energies))
            print(pitch, step, mode, detector, tag, data["metric"], data["physical_30"], flush=True)
            del tr
    return dict(pitch_mm=pitch, step_mm=step, checks=checks)


def plot(checks, output):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 7), layout="constrained")
    ax = fig.subplots(2, 2).ravel()
    fig.suptitle("Normal B   /   Post-objective correction at 300 kV", fontsize=16, weight="bold")
    im = checks["imaging_camera"]
    labels = dict(previous="Previous relay", trim_only="Field trim only", corrected="Trim + multipole map")
    colors = dict(previous="#586576", trim_only="#cc720c", corrected="#007978")
    for tag, row in im.items():
        curve = row["curve"]
        ax[0].plot(curve["canonical_mrad"], curve["error"], color=colors[tag], lw=2, label=labels[tag])
    ax[0].set(yscale="log", ylabel="Object displacement (nm)", xlabel="Normalized transverse momentum × 1000")
    ax[0].legend(frameon=False)
    ax[0].set_title("Single-energy imaging through the cone", loc="left")
    scan = im["corrected"]["excitation_scan"]
    ax[1].plot([100*(p["factor"]-1.) for p in scan], [1000*p["error_nm"] for p in scan],
               color=colors["corrected"], lw=2, marker="o")
    ax[1].set(xlabel="Change in all map strengths (%)", ylabel="Object displacement (pm)")
    ax[1].set_title("Corrector sensitivity at 30 mrad", loc="left")
    for i, part in enumerate(("camera", "flu_screen"), start=2):
        for tag, row in checks["diffraction_"+part].items():
            curve = row["curve"]
            ax[i].plot(curve["canonical_mrad"][:300], curve["error"][:300], color=colors[tag],
                       lw=2, label="Previous" if tag=="previous" else "Retuned")
        ax[i].set(xlabel="Normalized transverse momentum × 1000", ylabel="Position error (µm)")
        ax[i].set_title("Diffraction at 50 mm   /   "+("Camera" if i==2 else "Fluorescent screen"), loc="left")
        ax[i].legend(frameon=False)
    for p in ax:
        p.grid(alpha=.22)
    fig.savefig(output, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    report, rays = pj.trial_trace(args.illumination, profile)
    if (not normal_default.matches_relay(report, profile)
            or report["illumination"]["geometry"] != normal_default.DUAL_GAP):
        raise ValueError("Expected the matching Normal B launch")
    args.output.mkdir(parents=True, exist_ok=False)
    energies = energy_quadrature(rays)
    rows = [inspect_mesh(profile, report, energies, pitch, step, pitch == .5 and step == .05)
            for pitch in (.5, .375) for step in (.05, .025)]
    data = dict(schema="normal-b-cs-audit-v1", field_sha256=report["field_sha256"],
                landings_sha256=report["landings_sha256"], energy_ev=energies[0].tolist(),
                weights=energies[1].tolist(), meshes=rows, scope="Paired meshes with conjugacy restored. "
                "The corrector stays fixed across meshes and energies. Physical 30 uses sin(0.030). "
                "Canonical 30 uses u=0.030. Cone maxima refer to the canonical grid. The energy "
                "check assigns the same physical angle to all groups. It is a pencil comparison.")
    (args.output/"audit.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    plot(rows[0]["checks"], args.output/"angles.png")


if __name__ == "__main__":
    main()
