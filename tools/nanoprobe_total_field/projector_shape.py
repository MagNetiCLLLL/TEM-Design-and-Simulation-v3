"""Measure the isolated effect of the compact pole profile at fixed linear drives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector import objective_current, trial_trace, verify_projector
from temsim.fem.projector_calibration import calibrate, transport
from temsim.fem.projector_field import projector_field
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_transport import ProjectorTransport
from temsim.fem.resources import limit_worker
from temsim.fem.tem_camera import bundled_illumination


def measure(z, b):
    """FWHM of the principal |Bz| lobe and the strength of its complete support."""
    y = abs(b)
    peak = int(np.argmax(y))
    half = y[peak]/2.
    left = np.flatnonzero(y[:peak] < half)[-1]
    right = peak + np.flatnonzero(y[peak:] < half)[0]
    zl = np.interp(half, y[[left, left+1]], z[[left, left+1]])
    zr = np.interp(half, y[[right, right-1]], z[[right, right-1]])
    return dict(fwhm_mm=float(zr-zl), peak_t=float(b[peak]), peak_z_mm=float(z[peak]),
                integral_t2_mm=float(trapezoid(y**2, z)))


def compare(profile, geometry, ol, energy, pitch):
    installed, compact = [projector_field(profile, geometry.detector_z_mm, pitch_mm=pitch, compact=flag)
                          for flag in (False, True)]
    np.testing.assert_array_equal(installed.bz_t_per_a_r[:, :, 0], compact.bz_t_per_a_r[:, :, 0])
    fit = dict(mode="imaging", energy_ev=energy, objective_a=ol, target=400000.)
    ref = calibrate(installed, geometry, **fit)
    same = transport(compact, geometry, ref.currents_a, energy_ev=energy)
    tuned = calibrate(compact, geometry, **fit)
    z = installed.z_mm
    arrays = {"z_mm": z}
    results = {}
    for key, f, solution in (("installed", installed, ref), ("fixed_input", compact, same),
                             ("recalibrated", compact, tuned)):
        drives = solution.currents_a
        field = f.bz_t_per_a * [drives[k] for k in f.names]
        arrays[key] = field[:, 1:]
        item = dict(transfer=solution.report(), lenses={k:measure(z, field[:, i])
                    for i, k in enumerate(f.names) if i})
        if key != "installed":
            item["coil_currents_a"] = {k:drives[k]*f.meta["coil_a_per_input_a"][k] for k in f.names}
        if key != "fixed_input":
            tracer = ProjectorTransport(f, geometry, drives, subdivide=2)
            item["pencil_test"] = verify_projector(tracer, solution)
        else:
            item["scope"] = "Unretuned diagnostic at the installed input drives. No focus constraint."
        results[key] = item
    errors = {k:abs(results["fixed_input"]["lenses"][k]["integral_t2_mm"] /
                    results["installed"]["lenses"][k]["integral_t2_mm"]-1) for k in installed.names[1:]}
    if max(errors.values()) > 1.e-11:
        raise ValueError("The isolated field strengths differ")
    results.update(geometry=geometry.summary(), compact_field=compact.meta, relative_errors=errors,
                   nominal_pitch_mm=pitch, installed_mesh=installed.meta["mesh"])
    return results, arrays


def plot(folder, results, arrays):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11.4, 6.5))
    fig.subplots_adjust(left=.085, bottom=.11, right=.98, top=.77, hspace=.52, wspace=.19)
    ink = "#122940"
    fig.text(.055, .929, "Projector field shape at fixed input", fontsize=19, weight="bold", color=ink)
    fig.text(.055, .874, "300 kV    /    Linear iron    /    Same integrated Bz² for each lens    /    Before refocusing",
             fontsize=11, color="#435d75")
    z = arrays["z_mm"]
    axes = fig.subplots(2, 2)
    for i, (name, ax) in enumerate(zip(results["installed"]["lenses"], axes.flat)):
        ref, trial = [results[k]["lenses"][name] for k in ("installed", "fixed_input")]
        centre = sum(results["compact_field"]["windows_mm"][name])/2
        for key, label, colour, style in [("installed","Installed","#516f8e","--"),
                                           ("fixed_input","Compact","#087c74","-")]:
            ax.plot(z-centre, arrays[key][:, i], lw=2.1, color=colour, ls=style, label=label)
        ax.set_xlim(-62,62)
        ax.set_ylim(bottom=0.)
        ax.grid(axis="y", alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#bac7d3")
        ax.tick_params(labelsize=9, colors="#435d75")
        if i >= 2:
            ax.set_xlabel("Distance from gap centre (mm)", color=ink)
        if i%2 == 0:
            ax.set_ylabel("Axial field (T)", color=ink)
        ax.set_title(f"{name}     FWHM   {ref['fwhm_mm']:.2f}  →  {trial['fwhm_mm']:.2f} mm",
                     color=ink, fontsize=11.5, weight="bold", loc="left", pad=9)
    axes[0,1].legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(folder/"shape.png", dpi=165)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pitch-mm", type=float, default=.5)
    args = parser.parse_args()
    limit_worker()
    args.output.mkdir(exist_ok=False, parents=True)
    p = load_profile(default_fem_profile())
    report, _ = trial_trace(bundled_illumination(), p)
    g = projector_geometry(p, "camera", objective_um=30.)
    energy = load_profile(input_file(p, "electrodes"))["request"]["high_tension_v"]
    results, arrays = compare(p, g, objective_current(p, report), energy, args.pitch_mm)
    results["incident_sha256"] = report["field_sha256"]
    (args.output/"shape.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf8")
    np.savez_compressed(args.output/"shape.npz", **arrays, lenses=list(results["installed"]["lenses"]))
    plot(args.output, results, arrays)
    print("Largest relative strength mismatch", max(results["relative_errors"].values()))
    for key in ("installed", "fixed_input", "recalibrated"):
        t = results[key]["transfer"]
        print(key, "A", t["a"], "B (mm)", t["b_mm"])


if __name__ == "__main__":
    main()
