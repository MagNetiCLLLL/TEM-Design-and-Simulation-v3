"""Trace the paraxial angular response and integrate the round-lens C3 functional.

Compare two independent Ideal Coil imaging requests with identical mechanics.
The field calculation is independent of the nonlinear ray fit in coil_spherical.
No finite-element inputs or instrument drives are changed here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.interpolate import CubicSpline

from temsim import input_io
from temsim.coil_projector import OBJECTIVE
from temsim.editor_batch_gun import digest, restore_job
from tools.nanoprobe_total_field.coil_gradient_audit import KEYS, signed_fields
from tools.nanoprobe_total_field.diagnose_coil_waists import larmor_factor


def spherical_integral(z, k):
    """Return the signed angular response, radial slope and cumulative C3 in mm.

    For zero canonical angular momentum, the fourth-order term of the
    normalized axial Hamiltonian is ((p_r²+k²r²)² - k k'' r⁴)/8. Evaluate
    four times this term on the paraxial unit-slope solution. Only the full
    integral at a conjugate represents an object-referred coefficient.
    """
    z = np.asarray(z, float)
    k = np.asarray(k, float)
    if (z.ndim != 1 or k.shape != z.shape or len(z) < 5
            or not np.isfinite([z, k]).all() or np.any(np.diff(z) <= 0.)):
        raise ValueError("Expected resolved finite axial coordinates and field")
    rate = CubicSpline(z, k)

    def rhs(at, ray):
        return ray[1], -float(rate(at))**2*ray[0]

    sol = solve_ivp(rhs, (z[0], z[-1]), (0., 1.), method="DOP853",
                    t_eval=z, rtol=2.e-12, atol=1.e-13, max_step=1.)
    if not sol.success:
        raise RuntimeError(sol.message)
    r, slope = sol.y
    density = .5*((slope**2+(k*r)**2)**2 - k*rate(z, 2)*r**4)
    return r, slope, cumulative_simpson(density, x=z, initial=0.)


def profile(request_file):
    request = json.loads(request_file.read_bytes())
    context = request["context"]
    if (context["method"] != "coil" or context["mode"] != "imaging"
            or request["step_mm"] != .05):
        raise ValueError("Expected Ideal Coil imaging at 0.05 mm")
    state = restore_job(request)
    start, stop = state.sample.z_mm, state.camera.z_mm
    if (state.ac_deflector.scan_enabled or state.descan_deflector.scan_enabled
            or not state.camera.inserted or not np.isclose(start, 1599.2)
            or not np.isclose(stop, 2986.65) or state.beam_voltage_kv != 300.):
        raise ValueError("Use a stationary 300 kV camera calibration")
    n = round((stop-start)/.05)
    # Include both objective packs. Use the original winding quadrature.
    z = start+np.arange(-5000, n+1)*.05
    with input_io.input_scope(state, inherit=False):
        b, info = signed_fields(state, z)
    ol = b[KEYS.index(OBJECTIVE), 0]
    symmetry = np.max(abs(ol[:5000]-ol[10000:5000:-1]))
    if symmetry > 1.e-9:
        raise ValueError("Objective field is not mirrored about the specimen")
    total = b[:, 0].sum(axis=0)
    post = z[5000:]
    r, slope, cs = spherical_integral(post, total[5000:]*larmor_factor(state.beam_voltage_kv))
    if abs(r[-1]) > .002:
        raise ValueError("Camera is too far from the paraxial conjugate for the C3 integral")
    info.update(request_sha256=digest(request_file), illumination=context["illumination"],
                objective_mirror_max_delta_t=float(symmetry),
                specimen_objective_t=float(ol[5000]), specimen_total_t=float(total[5000]),
                peak_objective_t=float(np.max(abs(ol))), camera_angular_response_mm=float(r[-1]),
                camera_slope=float(slope[-1]), integral_c3_mm=float(cs[-1]),
                cumulative_mm={str(x): float(np.interp(x, post, cs))
                               for x in (1700., 1814.4, 1900., 2100., 2400., 2986.65)})
    return info, (z, ol, total, post, r, cs)


def plot(path, records):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 7.1), dpi=150)
    fig.subplots_adjust(left=.085, right=.972, top=.825, bottom=.095, wspace=.23, hspace=.35)
    a, b, c, d = fig.subplots(2, 2).flat
    ink = "#172f49"
    fig.text(.045, .93, "Objective field and spherical aberration", color=ink, fontsize=19, weight="bold")
    upper = max(records, key=lambda label: records[label][0]["integral_c3_mm"])
    for (label, (info, data)), color in zip(records.items(), ("#b15c1a", "#007a79"), strict=True):
        z, ol, total, post, r, cs = data
        a.plot(z, ol, color=color, lw=2, label=label)
        b.plot(z, total, color=color, lw=1.7)
        c.plot(post, r, color=color, lw=1.8)
        d.plot(post, cs, color=color, lw=1.8)
        d.annotate(f"{info['integral_c3_mm']:.2f} mm", xy=(2850., cs[-1]),
                   xytext=(0., 6. if label == upper else -6.), textcoords="offset points",
                   va="bottom" if label == upper else "top", ha="right", color=color, weight="bold")
    fig.legend(*a.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.075, .915),
               ncol=2, frameon=False, handlelength=3)
    for ax, title, units, limits in (
            (a, "Mirrored objective windings", "Axial field (T)", (1350., 1850.)),
            (b, "All round windings", "Axial field (T)", (1350., 2650.)),
            (c, "Response to unit specimen slope", "Angular transfer (mm)", (1599.2, 2550.)),
            (d, "Cumulative spherical integral", "Contribution (mm)", (1599.2, 2986.65))):
        ax.set_xlim(*limits)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=ink)
        ax.set_ylabel(units, color=ink)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#d9e3e9", lw=.7)
        ax.axhline(0., color=ink, lw=.6)
        ax.margins(y=.13)
        if ax in (a, b):
            ax.axvline(1599.2, ls="--", color=ink, lw=.8)
        else:
            ax.set_xlabel("Distance from emitting tip (mm)", color=ink)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-request", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    old, new = profile(args.baseline_request), profile(args.request)
    if old[0]["illumination"] != new[0]["illumination"]:
        raise ValueError("Select the same incident mode")
    for key in KEYS:
        for prop in ("turns", "geometry_sha256"):
            if old[0]["windings"][key][prop] != new[0]["windings"][key][prop]:
                raise ValueError(f"{key} changed {prop}")
    if args.plot:
        plot(args.plot, {"Previous calibration": old, "Current calibration": new})
    report = dict(baseline=old[0], active=new[0])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("C3 integrals (mm)", old[0]["integral_c3_mm"], new[0]["integral_c3_mm"])


if __name__ == "__main__":
    main()
