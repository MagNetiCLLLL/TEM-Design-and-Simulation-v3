"""Measure the fixed, registered Si [110] pair in integer TEM camera exposures.

The five real-space regions are fixed by the CIF before inspecting any intensity.
The independent vacuum exposure controls for the stationary convergent probe.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import binomtest, fisher_exact, norm

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.tem_camera import digest, load_camera
from temsim.fem.tem_exit import silicon_110_unit
if __package__:
    from .projector_cs_vacuum import verify_reference
else:
    from projector_cs_vacuum import verify_reference


# Two-sided five-sigma tail probability for each pre-specified comparison.
# A resolved pair requires all four contrasts and the corresponding vacuum
# controls in the same direction. No scan for the best position or polarity.
TAIL = float(2*norm.sf(5.))
HALF_PM = 25.


def counts(si, vacuum, mask):
    """Every native pixel whose centre is in the region has exactly one vote."""
    n = int(np.count_nonzero(mask))
    a = int(si[mask].sum())
    if vacuum is None:
        return dict(pixels=n, si=a, si_per_pixel=a/n if n else None)
    b = int(vacuum[mask].sum())
    return dict(pixels=n, si=a, vacuum=b, si_per_pixel=a/n if n else None,
                vacuum_per_pixel=b/n if n else None, ratio=a/b if b else None,
                excess_z=float((a-b)/np.sqrt(a+b)) if a+b else None)


def profile(si, vacuum, xy, half_width, interval, limit):
    """Project centres onto [001] and return integer strip sums, without resampling."""
    inside = (abs(xy.imag) < half_width) & (abs(xy.real) <= limit)
    x, a = xy.real[inside], si[inside]
    b = vacuum[inside] if vacuum is not None else None
    bins = np.floor(x/interval).astype(int)
    rows = []
    for j in np.unique(bins):
        take = bins == j
        rows.append(dict(position=float(x[take].mean()), **counts(a, b, take)))
    return rows


def _compare(site, other, si, ref):
    """Exact tests for the same Si rate and for the same Si-to-vacuum ratio."""
    a, b = si["si"], ref["si"]
    p = si["pixels"]/(si["pixels"]+ref["pixels"])
    raw = binomtest(a, a+b, p).pvalue if a+b else 1.
    raw_var = a/si["pixels"]**2+b/ref["pixels"]**2
    result = dict(site=site, compared_with=other,
                  raw_z=float((a/si["pixels"]-b/ref["pixels"])/np.sqrt(raw_var)) if raw_var else None,
                  raw_sign=int(np.sign(a*ref["pixels"]-b*si["pixels"])), raw_p=float(raw))
    if "vacuum" not in si:
        return result
    c, d = si["vacuum"], ref["vacuum"]
    control = fisher_exact([[a, b], [c, d]]).pvalue
    ratio_var = 1/a+1/b+1/c+1/d if min(a, b, c, d) > 0 else None
    return dict(result, log_ratio_z=float(np.log(a*d/(b*c))/np.sqrt(ratio_var)) if ratio_var else None,
                ratio_sign=int(np.sign(a*d-b*c)),
                ratio_p=float(control))


def _outcome(comparisons, key):
    for sign, label in ((1, "bright"), (-1, "dark")):
        if all(r[key+"_sign"] == sign and r[key+"_p"] <= TAIL for r in comparisons):
            return label
    return "none"


def imaging(si, vacuum, meta):
    """Inverse-map native pixel centres through signed A and the Larmor rotation."""
    spec, transfer = meta["specimen"], meta["transfer"]
    pr = meta["projection"]
    cal = pr["calibration"]
    pitch = 1000.*transfer["object_pixel_nm"]
    angle = transfer["axis_rotation_rad"]
    expected = cal["a"]*np.exp(1j*cal["rotation_rad"])
    if (not np.isclose(pitch, 1.e6*pr["geometry"]["pitch_um"]/abs(expected), rtol=1.e-10)
            or not np.isclose(np.exp(1j*angle), expected/abs(expected), atol=1.e-10, rtol=0)):
        raise ValueError("Image pitch or signed rotation disagrees with calibrated transfer")
    _, half_A = silicon_110_unit(spec["pixels"]*spec["pitch_nm"]*10.)
    distance = 200.*half_A
    if (spec["axis_x"] != "[001]" or spec["axis_y"] != "[1,-1,0]"
            or not np.isclose(distance, 1000.*spec["column_separation_nm"], rtol=1.e-10)
            or not np.isclose(4.*distance, 1000.*spec["lattice_nm"], rtol=1.e-10)):
        raise ValueError("The image axis and atom positions must match the Si [110] CIF")
    centres = np.arange(len(si))+.5-len(si)/2
    select = abs(centres)*pitch <= 2.*distance
    axis = centres[select]*pitch
    position = (axis[None, :]+1j*axis[:, None])*np.exp(-1j*angle)
    a = si[np.ix_(select, select)]
    b = vacuum[np.ix_(select, select)] if vacuum is not None else None
    windows = {}
    for j, name in enumerate(("left_outer", "left", "middle", "right", "right_outer")):
        x = (j-2)*distance/2.
        keep = (abs(position.real-x) < HALF_PM) & (abs(position.imag) < HALF_PM)
        windows[name] = dict(target_pm=x, **counts(a, b, keep))
    result = dict(separation_pm=distance, pitch_pm=pitch, separation_pixels=distance/pitch,
                  axis_rotation_rad=angle, half_width_pm=HALF_PM, windows=windows,
                  profile=profile(a, b, position, HALF_PM, pitch, distance*1.55),
                  status="UNDERSAMPLED")
    if distance < 2.*pitch or not all(v["pixels"] for v in windows.values()):
        return result
    checks = [_compare(site, neighbor, windows[site], windows[neighbor])
              for site in ("left", "right") for neighbor in ("middle", site+"_outer")]
    raw = _outcome(checks, "raw")
    corrected = _outcome(checks, "ratio") if vacuum is not None else None
    weak = min(windows[k]["si_per_pixel"] for k in ("left", "right"))
    result.update(comparisons=checks, raw_extrema=raw, ratio_extrema=corrected,
                  midpoint_dip_vs_weaker_site=1.-windows["middle"]["si_per_pixel"]/weak if weak else None,
                  status="CONTROL ONLY" if vacuum is None else
                  "RESOLVED" if raw == corrected != "none" else "NOT DEMONSTRATED")
    return result


def diffraction(si, vacuum, meta, radial):
    """Use the calibrated radial ray map for the representative energy group."""
    spec = meta["specimen"]
    wavelength = spec["wavelength_nm"]
    mm = meta["projection"]["geometry"]["pitch_um"]*.001
    u = radial["u_rad"]
    vector = radial["x_mm"]+1j*radial["y_mm"]
    radii = abs(vector)
    if (radii[0] > 1.e-10 or not np.all(np.diff(radii) > 0.) or u[-1] < np.sin(.045)
            or not np.isclose(radial["energy_eV"], spec["energy_eV"])):
        raise ValueError("Invalid representative diffraction map or insufficient angular range")
    radius = CubicSpline(u, radii)
    outer = float(radius(np.sin(.045)))
    if outer > len(si)*mm/2.:
        raise ValueError("The matched 35–45 mrad annulus must fit on the camera")
    centres = (np.arange(len(si))+.5-len(si)/2)*mm
    use = abs(centres) <= outer
    v = centres[use]
    a, b = si[np.ix_(use, use)], vacuum[np.ix_(use, use)]
    z = v[None, :]+1j*v[:, None]
    r = abs(z)
    annulus = counts(a, b, (r > radius(np.sin(.035))) & (r <= outer))
    # Convert transverse direction cosines to signed specimen angles.
    # Use all native pixel centres within the calibrated angular field.
    live = r <= outer
    z, r, a, b = z[live], r[live], a[live], b[live]
    inverse = CubicSpline(radii, u)
    direction = np.conj(vector[1:])/radii[1:]
    turn = CubicSpline(radii, np.r_[direction[0], direction])
    angles = z*turn(r)*(1000.*np.arcsin(inverse(r))/r)
    alpha = max(row["sampled_edge_mrad"] for row in meta["transfer"]["channels"])
    rois = []
    for h, k, l in ((1, -1, 1), (1, -1, -1), (2, -2, 0), (0, 0, 4)):
        for sign in (-1, 1):
            g = sign*complex(l, (h-k)/np.sqrt(2))/spec["lattice_nm"]
            centre = g/abs(g)*np.arcsin(abs(g)*wavelength)*1000.
            rois.append(dict(hkl=[sign*h, sign*k, sign*l], spacing_nm=1./abs(g),
                             predicted_mrad=[centre.real, centre.imag],
                             overlaps_central_disk=bool(abs(centre) < 2.*alpha),
                             **counts(a, b, abs(angles-centre) < 1.)))
    return dict(sampled_edge_mrad=alpha, wavelength_nm=wavelength, ring_35_45_mrad=annulus,
                nominal_centres=rois, roi_radius_mrad=1., strip_half_width_mrad=1.,
                profile=profile(a, b, angles, 1., 1., 45.))


def _boxes(intensity, pitch_nm, distance_nm):
    """Integrate 50 pm boxes analytically on the periodic intensity Fourier series."""
    n = len(intensity)
    side = 2.*HALF_PM*.001
    q = np.fft.fftfreq(n, pitch_nm)
    weights = np.sinc(q*side)*side/(n*pitch_nm)
    spectrum = np.fft.fft2(np.fft.ifftshift(intensity))
    horizontal = (weights @ spectrum)*weights/intensity.sum()
    return {name:float((horizontal @ np.exp(2j*np.pi*q*x)).real)
            for name, x in (("left", -.5*distance_nm), ("middle", 0.), ("right", .5*distance_nm))}


def incident_boxes(illumination, meta):
    """Compare the registered source model with the camera translation quadrature."""
    from temsim.fem.diffraction import _translate, _wave
    from temsim.fem.normal_camera import source_nodes
    from temsim.fem.projector import trial_trace
    from temsim.fem.si110 import _scan_source

    report, rays = trial_trace(illumination, load_profile(default_fem_profile()))
    if report["landings_sha256"] != meta["source_sha256"]:
        raise ValueError("The incident beam differs from the archived exposure")
    spec = meta["specimen"]
    pitch = spec["pitch_nm"]
    modes, _, _, _, _, total, metrics = _scan_source(
        rays, silicon_110_unit, 17, 3, spec["pixels"], pitch, register_peak=True)
    if (not np.isclose(total*1.e6, meta["current_pa"], rtol=1.e-10)
            or not np.allclose(metrics["scan_registration"]["applied_shift_xy_nm"],
                               meta["source_density"]["registration"]["applied_shift_xy_nm"], atol=1.e-10)):
        raise ValueError("Source registration or current changed")
    groups = meta["transfer"]["channels"]
    result = dict(
        scope="Fraction of incident current in 50 pm squares before Si or projector transfer. "
              "Three reconstructed pupils with subpixel residual translation. These are model "
              "integrals used to diagnose illumination, separate from the counted measurements.",
        camera_nodes_per_group=[len(g["nodes"]) for g in groups])
    for case in ("all_offsets", "camera_nodes", "nodes_32"):
        intensity = np.zeros((spec["pixels"],)*2)
        for (pupil, _, xy, w), group in zip(modes, groups, strict=True):
            if case == "camera_nodes":
                xy = np.array([r["shift_nm"] for r in group["nodes"]])
                w = np.array([r["fraction"] for r in group["nodes"]])
            elif case == "nodes_32":
                xy, w = source_nodes(xy, w, 32)
            intensity += _translate(abs(_wave(pupil))**2, xy, w, pitch)
        if not np.isclose(intensity.sum(), total, rtol=1.e-10, atol=0.):
            raise ValueError("Incident illumination reconstruction lost flux")
        result[case] = _boxes(intensity, pitch, spec["column_separation_nm"])
    return result


def analyse(camera, vacuum, prior=None, illumination=None):
    """Validate both TIFFs, replay their draws and recount all four event archives."""
    verify_reference(camera, vacuum)
    report = dict(
        schema="normal-b-tem-doublet-v1", recount="PASS",
        method="Disjoint 50 pm squares at five fixed sites along [001]. Compare both columns "
               "to the midpoint and their respective outer flanks. Require four same-polarity "
               "extrema comparisons in Si and in Si/vacuum, each at two-sided five-sigma "
               "equivalent significance. Exact binomial and Fisher tests on independent "
               "Poisson shots, with no position fitting. Signed z scores use large-count "
               "variance estimates only. Zero p values indicate numerical underflow.",
        two_sided_p_limit=TAIL,
        scope="A single registered, stationary-probe exposure. This diagnostic tests the "
              "specified Si pair, not a universal resolution limit. Counting errors exclude "
              "systematic transfer, illumination and specimen uncertainty. Diffraction coordinates "
              "use the middle energy. Reciprocal-lattice markers predict disk centres only.",
        vacuum_sha256=digest(vacuum/"comparison.json"))
    frames = {}
    for mode in ("imaging", "diffraction"):
        root = camera/mode
        meta = json.loads((root/"camera.json").read_text(encoding="utf-8"))
        registration = meta["source_density"]["registration"]
        if (not meta["convergent"] or registration["method"] != "vacuum-peak-v1"
                or np.max(np.abs(registration["peak_after_xy_nm"])) > .05*registration["pitch_nm"]
                or meta["specimen"]["beam"] != "[110]"):
            raise ValueError("Expected a registered stationary Si [110] probe")
        if mode == "imaging":
            report.update(source_sha256=meta["source_sha256"], registration=registration,
                          current_pa=meta["current_pa"], exposure_ms=meta["exposure_ms"])
            if illumination:
                report["incident_boxes"] = incident_boxes(illumination, meta)
        elif any(report[k] != value for k, value in (("registration", registration),
                  ("current_pa", meta["current_pa"]), ("exposure_ms", meta["exposure_ms"]))):
            raise ValueError("Diffraction and imaging must use the same registration and dose")
        with np.load(root/"camera.npz") as a, np.load(vacuum/(mode+".npz")) as b:
            si, blank = a["detected"], b["detected"]
        if si.shape != blank.shape:
            raise ValueError("Control and specimen must use the same native grid")
        with np.load(root/"transfer.npz") as radial:
            result = (imaging(si, blank, meta) if mode == "imaging" else
                      diffraction(si, blank, meta, radial))
        result.update(camera_sha256=digest(root/"camera.json"), pitch_um=meta["projection"]["geometry"]["pitch_um"],
                      detected_si=int(si.sum()), detected_vacuum=int(blank.sum()),
                      max_field_error_px=max(row["transfer"]["edge_error_pixels"]
                                             for row in meta["transfer"]["channels"]))
        frames[mode] = si, blank
        report[mode] = result
        if mode == "imaging" and prior is not None:
            old, settings = load_camera(prior, load_profile(default_fem_profile()), repeat_draw=True)
            keys = ("current_pa", "exposure_ms", "target", "seed", "objective_um", "underfocus_nm",
                    "exit_wave_sha256", "source_sha256", "source_density", "mode", "cells")
            if (any(meta[k] != settings[k] for k in keys) or old.shape != si.shape
                    or settings["projection"]["geometry"]["pitch_um"] != result["pitch_um"]
                    or not settings.get("prior_joint")):
                raise ValueError("Expected a matched, same-pitch prior joint-corrector image")
            report["prior"] = dict(imaging(old, None, settings),
                                   camera_sha256=digest(prior/"camera.json"), detected_si=int(old.sum()),
                                   scope="Matched Si dose and seed. No blank for this control. "
                                         "No independence assumed between projector settings.")
    return report, frames


def plot(path, report, frames):
    """Only native count pixels and disjoint sums enter the displayed measurements."""
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure

    fig = Figure(figsize=(14, 8.5), layout="constrained", facecolor="#fafbfc")
    axes = fig.subplots(2, 3, width_ratios=(1., 1., 1.42))
    ink, si_colour, blank_colour = "#102237", "#006b68", "#974615"
    fig.suptitle("Si [110]    |    Stationary probe at the registered midpoint", color=ink,
                 fontsize=17, weight="bold")
    for row, mode in enumerate(("imaging", "diffraction")):
        record = report[mode]
        si, blank = frames[mode]
        centre = len(si)//2
        image = mode == "imaging"
        step = record["pitch_pm"] if image else record["pitch_um"]*.001
        half = min(centre, max(3, int(np.ceil((275. if image else 2.4)/step))))
        crop = np.s_[centre-half:centre+half, centre-half:centre+half]
        scale = LogNorm(1., max(2, int(si[crop].max()), int(blank[crop].max())))
        for idx, (frame, label) in enumerate(((si, "Si [110]"), (blank, "Vacuum"))):
            ax = axes[row, idx]
            edge = half*step
            ax.set_facecolor("#060623")
            panel = ax.imshow(frame[crop], interpolation="nearest", origin="lower", cmap="magma",
                              norm=scale, extent=(-edge, edge, -edge, edge))
            ax.set_title(("Image" if image else "Diffraction")+"   ·   "+label, color=ink)
            ax.set_xlabel("Object scale on camera X (pm)" if image else "Camera X (mm)")
            if not idx:
                ax.set_ylabel("Object scale on camera Y (pm)" if image else "Camera Y (mm)")
            if image:
                sites = np.array([-.5, .5])*record["separation_pm"]*np.exp(1j*record["axis_rotation_rad"])
                ax.scatter(sites.real, sites.imag, facecolors="none", edgecolors="#43eded", s=90)
            ax.tick_params(labelsize=8)
        bar = fig.colorbar(panel, ax=axes[row, :2].tolist(), fraction=.032, pad=.03)
        bar.ax.tick_params(labelsize=8)
        bar.set_label("Electrons per pixel", fontsize=9)
        ax = axes[row, 2]
        rows = record["profile"]
        if rows:
            x = [r["position"] for r in rows]
            for key, label, c in (("si", "Si [110]", si_colour), ("vacuum", "Vacuum", blank_colour)):
                ax.errorbar(x, [r[key+"_per_pixel"] for r in rows],
                            yerr=[np.sqrt(r[key])/r["pixels"] for r in rows], label=label,
                            color=c, marker="o", ms=3, lw=1.4, capsize=2)
            if image and "prior" in report:
                prior = report["prior"]["profile"]
                ax.plot([r["position"] for r in prior], [r["si_per_pixel"] for r in prior],
                        color="#455b9c", marker=".", lw=1.2, label="Prior Si")
            ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3)
            ax.set_ylim(top=ax.get_ylim()[1]*1.18)
        else:
            ax.text(.5, .5, "No pixel centres in the strip", ha="center",
                    transform=ax.transAxes, color=ink, backgroundcolor="white")
        if image:
            for site in (-.5, .5):
                ax.axvline(site*record["separation_pm"], ymax=.88, color="#72809c", lw=1, ls="--")
            ax.set_title("Fixed [001] strip   ·   ±25 pm across", color=ink)
            ax.set_xlabel("Distance along [001] (pm)   ·   dashed lines at the Si sites")
        else:
            for roi in record["nominal_centres"]:
                if roi["hkl"][0] == 0:
                    ax.axvline(roi["predicted_mrad"][0], ymax=.88, color="#72809c", lw=1, ls="--")
            ax.set_title("Calibrated [001] strip   ·   ±1 mrad across", color=ink)
            ax.set_xlabel("Angular offset (mrad)   ·   dashed lines at ±004")
        ax.set_ylabel("Mean electrons per pixel   ·   ±1σ")
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", alpha=.22)
        ax.set_ylim(bottom=0)
    fig.savefig(path, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path)
    parser.add_argument("vacuum", type=Path)
    parser.add_argument("output", type=Path, help="New base path without extension for the JSON and PNG")
    parser.add_argument("--prior", type=Path, help="Matched prior joint-corrector Si imaging directory")
    parser.add_argument("--illumination", type=Path, help="Reconstruct the registered incident intensity as a control")
    args = parser.parse_args(argv)
    data, picture = (args.output.with_suffix(suffix) for suffix in (".json", ".png"))
    if data.exists() or picture.exists():
        parser.error("Choose new output files")
    report, frames = analyse(args.camera, args.vacuum, args.prior, args.illumination)
    data.parent.mkdir(parents=True, exist_ok=True)
    plot(picture, report, frames)
    data.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print("Registered pair", report["imaging"]["status"])
    print("35-45 mrad", report["diffraction"]["ring_35_45_mrad"])


if __name__ == "__main__":
    main()
