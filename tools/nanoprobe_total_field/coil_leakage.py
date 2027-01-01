"""Compare upstream fields of the last two Ideal Coil projectors.

Rebuild the field from four explicit stationary camera requests. Positive
switch changes mean the axial field increases from imaging to diffraction.
Sampling the original winding law for this report does not alter any mesh.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim import input_io
from temsim.coil_projector import PROJECTORS
from temsim.editor_batch_gun import digest, restore_job
from tools.nanoprobe_total_field.coil_gradient_audit import KEYS, signed_fields


EXIT_MM, SAMPLE_MM, PITCH_MM = 450., 1599.2, .05
MODES = ("imaging", "diffraction")
SWITCH = "diffraction_minus_imaging"
OUTPUTS = ("P1", "P2", "P1_P2", "all_projectors")


def ratio_error_budget(section_ut, relative_error=1.e-4):
    """Specimen field sensitivity assuming fractional error on each real section.

    A common error multiplies the signed sum. Independent section errors
    change that sum, with a tight worst case when all changes align.
    """
    contributions = np.asarray(section_ut, dtype=float)
    if (contributions.ndim != 1 or not len(contributions) or not np.isfinite(contributions).all()
            or not np.isfinite(relative_error) or relative_error < 0):
        raise ValueError("Expected signed section contributions and a nonnegative fractional error")
    return dict(relative_error=relative_error, section_specimen_ut=contributions.tolist(),
                common_delta_bound_nt=float(abs(contributions.sum())*relative_error*1.e3),
                independent_delta_bound_nt=float(np.abs(contributions).sum()*relative_error*1.e3))


def specimen_sensitivity(state, reference_t):
    from temsim.physics.unified_field_runtime import get_unified_field_runtime

    owners = get_unified_field_runtime(state).snapshot.contributions
    result = {}
    for key, name in zip(PROJECTORS[-2:], ("P1", "P2"), strict=True):
        owner, = (r.potential for r in owners if r.source_id == key)
        z = np.array([state.sample.z_mm*.001])
        contributions = np.array([
            p.axial_derivatives(z-p.registration.origin_array_m[2], maximum_order=1)[0][0]
            for p in owner.coils])
        if not np.isclose(contributions.sum(), reference_t[KEYS.index(key)], rtol=0., atol=1.e-13):
            raise ValueError("Section fields do not reproduce the nominal specimen field")
        result[name] = ratio_error_budget(contributions*1.e6)
    return result


def capture(path, mode, z):
    """Extract the signed Bz from each winding, with the physical input identity."""
    request = json.loads(path.read_bytes())
    context = request["context"]
    if context["method"] != "coil" or context["mode"] != mode or request["step_mm"] != PITCH_MM:
        raise ValueError(f"Expected an Ideal Coil {mode} request at {PITCH_MM} mm")
    state = restore_job(request)
    if (state.ac_deflector.scan_enabled or state.descan_deflector.scan_enabled or
            state.beam_voltage_kv != 300. or not state.camera.inserted or
            not np.allclose([state.electron_gun.exit_plane_z_mm, state.sample.z_mm, state.camera.z_mm],
                            [EXIT_MM, SAMPLE_MM, 2986.65], atol=1.e-8, rtol=0.)):
        raise ValueError("Use a stationary 300 kV camera calibration on the original column")
    with input_io.input_scope(state, inherit=False):
        fields, metadata = signed_fields(state, z)
        metadata["sensitivity"] = specimen_sensitivity(state, fields[:, 0, -1])
    metadata.update(illumination=context["illumination"], request_sha256=digest(path))
    return metadata, fields[:, 0]*1.e6


def metrics(z, bz):
    """Signed landmarks and extrema in microtesla. Include both endpoints."""
    if z.ndim != 1 or bz.shape != z.shape or not np.all(np.isfinite(bz)):
        raise ValueError("Expected one finite field value per reporting node")
    start = int(np.searchsorted(z, EXIT_MM))
    if (not np.all(np.diff(z) > 0.) or z[0] != 0. or z[-1] != SAMPLE_MM
            or start >= len(z) or z[start] != EXIT_MM):
        raise ValueError("Reporting axis must include tip, gun exit and specimen")

    def window(first):
        i = first+int(np.argmax(np.abs(bz[first:])))
        return dict(peak_abs_ut=float(abs(bz[i])), signed_at_peak_ut=float(bz[i]),
                    peak_z_mm=float(z[i]), min_ut=float(np.min(bz[first:])),
                    max_ut=float(np.max(bz[first:])))

    return dict(tip_ut=float(bz[0]), gun_exit_ut=float(bz[start]), specimen_ut=float(bz[-1]),
                tip_to_specimen=window(0), exit_to_specimen=window(start))


def channels(fields):
    """Sum signed fields before measuring maxima to preserve cancellation."""
    dl, il, p1, p2 = (fields[KEYS.index(key)] for key in PROJECTORS)
    return dict(P1=p1, P2=p2, P1_P2=p1+p2, all_projectors=dl+il+p1+p2)


def compare(z, captures):
    """Accept different illuminations between settings only in separate audits."""
    reference = captures["baseline"]["imaging"][0]
    report, curves = {}, {}
    for case, pair in captures.items():
        metadata, fields = {}, {}
        for mode in MODES:
            info, values = pair[mode]
            if info["illumination"] != reference["illumination"]:
                raise ValueError("Illumination mode changed between jobs")
            for key in KEYS:
                previous, current = reference["windings"][key], info["windings"][key]
                for attr in ("geometry_sha256", "turns", "source_annuli"):
                    if previous[attr] != current[attr]:
                        raise ValueError(f"{key} changed {attr}")
                if (mode == "diffraction" and key not in PROJECTORS and
                        not np.array_equal(values[KEYS.index(key)], fields["imaging"][KEYS.index(key)])):
                    raise ValueError(f"{key} changed across a projector switch")
            metadata[mode], fields[mode] = info, values
        fields[SWITCH] = fields["diffraction"]-fields["imaging"]
        curves[case] = {mode: channels(values) for mode, values in fields.items()}
        report[case] = dict(inputs=metadata, **{
            mode: {name: metrics(z, b) for name, b in data.items()}
            for mode, data in curves[case].items()})

    def reduction(mode, name):
        before, after = (report[c][mode][name]["tip_to_specimen"]["peak_abs_ut"]
                         for c in ("baseline", "active"))
        return 100.*(1.-after/before) if before else None

    report["tip_to_specimen_peak_reduction_percent"] = {
        mode: {name: reduction(mode, name) for name in OUTPUTS} for mode in (*MODES, SWITCH)}
    return report, curves


def plot(path, z, curves):
    """Give each case its own linear scale so a small residual remains visible."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, orange, teal, violet, gray = "#172f49", "#b35616", "#007a79", "#6852a2", "#546b80"
    fig = Figure(figsize=(13, 7.5), dpi=150)
    axes = fig.subplots(2, 3, sharex=True)
    fig.subplots_adjust(left=.083, right=.976, top=.775, bottom=.14, wspace=.31, hspace=.34)
    fig.text(.04, .93, "Projector leakage upstream of the specimen", fontsize=20, weight="bold", color=ink)
    legend = [(orange, "-", "Imaging"), (teal, "--", "Diffraction"),
              (violet, "-", "P1 + P2 change"), (gray, "--", "All four projectors change")]
    handles = [Line2D([], [], lw=2., color=c, ls=s, label=t) for c, s, t in legend]
    fig.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(.034, .904), frameon=False)
    for row, key in enumerate(("baseline", "active")):
        data = curves[key]
        label = "Previous" if row == 0 else "Current"
        for col, name in enumerate(("P1", "P2", "Diffraction minus imaging")):
            ax = axes[row, col]
            if col < 2:
                series = [data[mode][name] for mode in MODES]
            else:
                series = [data[SWITCH][name] for name in ("P1_P2", "all_projectors")]
            peak = max(float(np.max(abs(b))) for b in series)
            factor, unit = (1., "µT") if peak >= .1 else ((1.e3, "nT") if peak >= .0001 else (1.e6, "pT"))
            ax.axvline(EXIT_MM, ls=":", color=gray, lw=1.)
            ax.axhline(0, color=gray, lw=.8)
            for b, (color, style, _) in zip(series, legend[:2] if col < 2 else legend[2:], strict=True):
                ax.plot(z, b*factor, c=color, ls=style, lw=2.)
            ax.set_title(f"{label} · {name}", color=ink, weight="bold", fontsize=11., loc="left")
            ax.set_ylabel(f"Axial field ({unit})", color=ink)
            ax.set_xlim(0., SAMPLE_MM)
            ax.set_xticks([0, 450, 1000, SAMPLE_MM], ["0", "450", "1000", "1599.2"])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#d9e3e9", lw=.6)
            ax.margins(y=.1)
    fig.text(.5, .064, "Distance from emitting tip (mm)    ·    Gun exit at 450 mm    ·    Specimen at 1599.2 mm",
             color=ink, ha="center", fontsize=11.)
    fig.text(.5, .028, "Each panel uses its own linear field scale.", ha="center", color=gray, fontsize=10.)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for prefix in ("", "baseline-"):
        for mode in MODES:
            parser.add_argument("--"+prefix+mode, type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    z = np.linspace(0., SAMPLE_MM, 1+round(SAMPLE_MM/PITCH_MM))
    captures = {name: {mode: capture(getattr(args, prefix+mode), mode, z) for mode in MODES}
                for name, prefix in (("baseline", "baseline_"), ("active", ""))}
    report, curves = compare(z, captures)
    report["axis_mm"] = dict(tip=0., gun_exit=EXIT_MM, specimen=SAMPLE_MM, pitch=PITCH_MM, nodes=len(z))
    if args.plot:
        plot(args.plot, z, curves)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for case in ("baseline", "active"):
        change = report[case][SWITCH]["all_projectors"]
        print(case, "switch at gun exit and specimen (uT)", change["gun_exit_ut"], change["specimen_ut"])


if __name__ == "__main__":
    main()
