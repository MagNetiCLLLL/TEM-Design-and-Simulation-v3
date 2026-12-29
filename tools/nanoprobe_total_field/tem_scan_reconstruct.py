"""Reconstruct a specimen translation series using only recorded camera pixels.

The estimator is a ratio of registered integer sums. The reference denominator
is an independent blank exposure at each shift. No specimen or opening-angle
model enters the registration, and no pixels are interpolated. Positions of
the nominal Si pair are used only when testing the resulting object contrast.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.tem_camera import digest

if __package__:
    from . import tem_doublet_check as check
else:
    import tem_doublet_check as check


HALF_SEED = 71129
MATCH_SEED = 71130


def register(frames, moves):
    """Undo mechanical specimen motions in native (x, y) camera pixels.

    Pad by the maximum shift. Keep every photoelectron exactly once and
    distinguish zero counts from missing exposure near the four borders.
    """
    frames, moves = np.asarray(frames), np.asarray(moves)
    if (frames.ndim != 3 or not frames.size or frames.shape[1] != frames.shape[2]
            or frames.shape[1] % 2 or frames.dtype.kind not in "iu" or frames.min() < 0
            or moves.shape != (len(frames), 2) or moves.dtype.kind != "i"
            or np.max(np.abs(moves.astype(float))) >= frames.shape[1]//2):
        raise ValueError("Expected native integer frames and one bounded signed pixel motion per shot")
    if frames.max() > np.iinfo(np.int64).max//len(frames):
        raise ValueError("Coaddition exceeds the signed count range")
    border = int(np.abs(moves).max())
    side = frames.shape[1]
    result = np.zeros((side+2*border,)*2, np.int64)
    coverage = np.zeros(result.shape, np.int32)
    for frame, (dx, dy) in zip(frames, moves, strict=True):
        y, x = border-int(dy), border-int(dx)
        result[y:y+side, x:x+side] += frame.astype(np.int64, copy=False)
        coverage[y:y+side, x:x+side] += 1
    if int(result.sum()) != int(frames.sum()):
        raise ValueError("Registration lost detector events")
    return result, coverage


def split(frame, rng, fraction=.5):
    """Independent Poisson thinnings of one recorded exposure without redrawing it."""
    selected = np.nonzero(frame)
    first = np.zeros_like(frame)
    first[selected] = rng.binomial(frame[selected], fraction)
    return first, frame-first


def flat_field(si, blank):
    """Equal exposure Poisson rate ratio. Undefined pixels carry NaN, without filling."""
    return np.divide(si, blank, where=blank > 0, out=np.full(si.shape, np.nan))


def _extrema(profile, polarity, distance):
    """Return native-bin extrema without a fit or a subpixel interpolation.

    Search the entire strip first. Retain the centres of the actual bins,
    even if the observed extrema disagree with the crystallographic sites.
    """
    sign = {"bright": 1, "dark": -1}[polarity]
    candidates = []
    for i in range(1, len(profile)-1):
        a, b, c = (row["ratio"] for row in profile[i-1:i+2])
        if None not in (a, b, c) and sign*(b-a) > 0 and sign*(b-c) > 0:
            candidates.append(float(profile[i]["position"]))
    targets = [-distance/2, distance/2]
    matches = [[x for x in candidates if abs(x-target) < check.HALF_PM] for target in targets]
    result = dict(local_extrema_pm=candidates, unambiguous_pair=all(len(group) == 1 for group in matches))
    if result["unambiguous_pair"]:
        left, right = (group[0] for group in matches)
        result.update(positions_pm=[left, right], separation_pm=right-left, midpoint_pm=(left+right)/2,
                      offsets_pm=[left-targets[0], right-targets[1]])
    return result


def measure(si, blank, settings):
    """Evaluate fixed windows and independent profile geometry on one accumulation."""
    row = check.imaging(si, blank, settings)
    if row["status"] == "UNDERSAMPLED":
        raise ValueError("Cannot sample both column sites with this sensor")
    row["direct_frame_status"] = row.pop("status")
    regions = row["windows"]
    left, middle, right = (regions[name]["ratio"] for name in ("left", "middle", "right"))
    if None not in (left, middle, right):
        weak = min(left, right)
        row["bright_dip_relative_to_weaker_site"] = 1.-middle/weak if weak > 0 else None
        row["dark_dip_relative_to_centre"] = 1.-max(left, right)/middle if middle > 0 else None
    for label in ("bright", "dark"):
        row[label] = _extrema(row["profile"], label, row["separation_pm"])
    polarity = row["ratio_extrema"]
    row["matched"] = polarity if polarity != "none" and row[polarity]["unambiguous_pair"] else "none"
    return row


def reconstruct(si, blank, moves, settings):
    """Shift, coadd, divide and perform a fixed test on full and split counts."""
    if si.shape != blank.shape:
        raise ValueError("Each shot needs a matching blank on the same detector")
    moves = np.asarray(moves)
    centre = np.flatnonzero(np.all(moves == 0, axis=1))
    if len(centre) != 1 or len(np.unique(moves, axis=0)) != len(si) or len(si) < 2:
        raise ValueError("A scan needs distinct positions including the centre")
    single = int(centre[0])
    sample, coverage = register(si, moves)
    control, _ = register(blank, moves)
    geometry = measure(sample, control, settings)
    margin = int(np.ceil(2.*geometry["separation_pm"]/geometry["pitch_pm"]))
    n = len(coverage)//2
    if margin >= n or not np.all(coverage[n-margin:n+margin, n-margin:n+margin] == len(si)):
        raise ValueError("Insufficient coverage of the tested field")
    rng = np.random.default_rng(HALF_SEED)
    first, second = split(sample, rng)
    a, b = split(control, rng)
    half_a, half_b = measure(first, a, settings), measure(second, b, settings)
    null = measure(a, b, settings)
    # A single position receives only 1 / (number of positions) of the
    # multi-exposure dose. Use one preselected thinning for a fair comparison.
    matched_rng = np.random.default_rng(MATCH_SEED)
    thin_si = split(sample, matched_rng, 1./len(moves))[0]
    thin_vac = split(control, matched_rng, 1./len(moves))[0]
    match_one = measure(thin_si, thin_vac, settings)
    match_one.update(seed=MATCH_SEED, si=int(thin_si.sum()), vacuum=int(thin_vac.sum()),
                     fraction=1./len(moves),
                     scope="Diagnostic Poisson thinning to the expected dose of a single shot. "
                           "This uses a subset of the same exposures.")
    match = geometry["matched"]
    passed = (match != "none" and match == half_a["matched"] == half_b["matched"]
              and null["ratio_extrema"] == "none")
    # Different stage coordinates provide a stronger holdout against an
    # illumination artefact than thinning the same Poisson draw twice.
    # Keep this check distinct from the pre-existing resolution criterion.
    by_position = {}
    for first_index, name in enumerate(("even", "odd")):
        take = slice(first_index, None, 2)
        subset, _ = register(si[take], moves[take])
        reference, _ = register(blank[take], moves[take])
        by_position[name] = dict(indices=list(range(first_index, len(si), 2)),
                                 si_hits=int(subset.sum()), vacuum_hits=int(reference.sum()),
                                 result=measure(subset, reference, settings))
        del subset, reference
    by_position["consistent"] = (match != "none" and
                                 all(row["result"]["matched"] == match for row in by_position.values()))
    by_position["scope"] = ("Independent shots at alternating zero-based positions in acquisition order. "
                            "Both subsets use their own registered vacuum controls. Secondary check only.")
    result = dict(
        status="RESOLVED" if passed else "NOT DEMONSTRATED",
        estimator="Ratio of mechanically registered native Si and vacuum sums at equal dose. "
                  "No cyclic wrap, resampling, deconvolution or intensity-derived alignment.",
        criterion="Compare both 50 pm column squares to the midpoint and respective outer "
                  "squares. Require four common-polarity two-sided Fisher contrasts at 5 sigma "
                  "in the ratio, plus one matching local extremum within 25 pm of each site "
                  "in the native-width [001] profile, in the full exposure and both halves. "
                  "The blank split must not give four such significant contrasts.",
        scope="Shot noise only. Two independent binomial thinnings of the Poisson counts "
              "share one physical forward model. The profile uses bins, not fitted peak positions. "
              "Direct frame status also requires matching extrema in the unnormalised counts. "
              "No universal resolution or projected potential is inferred.",
        half_seed=HALF_SEED, threshold=check.TAIL, centre_index=single,
        si_hits=int(sample.sum()), vacuum_hits=int(control.sum()),
        si_split_hits=[int(first.sum()), int(second.sum())],
        vacuum_split_hits=[int(a.sum()), int(b.sum())],
        stationary=measure(si[single], blank[single], settings), position_split=by_position,
        registered=geometry, half_a=half_a, half_b=half_b, blank_split=null, matched_dose=match_one)
    arrays = dict(si=sample, vacuum=control, coverage=coverage, si_a=first, vacuum_a=a,
                  ratio=flat_field(sample, control))
    return result, arrays


def displacements(meta):
    """Confirm the signed imaging calibration and the mechanical command separately."""
    proj = meta["projection"]["imaging"]
    cal = proj["calibration"]
    pitch = float(meta["object_pixel_nm"])
    magnification = cal["a"]*np.exp(1j*cal["rotation_rad"])
    if (not np.isclose(abs(magnification), 1.e5, rtol=1.e-6)
            or not np.isclose(pitch, 1000.*proj["geometry"]["pitch_um"]/abs(magnification), rtol=1.e-8)):
        raise ValueError("Inconsistent object sampling")
    angle = float(np.angle(magnification))
    commanded = np.asarray([row["shift_px"] for row in meta["frames"]])
    for move, sample, control in zip(commanded, meta["frames"], meta["vacuum"], strict=True):
        actual = complex(*sample["shift_nm"])*np.exp(1j*angle)/pitch
        if (not np.isclose(complex(*move), actual, rtol=0, atol=1.e-6)
                or not np.array_equal(control["shift_px"], move)):
            raise ValueError("Specimen motion disagrees with the calibrated detector displacement")
    return commanded, dict(specimen=meta["specimen"], projection=proj,
                           transfer=dict(object_pixel_nm=pitch, axis_rotation_rad=angle))

def _ledger(rows):
    keys = ("incident", "unresolved", "blocked", "missed", "detected")
    total = {key:sum(int(row["counts"][key]) for row in rows) for key in keys}
    if total["incident"] != sum(total[key] for key in keys[1:]):
        raise ValueError("Incomplete electron ledger")
    return total


def analyse(folder):
    """Recount the exposures before passing only integer arrays to the reconstruction."""
    from temsim.fem.tem_scan import verify_scan
    meta, frames = verify_scan(folder)
    if len(meta["channels"]) != 128:
        raise ValueError("The comparison requires 128 current-weighted energy groups")
    paired = meta["frames"]+meta["vacuum"]+[meta["diffraction"], meta["blank_diffraction"]]
    if len({row["seed"] for row in paired}) != len(paired):
        raise ValueError("Specimen and vacuum shots must have distinct seeds")
    moves, settings = displacements(meta)
    imaging, arrays = reconstruct(frames["si"], frames["vacuum"], moves, settings)
    middle = meta["channels"][meta["representative_group"]]
    spec = dict(meta["specimen"], wavelength_nm=middle["wavelength_nm"], energy_eV=middle["energy_eV"])
    projection = meta["projection"]["diffraction"]
    diff = dict(projection=projection, specimen=spec, transfer=dict(channels=meta["channels"]))
    pattern, vacuum = frames["diffraction"], frames["blank_diffraction"]
    diffraction = check.diffraction(pattern, vacuum, diff, frames)
    ring = diffraction["ring_35_45_mrad"]
    if ring["si"]+ring["vacuum"]:
        from scipy.stats import binomtest
        ring["equal_rate_p"] = float(binomtest(ring["si"], ring["si"]+ring["vacuum"], .5).pvalue)
    diffraction.update(pitch_um=projection["geometry"]["pitch_um"],
                       calibration_energy_eV=middle["energy_eV"],
                       scope="A single central specimen position and a matched vacuum shot. "
                             "The measured radial map at one representative energy defines "
                             "intervals. The exposure integrates all energy groups. The labelled "
                             "reflection centres belong to overlapping convergent disks.")
    ledger = {key:_ledger(rows) for key, rows in (("imaging", meta["frames"]),
              ("vacuum", meta["vacuum"]), ("diffraction", [meta["diffraction"]]),
              ("blank_diffraction", [meta["blank_diffraction"]]))}
    for key, value in (("imaging", imaging["si_hits"]), ("vacuum", imaging["vacuum_hits"]),
                       ("diffraction", int(pattern.sum())), ("blank_diffraction", int(vacuum.sum()))):
        if value != ledger[key]["detected"]:
            raise ValueError("Recorded pixels disagree with the reported detector counts")
    report = dict(schema="tem-scan-reconstruction-v1", scan_sha256=digest(folder/"scan.json"),
                  records_sha256=digest(folder/"scan.npz"), energy_groups=len(meta["channels"]),
                  shots=len(moves), shot_ms=meta["exposure_ms"], exposure_ms=len(moves)*meta["exposure_ms"],
                  current_pa=meta["current_pa"], counts=ledger, imaging=imaging, diffraction=diffraction)
    pictures = frames["si"][imaging["centre_index"]], pattern, vacuum
    return report, arrays, pictures


INK, TEAL, ORANGE, INDIGO = "#112742", "#006964", "#a3480c", "#62479a"


def _panel(ax, image, step, half_size, title, norm, palette, label):
    size = min(len(image)//2, int(np.ceil(half_size/step)))
    start = len(image)//2-size
    w = slice(start, start+2*size)
    extent = size*step
    panel = ax.imshow(image[w, w], extent=(-extent, extent, -extent, extent), norm=norm,
                      cmap=palette, origin="lower", interpolation="nearest")
    ax.set_facecolor("#08101d")
    ax.set_title(title, color=INK, fontsize=12, pad=8)
    ax.tick_params(labelsize=8)
    bar = ax.figure.colorbar(panel, ax=ax, shrink=.74, fraction=.05, pad=.035)
    bar.ax.tick_params(labelsize=8)
    bar.set_label(label, fontsize=9)


def _line(ax, rows, colour, name, *, ratio=True):
    pos = [r["position"] for r in rows]
    if ratio:
        a = np.array([r["si"] for r in rows], dtype=float)
        b = np.array([r["vacuum"] for r in rows], dtype=float)
        y = flat_field(a, b)
        deviation = np.sqrt(np.divide(a*(1.+y), b**2, out=np.full(len(y), np.nan), where=b > 0))
    else:
        y = [r["si_per_pixel"] for r in rows]
        deviation = [np.sqrt(r["si"])/r["pixels"] for r in rows]
    ax.errorbar(pos, y, yerr=deviation, color=colour, label=name, marker="o", ms=3,
                elinewidth=1., lw=1.5, capsize=2)


def _style(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=9)


def _imaging_figure(path, report, arrays, stationary):
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    from matplotlib.figure import Figure

    record = report["imaging"]
    full = record["registered"]
    pitch = full["pitch_pm"]
    d = full["separation_pm"]
    angle = full["axis_rotation_rad"]
    fig = Figure(figsize=(14.2, 8.0), layout="constrained", facecolor="#fbfcfd")
    axes = fig.subplots(2, 3, height_ratios=[1.22, 1.])
    fig.suptitle(f"Si [110]   /   {report['shots']} specimen positions   ·   128 energy groups"
                 f"   ·   {pitch:.0f} pm per pixel", weight="bold", fontsize=16, color=INK)

    def add(ax, image, title, norm, cmap="magma", label="Electrons per pixel"):
        _panel(ax, image, pitch, 220., title, norm, cmap, label)
        sites = np.array([-.5, .5])*d*np.exp(1j*angle)
        ax.scatter(sites.real, sites.imag, facecolor="none", edgecolor="#29f3c8",
                   linewidth=1.2, s=95)
        if ax == axes[0, 0]:
            ax.set_ylabel("Camera Y at object scale (pm)")
        ax.set_xlabel("Camera X at object scale (pm)")

    add(axes[0, 0], stationary, "One exposure at the midpoint", LogNorm(1., stationary.max()))
    add(axes[0, 1], arrays["si"], "Integer sum after registration", LogNorm(1., arrays["si"].max()))
    ratio = np.ma.masked_where(arrays["vacuum"] < 1000, arrays["ratio"])
    add(axes[0, 2], ratio, "Registered sums   /   vacuum control",
        TwoSlopeNorm(vmin=.8, vcenter=1., vmax=1.2), "RdBu_r", "Si / vacuum")
    ax, bx, cx = axes[1]
    ax.set_title("Native counts per exposure", color=INK)
    ax.set_yscale("log")
    _line(ax, record["stationary"]["profile"], INDIGO, "Single", ratio=False)
    rows = full["profile"]
    for key, colour, name in (("si", TEAL, "Registered Si"), ("vacuum", ORANGE, "Registered blank")):
        ax.plot([r["position"] for r in rows], [r[key+"_per_pixel"]/report["shots"] for r in rows],
                color=colour, marker="o", ms=3., lw=1.45, label=name)
    bx.set_title("Transmission along [001]", color=INK)
    _line(bx, record["stationary"]["profile"], INDIGO, "Single")
    _line(bx, record["matched_dose"]["profile"], ORANGE, "Scan at single dose")
    _line(bx, rows, TEAL, "Full scan")
    cx.set_title("Independent half-dose checks", color=INK)
    _line(cx, record["half_a"]["profile"], TEAL, "Half A")
    _line(cx, record["half_b"]["profile"], ORANGE, "Half B")
    for chart in (ax, bx, cx):
        if chart is not ax:
            chart.axhline(1., lw=1, color="#758cad", alpha=.6)
        for site in (-.5*d, .5*d):
            chart.axvline(site, color="#758cad", lw=1., ls="--")
        _style(chart, "Along [001] (pm)", "Electrons per pixel" if chart is ax else "Si / vacuum")
    fig.supxlabel(f"Rings and dashed lines mark the fixed Si sites.     Strip width 50 pm.     "
                  f"Error bars show counting noise (1σ).     Doublet    {record['status']}",
                  fontsize=10, color=INK)
    fig.savefig(path, dpi=150)


def _diffraction_figure(path, report, si, blank):
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure

    rec = report["diffraction"]
    pitch = .001*rec["pitch_um"]
    scale = LogNorm(1., max(si.max(), blank.max()))
    fig = Figure(figsize=(14.4, 5.1), layout="constrained", facecolor="#fbfcfd")
    axes = fig.subplots(1, 3, width_ratios=[1., 1., 1.14])
    fig.suptitle("Convergent diffraction   /   50 mm   ·   128 energy groups   ·   "
                 "Central specimen position", color=INK, weight="bold", fontsize=16)
    for i, (image, title) in enumerate(((si, "Si [110]"), (blank, "Vacuum"))):
        ax = axes[i]
        _panel(ax, image, pitch, 2.4, title, scale, "magma", "Electrons per pixel")
        if not i:
            ax.set_ylabel("Camera Y (mm)")
        ax.set_xlabel("Camera X (mm)")
    ax = axes[2]
    rows = rec["profile"]
    x = [r["position"] for r in rows]
    for key, colour, label in (("si", TEAL, "Si [110]"), ("vacuum", ORANGE, "Vacuum")):
        y = [r[key+"_per_pixel"] for r in rows]
        sd = [np.sqrt(r[key])/r["pixels"] for r in rows]
        ax.errorbar(x, y, yerr=sd, marker="o", color=colour, ms=2.7, label=label, lw=1.4)
    for roi in rec["nominal_centres"]:
        if roi["hkl"][0] == 0:
            ax.axvline(roi["predicted_mrad"][0], lw=1., color="#758cad", ls="--")
    for left, right in ((-45, -35), (35, 45)):
        ax.axvspan(left, right, color="#85c5d7", alpha=.2)
    ax.set_title("Strip along [001]   ·   ±1 mrad across", color=INK)
    ax.set_ylim(0, 1.19*ax.get_ylim()[1])
    _style(ax, "Angular offset (mrad)", "Mean electrons per pixel")
    ring = rec["ring_35_45_mrad"]
    fig.supxlabel(f"35–45 mrad annulus      Si   {ring['si']:,}      Vacuum   {ring['vacuum']:,}      "
                  "Dashed lines indicate ±004 in overlapping disks.", fontsize=10, color=INK)
    fig.savefig(path, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path, help="Directory of the verified 128-group exposures")
    parser.add_argument("--output", type=Path, help="Optional separate output directory")
    args = parser.parse_args(argv)
    root = args.output or args.camera
    root.mkdir(parents=True, exist_ok=True)
    targets = [root/f for f in ("reconstruction.json", "reconstruction.npz", "reconstruction.png",
                                "diffraction.png")]
    if any(f.exists() for f in targets):
        parser.error("Choose a fresh output directory")
    result, data, frames = analyse(args.camera)
    _imaging_figure(targets[2], result, data, frames[0])
    _diffraction_figure(targets[3], result, *frames[1:])
    np.savez_compressed(targets[1], **data)
    result["registered_arrays_sha256"] = digest(targets[1])
    targets[0].write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result["imaging"]["status"], result["imaging"]["si_hits"])
    print("35 to 45 mrad", result["diffraction"]["ring_35_45_mrad"])


if __name__ == "__main__":
    main()
