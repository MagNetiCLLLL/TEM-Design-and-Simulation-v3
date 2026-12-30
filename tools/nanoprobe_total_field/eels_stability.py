"""Independent native-channel EELS checks with disjoint gun pairs and an unshifted blank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem import eels_mesh, eels_relay
from temsim.fem.eels import channels
from temsim.fem.eels_joint import load_result
from temsim.fem.eels_sensor import PSF_FWHM_PX, READ_NOISE_E, _comb, sensor
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker

from .eels_refinement import instrument

SPACING = 0.50
HALF_WINDOW = 0.005
FOLDS = 3
SEED = 512945


def partition(source_ids):
    """Keep antithetic partners together. Assign the extra loss without observing impacts."""
    source_ids = np.asarray(source_ids)
    if (
        source_ids.ndim != 1
        or len(source_ids) == 0
        or source_ids.dtype.kind not in "iu"
        or source_ids.min() < 0
        or np.unique(source_ids).size != len(source_ids)
    ):
        raise ValueError("Expected distinct zero-loss launch IDs")
    _, inverse = np.unique(source_ids // 2, return_inverse=True)
    rng = np.random.default_rng(SEED)
    fold = rng.permutation(int(inverse.max()) + 1)[inverse] % FOLDS
    shift = np.zeros(len(fold), dtype=bool)
    for index in range(FOLDS):
        ids = np.flatnonzero(fold == index)
        shift[rng.permutation(ids)[: len(ids) // 2]] = True
    return fold, shift


def assess(axis, signal, peaks, lines):
    """Keep the original nearest-maximum test. Also require a sustained valley."""
    result = _comb(peaks, lines, signal)
    result.update(median_ratio=None, spacing_ev=None, sustained=False)
    if not result["valley_ratios"]:
        return result
    i, j = sorted(result["channels"])
    k = i + int(np.argmin(signal[i : j + 1]))
    indices = np.flatnonzero(abs(axis - axis[k]) <= HALF_WINDOW + 1e-12)
    ratio = float(np.median(signal[indices]) / min(signal[i], signal[j]))
    full = bool(axis[i] < axis[k] - HALF_WINDOW and axis[k] + HALF_WINDOW < axis[j])
    spacing = float(axis[j] - axis[i])
    result.update(
        maxima_ev=[float(axis[i]), float(axis[j])],
        spacing_ev=spacing,
        bottom_ev=float(axis[k]),
        neighborhood_channels=indices.tolist(),
        complete_window=full,
        median_ratio=ratio,
        sustained=bool(result["resolved"] and full and ratio <= 0.2 and abs(spacing - SPACING) <= 0.05),
    )
    return result


def _read(report, arrays, coordinates, noise_seed):
    """Integrate each physical hit once. No energy cut, smoothing or response inversion."""
    x, y = coordinates.T
    axis = arrays["loss_axis_ev"]
    px, counts = channels(x, y, report["pitch_um"] * 0.001, report["pixels"], report["active_height_mm"])
    packet = {
        "detector_x_mm": x,
        "detector_y_mm": y,
        "counts": counts,
        "pixel": px,
        "calibrated": arrays["calibrated"],
        "loss_axis_ev": axis,
    }
    r = dict(report, detected=int(counts.sum()), emitted=len(x))
    stats, extra = sensor(r, packet, seed=noise_seed)
    anchor = report["sensor"]["peak_ev"]
    support = axis[packet["calibrated"]]
    if anchor is None or not support[0] < anchor < anchor + SPACING < support[-1]:
        raise ValueError("Both calibration maxima must fit inside the active strip")
    lines = [anchor, anchor + SPACING]
    signal = extra["readout_e"]
    result = assess(axis, signal, stats["peaks"], lines)
    # The global intensity maximum of each lobe can be offset from its
    # nearest significant local maximum for a discretely sampled gun.
    strongest = []
    for line in lines:
        candidates = [q for q in stats["peaks"] if abs(q["loss_ev"] - line) < 0.06]
        if candidates:
            strongest.append(max(candidates, key=lambda q: q["height"]))
    check = assess(axis, signal, strongest, lines)
    result.update(
        hits=stats["detected"],
        read_noise_seed=noise_seed,
        dominant=check,
        uncalibrated=stats["uncalibrated_hits"],
    )
    return result, {"hits": counts, "psf_e": extra["psf_e"], "readout_e": signal}


def _project(a, column, chosen, output):
    """Apply the calibration loss at the specimen, before every projector lens."""
    profile = load_profile(default_fem_profile())
    tracer, info = eels_relay.calibrate(eels_relay.assembly(profile))
    for key in ("mesh", "field_sha256", "currents_a", "drift_mm", "drift_radius_mm", "probe_reference_ev"):
        if info[key] != column["projector"][key]:
            raise ValueError("Projector settings changed since the unshifted exposure")
    ends, stops, _, _, _, _ = eels_relay.trace(
        tracer,
        a["specimen_out_mm"][chosen],
        a["specimen_incident_ev"][chosen] - SPACING,
        0,
        info["drift_mm"],
        info["drift_radius_mm"],
    )
    np.savez_compressed(
        output / "shifted.npz", source_ids=a["specimen_ids"][chosen], entrance=ends, stop=stops
    )
    return ends, stops == -1


def _trace(beam, blade, coordinates, energy, reached):
    result = np.full((len(reached), 2), np.nan)
    t, _ = beam.trace(coordinates[reached], energy[reached], blade=blade)
    hit = t[:, 0] == 0
    if not np.array_equal(hit, np.isfinite(t[:, 4:6]).all(axis=1)):
        raise ValueError("A stopped trajectory has detector coordinates")
    result[reached] = t[:, 4:6]
    return result


def _evaluate(r, data, ids, moved, fold, shifted_xy):
    """Rebuild both measured spectra in each disjoint group from strip coordinates."""
    rows = np.full(r["column"]["emitted"], -1, dtype=np.int64)
    rows[data["source_ids"]] = np.arange(len(data["source_ids"]))
    idx = rows[ids]
    reached = idx >= 0
    unchanged = np.full((len(ids), 2), np.nan)
    for dim, k in enumerate(("detector_x_mm", "detector_y_mm")):
        unchanged[reached, dim] = data[k][idx[reached]]
    shifted = unchanged.copy()
    shifted[moved] = shifted_xy
    cases, spectra = [], {}
    for index in range(FOLDS):
        mask = fold == index
        row = {"fold": index, "total": int(mask.sum()), "shifted": int(moved[mask].sum())}
        for kind, xy, seed in (("blank", unchanged, 6740 + index), ("doublet", shifted, 6840 + index)):
            metrics, traces = _read(r, data, xy[mask], seed)
            row[kind] = metrics
            spectra.update({f"{index}_{kind}_{key}": value for key, value in traces.items()})
        row["pass"] = bool(
            row["doublet"]["sustained"]
            and row["doublet"]["dominant"]["sustained"]
            and row["doublet"]["uncalibrated"] == 0
            and not row["blank"]["resolved"]
            and not row["blank"]["dominant"]["resolved"]
            and row["blank"]["uncalibrated"] == 0
        )
        cases.append(row)
    return cases, spectra


def check(exposures, field, output, *, specimen=True):
    """Compare like-for-like, including any loss at a physical stop after the energy shift."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report, a = load_result(exposures[0])
    col = report["column"]
    if not eels_mesh.is_fixed(report["field"]) or not eels_mesh.fixed_column(col):
        raise ValueError("Fixed meshes required")
    zero = np.flatnonzero(a["specimen_loss_ev"] == 0)
    ids = a["specimen_ids"][zero]
    fold, moved = partition(ids)
    # Map by launch ID, not by trajectory display order. Upstream losses
    # remain part of the reported population even when a ray is stopped.
    if specimen:
        entrance, good = _project(a, col, zero[moved], output)
    else:
        lookup = np.full(col["emitted"], -1, dtype=np.int64)
        lookup[a["source_ids"]] = np.arange(len(a["source_ids"]))
        rows = lookup[ids[moved]]
        entrance, good = a["entrance"][rows], rows >= 0
    shifted_energy = a["specimen_incident_ev"][zero[moved]] - SPACING
    archive = {"source_ids": ids, "fold": fold, "moved": moved}
    vacuum = col["specimen"].get("model") == "vacuum"
    injection = "Empty object plane before projection" if vacuum else "Si exit before projection"
    summary = {
        "schema": "vacuum-native-stability-v1" if vacuum else "si110-native-stability-v1",
        "source_seed": col["illumination_seed"],
        "scattering_seed": col["specimen"]["seed"],
        "launched": col["emitted"],
        "energy_shift_at": injection if specimen else "spectrometer entrance",
        "spacing_ev": SPACING,
        "half_window_ev": HALF_WINDOW,
        "assignment_seed": SEED,
        "zero_at_specimen": len(zero),
        "shifted": int(moved.sum()),
        "shifted_projector_survivors": int(good.sum()),
        "settings": {},
    }
    for folder in exposures:
        r, data = load_result(folder)
        name = Path(folder).name
        if (
            name in summary["settings"]
            or r["column"] != col
            or r["field"]["digest"] != report["field"]["digest"]
            or r["slit_ev"] is not None
            or r["sensor"]["read_noise_e"] != READ_NOISE_E
            or r["sensor"]["psf_fwhm_px"] != PSF_FWHM_PX
            or any(
                not np.array_equal(data[key], a[key])
                for key in (
                    "specimen_ids",
                    "source_ids",
                    "energy_ev",
                    "loss_ev",
                    "entrance",
                    "specimen_out_mm",
                )
            )
        ):
            raise ValueError("A detector setting changed the incident beam or detector response")
        instrument_model, blade = instrument(r, field)
        if r["field"]["digest"] != instrument_model.meta["digest"]:
            raise ValueError("Wrong solved spectrometer field")
        shifted = _trace(instrument_model, blade, entrance, shifted_energy, good)
        archive[name + "_shifted_xy_mm"] = shifted
        archive[name + "_axis_ev"] = data["loss_axis_ev"]
        cases, spectra = _evaluate(r, data, ids, moved, fold, shifted)
        archive.update({name + "_" + key: value for key, value in spectra.items()})
        for index, row in enumerate(cases):
            print(
                name,
                index,
                row["doublet"]["hits"],
                row["doublet"]["median_ratio"],
                row["doublet"]["dominant"]["median_ratio"],
                row["pass"],
                flush=True,
            )
        summary["settings"][name] = {
            "exposure": r["sha256"],
            "cases": cases,
            "stable": all(q["pass"] for q in cases),
        }
    np.savez_compressed(output / "stability.npz", **archive)
    for stem in ("stability", "shifted"):
        path = output / (stem + ".npz")
        if path.exists():
            summary[stem + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "stability.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return summary


def verify(folder, exposures):
    """Recount archived calibration impacts and reproduce the signed readouts and scores."""
    folder = Path(folder)
    info = json.loads((folder / "stability.json").read_text(encoding="utf8"))
    if set(info["settings"]) != {Path(d).name for d in exposures}:
        raise ValueError("Supply all measured settings")
    for stem in ("stability", "shifted"):
        if stem == "shifted" and info["energy_shift_at"] == "spectrometer entrance":
            continue
        if hashlib.sha256((folder / (stem + ".npz")).read_bytes()).hexdigest() != info[stem + "_sha256"]:
            raise ValueError("Changed calibration data")
    with np.load(folder / "stability.npz", allow_pickle=False) as z:
        for path in exposures:
            name = Path(path).name
            r, a = load_result(path)
            ids = a["specimen_ids"][a["specimen_loss_ev"] == 0]
            fold, moved = partition(ids)
            results = info["settings"][name]
            if (
                results["exposure"] != r["sha256"]
                or info["spacing_ev"] != SPACING
                or info["half_window_ev"] != HALF_WINDOW
                or info["assignment_seed"] != SEED
                or not np.array_equal(z["source_ids"], ids)
                or not np.array_equal(z["moved"], moved)
                or not np.array_equal(z["fold"], fold)
                or not np.array_equal(z[name + "_axis_ev"], a["loss_axis_ev"])
            ):
                raise ValueError("Changed source, detector or calibration partition")
            xy = z[name + "_shifted_xy_mm"]
            if info["energy_shift_at"] != "spectrometer entrance":
                with np.load(folder / "shifted.npz", allow_pickle=False) as extra:
                    reached = extra["stop"] == -1
                    if (
                        not np.array_equal(extra["source_ids"], ids[moved])
                        or int(reached.sum()) != info["shifted_projector_survivors"]
                        or np.isfinite(xy[~reached]).any()
                    ):
                        raise ValueError("Shifted projector and detector histories disagree")
            cases, spectra = _evaluate(r, a, ids, moved, fold, xy)
            if (
                cases != results["cases"]
                or results["stable"] != all(t["pass"] for t in cases)
                or any(not np.array_equal(z[name + "_" + k], v) for k, v in spectra.items())
            ):
                raise ValueError("Native calibration recount or stability check failed")
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("exposures", type=Path, nargs="+")
    p.add_argument("--at-entrance", action="store_true", help="Repeat the earlier entrance-only calibration")
    p.add_argument(
        "--verify", action="store_true", help="Recount existing calibration records without tracing"
    )
    args = p.parse_args()
    if args.verify:
        verify(args.output, args.exposures)
        print("Calibration impacts, native readouts and pass flags verified")
        return
    limit_worker()
    check(args.exposures, args.field, args.output, specimen=not args.at_entrance)


if __name__ == "__main__":
    main()
