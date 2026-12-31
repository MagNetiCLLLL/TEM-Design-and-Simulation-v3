"""Audit the Normal geometric screen, mapped wave and counted Si [110] scan."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem import normal_default
from temsim.fem.detector_counts import audit_channels, load_scan
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.si110 import contrast
from temsim.physics.fem_source_sampling import landing_metrics


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _geometry(rays, report):
    """Measure the radial tails and fit correlations without moving a single ray."""
    weights = rays["current_uA"]
    w = weights/weights.sum()
    end = rays["end"]
    xy = (end[:, :2] - w @ end[:, :2])*1.e9
    radius2 = np.sum(xy*xy, axis=1)
    ms = float(w @ radius2)
    slope = end[:, 2:]
    de = rays["energy_eV"] - np.average(rays["energy_eV"], weights=w)
    sigma = float(np.sqrt(w @ de**2))
    r = .068  # Si [110] half-spacing, descriptive tail statistic for this dedicated scan.

    def share(mask):
        return dict(current_fraction=float(w[mask].sum()),
                    current_pA=float(weights[mask].sum()*1.e6),
                    second_moment_fraction=float(w[mask] @ radius2[mask]/ms))

    # Fit a common tangent offset first. The second regressor tests whether
    # energy-dependent radial displacement explains additional variance.
    # This is a projection of measured positions, never a corrected spot.
    def fit(*terms):
        design = np.stack([q-w @ q for q in terms], axis=-1)
        root = np.sqrt(w)[:, None]
        coefs = np.linalg.lstsq((design*root[:, :, None]).reshape(-1, len(terms)),
                                (xy*root).ravel(), rcond=None)[0]
        residual = xy-design @ coefs
        return float(1.-w @ np.sum(residual**2, axis=1)/ms)

    focus = fit(slope)
    both = fit(slope, slope*de[:, None])
    runs = []
    offset = 0
    for run in report["source_sampling"]["runs"]:
        stop = offset+run["emitted"]
        selected = (rays["ray_ids"] >= offset) & (rays["ray_ids"] < stop)
        values = landing_metrics(end[selected], weights[selected], rays["parent_ids"][selected],
                                 project_focus=False)
        runs.append(dict(run, arrivals=values["sample"], contribution_pA=values["sample_pA"],
                         d50_nm=values["d50_nm"], d95_nm=values["d95_nm"]))
        offset = stop
    return dict(energy_sigma_eV=sigma, screen_radius_nm=r, outside_screen_radius=share(radius2 > r*r),
                outside_250pm=share(radius2 > .25**2), beyond_one_energy_sigma=share(abs(de) > sigma),
                tangent_r2=focus, energy_slope_incremental_r2=both-focus, batches=runs)


def _line(axis, counts):
    """Keep the exact nominal test. Report nearby sampled peaks separately."""
    mid, quarter = len(axis)//2, len(axis)//4
    line = counts[mid].astype(float)
    nominal = [quarter, 3*quarter]
    peaks = [1+int(np.argmax(line[1:mid])), mid+1+int(np.argmax(line[mid+1:-1]))]
    local = [bool(line[i] > max(line[i-1], line[i+1])) for i in peaks]
    weak = min(line[peaks])
    return dict(contrast(counts), line_counts=counts[mid].tolist(),
                nominal_indices=nominal, nominal_counts=counts[mid, nominal].tolist(),
                peak_indices=peaks, peak_counts=counts[mid, peaks].tolist(), peak_is_local_maximum=local,
                pitch_pm=float(np.diff(axis)[0]*1000), peak_position_pm=(axis[peaks]*1000).tolist(),
                peak_offset_pm=((axis[peaks]-axis[nominal])*1000).tolist(),
                peak_spacing_pm=float(np.diff(axis[peaks])[0]*1000),
                midpoint_dip_relative_to_weaker_sampled_peak=float(1.-line[mid]/weak) if weak > 0 else None)


def _peaks_2d(axis, counts):
    """Report the strongest samples in each half and test the eight nominal neighbours."""
    mid, left = len(axis)//2, len(axis)//4
    rows = []
    for col, start, stop in ((left, 0, mid), (3*left, mid+1, len(axis))):
        region = counts[:, start:stop]
        y, x = np.unravel_index(int(region.argmax()), region.shape)
        x += start
        patch = counts[mid-1:mid+2, col-1:col+2].ravel()
        rows.append(dict(index_xy=[int(x), int(y)], peak_counts=int(counts[y, x]),
                         offset_xy_pm=[float(1000*(axis[x]-axis[col])), float(1000*(axis[y]-axis[mid]))],
                         nominal_above_eight_neighbors=bool(patch[4] > np.delete(patch, 4).max())))
    return rows


def _scan(illumination, scan):
    audit = audit_channels(scan)
    axis, ys, frames, meta = load_scan(scan/"si110.npz")
    normal_default.check_scan_source(illumination, scan, meta)
    if not np.array_equal(axis, ys):
        raise ValueError("The Si [110] audit requires a square scan with equal coordinates")
    image = frames["detected"]
    result = dict(audit=audit, line=_line(axis, image), peaks_2d=_peaks_2d(axis, image),
                  scan_registration=meta.get("scan_registration"),
                  wave={k:meta["wave"][k] for k in ("modes", "peak_xy_nm", "d50_nm", "d95_nm", "warnings")},
                  dwell_us=meta["dwell_us"], shot_seed=meta["shot_seed"], detector_mrad=meta["detector_mrad"])
    return result, axis, meta


def _check_origin(record):
    if not isinstance(record, dict) or record.get("method") != "vacuum-peak-v1":
        raise ValueError("Missing Normal vacuum peak registration")
    offsets = np.asarray([record.get(k) for k in
                          ("peak_before_xy_nm", "applied_shift_xy_nm", "peak_after_xy_nm")], float)
    pitch = record.get("pitch_nm", 0.)
    if (offsets.shape != (3, 2) or not np.isfinite(offsets).all() or not 0. < pitch < np.inf
            or not np.allclose(offsets[0], -offsets[1], rtol=0., atol=1.e-12)
            or np.max(abs(offsets[2])) > .05*pitch):
        raise ValueError("Incorrect scan displacement or residual vacuum peak")


def _check_receiver(folder, modes):
    """Require exactly the same traced receiver for the two incident origins."""
    fixed = ("canonical_mrad", "energy_eV", "hit", "stop_index", "stop_z_mm", "radius_mm")
    for i in range(1, modes+1):
        path = Path("channels")/f"mode-{i}.npz"
        with (np.load(folder/"haadf"/path) as shifted,
              np.load(folder/"unregistered"/path) as original):
            for key in fixed:
                if not np.array_equal(original[key], shifted[key], equal_nan=True):
                    raise ValueError(f"Different HAADF acceptance at mode {i}, {key}")


def measure(illumination, folder):
    report = normal_default.verify(illumination, load_profile(default_fem_profile()), dual_gap=None)
    with np.load(illumination/"landings.npz", allow_pickle=False) as archive:
        rays = dict(archive)
    geometry = _geometry(rays, report)
    waves = {}
    for bins in (16, 128):
        path = folder/f"wave{bins}"
        record = load_profile(path/"report.json")
        wave = record["wave"]
        if (record["field_sha256"] != report["field_sha256"]
                or record["landings_sha256"] != report["landings_sha256"]
                or record["wave_sha256"] != _digest(path/"wave.npz")
                or wave["modes"] != bins or wave["rays"] != report["sample"]
                or not np.isclose(wave["sample_pA"], report["sample_nA"]*1000, rtol=1.e-10)):
            raise ValueError(f"Wrong {bins}-group probe or current")
        with np.load(path/"wave.npz") as data:
            if not np.isclose(data["intensity_uA"].sum(), rays["current_uA"].sum(), atol=0., rtol=1.e-10):
                raise ValueError("Wave intensity does not integrate to the incident current")
        waves[str(bins)] = {k:wave[k] for k in ("sample_pA", "alpha95_mrad", "d50_nm", "d95_nm",
                                                  "min_effective_rays_per_channel",
                                                  "groups_under_100_effective_rays", "warnings")}
    haadf, axis, meta = _scan(illumination, folder/"haadf")
    _check_origin(haadf["scan_registration"])
    result = dict(schema="normal-100k-validation-v2", field_sha256=report["field_sha256"],
                  geometric_screen=report["geometric_screen"], probe=report["geometric_probe"],
                  geometry=geometry, waves=waves, haadf=haadf)
    if (folder/"unregistered").is_dir():
        control, x, original = _scan(illumination, folder/"unregistered")
        keys = ("cif_sha256", "thickness_nm", "pitch_nm", "pixels", "sample_pA", "projection",
                "column_separation_nm", "dwell_us", "shot_seed", "detector_mrad", "abtem")
        if (not np.array_equal(x, axis) or any(meta[k] != original[k] for k in keys)
                or haadf["wave"] != control["wave"] or control["scan_registration"] is not None
                or len(meta["modes"]) != len(original["modes"])):
            raise ValueError("The unregistered scan must use the same beam, grid, dose and detector")
        _check_receiver(folder, len(meta["modes"]))
        result["unregistered"] = control
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Contains wave16, wave128 and haadf")
    parser.add_argument("--illumination", type=Path, required=True)
    args = parser.parse_args(argv)
    result = measure(args.illumination, args.folder)
    (args.folder/"analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Illumination record", result["geometric_screen"]["status"])
    print("HAADF channel recount", result["haadf"]["audit"])
    print("HAADF central line", result["haadf"]["line"])


if __name__ == "__main__":
    main()
