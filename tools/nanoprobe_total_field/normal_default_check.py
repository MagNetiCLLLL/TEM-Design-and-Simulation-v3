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
    r = .5*report["geometric_screen"]["criteria"]["d95_nm"]["maximum"]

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


def measure(illumination, folder):
    report = normal_default.verify(illumination, load_profile(default_fem_profile()))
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
    scan = folder/"haadf"
    audit = audit_channels(scan)
    axis, _, frames, meta = load_scan(scan/"si110.npz")
    normal_default.check_scan_source(illumination, scan, meta)
    return dict(schema="normal-100k-validation-v1", field_sha256=report["field_sha256"],
                geometric_screen=report["geometric_screen"], probe=report["geometric_probe"],
                geometry=geometry, waves=waves, haadf=dict(audit=audit, line=_line(axis, frames["detected"]),
                    wave={k:meta["wave"][k] for k in ("modes", "peak_xy_nm", "d50_nm", "d95_nm", "warnings")},
                    dwell_us=meta["dwell_us"], shot_seed=meta["shot_seed"], detector_mrad=meta["detector_mrad"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Contains wave16, wave128 and haadf")
    parser.add_argument("--illumination", type=Path, default=normal_default.preview_dir())
    args = parser.parse_args(argv)
    result = measure(args.illumination, args.folder)
    (args.folder/"analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Geometric screen", result["geometric_screen"]["status"])
    print("HAADF channel recount", result["haadf"]["audit"])
    print("HAADF central line", result["haadf"]["line"])


if __name__ == "__main__":
    main()
