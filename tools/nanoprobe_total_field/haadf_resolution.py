"""Recount a registered Si [110] scan and check its energy modes against the FEM arrivals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from temsim.fem.detector_counts import audit_channels, load_scan
from temsim.fem.diffraction import _groups
from temsim.fem.profiles import load_profile
from temsim.fem.tem_exit import silicon_110_unit
from temsim.paths import BUNDLED_SI_CIF

if __package__:
    from .normal_default_check import _check_origin, _digest, _scan
else:
    from normal_default_check import _check_origin, _digest, _scan


def _check_spectrum(weights, energy, meta):
    """Test both the incident pupil and the detector against each arrival group."""
    wave = meta["wave"]
    count = len(meta["modes"])
    labels = _groups(energy, weights, None, count)
    if (count != wave["modes"] or len(wave["mode_diagnostics"]) != count
            or wave["rays"] != meta["arrivals"] or len(weights) != wave["rays"]
            or not np.array_equal(np.unique(labels), np.arange(count))
            or not np.isclose(wave["sample_pA"], meta["sample_pA"], rtol=1.e-10, atol=0.)):
        raise ValueError("Incomplete incident wave or energy groups")
    rows = []
    for i, (pupil, detector) in enumerate(zip(wave["mode_diagnostics"], meta["modes"], strict=True)):
        use = labels == i
        current = weights[use].sum()
        mean = np.average(energy[use], weights=weights[use])
        if (pupil["mode_id"] != i or pupil["rays"] != int(use.sum())
                or any(not np.isclose(entry["energy_eV"], mean, rtol=0., atol=1.e-8)
                       or not np.isclose(entry["current_uA"], current, rtol=1.e-12, atol=0.)
                       for entry in (pupil, detector))):
            raise ValueError(f"Energy group {i} differs from the specimen arrivals")
        rows.append(dict(arrivals=int(use.sum()), sample_pA=float(current*1.e6), energy_eV=float(mean)))
    return rows


def _nominal_columns(axis, separation, line):
    """Compare fixed sites to the midpoint without searching for peaks in the data."""
    if (len(axis) < 17 or len(axis) % 4 != 1 or separation <= 0
            or not np.allclose(axis, np.linspace(-separation, separation, len(axis)), rtol=0., atol=1.e-12)):
        raise ValueError("Nominal Si column coordinates do not match the scan grid")
    mid = len(axis)//2
    center = line[mid]
    sites = []
    for i in (mid//2, mid+mid//2):
        value = line[i]
        # For independent Poisson counts the variance of their difference
        # equals the sum of their means. This is a noise scale, not a gate.
        scale = np.sqrt(value+center)
        sites.append(dict(position_pm=float(axis[i]*1000.), detected=value,
                          margin_over_larger_line_neighbor=value-max(line[i-1], line[i+1]),
                          excess_over_midpoint=value-center,
                          excess_in_shot_noise_units=float((value-center)/scale) if scale else None))
    return dict(separation_pm=separation*1000., midpoint_detected=center, sites=sites)


def measure(illumination, scan):
    result, axis, meta = _scan(illumination, scan)
    _check_origin(result["scan_registration"])
    atoms, half_a = silicon_110_unit(meta["pitch_nm"]*meta["pixels"]*10.)
    if (meta["cif_sha256"] != _digest(BUNDLED_SI_CIF)
            or not np.isclose(half_a/5., meta["column_separation_nm"], rtol=0., atol=1.e-12)
            or not np.isclose(atoms.cell[2, 2]/10., meta["thickness_nm"], rtol=0., atol=1.e-12)):
        raise ValueError("Si lattice or specimen thickness differs from the scan")
    source = load_profile(illumination/"result.json")
    plan = source["illumination"]
    if (meta["sample_z_mm"] != source["sample_z_mm"] or plan["field_sha256"] != meta["field_sha256"]
            or plan["reference"] != meta["reference"]):
        raise ValueError("Specimen plane or field identity differs from the illumination")
    with np.load(illumination/"landings.npz", allow_pickle=False) as rays:
        groups = _check_spectrum(rays["current_uA"], rays["energy_eV"], meta)
    result.update(schema="si110-haadf-resolution-v1",
                  source=dict(geometry=plan["geometry"], mode=plan["mode"], lenses_A=plan["lenses_A"],
                              foil_diameter_um=plan["foil_diameter_um"], emitted=meta["emitted"],
                              arrivals=meta["arrivals"], sample_pA=meta["sample_pA"],
                              field_sha256=source["field_sha256"], landings_sha256=source["landings_sha256"]),
                  specimen_z_mm=meta["sample_z_mm"], thickness_nm=meta["thickness_nm"], energy_groups=groups,
                  pixels=meta["pixels"], pitch_nm=meta["pitch_nm"], multislice=meta["wave"].get("multislice"),
                  nominal=_nominal_columns(axis, meta["column_separation_nm"], result["line"]["line_counts"]),
                  calibration=meta["projection"]["validation"]["status"],
                  camera_length_mm=meta["projection"]["calibration"]["camera_length_mm"],
                  scope=meta["scope"], scan_sha256=_digest(scan/"si110.npz"))
    return result


def export(illumination, scan, output):
    """Save a portable integer recount, leaving the full landing archive in the source folder."""
    result = measure(illumination, scan)
    if _digest(scan/"si110.png") != load_profile(scan/"si110.json")["plot_sha256"]:
        raise ValueError("The Si image has changed since the detector scan")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("si110.npz", "si110.png"):
        shutil.copyfile(scan/name, output/name)
    (output/"channels").mkdir()
    for path in (scan/"channels").glob("*.npz"):
        shutil.copyfile(path, output/"channels"/path.name)
    if audit_channels(output) != result["audit"] or _digest(output/"si110.npz") != result["scan_sha256"]:
        raise ValueError("The copied scan does not reproduce the detector recount")
    (output/"resolution.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


def compare(before, after, path):
    """Use a common linear color scale and unfiltered hit counts at equal dwell time."""
    from matplotlib.figure import Figure

    scans = []
    for directory in (before, after):
        audit_channels(directory)
        axis, _, images, meta = load_scan(directory/"si110.npz")
        scans.append((axis, images["detected"], meta))
    x, a, first = scans[0]
    y, b, second = scans[1]
    keys = ("cif_sha256", "thickness_nm", "pixels", "pitch_nm", "dwell_us", "shot_seed", "emitted")
    if (not np.array_equal(x, y) or any(first[k] != second[k] for k in keys)
            or len(first["modes"]) != len(second["modes"])
            or first["projection"]["geometry"] != second["projection"]["geometry"]):
        raise ValueError("Require matching specimen, scan grid, exposure and detector")
    x = x*1000.
    extent = x[-1]+(x[1]-x[0])/2
    maximum = int(max(a.max(), b.max()))
    fig = Figure(figsize=(12.4, 4.4), layout="constrained")
    left, right, line = fig.subplots(1, 3, width_ratios=[1, 1, 1.25])
    for ax, label, counts, meta, style, color in (
            (left, "Initial B", a, first, "o--", "#5d6d84"),
            (right, "Retuned B", b, second, "s-", "#00796b")):
        panel = ax.imshow(counts, vmin=0., vmax=maximum, cmap="inferno", interpolation="none",
                          origin="lower", extent=(-extent, extent, -extent, extent))
        ax.set(title=f"{label}  ·  {meta['sample_pA']:.2f} pA", xlabel="[001] (pm)")
        line.plot(x, counts[len(x)//2], style, color=color, ms=4, label=label)
    left.set_ylabel("[1,−1,0] (pm)")
    fig.colorbar(panel, ax=[left, right], orientation="horizontal", shrink=.75, label="Electrons per dwell")
    for column in (-x[-1]/2, x[-1]/2):
        line.axvline(column, ymin=.18, color="#475569", lw=1, ls=":", alpha=.6)
    line.set(xlabel="[001] (pm)", ylabel="Electrons per dwell", title="Central line through the Si pair")
    line.set_ylim(bottom=0.)
    line.grid(alpha=.15)
    line.legend(loc="lower center", ncols=2, frameon=False)
    fig.suptitle(f"Si [110] HAADF   ·   {len(x)} × {len(x)} scan   ·   {first['dwell_us']:g} µs per dwell")
    fig.savefig(path, dpi=160)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New folder for the count records, image and resolution report")
    parser.add_argument("--illumination", type=Path, required=True)
    parser.add_argument("--scan", type=Path, required=True, help="Completed si110_image.py output")
    parser.add_argument("--compare", type=Path, help="Optional initial B archive for a common-scale figure")
    args = parser.parse_args(argv)
    result = export(args.illumination, args.scan, args.output)
    if args.compare:
        compare(args.compare, args.output, args.output/"comparison.png")
    print("Recount", result["audit"])
    print("Nominal columns", result["nominal"])
    print("2D peaks", result["peaks_2d"])


if __name__ == "__main__":
    main()
