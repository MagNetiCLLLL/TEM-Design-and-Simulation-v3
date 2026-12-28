"""Measure the full-bandwidth wave at the specimen from a default Normal replay.

The replay supplies one C3 entrance and one specimen state per surviving
launch. Keep the matched states and their absolute weights intact. Repeat
the measurement with --bins 16 to check sensitivity to energy grouping.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem import normal_default
from temsim.fem.diffraction import _groups
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.physics.fem_source_sampling import landing_metrics

if __package__:
    from . import normal_wave as nw
else:
    import normal_wave as nw


def _check_arrivals(rays, report):
    """Guard the entrance plane, arrival identities and measured specimen geometry."""
    n = report["sample"]
    if ("entrance" not in rays or rays["entrance"].shape != (n, 4)
            or not np.isfinite(rays["entrance"]).all()
            or float(rays.get("entrance_z_m", 0.)) != .860):
        raise ValueError("Retrace Normal with the matched C3 entrance states at 860 mm")
    parents = rays["parent_ids"]
    ids = rays["ray_ids"]
    if (parents.shape != (n,) or parents.dtype.kind not in "iu" or np.any(parents < 0)
            or ids.shape != (n,) or np.any(ids[1:] <= ids[:-1])
            or rays["energy_eV"].shape != (n,) or not np.isfinite(rays["energy_eV"]).all()
            or np.any(rays["energy_eV"] <= 0.) or not np.isfinite(float(rays["axial_field_T"]))):
        raise ValueError("Missing or invalid Normal landing identities, energies or axial field")
    geometric = landing_metrics(rays["end"], rays["current_uA"], parents, project_focus=False)
    geometric.pop("linear_focus")
    for key in ("sample_pA", "d50_nm", "d95_nm", "rms_radius_nm", "alpha95_mrad"):
        if not np.isclose(geometric[key], report["geometric_probe"][key], atol=1.e-12, rtol=1.e-10):
            raise ValueError(f"Recomputed geometric probe differs from the replay at {key}")
    return geometric


def _audit_modes(rays, wave, bins):
    """Check the incoherent sum against the full accepted spectrum, including sparse groups."""
    weights, energies = rays["current_uA"], rays["energy_eV"]
    labels = _groups(energies, weights, None, bins, max_bins=128)
    rows = wave["mode_diagnostics"]
    if len(rows) != bins or not np.array_equal(np.unique(labels), np.arange(bins)):
        raise ValueError("Incomplete energy grouping. Identical energies must stay together.")
    for label, row in enumerate(rows):
        use = labels == label
        current = weights[use]
        mean = np.average(energies[use], weights=current)
        if (row["mode_id"] != label
                or not np.isclose(row["current_uA"], current.sum(), rtol=1.e-12, atol=0.)
                or not np.isclose(row["energy_eV"], mean, rtol=0., atol=1.e-8)):
            raise ValueError(f"Energy group {label} does not match the accepted spectrum")
        row["arrivals"] = int(use.sum())
        row["distinct_parents"] = int(np.unique(rays["parent_ids"][use]).size)
    wave["groups_under_100_effective_rays"] = sum(row["effective_rays"] < 100 for row in rows)


def solve(directory, output, *, bins=128):
    if output.exists():
        raise FileExistsError(output)
    profile = load_profile(default_fem_profile())
    report = normal_default.verify(directory, profile, dual_gap=None)
    with np.load(directory / "landings.npz", allow_pickle=False) as data:
        rays = dict(data)
    geometric = _check_arrivals(rays, report)
    print(f"Normal: {report['sample']} arrivals, {geometric['sample_pA']:.9f} pA, {bins} energy groups",
          flush=True)
    # Identical fit orders, frequency sampling, full bandwidth and incoherent
    # translation model to the high-statistics Normal sixfold study.
    wave, axis, image = nw.measure(rays, pixels=1536, pitch=.004, bins=bins)
    _audit_modes(rays, wave, bins)
    row = dict(
        schema="normal-default-wave-v1",
        scope="One weighted Normal replay at the physical specimen plane. No additional azimuths. "
              "The fitted-pupil intensity estimates the vacuum probe. HAADF counts require a separate scan.",
        source=dict(count=report["emitted"], sample=report["sample"], sampling=report["source_sampling"],
                    distinct_parents=int(np.unique(rays["parent_ids"]).size),
                    source_sha256=report["source_sha256"]),
        specimen_z_mm=report["sample_z_mm"], entrance_z_m=float(rays["entrance_z_m"]),
        field_sha256=report["field_sha256"], landings_sha256=report["landings_sha256"],
        geometry=report["illumination"]["geometry"],
        relay_sha256=nw._sha(normal_default.relay_path()), ray=geometric, wave=wave)
    output.mkdir(parents=True)
    path = output / "wave.npz"
    np.savez_compressed(path, x_nm=axis, intensity_uA=image, centroid_xy_nm=wave["centroid_xy_nm"],
                        modes=wave["modes"], field_sha256=row["field_sha256"], landings_sha256=row["landings_sha256"])
    row["wave_sha256"] = nw._sha(path)
    nw._save(output / "report.json", row)
    print(f"Wave D50 {wave['d50_nm']*1000:.3f} pm, D95 {wave['d95_nm']*1000:.3f} pm, "
          f"alpha95 {wave['alpha95_mrad']:.5f} mrad, {wave['sample_pA']:.9f} pA")
    for warning in wave["warnings"]:
        print("Warning:", warning)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for report.json and wave.npz")
    parser.add_argument("--illumination", type=Path, required=True,
                        help="Directory from a fresh default replay")
    parser.add_argument("--bins", type=int, choices=(16, 128), default=128)
    args = parser.parse_args(argv)
    limit_worker()
    solve(args.illumination, args.output, bins=args.bins)


if __name__ == "__main__":
    main()
