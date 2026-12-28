"""Repeat the bare 60 um C2 Hard-Edge FEM probe, with paired emission and nested budgets.

Run from the checkout root with PYTHONPATH=src. The angular nets resample
the verified tip archive without changing its total current or fitting the
relay. No archived landings are used. Only the incident probe is tracked.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import restrict_aperture
from temsim.fem.diffraction import calculate_probe
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.probe_aberrations import analyse_probe, check_pairs
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.relay import reference, trial_table
from temsim.fem.resources import limit_worker
from temsim.physics.fem_source_sampling import angular_quadrature, landing_metrics

if __package__:
    from .population_trace import _column, _gun
    from .sampling_study import prepare_launches
else:
    from population_trace import _column, _gun
    from sampling_study import prepare_launches


INSERT_UM = 60.
SCHEDULE = ((4096, 1249), (16384, 1259))


def trace(profile, relay, count, seed):
    """Retain endpoint identity and absolute weights from tip through specimen."""
    def gun(phase, weights, electric, magnetic, stops, exit_m):
        return _gun(phase, weights, electric, magnetic, stops, exit_m, record=False)

    mesh, table, exits, ids, _, weights, parents, strata = prepare_launches(
        profile, [count], 1, seed, trial=relay, gun_trace=gun)
    request = load_profile(input_file(profile, "electrodes"))["request"]
    foil, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
    restrict_aperture(mesh, foil, INSERT_UM)
    rays = {}
    end, loss, _ = _column(mesh, table, exits, np.array([0, len(mesh["z"])-1]), specimen=rays, chunk=2048)
    live = loss == -1
    landed = ids[live]
    rays.update(end=end[live], current_uA=weights[landed], ray_ids=landed, parent_ids=parents[landed],
                field_sha256=table["field_sha"], seed=seed, emitted=count, gun_exit=ids, loss=loss, bands=strata)
    return rays


def source_at_budget(profile, count, seed):
    from temsim.fem.profiles import paired_tip_population
    source = load_profile(input_file(profile, "source_profile"))
    with np.load(input_file(profile, "original_source"), allow_pickle=False) as archive:
        phase, weights, digest = paired_tip_population(
            archive["phase"], archive["weight_uA"], sampling=source.get("source_sampling"))
    if digest != profile["source_phase_current_sha256"]:
        raise ValueError("Source archive changed")
    cap = load_profile(input_file(profile, "electrodes"))["request"]["cathode_geometry"]
    return angular_quadrature(phase, weights, cap["apex_radius_nm"], count, seed)


def nested_ids(full, small):
    """Match a smaller scrambled net to exact prefixes of the four strata."""
    phase, current, parents, bands = full
    x, w, p, b = small
    index = np.concatenate([np.flatnonzero(bands == k)[:np.count_nonzero(b == k)] for k in range(4)])
    if (not np.array_equal(phase[index], x) or not np.array_equal(parents[index], p)
            or not np.array_equal(bands[index], b) or not np.array_equal(current[index]*len(phase)/len(x), w)):
        raise ValueError("The requested nested launch is not a verified prefix of the larger quadrature")
    return index


def one_budget(profile, rays, full, count):
    """Reintegrate the original current in each stratum, never after selection."""
    seed, original = int(rays["seed"]), int(rays["emitted"])
    small = full if count == original else source_at_budget(profile, count, seed)
    index = nested_ids(full, small)
    _, weights, parents, strata = small
    if not np.isclose(weights.sum(), profile["source_current_uA"], atol=0., rtol=1.e-12):
        raise ValueError("Angular refinement changed total emitted current")
    new_ids = np.full(original, -1, int)
    new_ids[index] = np.arange(count)
    landed = new_ids[rays["ray_ids"]]
    take = landed >= 0
    landed = landed[take]
    entering = new_ids[rays["gun_exit"]]
    entering = entering[entering >= 0]
    current = weights[landed]
    selected = dict(end=rays["end"][take], energy_eV=rays["energy_eV"][take],
                    current_uA=current, parent_ids=parents[landed], ray_ids=landed,
                    axial_field_T=rays["axial_field_T"])
    geometry = landing_metrics(selected["end"], current, selected["parent_ids"])
    wave = analyse_probe(selected)
    # Double the FFT-cell width while retaining the real-space pitch, so
    # the angular grid is twice as fine without changing the launch sample.
    control = calculate_probe(selected["end"], current, selected["energy_eV"],
                              ray_ids=landed, axial_field_T=float(rays["axial_field_T"]),
                              pixels=2*wave["pixels"], pitch_nm=wave["pitch_nm"],
                              energy_bins=3, phase_order=6).metrics
    keys = ("pixels", "fwhm_nm", "d50_nm", "d95_nm", "alpha95_mrad", "spectral_edge_mrad", "warnings")
    return dict(emitted=count, seed=seed, nested_in=original if count != original else None,
                gun_exit=len(entering), gun_unpaired=int(np.count_nonzero(~np.isin(entering^1, entering))),
                specimen_unpaired=int(np.count_nonzero(~np.isin(landed^1, landed))),
                landed_per_stratum=np.bincount(strata[landed], minlength=4).tolist(),
                current_pA_per_stratum=(np.bincount(strata[landed], weights=current, minlength=4)*1.e6).tolist(),
                geometry=geometry, wave=wave, finer_angular_grid={k: control[k] for k in keys})


def assemble(profile, relay, traces, symmetry):
    rows = []
    for rays in traces:
        n, seed = int(rays["emitted"]), int(rays["seed"])
        full = source_at_budget(profile, n, seed)
        _, w, parents, bands = full
        ids = rays["ray_ids"]
        if (str(rays["field_sha256"]) != symmetry["field_sha256"] or symmetry["aperture_um"] != INSERT_UM
                or not np.array_equal(rays["gun_exit"][rays["loss"] == -1], ids)
                or not np.array_equal(bands, rays["bands"])
                or not np.array_equal(w[ids], rays["current_uA"])
                or not np.array_equal(parents[ids], rays["parent_ids"])):
            raise ValueError("Launch, transmission, field or C2 insert mismatch")
        for count in [size for size in (4096, 8192) if size < n] + [n]:
            rows.append(one_budget(profile, rays, full, count))
    return dict(schema="fem-probe-aberrations-v1", reference=reference(profile),
                field_sha256=symmetry["field_sha256"], relay=relay, aperture_um=INSERT_UM,
                scope="Incident STEM probe only. Full bandwidth, no phase plate. The verified 3-D linear "
                      "hard-edge magnetic basis and empirical tip radius and energy law remain fixed. "
                      "This does not test nonlinear magnetics or detector resolution.",
                units="FWHM and encircled-power diameters in nm, alpha95 in mrad. Geometry uses mechanical "
                      "slopes and wave uses the angular power distribution in the local symmetric gauge.",
                terms="Three incoherently added energy bands. W = sum Cnm alpha^(n+1) cos(m(phi-azimuth))/(n+1), "
                      "alpha = wavelength * |q-q0| at each pupil centre, P proportional to exp(-2 pi i W/wavelength). "
                      "Cnm in nm, signed for m=0 and magnitudes otherwise. Phase degree 6 gives geometric order 5. "
                      "Parent jackknife uses fixed band, origin and radius and is a sensitivity, not a confidence interval.",
                sampling="Fresh paired scrambled Sobol angular nets. Same-seed prefixes matched exactly in phase "
                         "space, parent ID and current before stops. Different seeds are independent scrambles. "
                         "Changing the net also changes the equal-current energy bands. Angular refinement cannot "
                         "establish the absolute pupil boundary or calibrate individual lens aberrations.",
                symmetry_definition="Position sum before the first odd harmonic and with the field rotated by pi. "
                                    "The unrotated specimen vector sum can include real hexapole deflection.",
                symmetry=symmetry, populations=rows)


def write_report(path, report):
    """Keep a compact coefficient sheet next to the full diagnostic record."""
    sheet = path.with_suffix(".csv")
    if path.suffix != ".json" or path.exists() or sheet.exists():
        raise ValueError("Use a new .json output and a vacant companion .csv path")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    with sheet.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Emitted", "Seed", "Arrival count", "Energy band", "Mean energy (eV)", "Band rays",
                         "Coefficient", "Signed m=0 or magnitude", "Parent jackknife scale", "Unit",
                         "Azimuth (deg)", "Edge phase (rad)"])
        for row in report["populations"]:
            wave = row["wave"]
            for band in wave["bands"]:
                for term, values in band["terms"].items():
                    unit = (0, 0, 0, 1, 1, 2)[int(term[1])]
                    divisor = 1000**unit
                    writer.writerow([row["emitted"], row["seed"], wave["rays"], band["mode_id"],
                                     band["energy_eV"], band["rays"], term, values["value_nm"]/divisor,
                                     values["jackknife_nm"]/divisor, ("nm", "um", "mm")[unit],
                                     values["azimuth_deg"], values["edge_phase_rad"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Use a new .json output and a vacant companion .csv path")
    limit_worker()
    path = default_fem_profile()
    profile = load_profile(path)
    relay = load_profile(path.with_name("plate-design.json"))["relay"]
    field = trial_table(profile, load_bore_table(profile, "column"), relay)
    pairs = check_pairs(profile, field, INSERT_UM)
    del field
    traces = (trace(profile, relay, n, seed) for n, seed in SCHEDULE)
    report = assemble(profile, relay, traces, pairs)
    write_report(args.output, report)
    print("Rotation issues", pairs["issues"])
    for row in report["populations"]:
        wave = row["wave"]
        print(row["emitted"], row["seed"], wave["rays"], wave["fwhm_nm"], wave["alpha95_mrad"])


if __name__ == "__main__":
    main()
