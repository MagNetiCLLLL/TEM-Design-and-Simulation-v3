"""Screen C1/C2 settings against three illumination references without retracing the gun.

One normalised point-source ray is projected in the Larmor frame. Its zeros
are candidate conjugates, not minima of a finite current-weighted beam.
Run with PYTHONPATH=src. No operating configuration is written.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c, e, m_e
from scipy.interpolate import CubicSpline

from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_gun_handoff
from temsim.fem.resources import limit_worker
from temsim.fem.window_study import WindowStudy
from temsim.optics.relative_crossovers import fem_microprobe_regions, fem_regions


def current_grid(step_a):
    """Signed exploratory currents in A. The first range fixes the global polarity."""
    if not np.isfinite(step_a) or not .15 <= step_a <= 10:
        raise ValueError("Specify 0.15 to 10 A, dividing the 10 A half-span exactly")
    half = round(10 / step_a)
    if not np.isclose(step_a * half, 10., atol=1.e-10, rtol=0):
        raise ValueError("Current grid step must divide 10 A exactly")
    axis = np.linspace(-10., 10., 2 * half + 1)
    return np.stack(np.meshgrid(axis - 10., axis, indexing="ij"), axis=-1).reshape(-1, 2)


def crossings(z_mm, fields, currents, energy_ev, source_mm, subdivisions):
    """Project a batch of [I1,I2] using [fixed Bz, C1 T/A, C2 T/A].

    At the exit the arbitrary meridional height is one and its derivative
    is set by the upstream point source. The field is cubically interpolated
    onto step midpoints. Integrate each frozen-strength step exactly, including
    the zero-field drift. Resolve at most one sign change per step.
    """
    z, fields, currents = (np.asarray(a, dtype=float) for a in (z_mm, fields, currents))
    if (z.ndim != 1 or z.size < 2 or np.any(np.diff(z) <= 0)
            or fields.shape != (3, len(z)) or currents.ndim != 2 or currents.shape[1] != 2
            or not len(currents) or not all(np.isfinite(a).all() for a in (z, fields, currents))
            or not np.isfinite([energy_ev, source_mm]).all() or not 0 < energy_ev
            or source_mm >= z[0] or type(subdivisions) is not int or not 1 <= subdivisions <= 16):
        raise ValueError("Invalid field grid, signed currents, energy, source or subdivisions")
    nodes = np.r_[np.linspace(z[:-1], z[1:], subdivisions, endpoint=False).T.ravel(), z[-1]]
    # Relativistic e/(2p), converted from 1/(T m) to 1/(T mm).
    factor = 1.e-3 * c / (2 * np.sqrt(energy_ev * (energy_ev + 2 * m_e * c*c/e)))
    strength = factor * CubicSpline(z, fields, axis=1)(.5 * (nodes[1:] + nodes[:-1]))
    x = np.ones(len(currents))
    slope = x / (z[0] - source_mm)
    roots = [[] for _ in currents]
    i1, i2 = currents.T
    for a, h, (base, b1, b2) in zip(nodes, np.diff(nodes), strength.T):
        k = base + b1 * i1 + b2 * i2
        phase = h * k
        if np.max(np.abs(phase)) >= np.pi / 2:
            raise ValueError("Unresolved phase advance. Increase subdivisions.")
        cosine = np.cos(phase)
        drift = h * np.sinc(phase / np.pi)
        after = cosine*x + drift*slope
        # Count a zero at the right end exactly once. The specimen is excluded.
        hit = np.flatnonzero((x != 0) & ((after == 0) | (np.signbit(x) != np.signbit(after))))
        for index in hit:
            angle = abs(phase[index])
            left, right = abs(x[index]), abs(after[index])
            t = (left / (left + right) if angle < 1.e-7 else
                 np.arctan2(left * np.sin(angle), right + left * np.cos(angle)) / angle)
            position = float(a + h*t)
            if position < z[-1] - 1.e-8:
                roots[index].append(position)
        slope = cosine*slope - k*k*drift*x
        x = after
    if not np.isfinite([x, slope]).all():
        raise ValueError("Non-finite meridional projection")
    return roots


def compare_mode(regions, currents, roots, nominal):
    """Rank the first two positive landmarks for Micro, first two rules for Nano.

    For Microprobe also check the zero-count intervals through the second
    requested landmark. Ties favour fewer downstream errors, then smaller
    changes from the archived currents. Index zero is the separate baseline.
    """
    names = list(regions)
    bounds = np.array([row["bounds_mm"] for row in regions.values()])
    target = np.array([row["expected_count"] for row in regions.values()])
    stop = names.index("c2_to_c3") + 1 if "c2_to_c3" in regions else np.flatnonzero(target)[1] + 1
    # Bin only open-interval roots. Preserve out-of-scope zeros in each raw list.
    counts = np.zeros((len(roots), len(names)), dtype=int)
    for j, (lo, hi) in enumerate(bounds):
        counts[:, j] = [sum(lo + 1.e-8 < p < hi - 1.e-8 for p in row) for row in roots]
    errors = abs(counts - target)
    early = errors[:, :stop].sum(axis=1)
    total = errors.sum(axis=1)
    displacement = np.sum((currents - nominal)**2, axis=1)
    best = 1 + int(np.lexsort((displacement[1:], total[1:], early[1:]))[0])

    def describe(i):
        intervals = {}
        for name, (lo, hi), expected, count in zip(names, bounds, target, counts[i]):
            intervals[name] = dict(bounds_mm=[float(lo), float(hi)], expected_count=int(expected),
                                   count=int(count), positions_mm=[p for p in roots[i] if lo+1.e-8 < p < hi-1.e-8])
        return dict(current_A=currents[i].tolist(), crossings_mm=roots[i], intervals=intervals,
                    early_match=bool(early[i] == 0), all_intervals_match=bool(total[i] == 0),
                    absolute_count_error=int(total[i]))

    return dict(early_regions=names[:stop], early_matches=int(np.count_nonzero(early[1:] == 0)),
                full_matches=int(np.count_nonzero(total[1:] == 0)),
                status=("sampled_match" if total[best] == 0 else "no_sampled_match"),
                baseline=describe(0), selected=describe(best))


def _field_basis(study, keys, sources, residual, smoothing, scope):
    """Keep all multipoles out of the on-axis round-lens projection."""
    off = dict.fromkeys(study.currents, 0.)
    adjusted = dict(residual_fraction=residual, smoothing_mm=smoothing)
    if scope == "all":
        adjusted_base = adjusted
    else:
        adjusted_base = dict(residual_fraction=study.summary()["residual_fraction"], smoothing_mm=smoothing)
    suppress = {key: 0. for key in off if key in keys or sources[key]["kind"] != "round"}
    fixed = study.axial(suppress, **adjusted_base)
    responses = [study.axial({**off, key: 1.}, **adjusted) for key in keys]
    return np.vstack((fixed, *responses))


def study(profile, *, source_mm=142.5, fractions=None, step_a=.5, subdivisions=2, scope="pair"):
    """Project a fixed source at the nominal voltage through the verified column."""
    fractions = (1., .5, .25) if fractions is None else tuple(fractions)
    if (scope not in ("pair", "all") or not fractions or fractions[0] != 1.
            or any(not 0 < f <= 1 for f in fractions) or len(set(fractions)) != len(fractions)):
        raise ValueError("Choose pair or all and unique fringe length fractions in (0,1], nominal first")
    grid = current_grid(step_a)
    gun = float(validate_gun_handoff(profile))
    surface = float(profile["specimen_upper_surface_z_mm"])
    electrodes = load_profile(input_file(profile, "electrodes"))
    if (electrodes["request_sha256"] != profile["electrode_request_sha256"]
            or electrodes["file_sha256"] != profile["assets"]["electric_fem"]["sha256"]):
        raise ValueError("Electrode input mismatch")
    request = electrodes["request"]
    foil, = [r for r in request["rings"] if r["key"] == "condenser_aperture_2"]
    c2 = 500 * (foil["start_m"] + foil["stop_m"])
    energy = float(request["high_tension_v"])
    with np.load(input_file(profile, "electric_fem"), allow_pickle=False) as electric:
        z = electric["z"] * 1000
        observed = (z >= gun) & (z <= surface)
        if (str(electric["sha"]) != electrodes["request_sha256"] or not observed.any()
                or not z[0] <= gun < c2 < surface <= z[-1]
                or not np.allclose(electric["voltage"][0, observed], energy, rtol=1.e-8)):
            raise ValueError("A constant on-axis column potential is required")
    geometry = load_profile(input_file(profile, "geometry_recipe"))
    planes = (geometry, gun, surface, c2)
    modes = {"nano_probe": fem_regions(*planes, large_angle=False),
             "nano_probe_large_angle": fem_regions(*planes, large_angle=True),
             "micro_probe": fem_microprobe_regions(*planes)}
    table = load_bore_table(profile, "column")
    window = WindowStudy(profile, table)
    summary = window.summary()
    z = table["z_m"] * 1000
    if not z[0] - 1.e-8 <= gun < surface <= z[-1] + 1.e-8:
        raise ValueError("Gun and specimen lie outside the magnetic grid")
    knots = np.r_[gun, z[(z > gun + 1.e-8) & (z < surface - 1.e-8)], surface]
    keys = []
    for lens in ("condenser_lens_1", "condenser_lens_2"):
        group = [k for k in window.currents if k.split("/")[0] == lens]
        if len(group) != 1:
            raise ValueError(f"Require one independently solved {lens} pack")
        keys.append(group[0])
    wa, wb = (summary["windows"][k] for k in keys)
    if (wa["gap_from_tip_mm"] != wb["gap_from_tip_mm"]
            or wa["bore_radius_mm"] != wb["bore_radius_mm"]):
        raise ValueError("This scan is for the shared-gap C1/C2 assembly only")
    nominal = np.array([window.currents[k] for k in keys])
    currents = np.vstack((nominal, grid))
    scans = []
    for fraction in fractions:
        residual = summary["residual_fraction"]**fraction
        basis = _field_basis(window, keys, geometry["recipe"]["sources"], residual,
                             summary["edge_smoothing_mm"], scope)
        fields = [np.interp(knots, z, row) for row in basis]
        roots = crossings(knots, fields, currents, energy, source_mm, subdivisions)
        comparisons = {k: compare_mode(v, currents, roots, nominal) for k, v in modes.items()}
        scans.append(dict(fringe_length_fraction=fraction, residual_fraction=residual,
                          fringe_length_mm=wa["decay_length_mm"]*fraction, modes=comparisons))
    return dict(schema="fem-paraxial-mode-projection-v1", reference=summary["reference"],
                electrode_request_sha256=profile["electrode_request_sha256"], energy_ev=energy,
                gun_exit_mm=gun, specimen_mm=surface, assumed_source_mm=source_mm, c2_aperture_mm=c2,
                gap_from_tip_mm=wa["gap_from_tip_mm"], window_scope=scope,
                edge_smoothing_mm=summary["edge_smoothing_mm"], subdivisions=subdivisions,
                windings=keys, baseline_A=nominal.tolist(), grid_step_A=step_a,
                grid_min_A=grid.min(axis=0).tolist(), grid_max_A=grid.max(axis=0).tolist(),
                samples_per_window=len(grid), scans=scans,
                method="Unit meridional height at gun exit, slope 1/(exit-source). Relativistic "
                       "constant-energy Larmor projection of the summed round fields. Other round "
                       "currents held at baseline. Both windings share the gap. Fraction scales fringe "
                       "length, not the gap or amplitudes. Nominal currents are rescored per window.",
                selection="Minimise absolute count mismatch through the second requested landmark, "
                          "then across all specified intervals, then squared current displacement. "
                          "Open intervals exclude roots within 1e-8 mm of boundaries.",
                limitations="Hypothetical point source and discrete currents, not a traced beam. "
                            "Ignores clipping, multipoles, energy spread, aberrations and finite emittance. "
                            "Only the named intervals are scored. Matches do not confirm 2D beam waists, "
                            "illumination, specimen focus or resolution. Missing matches apply only to "
                            "the sampled grid. Current limits are exploratory, not hardware ratings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--source-mm", type=float, default=142.5, help="Assumed point-source Z from tip")
    parser.add_argument("--fractions", type=float, nargs="+", help="Fringe length ratios starting with 1")
    parser.add_argument("--scope", choices=("pair", "all"), default="pair",
                        help="Narrow C1/C2 alone or all round-lens windows")
    parser.add_argument("--step-a", type=float, default=.5)
    parser.add_argument("--subdivisions", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    report = study(load_profile(args.profile), source_mm=args.source_mm, fractions=args.fractions,
                   scope=args.scope, step_a=args.step_a, subdivisions=args.subdivisions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for scan in report["scans"]:
        for mode, row in scan["modes"].items():
            print(f"{scan['fringe_length_fraction']:g} {mode}: "
                  f"{row['early_matches']} early, {row['full_matches']} all intervals")


if __name__ == "__main__":
    main()
