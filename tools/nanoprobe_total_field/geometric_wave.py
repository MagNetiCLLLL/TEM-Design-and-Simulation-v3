"""Large Angle wave and geometric residuals at fixed transmitted current.

Run 'solve' once per beam (the jobs can run concurrently), then 'compare'
on the resulting wave folders. 'geometry' needs only a landing archive.
The geometric decomposition is diagnostic. It never changes the arrival
positions, energies, weights or propagated image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.constants import e, h

from temsim.fem.diffraction import _axes, _spot, wavelength_nm
from temsim.fem.large_angle_wave import (
    _basis, _boundary, _disk, _polynomial, _powers, _value, halo_metrics, reconstruct,
)
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.physics.beam_statistics import _weighted_quantile
from temsim.physics.fem_source_sampling import landing_metrics

if __package__:
    from .flux_wave import _harmonic_cells
    from .objective_wave import _measure, _tails, draw
else:
    from flux_wave import _harmonic_cells
    from objective_wave import _measure, _tails, draw


_REFERENCE = .035
_SCHEMA = "large-angle-geometric-wave-v1"
_MATCHED = ("ray_ids", "parent_ids", "energy_eV", "current_uA", "entrance")


def _mean_map(rays):
    """Fit the same 9/3 polynomial map as reconstruct, using bounded-memory QR.

    Each block reduces the augmented [design | target] to its upper triangle.
    Stacking triangles preserves the weighted LS objective without using
    normal equations. At zero centered energy only the spatial terms remain.
    """
    w = np.asarray(rays["current_uA"], float)
    end, energy = rays["end"], rays["energy_eV"]
    inc = rays["entrance"][:, 2:]
    if (len(w) < 130 or w.ndim != 1 or end.shape != (len(w), 4) or inc.shape != (len(w), 2)
            or energy.shape != w.shape or np.any(w <= 0.) or np.any(energy <= 0.)
            or not all(np.isfinite(a).all() for a in (inc, end, energy, w, rays["axial_field_T"]))):
        raise ValueError("Require finite specimen and entrance states with positive weights and energies")
    w = w/w.sum()
    uv = inc - w @ inc
    radius = np.linalg.norm(uv, axis=1).max()
    if radius <= 0.:
        raise ValueError("Incoming angles must span a pupil")
    uv /= radius
    mean = float(w @ energy)
    de = energy-mean
    center = w @ end[:, :2]
    shift = -.5e-9*e/h*float(rays["axial_field_T"])*wavelength_nm(mean)
    powers = _powers(9)
    k = len(_powers(3)) if np.ptp(energy) >= 1.e-9 else 0
    rows = np.empty((0, len(powers)+k+4))
    for i in range(0, len(w), 16384):
        part = slice(i, i+16384)
        v = end[part]
        alpha = v[:, 2:]/np.sqrt(1.+(v[:, 2:]**2).sum(axis=1))[:, None]
        alpha += shift*np.column_stack((-v[:, 1], v[:, 0]))
        basis = _basis(uv[part], powers)
        block = np.column_stack((basis, de[part, None]*basis[:, :k], alpha,
                                 (v[:, :2]-center)*1.e9))
        block *= np.sqrt(w[part, None])
        rows = np.linalg.qr(np.vstack([rows, block]), mode="r")
    matrix, target = rows[:, :-4], rows[:, -4:]
    solution, _, rank, s = np.linalg.lstsq(matrix, target, rcond=1.e-11)
    if rank != matrix.shape[1] or s[0]/s[-1] > 1.e8:
        raise ValueError("Insufficient angular or energy coverage")
    summary = dict(energy_eV=mean, energy_sigma_eV=float(np.sqrt(w @ de**2)),
                   input_slope_radius=float(radius), linear_energy_spatial_order=3 if k else None,
                   map_condition=float(s[0]/s[-1]),
                   unexplained_rms_nm=float(np.linalg.norm((target-matrix @ solution)[:, 2:])))
    return _polynomial(solution[:len(powers)], powers), summary


def _orders(mapping):
    """Separate orthogonal bivariate orders and signed third harmonics."""
    disk, area = _disk()
    powers = _powers(9)
    values = _value(mapping[..., 2:], disk)
    weight = np.sqrt(area[:, None])
    # QR in ascending total degree subtracts the complete lower-order space.
    # One RMS per degree is invariant under changes of basis within that space.
    q, _ = np.linalg.qr(weight*_basis(disk, powers))
    components = q.T @ (weight*values)
    degree = np.sum(powers, axis=1)
    norm = lambda mask: float(np.linalg.norm(components[mask]))
    # For z = dx + i*dy, e^-iθ z gives radial + i*tangential error.
    # The conjugate angular modes of this complex signal need not be equal.
    theta = np.arctan2(disk[:, 1], disk[:, 0])
    polar = (values[:, 0]+1j*values[:, 1])*np.exp(-1j*theta)
    ring_area = area.reshape(-1, 64).sum(axis=1)
    third = {}
    for harmonic in (-3, 3):
        amplitude = (polar*np.exp(-1j*harmonic*theta)).reshape(-1, 64).mean(axis=1)
        third[str(harmonic)] = float(np.sqrt(ring_area @ abs(amplitude)**2))
    return dict(order_rms_nm={str(n): norm(degree == n) for n in range(1, 10)},
                high_order_rms_nm=norm(degree >= 5), mean_energy_rms_nm=norm(degree >= 1),
                third_modes_rms_nm=third, threefold_rms_nm=float(np.linalg.norm(list(third.values()))))


def _polar_fit(mapping):
    """Effective scalar-gradient projections at orders 5, 7 and 9.

    The known fitted vector map is integrated on the illuminated disk.
    On a degree-nine angular map the largest Gram product has total degree
    162 in incoming coordinates. 44 Gauss points in r² and 192 azimuths
    integrate all such polynomial products. Nothing fills angular gaps.
    """
    r, weight = np.polynomial.legendre.leggauss(44)
    azimuth = 2*np.pi*np.arange(192)/192.
    z = (np.sqrt((r[:, None]+1.)/2.)*np.exp(1j*azimuth)).ravel()
    disk = np.column_stack((z.real, z.imag))
    scale = np.repeat(np.sqrt(weight/384.), 192)
    alpha = mapping[..., :2]
    center, _, edge, _ = _boundary(alpha, disk)
    states = _value(mapping, disk)
    q = states[:, :2]-center
    theta = np.arctan2(q[:, 1], q[:, 0])
    rho = np.linalg.norm(q, axis=1)/_REFERENCE
    # Coordinates of the measured image-plane displacement in the polar frame.
    observed = (states[:, 2]+1j*states[:, 3])*np.exp(-1j*theta)
    target = np.r_[scale*observed.real, scale*observed.imag]
    terms, columns, projections = [], [], {}
    for n in range(10):
        power = scale*rho**n
        for m in range((n+1) % 2, n+2, 2):
            # Gradient of C_nm |alpha|^(n+1) cos(m*theta)/(n+1)
            # divided by C_nm * reference_radius^n, plus its sine partner.
            cosine, sine = power*np.cos(m*theta), power*np.sin(m*theta)
            terms.append((n, m, len(columns)))
            columns.append(np.r_[cosine, -(m/(n+1))*sine])
            if m:
                columns.append(np.r_[sine, (m/(n+1))*cosine])
        if n not in (5, 7, 9):
            continue
        a = np.column_stack(columns)
        fit, _, rank, singular = np.linalg.lstsq(a, target, rcond=1.e-11)
        if rank != len(columns) or singular[0]/singular[-1] > 1.e8:
            raise ValueError("Insufficient pupil support to resolve the scalar gradient")
        coefficients = {}
        for degree, m, index in terms:
            if degree == 0:
                continue
            value = complex(fit[index], fit[index+1] if m else 0.)
            magnitude = abs(value) if m else value.real
            coefficients[f"C{degree}{m}"] = dict(
                value_nm=magnitude/_REFERENCE**degree,
                azimuth_deg=float(np.degrees(np.angle(value))/m) if m else None,
                radial_at_35_mrad_pm=magnitude*1000.,
                cosine_at_35_mrad_pm=value.real*1000., sine_at_35_mrad_pm=value.imag*1000.)
        projections[str(n)] = dict(terms=coefficients, condition=float(singular[0]/singular[-1]),
                                   residual_rms_nm=float(np.linalg.norm(target-a @ fit)))
    return dict(reference_radius=_REFERENCE, min_edge_mrad=float(edge.min()*1.e3),
                max_edge_mrad=float(edge.max()*1.e3), fits=projections,
                convention="W = sum C_nm rho^(n+1) cos(m (theta-orientation))/(n+1), W in nm. "
                           "Here rho is the canonical direction cosine relative to the mapped central ray. "
                           "Fit grad W to the mean-energy landing map with uniform incoming-disk weight. "
                           "Axisymmetric terms retain sign. Other terms give amplitude and orientation. "
                           "The common 0.035 radius only scales each term. Actual angular support is noncircular. "
                           "The highest order in each fit is the ray degree. Coefficients depend on truncation.")


def geometry(rays):
    """Use all transmitted rays for a mean-energy angular landing map."""
    mapping, summary = _mean_map(rays)
    return dict(summary, **_orders(mapping), polar=_polar_fit(mapping),
                scope="The ninth-order angular fit separates a linear energy response through spatial order "
                      "three. The reported spatial part is evaluated at the current-weighted mean energy. "
                      "Uniform-area orthogonal RMS on the incoming disk removes all lower polynomial orders "
                      "before measuring each order. High order combines degrees 5 to 9 in quadrature. "
                      "Third harmonics are signed angular modes of radial plus i times tangential error. "
                      "The diagnostics include effective source correlations. All original energy and source "
                      "variation is retained during wave propagation.")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _array_digest(a):
    """Include dimensions and dtype when matching sorted launch arrays."""
    digest = hashlib.sha256(repr((a.shape, a.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(a).view(np.uint8))
    return digest.hexdigest()


def _load(directory):
    profile = load_profile(default_fem_profile())
    trace, rays = trial_trace(directory, profile)
    plan = trace["illumination"]
    fixed = trace["fixed_current_validation"]
    stop = fixed["c1_stop"]
    if (plan["mode"] != "nano_probe_large_angle" or plan["geometry"] != "installed"
            or plan["round_only"] or plan.get("split") is not None
            or plan != load_profile(directory/"proposal.json") or fixed["current_A"] != plan["current_A"]
            or fixed["proposal_sha256"] != plan["fixed_current_source"]
            or trace["source_sha256"] != plan["reference"]["source_sha256"]
            or trace["paths_sha256"] != _sha(directory/"paths.npz")):
        raise ValueError("Require a signed full-field Large Angle trace and its original plan and paths")
    # Regenerate the field identity independently of the saved result and hash.
    trial_fields(profile, plan)
    gun = trace["gun_crossovers"]
    column = trace["large_angle_crossovers"]
    regions = column["intervals"].values()
    waists = [z for row in regions for z in row["waist_z_mm"]]
    if (column["status"] != "PASS" or gun["status"] != "PASS" or len(waists) != 5
            or gun["intervals"]["tip_to_gun_exit"]["median_crossings"] != 1
            or any(r["status"] != "PASS" or len(r["waist_z_mm"]) != r["expected_count"] for r in regions)):
        raise ValueError("Require one gun crossover and five verified column waists")
    if (plan["c1_diameter_um"] != 200. or stop["clear_diameter_um"] != 200.
            or plan["foil_diameter_um"] != 2.85 or fixed["c2_diameter_um"] != 2.85
            or trace["C2_transmitted"] != trace["sample"]
            or not np.isclose(trace["C2_transmitted_nA"], trace["sample_nA"], rtol=1.e-10, atol=0.)
            or not np.isclose(float(rays["entrance_z_m"]), .860, rtol=0., atol=1.e-10)
            or not np.isclose(trace["sample_z_mm"], profile["specimen_upper_surface_z_mm"], rtol=0., atol=1.e-7)):
        raise ValueError("Transmission, aperture diameters or measurement planes changed")
    runs = trace["source_sampling"]["runs"]
    if (trace["emitted"] != plan["count"] or trace["emitted"] != fixed["count"]
            or sum(r["emitted"] for r in runs) != plan["count"]
            or fixed["training_seed"] in {r["seed"] for r in runs}):
        raise ValueError("Invalid validation population or launch seed shared with training")
    ids = rays["ray_ids"]
    order = np.argsort(ids)
    if (ids.dtype.kind not in "iu" or ids.shape != (trace["sample"],) or not len(ids)
            or ids[order[0]] < 0 or ids[order[-1]] >= plan["count"]
            or np.any(ids[order[1:]] == ids[order[:-1]])):
        raise ValueError("Duplicate or invalid launch identities")
    for name in (*_MATCHED, "end"):
        rays[name] = rays[name][order]
    source = dict(count=plan["count"], sampling=trace["source_sampling"],
                  source_sha256=trace["source_sha256"], launches_sha256=stop["source_launches_sha256"],
                  stops_sha256=stop["stops_sha256"], gun_exit=trace["gun_exit"],
                  c1_um=plan["c1_diameter_um"], c2_um=plan["foil_diameter_um"],
                  condensers_A={k: plan["lenses_A"][k] for k in ("C1", "C2")},
                  incident_z_m=float(rays["entrance_z_m"]), specimen_z_mm=trace["sample_z_mm"],
                  c2_transmitted=trace["C2_transmitted"], sample=trace["sample"],
                  sample_pA=float(rays["current_uA"].sum()*1.e6),
                  matched_sha256={name: _array_digest(rays[name]) for name in _MATCHED})
    geo = landing_metrics(rays["end"], rays["current_uA"], rays["parent_ids"])
    if (not 34. <= geo["alpha95_mrad"] <= 36. or
            any(not np.isclose(geo[k], trace["geometric_probe"][k], rtol=1.e-9, atol=1.e-12)
                for k in ("sample_pA", "alpha95_mrad", "d95_nm", "rms_radius_nm"))):
        raise ValueError("Geometric semiangle, diameter or current differs from trace or target")
    x, w = rays["end"][:, :2], rays["current_uA"]/rays["current_uA"].sum()
    geo["d50_nm"] = 2.*_weighted_quantile(np.linalg.norm(x-w @ x, axis=1)*1.e9, w, .5)
    row = dict(schema=_SCHEMA, source=source, geometric=geo, waists_mm=waists, c2_um=source["c2_um"],
               baseline_field_sha256=plan.get("geometric_correction", {}).get("baseline_field_sha256"),
               proposal_sha256=fixed["proposal_sha256"], field_sha256=trace["field_sha256"],
               landings_sha256=trace["landings_sha256"], result_sha256=_sha(directory/"result.json"))
    if "outer_correction" in plan:
        row["outer_correction"] = plan["outer_correction"]
    if "reference_cohorts" in trace:
        records = trace["reference_cohorts"]
        if (sum(c["emitted"] for c in records) != source["count"]
                or sum(c["sample"] for c in records) != source["sample"]
                or any(c["large_angle_crossovers"]["status"] != "PASS" or len(c["waist_z_mm"]) != 5
                       or c["field_sha256"] != row["field_sha256"] for c in records)):
            raise ValueError("Incomplete reference history or inconsistent excitation")
        row["reference_cohorts"] = records
        row["waist_scope"] = trace["interpretation"]
    return rays, row


def split_harmonic(axis, image, centroid):
    """Independent 4 × 4 subcell estimate of the 25 pm annular third harmonic."""
    pairs = _harmonic_cells(axis, 4, centroid)
    total = np.zeros(max(indices.max() for indices, _ in pairs)+1, complex)
    for indices, phase in pairs:
        term = image.ravel()*phase
        total.real += np.bincount(indices, weights=term.real, minlength=len(total))
        total.imag += np.bincount(indices, weights=term.imag, minlength=len(total))
    return float(abs(total).sum()/image.sum())


def solve(directory, output, *, bins=128, pixels=1536, pitch_nm=.004, higher_order=False, phase_spread=False):
    """Keep every arrival in both the diagnostics and the propagated beam."""
    if output.exists():
        raise FileExistsError(output)
    x, _ = _axes(pixels, pitch_nm)
    rays, row = _load(directory)
    print("Verified arrivals", row["source"]["sample"], row["source"]["sample_pA"], "pA", flush=True)
    row["aberrations"] = a = geometry(rays)
    print("Orders 5-9 / threefold RMS (pm)", 1000*a["high_order_rms_nm"],
          1000*a["threefold_rms_nm"], flush=True)
    controls = dict(map_order=10, phase_order=14, chromatic_order=5) if higher_order else {}
    metrics, power = reconstruct(rays, energy_bins=bins, pixels=pixels, pitch_nm=pitch_nm,
                                 phase_spread=phase_spread, **controls)
    wave = _measure(metrics, x, power, row["source"]["sample"], row["source"]["sample_pA"])
    wave["split_third_harmonic_fraction"] = split_harmonic(x, power, wave["centroid_xy_nm"])
    if wave["modes"] != bins:
        raise ValueError("The energy distribution did not resolve every requested group")
    row["wave"] = wave
    print("Wave D50 / D95 (pm)", 1000*wave["d50_nm"], 1000*wave["d95_nm"],
          "alpha95 (mrad)", wave["alpha95_mrad"], "warnings", wave["warnings"], flush=True)
    output.mkdir(parents=True)
    path = output/"wave.npz"
    np.savez_compressed(path, x_nm=x, intensity_uA=power, centroid_xy_nm=wave["centroid_xy_nm"],
                        modes=wave["modes"], field_sha256=row["field_sha256"],
                        landings_sha256=row["landings_sha256"])
    row["wave_sha256"] = _sha(path)
    _write(output/"report.json", row)
    return row


def _read_wave(folder):
    row = load_profile(folder/"report.json")
    path = folder/"wave.npz"
    if row["schema"] != _SCHEMA or row["wave_sha256"] != _sha(path):
        raise ValueError("Unknown wave schema or wave archive changed")
    w = row["wave"]
    with np.load(path, allow_pickle=False) as data:
        x, image, center = data["x_nm"], data["intensity_uA"], data["centroid_xy_nm"]
        if (str(data["field_sha256"]) != row["field_sha256"]
                or str(data["landings_sha256"]) != row["landings_sha256"] or int(data["modes"]) != w["modes"]
                or not np.array_equal(x, _axes(w["pixels"], w["pitch_nm"])[0])
                or image.shape != (len(x), len(x)) or not np.isfinite(image).all() or np.min(image) < 0.
                or not np.isclose(image.sum()*1.e6, row["source"]["sample_pA"], rtol=1.e-10, atol=0.)):
            raise ValueError("Inconsistent wave grid, current, field or landing archive")
    spot = _spot(x, image)
    halo = halo_metrics(x, image, center)
    if (not np.allclose(spot["centroid_xy_nm"], center, rtol=0., atol=1.e-12)
            or not np.array_equal(center, w["centroid_xy_nm"])
            or any(not np.isclose(spot[k], w[k], rtol=1.e-10, atol=0.) for k in ("d50_nm", "d95_nm"))
            or not np.isclose(halo["third_harmonic_fraction"], w["third_harmonic_fraction"], rtol=1.e-10)
            or any(not np.isclose(w["tails"][cut][key], value, rtol=1.e-10, atol=1.e-15)
                   for cut, tail in _tails(x, image, center).items() for key, value in tail.items())):
        raise ValueError("Wave image does not reproduce the reported probe and halo")
    return row, (x, image, center)


def _paired(first, second):
    if first["source"] != second["source"]:
        raise ValueError("Require identical source, stops, condensers, IDs, energy, entrance and absolute weights")
    if second["baseline_field_sha256"] != first["field_sha256"]:
        raise ValueError("Geometric refinement did not start from the selected reference field")
    for key in ("pixels", "pitch_nm", "modes", "map_order", "phase_order", "chromatic_order",
                "phase_spread", "smoothing_scale", "include_residuals", "channels"):
        if first["wave"].get(key) != second["wave"].get(key):
            raise ValueError(f"Mismatch in wave parameters or energy bins ({key})")
    for row in (first, second):
        if (row["wave"]["rays"] != row["source"]["sample"] or len(row["waists_mm"]) != 5
                or not 34. <= row["wave"]["alpha95_mrad"] <= 36.
                or not 34. <= row["geometric"]["alpha95_mrad"] <= 36.):
            raise ValueError("Invalid wave population, waist count or convergence semiangle")


def compare(before, after, output):
    """Pair verified per-side archives without requiring a simultaneous solve."""
    if output.exists():
        raise FileExistsError(output)
    a, ma = _read_wave(before)
    b, mb = _read_wave(after)
    _paired(a, b)
    report = dict(schema="geometric-wave-comparison-v1", before=a, after=b, source=a["source"],
                  column_crossovers=5, gun_crossovers=1, common_arrivals=a["source"]["sample"],
                  scope="The sorted arrival IDs, parents, energies, incident states and individual absolute "
                        "weights have matching SHA-256 digests. Pupil reconstruction propagates a coherent "
                        "wave in each energy group and adds their intensities, including unresolved translation "
                        "spread. Tail thresholds are radii from the intensity centroid. No refocusing.")
    output.mkdir(parents=True)
    draw(report, [ma, mb], output/"comparison.png")
    _write(output/"comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    g = sub.add_parser("geometry", help="Mean-energy geometric decomposition only")
    g.add_argument("landings", type=Path)
    r = sub.add_parser("solve", help="One complete population directory to one wave directory")
    r.add_argument("population", type=Path)
    r.add_argument("--bins", type=int, default=128)
    r.add_argument("--pixels", type=int, default=1536)
    r.add_argument("--pitch-nm", type=float, default=.004)
    r.add_argument("--higher-order", action="store_true")
    r.add_argument("--phase-spread", action="store_true")
    c = sub.add_parser("compare", help="Match two wave directories and draw the comparison")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    for command in (g, r, c):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file or directory")
    limit_worker()
    if args.operation == "geometry":
        with np.load(args.landings, allow_pickle=False) as archive:
            result = geometry(dict(archive))
        _write(args.output, dict(result, landings_sha256=_sha(args.landings)))
    elif args.operation == "solve":
        solve(args.population, args.output, bins=args.bins, pixels=args.pixels,
              pitch_nm=args.pitch_nm, higher_order=args.higher_order, phase_spread=args.phase_spread)
    else:
        compare(args.before, args.after, args.output)


if __name__ == "__main__":
    main()
