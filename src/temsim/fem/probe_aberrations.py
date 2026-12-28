"""Probe and aberration diagnostics for upstream Hard-Edge FEM studies only.

The scalar phase is reconstructed locally about each energy band's pupil
centre. The fitted harmonics are effective probe terms, not a measurement
of the objective lens in isolation.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import e, h

from temsim.fem.diffraction import _basis, _groups, calculate_probe
from temsim.fem.single_electron import Emission, trace_electrons
from temsim.fem.symmetry import pair_error
from temsim.fem.profiles import validate_active_fem_profile


def symmetry_plan():
    """Antipodal launches on two tip sites, at two energies and 24 directions."""
    plan = []
    for x, y in ((0., 0.), (.05, -.03)):
        for energy in (.3, .55):
            for angle in (.1, .8, 1.2, 2.5):
                for azimuth in range(0, 180, 30):
                    plan.append(Emission(x, y, energy, angle, azimuth))
                    plan.append(Emission(-x, -y, energy, angle, azimuth+180))
    return plan


def compare_paths(rays, rotated, first_odd_mm):
    """Check inversion before odd fields and joint rotation through the whole column."""
    if not rays or len(rays) % 2 or len(rays) != len(rotated):
        raise ValueError("Need matching sets of complete diametric pairs")
    records, issues = [], []
    for i in range(0, len(rays), 2):
        a, b = rays[i:i+2]
        c, d = rotated[i+1], rotated[i]
        row = dict(first_emission=a[1]["emission"],
                   endpoints=[a[1]["component"], b[1]["component"]])
        records.append(row)
        try:
            row["early"] = pair_error(a[0], b[0], first_odd_mm)
            row["control"] = max(pair_error(a[0], c[0]), pair_error(b[0], d[0]),
                                 key=lambda item: item["max_nm"])
        except ValueError as exc:
            issues.append(dict(pair=i//2, cause=str(exc)))
            continue
        energy_error = max(abs(left["final_energy_ev"]-right["final_energy_ev"])
                           for (_, left), (_, right) in ((a,c), (b,d)))
        row["energy_error_eV"] = float(energy_error)
        if row["endpoints"] != [c[1]["component"], d[1]["component"]]:
            issues.append(dict(pair=i//2, cause="Stop changed under joint rotation"))
        if max(row["early"]["max_nm"], row["control"]["max_nm"]) > 1.e-3 or energy_error > 1.e-5:
            issues.append(dict(pair=i//2, cause="Position or energy residual exceeds symmetry diagnostic limits"))
        if a[1]["component"] != b[1]["component"]:
            issues.append(dict(pair=i//2, cause="One-sided interception in the original field"))
        if all(v[1]["outcome"] == "reached_specimen" for v in (a,b)):
            # A powered hexapole can displace both members in the same
            # direction. Do not use this unrotated quantity as a numerical error.
            row["sample_vector_sum_pm"] = float(np.linalg.norm(a[0][-1,:2]+b[0][-1,:2])*1.e9)
    landed = [r["sample_vector_sum_pm"] for r in records if "sample_vector_sum_pm" in r]
    if not landed:
        issues.append(dict(cause="No diametric pair reached the specimen"))
    return dict(pairs=len(records), first_odd_mm=first_odd_mm, arrived_pairs=len(landed),
                max_early_pm=max((r["early"]["max_nm"]*1000 for r in records if "early" in r), default=None),
                max_rotated_pm=max((r["control"]["max_nm"]*1000 for r in records if "control" in r), default=None),
                max_energy_error_eV=max((r["energy_error_eV"] for r in records if "energy_error_eV" in r),
                                        default=None),
                max_unrotated_sample_vector_sum_pm=max(landed, default=None),
                issues=issues, passed=not issues, records=records)


def check_pairs(profile, table, aperture_um):
    receipt = validate_active_fem_profile(profile)
    windows = receipt["round_lens_symmetry"]["multipole_windows_m"]
    first_odd = min((lo*1000 for lo, _, order in windows if order%2), default=None)
    plan = symmetry_plan()
    inputs = dict(profile=profile, illumination=(table, aperture_um))
    rays = trace_electrons(plan, **inputs)
    rotated = trace_electrons(plan, diagnostic="rotated", **inputs)
    return dict(compare_paths(rays, rotated, first_odd), field_sha256=str(table["field_sha"]),
                aperture_um=aperture_um)


def polar_terms(powers, coefficients_nm, scale):
    """Decompose W = scale sum c_ij (alpha_x/scale)^i (alpha_y/scale)^j.

    A degree d Cartesian monomial has at most d angular harmonics. A
    32-point ring integrates every product exactly up to the supported
    phase degree 6. Complex numbers store cosine + i sine, both in nm.
    """
    powers = np.asarray(powers)
    c = np.asarray(coefficients_nm, dtype=float)
    if (not np.isfinite(scale) or scale <= 0 or not np.isfinite(c).all()
            or powers.ndim != 2 or powers.shape[1] != 2 or powers.dtype.kind not in "iu"
            or not len(powers) or np.min(powers) < 0 or not np.all(np.isin(powers.sum(axis=1), range(1, 7)))
            or c.ndim not in (1, 2) or c.shape[-1] != len(powers)):
        raise ValueError("Expected a finite phase polynomial up to degree six and a positive angular scale")
    angles = np.arange(32)*(2*np.pi/32)
    samples = _basis(np.column_stack((np.cos(angles), np.sin(angles))), powers)
    spectrum = np.fft.rfft(samples, axis=0).conj()/len(angles)
    degree = powers.sum(axis=1)
    result = {}
    for d in range(1, int(max(degree))+1):
        for m in range(d % 2, d+1, 2):
            mask = degree == d
            factor = (2 if m else 1)*d*scale**(1.-d)
            result[d-1, m] = factor*(c[...,mask] @ spectrum[m,mask])
    return result


def wave_aberration(alpha, terms):
    """Return W in nm from the harmonic expansion, including the linear shift."""
    angle = np.arctan2(alpha[:,1], alpha[:,0])
    radius = np.linalg.norm(alpha, axis=1)
    return sum(radius**(n+1)/(n+1)*(z.real*np.cos(m*angle)+z.imag*np.sin(m*angle))
               for (n, m), z in terms.items())


def _jackknife(uv, xy, w, parents, powers, scale):
    """Drop one source parent at a time with energy, gauge and pupil coordinates fixed."""
    unique = np.unique(parents)
    if len(unique) < 2:
        raise ValueError("Need at least two emitter parents to check sampling sensitivity")
    a = _basis(uv, powers, gradient=True)*np.sqrt(w)[:,None,None]
    b = xy*np.sqrt(w)[:,None]
    deleted = []
    for parent in unique:
        keep = parents != parent
        c, _, rank, _ = np.linalg.lstsq(a[keep].reshape(-1, len(powers)), b[keep].ravel(), rcond=1.e-11)
        if rank != len(powers):
            raise ValueError("Dropping one parent leaves an underdetermined phase")
        deleted.append(c)
    return {k: float(np.sqrt((len(unique)-1)*np.mean(abs(v-v.mean())**2)))
            for k, v in polar_terms(powers, deleted, scale).items()}


def analyse_probe(rays, *, pixels=512, pitch_nm=.004):
    """Rebuild each coherent pupil and verify its sampled phasor after decomposition."""
    end = np.asarray(rays["end"])
    current = np.asarray(rays["current_uA"])
    energy = np.asarray(rays["energy_eV"])
    parents = np.asarray(rays["parent_ids"])
    bz = float(rays["axial_field_T"])
    if current.shape != energy.shape or current.shape != parents.shape or parents.dtype.kind not in "iu":
        raise ValueError("Need one energy and integer source parent per ray")
    labels = _groups(energy, current, None, 3)
    origin = np.average(end[:,:2], weights=current, axis=0)
    q = np.fft.fftshift(np.fft.fftfreq(pixels, pitch_nm))
    bands = []

    def decompose(pupil, diag, residual, w):
        powers, c = diag["scalar_powers_xy"], diag["scalar_coefficients_nm"]
        lam, radius = diag["wavelength_nm"], diag["radius_inv_nm"]
        scale = lam*radius
        center = np.array(diag["center_inv_nm"])
        terms = polar_terms(powers, c, scale)
        iy, ix = np.nonzero(pupil)
        grid = np.column_stack((q[ix], q[iy]))
        phase = wave_aberration(lam*(grid-center), terms)
        observed = pupil[iy,ix]
        error = float(np.max(abs(np.exp(-2j*np.pi*phase/lam)-observed/abs(observed))))
        if error > 1.e-9:
            raise ValueError("Harmonics do not reproduce the sampled pupil phase")
        take = labels == diag["mode_id"]
        s = end[take,2:]
        r = end[take,:2]
        freq = s/(lam*np.sqrt(1.+np.sum(s*s,axis=1,keepdims=True)))
        freq -= .5e-9*e/h*bz*np.column_stack((-r[:,1], r[:,0]))
        uv = (freq-center)/radius
        xy = (r-origin)*1.e9
        if not np.allclose(_basis(uv,powers,gradient=True)@c+residual, xy, rtol=0., atol=1.e-10):
            raise ValueError("Inconsistent specimen coordinates when repeating the phase fit")
        sigma = _jackknife(uv, xy, w, parents[take], powers, scale)
        columns = {}
        for (n,m), z in terms.items():
            if n == 0:
                continue
            value = float(abs(z) if m else z.real)
            columns[f"C{n}{m}"] = dict(value_nm=value, azimuth_deg=float(np.degrees(np.angle(z))/m) if m else None,
                                       jackknife_nm=sigma[n,m],
                                       edge_phase_rad=float(2*np.pi/lam*scale**(n+1)/(n+1)*value))
        fields = ("mode_id", "energy_eV", "rays", "current_uA", "effective_rays", "condition",
                  "holdout_rms_nm", "center_inv_nm", "sampled_edge_mrad")
        bands.append(dict(**{k:diag[k] for k in fields}, parents=len(np.unique(parents[take])),
                          max_unit_phasor_error=error, terms=columns))

    probe = calculate_probe(end, current, energy, ray_ids=rays["ray_ids"], axial_field_T=bz,
                            pixels=pixels, pitch_nm=pitch_nm, energy_bins=3, phase_order=6,
                            mode_callback=decompose)
    keys = ("sample_pA", "rays", "fwhm_nm", "d50_nm", "d95_nm", "alpha95_mrad",
            "spectral_edge_mrad", "warnings", "reliable", "axial_field_T", "gauge")
    return dict(**{k:probe.metrics[k] for k in keys}, bands=bands, pixels=pixels, pitch_nm=pitch_nm)
