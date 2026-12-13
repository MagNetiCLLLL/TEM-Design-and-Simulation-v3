"""Conditional angular quadrature for an axisymmetric, locally isotropic FEM tip.

The quadrature keeps the empirical joint law of
emission radius, normal momentum and tangential momentum magnitude from the
paired source. Both azimuths are integrated as independent uniform angles.
It cannot validate the radial or energy law of the original seed archive.
"""

import math

import numpy as np
from scipy.constants import c, e, m_e
from scipy.stats import qmc

from temsim.physics.beam_statistics import _weighted_quantile


# Numerical proposal for the 300 kV Nanoprobe. The approximate inward radial
# cancellation seen in transmitted trajectories only allocates sampling effort.
# All bands, including the unbounded complement, retain their physical mass.
INWARD_PER_NM = 3.02e-4  # momentum in units of m_e c, per nm of tip radius
BAND_EDGES = (4.0e-5, 7.0e-5, 1.5e-4)
# The wider Microprobe acceptance reaches into the very high-current
# complement of the original proposal. Split that region for quadrature.
# These are momentum strata, never beam stops or acceptance criteria.
MICROPROBE_BAND_EDGES = (1.5e-4, 3.e-4, 8.e-4)


def _fractions(t, b, edges):
    """CDF of |tangent + b e_radial| for a uniform local tangent azimuth."""
    # With delta measured from inward, squared residual is
    # (t-b)^2 + 4tb sin^2(delta/2). |delta|/pi is uniform on [0,1].
    out = [np.zeros_like(t)]
    for edge in edges:
        ratio = np.divide(edge**2 - (t-b)**2, 4*t*b,
                          out=(t+b <= edge).astype(float), where=(t*b > 0))
        out.append(2 / np.pi * np.arcsin(np.sqrt(np.clip(ratio, 0., 1.))))
    return np.stack([*out, np.ones_like(t)])


def angular_quadrature(paired_phase, paired_uA, radius_nm, rays, seed, *, band_edges=None,
                       proposal_scales=()):
    """Return phases, absolute currents, source-pair IDs and proposal bands.

    Within each band choose a source pair in proportion to its absolute
    current times its angular fraction. Then draw the two azimuths and form
    an antithetic pair by a pi rotation. Band currents sum to the emitted
    current exactly, with no normalization at any subsequent aperture.
    """
    from temsim.fem.profiles import paired_tip_population, TIP_PAIR_SCHEMA

    if not isinstance(rays, int) or rays < 16 or rays & (rays - 1):
        raise ValueError("Use a power-of-two ray budget of at least 16")
    if not np.isfinite(radius_nm) or radius_nm <= 0:
        raise ValueError("The emitter needs a finite positive apex radius")
    phase, current, _ = paired_tip_population(paired_phase, paired_uA, sampling=TIP_PAIR_SCHEMA)
    first = phase[::2]
    normal = first[:, :3] / (radius_nm * 1e-9) + [0., 0., 1.]
    if not np.allclose(np.linalg.norm(normal, axis=1), 1., atol=1e-10, rtol=0.) or np.any(normal[:, 2] < 0):
        raise ValueError("Seeds do not lie on the upper spherical emitting cap")
    sine = np.linalg.norm(normal[:, :2], axis=1)
    normal_u = np.sum(first[:, 3:] * normal, axis=1)
    if np.any(normal_u <= 0):
        raise ValueError("A source seed points into the emitting tip")
    tangent_u = np.linalg.norm(first[:, 3:] - normal_u[:, None]*normal, axis=1)
    edges = np.asarray(BAND_EDGES if band_edges is None else band_edges, dtype=float)
    if edges.shape != (3,) or not np.isfinite(edges).all() or not 0. < edges[0] < edges[1] < edges[2]:
        raise ValueError("Use three positive increasing angular quadrature boundaries")
    fractions = _fractions(tangent_u, INWARD_PER_NM*radius_nm*sine, edges)
    # For paired comparisons the inward angular intervals are concentric.
    # Allocate draws to the union at each threshold, including the unmodified
    # source. These optional scales only influence sampling, never the field,
    # phase, or total emitted charge. Keep even the outermost complement.
    for scale in proposal_scales:
        scale = np.asarray(scale, dtype=float)
        if scale.shape != tangent_u.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Expected a positive momentum scale per source pair")
        fractions = np.maximum(fractions, _fractions(
            tangent_u*scale, INWARD_PER_NM*radius_nm*sine, edges))
    masses = np.diff(fractions, axis=0) * (2*current[::2])
    output = np.empty((rays, 6))
    weights = np.empty(rays)
    parents, bands = np.empty((2, rays), dtype=int)
    offset = 0
    # 1/2, 1/4, 1/8, 1/8 of pairs. Reassign any empty band to a nonempty one.
    counts = np.array([rays//4, rays//8, rays//16, rays//16])
    totals = masses.sum(axis=1)
    empty = totals == 0
    counts[np.argmax(totals)] += counts[empty].sum()
    counts[empty] = 0
    rng = np.random.default_rng(seed)
    for band, size in enumerate(counts):
        if not size:
            continue
        # Independent scramble per stratum. A truncated net is needed only
        # if an empty stratum was reassigned.
        sobol = qmc.Sobol(d=3, scramble=True, seed=int(rng.integers(2**32)))
        u, v, w = sobol.random_base2(int(size-1).bit_length())[:size].T
        cdf = np.cumsum(masses[band])
        ids = np.searchsorted(cdf / cdf[-1], u, side="right")
        lo, hi = fractions[band, ids], fractions[band+1, ids]
        delta = np.pi * np.copysign(lo + np.abs(2*v-1)*(hi-lo), 2*v-1)
        phi = np.pi*w  # the other half-circle comes from the opposite ray
        cos, sin = np.cos(phi), np.sin(phi)
        s, c = sine[ids], normal[ids, 2]
        r = radius_nm*1e-9*s
        radial = normal_u[ids]*s - tangent_u[ids]*np.cos(delta)*c
        azimuthal = tangent_u[ids]*np.sin(delta)
        longitudinal = normal_u[ids]*c + tangent_u[ids]*np.cos(delta)*s
        section = slice(offset, offset + 2*size)
        output[offset:offset+2*size:2] = np.column_stack((
            r*cos, r*sin, first[ids, 2], radial*cos-azimuthal*sin,
            radial*sin+azimuthal*cos, longitudinal))
        weights[section] = totals[band]/(2*size)
        parents[section] = np.repeat(ids, 2)
        bands[section] = band
        offset += 2*size
    output[1::2] = output[::2]*[-1., -1., 1., -1., -1., 1.]
    return output, weights, parents, bands


def _coverage_units(weight):
    """Represent the sweep's signed current changes exactly, once per bundle.

    Binary floats have power-of-two denominators. Reduce the common units
    so equal-current rays cost one integer each. Use Python integers only
    when a wide range of currents could overflow the vectorised int64 sum.
    """
    unique, inverse = np.unique(weight, return_inverse=True)
    ratios = [float(w).as_integer_ratio() for w in unique]
    scale = max(d for _, d in ratios)
    units = [n * (scale // d) for n, d in ratios]
    divisor = math.gcd(*units)
    units = [n // divisor for n in units]
    bound = len(weight) * max(units)
    dtype = np.int64 if bound <= np.iinfo(np.int64).max else object

    # Match _weighted_quantile's correctly rounded prefix and one-ulp
    # boundary. Integer division to float rounds just once, even when the
    # exact numerator is too large to represent directly as a double.
    target = math.nextafter(.95 * math.fsum(weight), -math.inf)
    low, high = 0, bound
    while low < high:
        mid = (low + high) // 2
        if (mid * divisor) / scale < target:
            low = mid + 1
        else:
            high = mid
    return np.asarray(units, dtype=dtype)[inverse], low


def _linear_focus(xy_nm, slopes, weight, surface_r95):
    """Project the same rays along their tangents, with positive z downstream.

    No further Lorentz integration or aperture clipping is performed. These
    estimates diagnose local defocus only and are not focal-plane measurements.
    """
    speed2 = np.sum(slopes**2, axis=1)
    moving = speed2 > 0.
    if not moving.any():
        return None
    dot = np.sum(xy_nm*slopes, axis=1)
    rms_z = float(-(weight @ dot) / (weight @ speed2))
    rms2 = weight @ np.sum((xy_nm + rms_z*slopes)**2, axis=1)

    # D95(z) can have multiple local minima. For a given radius each ray
    # lies inside the centered disk over one closed z interval. Bisect on
    # radius, testing whether any z covers at least 95% of the current.
    static_r = np.linalg.norm(xy_nm[~moving], axis=1)
    speed = np.sqrt(speed2[moving])
    centers = -dot[moving] / speed2[moving]
    perp = np.abs(xy_nm[moving, 0]*slopes[moving, 1] - xy_nm[moving, 1]*slopes[moving, 0])/speed
    units, threshold = _coverage_units(weight)
    mobile_w, static = units[moving], units[~moving]
    low, high, d95_z = 0., float(surface_r95), 0.
    for _ in range(48):
        trial = (low + high)/2
        support = perp <= trial
        margin = np.sqrt((trial-perp[support])*(trial+perp[support])) / speed[support]
        events = np.r_[centers[support]-margin, centers[support]+margin]
        changes = np.r_[mobile_w[support], -mobile_w[support]]
        # At equal positions include the left endpoints before removing
        # right endpoints. A zero-width interval can contain the optimum.
        order = np.argsort(events, kind="stable")
        static_w = static[static_r <= trial].sum()
        coverage = static_w + np.cumsum(changes[order])
        valid = np.flatnonzero(coverage[:-1] >= threshold)
        if len(valid):
            high = trial
            left, right = events[order[valid]], events[order[valid+1]]
            location = np.clip(0., left, right)
            d95_z = float(location[np.argmin(np.abs(location))])
        else:
            low = trial
    # Re-evaluate the discrete quantile at the projected plane, ensuring
    # round-off cannot claim an improvement over the surface radius.
    radii = np.linalg.norm(xy_nm + d95_z*slopes, axis=1)
    best = _weighted_quantile(radii, weight, .95)
    if best >= surface_r95:
        best, d95_z = surface_r95, 0.
    return dict(rms_offset_nm=rms_z, rms_radius_nm=float(np.sqrt(rms2)),
                d95_offset_nm=d95_z, d95_nm=2*best)


def larmor_factor(energy_eV):
    """Positive e/(2p) in inverse tesla metres at the nominal kinetic energy."""
    if (isinstance(energy_eV, bool) or not isinstance(energy_eV, (float, int, np.floating, np.integer))
            or not math.isfinite(energy_eV) or energy_eV <= 0):
        raise ValueError("Larmor rotation requires positive finite energy in eV")
    energy = float(energy_eV)
    return c / (2 * math.sqrt(energy * (energy + 2*m_e*c*c/e)))


def landing_metrics(end, current_uA, parent_ids, *, axial_field_T=None, energy_eV=None):
    """Current-weighted geometric metrics at the single specimen plane.

    The signed curvature fits the radial part of the centred kinetic slopes
    to k * (x, y) by weighted least squares. Positions are in metres and k is
    positive for divergence along increasing z. A rigid rotation contributes
    zero to the radial fit. Cancellation between axes or ray families remains
    possible, so k alone cannot establish parallel illumination or a focus.

    When supplied, signed on-axis Bz and nominal energy independently predict
    the paraxial Larmor rotation at this plane. Neither rotation diagnostic
    changes the measured kinetic angles or the acceptance criteria.
    """
    end = np.asarray(end, dtype=float)
    current = np.asarray(current_uA, dtype=float)
    parents = np.asarray(parent_ids)
    if (end.shape != (len(current), 4) or current.ndim != 1 or parents.shape != current.shape
            or not np.isfinite(end).all() or not np.isfinite(current).all() or np.any(current <= 0)):
        raise ValueError("Expect finite (x,y,dx/dz,dy/dz) states with positive currents")
    if axial_field_T is not None:
        if (isinstance(axial_field_T, bool) or not isinstance(axial_field_T, (float, int, np.floating, np.integer))
                or not math.isfinite(axial_field_T)):
            raise ValueError("Use a finite signed axial field in tesla")
        axial_field_T = float(axial_field_T)
    factor = larmor_factor(energy_eV) if energy_eV is not None else None
    prediction = dict(axial_field_T=axial_field_T, energy_eV=None if energy_eV is None else float(energy_eV),
                      predicted_rotation_per_m=None, alpha95_after_predicted_rotation_mrad=None)
    if not len(current):
        return dict(sample=0, sample_pA=0., effective_rays=0., effective_source_pairs=0.,
                  rms_radius_nm=None, d95_nm=None, alpha95_mrad=None, linear_focus=None,
                  radial_wavefront_curvature_per_m=None, fitted_rotation_per_m=None,
                  derotated_alpha95_mrad=None, **prediction)
    weight = current / current.sum()
    centered = end - end[0]
    centered -= weight @ centered
    radius = np.linalg.norm(centered[:, :2], axis=1)*1e9
    angles = np.arctan(np.linalg.norm(centered[:, 2:], axis=1))*1e3
    xy = centered[:, :2]
    mean_r2 = weight @ np.sum(xy * xy, axis=1)
    curvature = float((weight @ np.sum(xy * centered[:, 2:], axis=1)) / mean_r2) if mean_r2 > 0 else None
    # Fit u = k*r + omega*(-y, x) in centred kinetic coordinates. Remove
    # only the fitted rotation for this diagnostic. Keep the measured alpha95
    # and radial divergence unchanged for comparisons and acceptance.
    tangent = np.column_stack((-xy[:, 1], xy[:, 0]))

    def residual_angle(omega):
        residual = centered[:, 2:] - omega*tangent
        return _weighted_quantile(np.arctan(np.linalg.norm(residual, axis=1))*1e3, weight, .95)

    rotation = derotated = None
    if mean_r2 > 0:
        rotation = float((weight @ np.sum(tangent * centered[:, 2:], axis=1)) / mean_r2)
        derotated = residual_angle(rotation)
    if axial_field_T is not None and factor is not None:
        predicted = axial_field_T * factor
        prediction.update(predicted_rotation_per_m=predicted,
                          alpha95_after_predicted_rotation_mrad=residual_angle(predicted))

    pair_w = np.bincount(parents, weights=weight)
    r95 = _weighted_quantile(radius, weight, .95)
    return dict(sample=len(weight), sample_pA=float(current.sum()*1e6),
                effective_rays=float(1/(weight @ weight)),
                effective_source_pairs=float(1/(pair_w @ pair_w)),
                rms_radius_nm=float(np.sqrt(weight @ radius**2)),
                d95_nm=2*r95, alpha95_mrad=_weighted_quantile(angles, weight, .95),
                radial_wavefront_curvature_per_m=curvature,
                fitted_rotation_per_m=rotation, derotated_alpha95_mrad=derotated, **prediction,
                linear_focus=_linear_focus(centered[:, :2]*1e9, centered[:, 2:], weight, r95))


def budget_summary(rows):
    """Between-scramble variation and budget changes without a pass threshold."""
    summary, previous = [], {}
    for budget in sorted({row["emitted"] for row in rows}):
        runs = [row for row in rows if row["emitted"] == budget]
        scores = {}
        for name in ("sample_pA", "rms_radius_nm", "d95_nm", "alpha95_mrad",
                     "linear_rms_offset_nm", "linear_d95_offset_nm"):
            if name.startswith("linear_"):
                values = [(row.get("linear_focus") or {}).get(name.removeprefix("linear_")) for row in runs]
            else:
                values = [row[name] for row in runs]
            # Never silently remove a failed scramble from a comparison.
            if None in values:
                scores[name] = None
                continue
            mean = float(np.mean(values))
            before = previous.get(name)
            scores[name] = dict(mean=mean, minimum=min(values), maximum=max(values),
                                change_from_previous_mean=None if before is None else mean-before["mean"])
        summary.append(dict(emitted=budget, repeats=len(runs), metrics=scores))
        previous = scores
    return summary
