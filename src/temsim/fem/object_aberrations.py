"""Effective polar aberrations at the FEM specimen entrance, before scattering.

This module only reads incident landing states. The fitted pupil is a diagnostic
and never changes the source, propagator, exposure or detector acceptance.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c, e, h, m_e


def _gradients(alpha, degree):
    """Complex transverse gradient columns for a scalar wave aberration.

    A coefficient equals the radial displacement at the normalization radius.
    Derivatives at the origin include the two constant registration terms.
    """
    radius = np.abs(alpha)
    direction = np.divide(alpha, radius, where=radius > 0., out=np.ones_like(alpha))
    powers = [direction**k for k in range(degree+2)]
    columns = []
    for n in range(degree+1):
        z = direction * radius**n
        for m in range((n+1) % 2, n+2, 2):
            angular = powers[m]
            columns.append(z*(angular.real-1j*(m/(n+1))*angular.imag))
            if m:
                columns.append(z*(angular.imag+1j*(m/(n+1))*angular.real))
    return np.column_stack(columns)


def _size(order):
    return (order+2)*(order+3)//2-1


def _fit(stack, indices):
    matrix = stack[:, indices]
    target = stack[:, -1]
    beta, _, rank, s = np.linalg.lstsq(matrix, target, rcond=1.e-11)
    if rank < len(indices) or s[0]/s[-1] > 1.e8:
        raise ValueError("Insufficient independent rays or angular coverage for a high-order phase fit")
    return beta, float(np.linalg.norm(matrix @ beta - target)), float(s[0]/s[-1])


def _blocks(coord, position, de, weight, group, mono):
    """Block QR keeps the fit stable and bounds memory for million-ray launches."""
    out = []
    for k in range(8):
        indices = np.flatnonzero(group == k)
        reduced = None
        for start in range(0, len(indices), 8192):
            take = indices[start:start+8192]
            matrix = _gradients(coord[take], 11)
            if not mono:
                matrix = np.column_stack((matrix, matrix[:, :_size(3)]*de[take, None]))
            block = np.column_stack((matrix, position[take]))*np.sqrt(weight[take, None])
            rows = np.vstack((block.real, block.imag))
            if reduced is not None:
                rows = np.vstack((reduced, rows))
            reduced = np.linalg.qr(rows, mode="r")
        out.append(reduced)
    return out


def _order_rms(stack):
    """Sequential projection after translation and chromatic nuisance columns."""
    count = _size(9)
    order = np.r_[_size(11):stack.shape[1]-1, 0:count]
    q, _ = np.linalg.qr(stack[:, order])
    projected = (q.T @ stack[:, -1])[-count:]
    return {str(n): float(1.e3*np.linalg.norm(projected[_size(n-1):_size(n)]))
            for n in range(1, 10)}


def _terms(beta, errors, shift, reference):
    terms = {}
    i = 2  # C01 translation is a nuisance term, never a geometric aberration.
    for n in range(1, 10):
        for m in range((n+1) % 2, n+2, 2):
            term = slice(i, i+1+int(m > 0))
            value = complex(beta[i], beta[i+1] if m else 0.)
            magnitude = abs(value) if m else value.real
            sigma = float(np.linalg.norm(errors[term]))
            delta = float(np.linalg.norm(shift[term]))
            terms[f"C{n}{m}"] = dict(
                order=n, harmonic=m, value_nm=magnitude/reference**n,
                cosine_nm=value.real/reference**n, sine_nm=value.imag/reference**n,
                azimuth_deg=float(np.rad2deg(np.angle(value))/m) if m and magnitude else None,
                radial_pm=magnitude*1.e3, jackknife_pm=1.e3*sigma, order_change_pm=1.e3*delta,
                above_sensitivity=bool(abs(magnitude) > max(sigma, delta)))
            i = term.stop
    return terms


def measure(rays, *, reference_mrad=30., mono=False):
    """Fit incident rays at fixed z in the symmetric canonical gauge.

    Report orders 1 through 9. Estimate sampling sensitivity by deleting
    balanced groups of source parents and degree sensitivity by including
    spatial orders 10 and 11. The optional mono flag suppresses chromatic
    fitting for controlled monoenergetic pencils with numerical energy noise.
    """
    end = np.asarray(rays["end"], float)
    energy = np.asarray(rays["energy_eV"], float)
    w = np.asarray(rays["current_uA"], float)
    parents = np.asarray(rays["parent_ids"])
    bz = float(rays["axial_field_T"])
    if (w.ndim != 1 or energy.shape != w.shape or parents.shape != w.shape
            or parents.dtype.kind not in "iu" or end.shape != (w.size, 4)
            or not all(np.isfinite(x).all() for x in (w, end, energy, bz, reference_mrad))
            or np.any(energy <= 0.) or np.any(w <= 0.) or reference_mrad <= 0.):
        raise ValueError("Need finite specimen states with positive current, energy and angular scale")
    unique, mapping = np.unique(parents, return_inverse=True)
    if len(unique) < 8 or w.size < 128:
        raise ValueError("At least eight source groups and 128 incident rays are needed for this diagnostic")
    w = w / w.sum()
    energy0 = float(w @ energy)
    de = energy-energy0
    sigma = float(np.sqrt(w @ (de*de)))
    if mono and np.ptp(energy) > 1.e-4:
        raise ValueError("Use a monoenergetic pencil when disabling chromatic fitting")
    mono = mono or sigma < 1.e-9
    if not mono:
        de /= sigma
    # x, y in metres and alpha = p_perp / |p| in the laboratory axes.
    lam = h*c/e/np.sqrt(energy*(energy+2*m_e*c*c/e))
    z = end[:, 0] + 1j*end[:, 1]
    slope = end[:, 2] + 1j*end[:, 3]
    alpha = slope / np.sqrt(1.+abs(slope)**2) - .5j*e/h*bz*lam*z
    edge = float(abs(alpha).max())
    if not np.isfinite(edge) or edge >= 1.:
        raise ValueError("No physical aperture angle for the supplied specimen momentum")
    ref = reference_mrad/1.e3
    group = np.random.default_rng(1637).permutation(len(unique))[mapping.ravel()] % 8
    blocks = _blocks(alpha / ref, z*1.e9, de, w, group, mono)
    stack = np.vstack(blocks)
    terms = np.r_[0:_size(9), _size(11):stack.shape[1]-1]
    beta, residual, condition = _fit(stack, terms)
    extra, _, higher_condition = _fit(stack, np.arange(stack.shape[1]-1))
    delta = extra[terms]-beta
    omitted = np.stack([_fit(np.vstack(blocks[:k]+blocks[k+1:]), terms)[0] for k in range(8)])
    sensitivity = np.sqrt(7.)*np.std(omitted, axis=0)
    # A positive radial C10 is diverging at the chosen plane, i.e. best
    # focus lies upstream. Sign Cc as E times the downstream focus shift.
    chromatic = _size(9)+2
    factor = -energy0*1.e-6/(sigma*ref) if not mono else None
    return dict(
        schema="fem-specimen-aberrations-v1", rays=len(w), effective_rays=float(1./(w@w)),
        parents=len(unique), energy_eV=energy0, sigma_eV=sigma, axial_field_T=bz,
        reference_mrad=reference_mrad, sampled_edge_mrad=float(np.arcsin(edge)*1.e3),
        condition=condition, order_11_condition=higher_condition, residual_rms_nm=residual,
        translation_nm=beta[:2].tolist(), terms=_terms(beta, sensitivity, delta, ref),
        order_rms_pm=_order_rms(stack),
        cc_mm=float(factor*beta[chromatic]) if not mono else None,
        cc_jackknife_mm=float(abs(factor)*sensitivity[chromatic]) if not mono else None,
        cc_order_change_mm=float(abs(factor*delta[chromatic])) if not mono else None,
        convention="W[nm] = sum Cnm alpha^(n+1) cos(m(phi-azimuth))/(n+1). "
                   "Fit grad W to physical object-plane positions in nm at the weighted mean energy. "
                   "Use canonical direction cosines about the optical axis, azimuth from +X toward +Y. "
                   "Axial terms retain sign. Other terms are amplitudes. Positive C10 means a focus upstream. "
                   "radial_pm is the signed axial or maximum anisotropic radial displacement at the "
                   "reference direction cosine. It is a normalization even outside the sampled cone.",
        scope="Effective coefficients of the full incident distribution, including source correlations. "
              "The fit keeps translation and linear energy dependence through order three if polychromatic. "
              "Cc = -E dC10/dE is the effective focus shift convention. The eight-group parent jackknife "
              "and change to order eleven indicate sensitivity. Neither is a confidence bound. "
              "above_sensitivity means larger than both diagnostics. order_rms_pm separates "
              "orthogonal increments after translation, chromatic nuisance and lower geometric orders. "
              "No projection-side rays enter the fit.")


def summary(report):
    def show(name):
        row = report["terms"][name]
        return f"{name} {row['radial_pm']:.4g}" + ("" if row["above_sensitivity"] else "*")

    items = " · ".join(show(x) for x in ("C10", "C23", "C30", "C50", "C56", "C83", "C90"))
    return (f"Effective radial terms in pm at {report['reference_mrad']:g} mrad · {items} · "
            "* sensitive to order or source sampling")
