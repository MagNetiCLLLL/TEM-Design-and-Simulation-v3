"""Rotational symmetry of current arriving at the specimen during one FEM job.

Use the live transport's stage derivatives to linearise the measured moments.
No virtual phase plate, shifted landing distribution or second particle trace.
"""
import numpy as np

from temsim.optics.probe_correction import TERMS, pupil_gradient


def _polynomial(t):
    x, y = t.T / .03
    return np.column_stack([x**j*y**(n-j) for n in range(6) for j in range(n+1)])


def fit_response(end, weights, jac):
    """Interpolate only the derivative, never the measured spot positions."""
    a = _polynomial(end[:, 2:4])
    root = np.sqrt(weights / weights.sum())[:, None]
    source = (jac[:, 0] + 1j*jac[:, 1])*1e9
    coeff, _, rank, singular = np.linalg.lstsq(a*root, source*root, rcond=1.e-9)
    if rank != a.shape[1] or singular[-1] < singular[0]*1.e-6:
        return None
    error = np.linalg.norm((a @ coeff-source)*root, axis=0)
    return coeff, error/np.maximum(1.e-12, np.linalg.norm(source*root, axis=0))


def _moments(z, w, dz, softening):
    """Complex harmonics with radial weight r^2, optionally tapered for the core.

    For the untapered second harmonic this is exactly the normalised difference
    between the two eigenvalues of the current-weighted covariance.
    """
    r = abs(z)
    phase = np.divide(z, r, out=np.zeros_like(z), where=r > 0)
    weight = r*r
    slope = 2*r
    if softening:
        factor = 1./(1. + weight / softening**2)
        weight *= factor
        slope *= factor**2
    norm = w @ weight
    exponents = np.arange(1, 7)
    basis = phase[:, None]**exponents
    values = (w*weight) @ basis / norm
    # Differentiate radius and phase, including the change in normalisation.
    local = phase.conj()[:, None]*dz
    radial = ((w*slope)[:, None]*(basis - values)).T @ local.real
    tangential = np.divide(weight, r, out=np.zeros_like(r), where=r > 0)
    angular = (1j*exponents[:, None])*((w*tangential)[:, None]*basis).T @ local.imag
    return values, (radial + angular)/norm


def _aberrations(plane, z, w, dz):
    """Project onto the laboratory-frame pupil gradients at the measured slopes.

    The jointly fitted coefficients are equivalent geometric terms. Include
    nuisance translation, rotation and chromatic terms in the same regression.
    """
    t = plane[:, 2:4]
    names, columns = [], []
    for name, (order, m) in TERMS.items():
        for g in pupil_gradient(t, name):
            names.append((name, order, m))
            columns.append((g[:, 0]+1j*g[:, 1])/(1e6*.03**order))
    slope = (t[:, 0] + 1j*t[:, 1])/.03
    de = plane[:, 4] - w @ plane[:, 4]
    columns.extend((np.ones_like(z), np.full_like(z, 1j), 1j*slope, de, 1j*de,
                    de*slope, 1j*de*slope, de*slope.conj(), 1j*de*slope.conj()))
    def stack(a):
        b = np.sqrt(w)[:, None]*a
        return np.vstack((b.real, b.imag))
    design = stack(np.column_stack(columns))
    target = stack(np.column_stack((z, dz)))
    fit, _, rank, _ = np.linalg.lstsq(design, target, rcond=1.e-8)
    terms, effects = {}, []
    for name, (order, harmonic) in TERMS.items():
        use = [i for i, row in enumerate(names) if row[0] == name]
        block = fit[use]
        xy = block[:, 0]
        terms[name] = dict(order=order, harmonic=harmonic, xy_nm=xy.tolist(),
                           amplitude_nm=float(np.linalg.norm(xy)),
                           orientation_deg=float(np.degrees(np.arctan2(xy[1], xy[0]))/harmonic)
                           if harmonic else None)
        if harmonic:
            effects.append((order, block*np.linalg.norm(design[:, use], axis=0)[:, None]))
    return dict(scale_mrad=30., terms=terms, rank=int(rank), columns=design.shape[1],
                residual_rms_nm=float(np.linalg.norm(target[:, 0]-design @ fit[:, 0])),
                convention="Joint geometric gradient fit at fixed slopes. Values are coefficients "
                "scaled by (0.03)^order in nm, not independent hardware settings."), effects


def _real(a):
    return np.concatenate((a.real, a.imag), axis=0)


def _proposals(z, w, dz, moments, core, effects, diff):
    """Damped local moment correction. Re-measure every adjustment in the GUI."""
    controls = diff["controls"]
    current = np.array(diff["current_A"])
    # Typical local changes (amperes) for the regularizer, not hardware bounds.
    limits = dict(ol=.000025, qpolx=.00018, qpoly=.00018, hp1=.07, hp2=.07,
                  hpolx=.7, hpoly=.7, hpcx=3., hpcy=3.)
    h, dh = moments
    k, dk = core
    rms = np.sqrt(w @ abs(z)**2)
    # Cost of changing the whole spot and its measured mean square radius.
    gram = (dz.conj().T @ (w[:, None]*dz)).real/rms**2
    grad = ((w*z.conj()) @ dz).real/rms**2
    eig, vectors = np.linalg.eigh(gram)
    move = np.sqrt(np.maximum(0., eig))[:, None] * vectors.T
    # Preserve convergence even for a weakly constrained change of excitation.
    angles = np.array(diff["angle_normal"])
    result = {}
    for label, degree in (("low", 2), ("balanced", 5), ("shape", 5), ("high", 5)):
        allowed = ("qpolx", "qpoly", "hpolx", "hpoly", "ol") if degree == 2 else tuple(limits)
        idx = [controls.index(key) for key in allowed]
        scale = np.array([limits[key] for key in allowed])
        wt = np.array([1., 1.5, 1., .9, .9, .9])
        cost = [_real(np.column_stack((h, dh))*wt[:, None]),
                .58*_real(np.column_stack((k, dk))*wt[:, None])]
        # Separate order and azimuth. Spherical terms are free to balance
        # the RMS objective. Higher-order terms are coupled through real coils.
        penalty = {"low": .04, "balanced": .035, "shape": 0., "high": .12}[label]
        cost.extend(penalty*block/rms for order, block in effects if order <= degree)
        cost.append(np.column_stack((np.zeros(len(move)), .6*move)))
        cost.append(np.r_[.035, 2.*grad][None, :])
        full = np.vstack(cost)
        mat, target = full[:, 1:], -full[:, 0]
        # Regularise the local fit in physical control units.
        a = mat[:, idx]*scale
        q = angles[np.ix_(idx, idx)]*np.outer(scale, scale)
        step = np.linalg.solve(a.T@a + 8.*q + .016**2*np.eye(len(idx)), a.T@target)
        step /= max(1., np.max(abs(step)), np.linalg.norm(move[:, idx]@(step*scale))/.24)
        delta = np.zeros(len(current))
        delta[idx] = step*scale
        result[label] = dict(
            proposed_A={name: float(current[i]+delta[i]) for i, name in zip(idx, allowed)},
            linear_harmonics=np.abs(h+dh@delta).tolist(),
            linear_core_harmonics=np.abs(k+dk@delta).tolist(),
            linear_rms_change_nm=float(rms*(grad@delta)),
            angular_change_rms_mrad=float(np.sqrt(max(0., delta @ angles @ delta))))
    return result


def symmetry(plane, weights, differential):
    w = weights/weights.sum()
    centre = np.average(plane[:, :2], axis=0, weights=w)*1.e9
    xy = plane[:, :2]*1.e9 - centre
    z = xy[:, 0]+1j*xy[:, 1]
    rms = float(np.sqrt(w @ abs(z)**2))
    if len(z) < 32 or not rms > 0.:
        return dict(status="unresolved", reason="Need a resolved two-dimensional specimen spot.")
    # Use the same power-of-two window for similar settings. Never clip
    # the population used to calculate symmetry or aberration diagnostics.
    half = float(2.**np.ceil(np.log2(3.*rms)))
    counts = np.histogram2d(xy[:, 1], xy[:, 0], bins=121, range=2*[(-half, half)], weights=weights)[0]
    grid = dict(half_width_nm=half, centre_nm=centre.tolist(), pA=counts.tolist(),
                captured_fraction=float(counts.sum()/weights.sum()))
    model = differential.response
    dz = np.empty((len(w), 0), complex)
    if model is not None:
        dz = _polynomial(plane[:, 2:4]) @ model[0]
        dz -= w @ dz
    moments = _moments(z, w, dz, 0.)
    core = _moments(z, w, dz, .35*rms)
    h = moments[0]
    ratio = np.sqrt((1.+abs(h[1]))/max(1.e-15, 1.-abs(h[1])))
    report = dict(status="complete", count=len(w), current_pA=float(weights.sum()),
                  axis_ratio=float(ratio), orientation_deg=float(np.degrees(np.angle(h[1]))*.5 % 180),
                  harmonics=abs(h).tolist(), core_harmonics=abs(core[0]).tolist(),
                  phases_deg=(np.degrees(np.angle(h))/np.arange(1, 7)).tolist(),
                  score=float(np.linalg.norm(h)), core_score=float(np.linalg.norm(core[0])),
                  rms_radius_nm=rms, grid=grid, proposals={},
                  weighting="Current times squared radius about the centroid. Core weight is "
                  "tapered by 1/(1+(radius/(0.35 RMS))^2). Scores are L2 norms for m=1..6.")
    fit, effects = _aberrations(plane, z, w, dz)
    report["aberrations"] = fit
    if model is not None and fit["rank"] == fit["columns"]:
        report["derivative_relative_residual"] = dict(zip(differential.controls, model[1].tolist()))
        report["proposals"] = _proposals(z, w, dz, moments, core, effects, differential.report)
    return report
