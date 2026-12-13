"""Pairwise inversion diagnostics for newly emitted Hard-Edge FEM fans."""
import numpy as np


def split_midpoints(mid, groups, weights):
    """Return weighted vectors of within-group scatter and group means.

    Use midpoints relative to the same global centroid, even when analysing
    a subset. Each vector norm is a 2D RMS length. Groups are launch rings
    for a controlled apex fan or fixed reference-angle bins for a finite tip.
    Only a complete fixed-energy, fixed-origin ring isolates azimuth.
    """
    mid = np.asarray(mid, float)
    groups = np.asarray(groups)
    w = np.asarray(weights, float)
    if (mid.shape != (len(w), 2) or groups.shape != w.shape or w.ndim != 1
            or not np.isfinite(mid).all() or not np.isfinite(w).all()
            or np.any(w < 0.) or w.sum() <= 0):
        raise ValueError("Provide finite midpoint pairs and nonnegative weights")
    _, ids = np.unique(groups, return_inverse=True)
    w = w / w.sum()
    mass = np.bincount(ids, weights=w)
    summed = np.column_stack([np.bincount(ids, weights=w*x) for x in mid.T])
    means = np.divide(summed, mass[:, None], out=np.zeros_like(summed),
                      where=mass[:, None] > 0)
    return (np.sqrt(w[:, None])*(mid-means[ids])).ravel(), (np.sqrt(mass[:, None])*means).ravel()


def midpoint_prediction(end, tags, selection):
    """Refit both landing coordinates, score held-out pair midpoints only.

    Folds remove both partners together. Use actual uncentred positions in
    metres and slopes. Report the error in picometres per pair. The refits
    measure prediction accuracy only.
    """
    from single_aberrations import _basis, _solve
    from outer_validation import _validate

    rings = _validate(end, tags, selection)
    design, _, blocks = _basis(end[:, 2:4])
    xy = end[:, :2]*1e12

    def score(folds, subset, omit):
        keep = np.ones(design.shape[-1], bool)
        for term in omit:
            keep[blocks[term]] = False
        matrix = design[:, :, keep]
        errors, cond = [], []
        for hold in folds:
            test = hold & np.repeat(subset, 2)
            if not test.any():
                continue
            if not np.array_equal(test[::2], test[1::2]):
                raise ValueError("Split an opposite pair")
            coef, _, condition = _solve(matrix[~hold].reshape(-1, keep.sum()),
                                        xy[~hold].ravel())
            if coef is None:
                raise ValueError("Deficient fit on training pupil")
            delta = matrix[test] @ coef - xy[test]
            errors.append(.5*(delta[::2]+delta[1::2]))
            cond.append(condition)
        if not errors:
            raise ValueError("No pairs held out")
        values = np.vstack(errors)
        return dict(pairs=len(values), rms_pm=float(np.linalg.norm(values)/np.sqrt(len(values))),
                    max_condition=max(cond))

    azimuth = [tags[:, 3] % 4 == k for k in range(4)]
    radial = [tags[:, 2] >= rings[-2]]
    all_pairs = np.ones(len(selection), bool)
    variants = [(), ('A2',), ('D4',), ('A2','D4'), ('B2',), ('A5',)]
    return {name: {'+'.join(omit) or 'complete': score(folds, subset, omit)
                   for omit in variants}
            for name, folds, subset in [('azimuth', azimuth, all_pairs),
                                        ('outer_azimuth', azimuth, selection),
                                        ('outer_rings', radial, all_pairs)]}


def ring_spectrum(mid, phi):
    """Complex-vector harmonics on a complete uniform grid of opposite pairs.

    phi is the measured launch azimuth of the first partner in radians.
    Positive and negative orders are distinct for x + i y. Their powers
    add to the variance within this ring, independent of its mean position.
    """
    mid = np.asarray(mid, float)
    phi = np.asarray(phi, float)
    n = len(mid)
    if (n < 5 or mid.shape != (n, 2) or phi.shape != (n,)
            or not np.isfinite(mid).all() or not np.isfinite(phi).all()):
        raise ValueError("Expected finite XY and at least five azimuths")
    ordered = np.sort(np.mod(phi, np.pi))
    spacing = np.diff(np.r_[ordered, ordered[0]+np.pi])
    if not np.allclose(spacing, np.pi/n, rtol=1e-8, atol=1e-12):
        raise ValueError("Azimuths must span one complete half turn uniformly")
    z = mid[:, 0] + 1j*mid[:, 1]
    orders = 2*np.rint(np.fft.fftfreq(n)*n).astype(int)
    coefficients = np.exp(-1j*orders[:, None]*phi) @ (z-z.mean()) / n
    np.testing.assert_allclose(np.sum(abs(coefficients)**2),
                               np.mean(abs(z-z.mean())**2), rtol=1e-8, atol=1e-22)
    return {int(k): c for k, c in zip(orders, coefficients, strict=True) if k}


def angular_components(end, tags):
    """Split measured within-ring variance using the fitted vector basis.

    Pair first and remove ring means separately for each term, including
    the unexplained residual. Inner products with the measured variation
    retain cancellations. Each term uses both signed quadratures together.
    Input units are metres and slopes. Output units are pm and pm squared.
    """
    from outer_validation import _components, _validate

    _validate(end, tags, np.ones(len(end)//2, bool))
    groups, w = tags[::2, 2], tags[::2, 5]

    def angular(x):
        return split_midpoints(.5*(x[::2]+x[1::2]), groups, w)[0]

    measured = angular(end[:, :2]*1e12)
    pieces = {k: angular(v) for k, v in _components(end)[0].items()}
    np.testing.assert_allclose(sum(pieces.values()), measured, atol=1e-8)
    signed = {k: float(measured @ v) for k, v in pieces.items()}
    np.testing.assert_allclose(sum(signed.values()), measured @ measured, atol=1e-7)
    a, d = pieces['A2'], pieces['D4']
    return dict(rms_pm=float(np.linalg.norm(measured)),
                terms_pm={k: float(np.linalg.norm(v)) for k, v in pieces.items()},
                signed_pm2=signed, joint_A2_D4_pm=float(np.linalg.norm(a+d)),
                cross_A2_D4_pm2=float(2*a@d))
