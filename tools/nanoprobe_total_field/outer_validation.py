"""Check fifth-order fits against measured FEM endpoints in a fresh paired fan.

The two arguments are same-run apex scans, one for each physical setting.
Use the reference angles only to choose pairs. Do not classify the moving
pupil again after tuning. All lengths returned by this module are in pm.
"""
import numpy as np

from single_aberrations import _basis, _solve, prediction_errors


def outer_pairs(end, threshold_mrad=25.):
    if len(end) % 2 or not np.isfinite(end).all():
        raise ValueError("Expected complete opposite pairs")
    raw = 1e3*np.arctan(np.linalg.norm(end[:, 2:4], axis=1))
    select = raw.reshape(-1, 2).mean(axis=1) >= threshold_mrad
    if not select.any():
        raise ValueError("No reference pairs at these angles")
    return select


def _validate(end, tags, select):
    if (end.shape != (2*len(select), 4) or not np.isfinite(end).all()
            or len(tags) != len(end) or not np.all(tags[:, 0] == 0.)
            or not np.all(tags[:, 1] == .30) or not np.all(tags[:, 2] >= 0)):
        raise ValueError("Use only the complete monoenergetic apex grid, without the axial row")
    if (not np.array_equal(tags[::2, 2], tags[1::2, 2])
            or np.any((tags[1::2, 3]-tags[::2, 3]) % 32 != 16)):
        raise ValueError("Opposite partners must be adjacent")
    rings = np.unique(tags[:, 2])
    if len(rings) < 6 or any(not np.array_equal(
            np.sort(tags[tags[:, 2] == r, 3]), np.arange(32)) for r in rings):
        raise ValueError("Need 32 distinct azimuths in each of at least six rings")
    return rings


def outer_validation(end, tags, select):
    """Re-fit every reduced model, holding out paired azimuths or two whole rings."""
    rings = _validate(end, tags, select)
    scores = {}
    for mode in ('azimuth', 'outer_rings'):
        folds = []
        if mode == 'azimuth':
            masks = [tags[:, 3] % 4 == k for k in range(4)]
        else:
            masks = [tags[:, 2] >= rings[-2]]
        for mask in masks:
            test = mask & np.repeat(select, 2) if mode == 'azimuth' else mask
            if test.any():
                folds.append(prediction_errors(end[~mask], end[test]))
        if not folds:
            raise ValueError("No outer rays held out")
        counts = [s['n'] for s in folds]

        def pooled(get):
            return float(1000*np.sqrt(np.average([get(s)**2 for s in folds], weights=counts)))

        orders = [pooled(lambda s: s['orders_rms_nm'][i]) for i in range(5)]
        omitted = {k: pooled(lambda s: s['without_rms_nm'][k]) - orders[-1]
                   for k in folds[0]['without_rms_nm']}
        scores[mode] = dict(rays=sum(counts), order_pm=orders, extra_pm=omitted)
    return scores


def _components(end):
    design, _, blocks = _basis(end[:, 2:4])
    xy = end[:, :2]*1e12
    coeff, _, condition = _solve(design.reshape(len(end)*2, -1), xy.ravel())
    if coeff is None:
        raise ValueError("Incomplete basis on this pupil")
    pieces = {k: design[:, :, sl] @ coeff[sl] for k, sl in blocks.items()}
    pieces['offset_rotation'] = design[:, :, :3] @ coeff[:3]
    pieces['residual'] = xy - design @ coeff
    return pieces, condition, design, coeff, blocks


def half_difference_change(ref, new, tags, select):
    """Split observed change of mean-square half-separation, including cancellations.

    For measured pair half-differences H, (H1+H0) dot (H1-H0) gives the
    exact difference in squared norms. Split only the second factor using
    each setting's own fitted basis, including the unexplained residual.
    Contributions depend on the basis and are not independent coil effects.
    Caller must check identical initial phase coordinates and transmission.
    """
    for end in (ref, new):
        _validate(end, tags, select)

    def half(x):
        return .5*(x[::2]-x[1::2])[select]

    def ms(x):
        return float(np.mean(np.sum(x*x, axis=1)))

    u, v = half(ref[:, :2])*1e12, half(new[:, :2])*1e12
    p, c0, d0, b0, blocks = _components(ref)
    q, c1, d1, b1, _ = _components(new)
    signed = {k: float(np.mean(np.sum((u+v)*half(q[k]-p[k]), axis=1))) for k in p}
    # Separately report the effects of fitted coefficient changes and of
    # evaluating the gradient at different measured slopes. Use the symmetric
    # product identity to assign the interaction equally to both parts.
    split = {}
    for k, sl in blocks.items():
        coeff_part = .5*(d1[:, :, sl]+d0[:, :, sl]) @ (b1[sl]-b0[sl])
        slope_part = .5*(d1[:, :, sl]-d0[:, :, sl]) @ (b1[sl]+b0[sl])
        components = [float(np.mean(np.sum((u+v)*half(x), axis=1)))
                      for x in (coeff_part, slope_part)]
        np.testing.assert_allclose(sum(components), signed[k], atol=1e-7)
        split[k] = dict(coefficient=components[0], slope=components[1])
    delta = ms(v)-ms(u)
    np.testing.assert_allclose(sum(signed.values()), delta, atol=1e-7, rtol=1e-9)
    return dict(pairs=int(select.sum()), reference_rms_pm=ms(u)**.5,
                trial_rms_pm=ms(v)**.5, delta_pm2=delta, signed_pm2=signed,
                condition=[c0, c1], split_pm2=split)
