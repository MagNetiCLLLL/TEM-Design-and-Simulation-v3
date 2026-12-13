"""Geometric aberration diagnostics for complete, monoenergetic tip-apex rings."""

import csv
from pathlib import Path

import numpy as np

from temsim.optics.probe_correction import TERMS, pupil_gradient


_SCALE = 0.030  # Reference mechanical slope, matching probe_symmetry_live.


def _folds(ring, azimuth):
    radii = np.unique(ring)
    for radius in radii:
        if not np.array_equal(np.sort(azimuth[ring == radius]), np.arange(32)):
            raise ValueError("Each ring must contain azimuth indices 0 through 31 exactly once")
    return {
        # Opposite emissions (i, i+16) always stay in the same fold.
        "azimuth": [azimuth % 4 == k for k in range(4)],
        "radial": [ring == r for r in radii[1:-1]],
    }


def _solve(a, b):
    """Fit both components together. Normalize columns on training rows only."""
    norms = np.linalg.norm(a, axis=0)
    scale = np.where(norms > 0, norms, 1.)
    coef, _, rank, singular = np.linalg.lstsq(a / scale, b, rcond=1.e-9)
    if rank < a.shape[1]:
        return None, int(rank), None
    return coef / scale, int(rank), float(singular[0] / singular[-1])


def _evaluate(design, xy, folds):
    # Rows alternate actual x and y intercepts. RMS is a 2D length per electron.
    a = design.reshape(2 * len(xy), -1)
    b = xy.ravel()
    coef, rank, cond = _solve(a, b)
    summary = dict(columns=a.shape[1], rank=rank, condition=cond, fit_rms_nm=None)
    if coef is not None:
        summary["fit_rms_nm"] = float(np.linalg.norm(a @ coef - b) / np.sqrt(len(xy)))
    for name, masks in folds.items():
        errors = []
        for mask in masks:
            hold = np.repeat(mask, 2)
            local, _, _ = _solve(a[~hold], b[~hold])
            if local is None:
                break
            errors.append(a[hold] @ local - b[hold])
        summary[name + "_rms_nm"] = None
        if masks and len(errors) == len(masks):
            delta = np.concatenate(errors).reshape(-1, 2)
            summary[name + "_rms_nm"] = float(np.linalg.norm(delta) / np.sqrt(len(delta)))
    return summary, coef


def _polynomial(slopes):
    """Unconstrained vector polynomial, including independent intercepts."""
    x, y = (slopes / _SCALE).T
    monomials = np.column_stack([x**j * y**(n-j) for n in range(6) for j in range(n+1)])
    return np.einsum("ik,ab->iakb", monomials, np.eye(2)).reshape(len(x), 2, -1)


def _delta(reduced, full):
    return None if reduced is None or full is None else reduced - full


def _basis(slopes):
    rotation = slopes[:, ::-1] * [-1., 1.] / _SCALE
    vectors = [np.broadcast_to(axis, slopes.shape) for axis in np.eye(2)] + [rotation]
    degrees = [0, 0, 0]
    blocks = {}
    for name, (order, _) in TERMS.items():
        start = len(vectors)
        vectors.extend(g / (1.e6 * _SCALE**order) for g in pupil_gradient(slopes, name))
        blocks[name] = slice(start, len(vectors))
        degrees.extend([order] * (len(vectors) - start))
    return np.stack(vectors, axis=-1), np.asarray(degrees), blocks


def prediction_errors(training, test, weights=None):
    """Test on separately launched rays. Inputs are [x,y] in metres and [tx,ty] slopes."""
    a, degrees, blocks = _basis(training[:, 2:4])
    b = _basis(test[:, 2:4])[0]
    if not np.isfinite(training[:, :4]).all() or not np.isfinite(test[:, :4]).all():
        raise ValueError("Use specimen arrivals only")

    def error(use):
        design = a[:, :, use].reshape(len(training)*2, -1)
        coef, _, _ = _solve(design, training[:, :2].ravel()*1e9)
        if coef is None:
            raise ValueError("Insufficient independent training slopes")
        delta = b[:, :, use] @ coef - test[:, :2]*1e9
        return float(np.sqrt(np.average(np.sum(delta**2, axis=1), weights=weights)))

    scores = [error(degrees <= k) for k in range(1, 6)]
    omitted = {}
    for name, block in blocks.items():
        keep = np.ones(len(degrees), bool)
        keep[block] = False
        omitted[name] = error(keep)
    return dict(n=len(test), orders_rms_nm=scores, without_rms_nm=omitted)


def fit_orders(slopes, xy_nm, ring, azimuth_index, output, label):
    """Fit a single apex and energy using measured, uncentred dx/dz, dy/dz.

    Ring IDs increase with launch radius. The two intercepts and one rotation
    are global nuisance terms, refit in each training fold. Equal ray weights
    measure the controlled fan, not a physical current distribution.
    """
    slopes, xy = np.asarray(slopes, float), np.asarray(xy_nm, float)
    ring, azimuth = np.asarray(ring), np.asarray(azimuth_index)
    if (ring.ndim != 1 or ring.size == 0 or azimuth.shape != ring.shape
            or slopes.shape != (ring.size, 2) or xy.shape != slopes.shape
            or not np.isfinite(slopes).all() or not np.isfinite(xy).all()
            or not np.isfinite(ring).all()):
        raise ValueError("Provide finite N by 2 slopes and landings with one ring and azimuth per ray")
    folds = _folds(ring, azimuth)
    design, degrees, blocks = _basis(slopes)
    orders = []
    for degree in range(1, 6):
        stats, coef = _evaluate(design[:, :, degrees <= degree], xy, folds)
        orders.append(dict(model="gradient", degree=degree, **stats))
    polynomial, _ = _evaluate(_polynomial(slopes), xy, folds)
    polynomial = dict(model="vector_polynomial", degree=5, **polynomial)

    terms = []
    for name, (order, harmonic) in TERMS.items():
        block = blocks[name]
        row = dict(term=name, order=order, harmonic=harmonic,
                   x_nm=None, y_nm=None, amplitude_nm=None, orientation_deg=None)
        if coef is not None:
            c = coef[block]
            row.update(x_nm=float(c[0]), amplitude_nm=float(np.linalg.norm(c)))
            if harmonic:
                row["y_nm"] = float(c[1])
                if row["amplitude_nm"] > 0:
                    row["orientation_deg"] = float(np.degrees(np.arctan2(c[1], c[0])) / harmonic)
        # Remove the entire term (both quadratures) and refit everything else.
        omitted = {}
        for degree in sorted({5, order}):
            keep = degrees <= degree
            keep[block] = False
            omitted[degree], _ = _evaluate(design[:, :, keep], xy, folds)
        for degree, prefix in ((5, ""), (order, "own_order_")):
            for name_cv in folds:
                key = name_cv + "_rms_nm"
                row[prefix + name_cv + "_delta_nm"] = _delta(omitted[degree][key], orders[degree-1][key])
        terms.append(row)

    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    for suffix, rows in (("orders", [*orders, polynomial]), ("terms", terms)):
        with (folder / f"{label}_{suffix}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return dict(
        count=len(xy), rings=len(np.unique(ring)), scale_mrad=1000 * _SCALE,
        orders=orders, terms=terms, polynomial5=polynomial,
        nuisance_nm=coef[:3].tolist() if coef is not None else None,
        convention="Laboratory -grad W. Signed components in nm = coefficient in mm × 1e6 × "
                   "0.03^order. Nuisance terms are X,Y offsets and rotation at slope 0.03.",
        validation="Equal-ray 2D RMS. Four azimuth folds keep opposite partners together. "
                   "Radial folds leave out one interior ring each. Delta = omitted-term RMS "
                   "minus baseline RMS at order five or own order. Condition uses normalized "
                   "columns. Null scores indicate missing folds or deficient rank.",
    )
