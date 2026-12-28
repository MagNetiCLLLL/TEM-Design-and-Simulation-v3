"""Two optical controls using the actual installed shared-gap C1 and C2 winding fields."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from temsim.fem.illumination import _pencil
from temsim.physics.condenser_response import _crossings_mm


def coupled_defaults(mode):
    """First source image, second conjugate or absolute foil gain, clear diameter."""
    return {
        "nano_probe": (598.327, None, 4.3248, 60.),
        "nano_probe_large_angle": (549.963, 818.2, None, 13.),
        "micro_probe": (549.897, 709., None, 20.),
    }[mode]


def drive_basis(strength, spacing):
    """Equalize the two independent field responses without changing the physical field."""
    matrix = strength * np.sqrt(spacing[:, None])
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    if not np.isfinite(singular).all() or singular[-1] <= singular[0]*1.e-10:
        raise ValueError("C1 and C2 cannot be separated on the supplied field grid")
    # The first coordinate is positive for like-signed positive winding currents.
    # The weak coordinate is oriented towards positive C1.
    vt *= np.sign(vt[:, :1])
    transform = vt.T * (np.linalg.norm(matrix[:, 0])/singular)
    return transform, float(singular[0]/singular[1])


def coordinated_currents(model, mode, *, spot_mm=None, second_mm=None, foil_gain=None):
    """Fit two conjugates or one conjugate and the signed transfer to the C2 foil.

    The similarity of the two columns makes an unconstrained solve in physical
    amperes numerically ill-conditioned. The optimizer works in orthogonal
    field coordinates. Only the inverse-mapped signed physical currents are
    supplied to the full FEM propagation.
    """
    if not model.installed or mode not in ("nano_probe", "nano_probe_large_angle", "micro_probe"):
        raise ValueError("Select an installed C1/C2 illumination mode")
    normal = mode == "nano_probe"
    if (normal and second_mm is not None) or (not normal and foil_gain is not None):
        raise ValueError("Normal uses foil gain. Large Angle and Microprobe use a second image")
    spot, second, gain, _ = coupled_defaults(mode)
    spot = spot if spot_mm is None else spot_mm
    second = second if second_mm is None else second_mm
    gain = gain if foil_gain is None else foil_gain
    if normal:
        if not (580. <= spot <= 620. and 0. < gain < np.inf):
            raise ValueError("Normal requires a 580–620 mm first image and a positive finite foil gain")
    elif not (545. < spot <= 556. and (650. < second < 765. if mode == "micro_probe" else 765. < second < 830.)):
        raise ValueError("Both source images must lie in their selected crossover intervals")

    stop = np.searchsorted(model.z, 840.)+1
    z = model.z[:stop]
    f = np.ascontiguousarray(model.strength[:stop-1, :2])
    basis, condition = drive_basis(f, np.diff(z))
    first, other = (spot, z[model.foil] if normal else second)

    def residual(amps):
        p = _pencil(z, f, amps, model.start)
        heights = np.interp([first, other], z, p[:, 0])
        if normal:
            heights[1] += gain
        return heights

    # Follow the lowest common-drive branch supporting the requested number
    # of images. Use one sign convention for both windings' common mode.
    def equations(x):
        return residual(basis @ x)
    x0 = np.array([-10. if normal else -46., 0.])
    result = least_squares(equations, x0, jac="3-point", bounds=([-22., -22.] if normal else [-66., -50.],
                          [-.01, 22. if normal else 50.]), xtol=1.e-13, ftol=1.e-13, gtol=1.e-13,
                          max_nfev=60)
    amps = basis @ result.x
    path = _pencil(z, f, amps, model.start)
    roots = _crossings_mm(z*.001, path[:, 0])
    targets = [first] if normal else [first, second]
    if (not result.success or len(roots) != len(targets) or np.max(abs(residual(amps))) > 1.e-8
            or np.max(abs(np.subtract(roots, targets))) > 1.e-5):
        raise ValueError("C1/C2 targets are not jointly reachable on the selected branch. "
                         "Move the two inputs closer to their defaults.")
    # Local inversion is expressed in the original physical coordinates.
    slope = np.interp([first, other], z, path[:, 1])
    rows = -1./slope if not normal else np.array([-1./slope[0], -1.])
    j = rows[:, None] * result.jac @ np.linalg.inv(basis)
    if not np.isfinite(j).all() or np.linalg.matrix_rank(j) < 2:
        raise ValueError("No local independent optical adjustment at these currents")
    values = dict(model.nominal, C1=float(amps[0]), C2=float(amps[1]))
    return values, dict(schema="installed-c12-coordinates-v1", spot_mm=first, second_mm=second,
        foil_gain=gain, condition_number=condition, current_transform_a=basis.tolist(),
        field_coordinates=result.x.tolist(), target_units=["mm", "ratio" if normal else "mm"],
        differential_currents_a_per_target=np.linalg.inv(j).tolist(), predicted_images_mm=roots,
        predicted_foil_gain=float(abs(path[model.foil, 0])), evaluations=int(result.nfev),
        assumption="Fixed linear permeability, original two windings, original windows and no thermal limits.")
