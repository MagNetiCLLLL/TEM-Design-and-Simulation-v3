"""High-dispersion EELS matching with independent synthetic entrance pencils.

Only the 31 drives of the joint FEM solution vary. The fitted pencils set
excitation, never an acceptance criterion on the measured electron ensemble.
"""

from __future__ import annotations

import json

import numpy as np

from temsim.paths import project_root

from . import eels_mesh
from .eels_volume import DRIVES

POSITION_RATIO = 0.95


def installed(meta, energy_ev):
    """Read signed winding setpoints only. Validate optics against the live field separately."""
    path = project_root() / "configs/physics/eels_native.json"
    profile = json.loads(path.read_text(encoding="utf8"))
    if (
        not eels_mesh.is_fixed(meta)
        or profile["schema"] != "eels-native-12000-v1"
        or profile["target_um_ev"] != 12000
        or profile["mesh_sha256"] != meta["mesh_sha256"]
        or profile["inputs_sha256"] != meta["inputs_sha256"]
        or not abs(profile["reference_ev"] - energy_ev) <= 1e-6
        or set(profile["drives_a"]) != set(DRIVES)
    ):
        raise ValueError("Incompatible native EELS profile, mesh or beam energy")
    return _currents([profile["drives_a"][k] for k in DRIVES])


_TILT = 1.0e-4  # slopes at the nominal field-free conjugate
_OFFSET = 5.0e-5  # mm
_HALF_STEP = 0.25  # eV
_WEIGHTS = np.r_[0.0002, np.ones(10), np.full(10, 0.007), np.full(10, 0.6)]
_UNITS = np.array([0.01, 0.5, 10.0, 500.0, 0.05, 200.0, 0.003, 0.003, 0.03])


def require_survey(report, target):
    """Check the two operating points used in the native resolution comparison."""
    gap = {4800: 0.05, 12000: 0.022}[target]
    if (
        report["target_um_ev"] != target
        or report["slit_ev"] is not None
        or report.get("guard_gap_mm") != gap
        or report["slit_gap_um"] != gap * 1000
        or not report["corrected"]
        or not np.isclose(report["path_step_mm"], 0.5, rtol=0, atol=1e-9)
        or not eels_mesh.is_fixed(report["field"])
        or not eels_mesh.fixed_column(report["column"])
    ):
        raise ValueError(f"Expected the corrected, guarded {target} µm/eV operating point")
    if target == 12000 and not np.array_equal(
        installed(report["field"], report["column"]["reference_ev"]),
        [report["drives_a"][key] for key in DRIVES],
    ):
        raise ValueError("The 12000 µm/eV operating currents have changed")


def _currents(drives):
    x = np.asarray(drives, dtype=float)
    if x.shape != _WEIGHTS.shape or not np.isfinite(x).all():
        raise ValueError("Expected 31 finite EELS currents")
    return x


def _pencils():
    states = np.zeros((10, 4))
    states[1:3, 2] = [-_TILT, _TILT]
    states[3, 3] = _TILT
    states[6:8, 0] = [-_OFFSET, _OFFSET]
    states[8:, 2] = [-_TILT, _TILT]
    losses = np.zeros(10)
    losses[4:6] = [-_HALF_STEP, _HALF_STEP]
    losses[8:] = 0.5
    return states, losses


def _response(paths):
    a = paths[:, :, 0]
    anchor = a[0]
    b = (a[2] - a[1]) * 0.5 / _TILT
    d = (a[5] - a[4]) * 0.5 / _HALF_STEP
    if not np.isfinite(paths).all() or abs(d[0]) < 1.0e-9:
        raise ValueError("Degenerate EELS pencil response")
    vertical = paths[3, -1, 1] / _TILT
    mag = (a[7, 0] - a[6, 0]) * 0.5 / _OFFSET
    ratio = mag * (-0.005 / d[0])
    return anchor, b, d, vertical, ratio


def measures(model, drives):
    """Return 13 focus checks in eels_focus order plus signed position sensitivity.

    Dispersion uses +/-0.25 eV to stay within the pilot orbit at 12 mm/eV.
    Off-energy angular response uses +0.5 eV. The last value is the signed
    slit magnification normalised to a -0.005 mm/eV slit dispersion. For
    -0.95 the equivalent shift for a 50 nm entrance displacement is 9.5 meV.
    """
    p = model.pilot(_currents(drives), *_pencils())
    anchor, b, d, v, ratio = _response(p)
    a = p[:, :, 0]
    return np.r_[
        anchor,
        b,
        d,
        v,
        (a[1] + a[2]) * 0.5 - anchor,
        a[3] - anchor,
        (a[9] - a[8]) * 0.5 - b * _TILT,
        ratio,
    ]


def validate(model, drives, dispersion=12000, ratio=POSITION_RATIO):
    """Check focus and clear central trajectories, including intermediate steps.

    The optimisation pilot clamps divergent trials. Check the complete inner
    path independently, inside the central 5.8 mm field representation. Full
    trace and channel calibration remain necessary for the outer strip.
    """
    x = _currents(drives)
    y = measures(model, x)
    target = dispersion * 0.001
    if not (
        np.isfinite(y).all()
        and abs(y[0]) < 0.00003
        and abs(y[1]) < 0.0007
        and abs(y[2]) < 0.2
        and abs(y[3]) < 10.0
        and y[4] < -0.001
        and abs(y[5] - target) < 0.00025
        and abs(y[6]) < 10.0
        and max(abs(y[8]), abs(y[10])) < 0.001
        and abs(y[12]) < 0.005 * target
        and abs(y[13] + ratio) < 0.002
    ):
        raise ValueError("High-dispersion EELS focus, dispersion or position response failed")
    states, losses = _pencils()
    g = model.g
    paths = model.pilot(x, states[:8], losses[:8], indices=np.arange(1, len(g.s)))
    if not np.isfinite(paths).all() or np.max(np.linalg.norm(paths, axis=2)) >= 5.8:
        raise ValueError("High-dispersion central trajectories leave the inner FEM field")
    axis = np.linspace(-0.25, 0.25, 17)
    sweep = model.pilot(x, np.zeros((len(axis), 4)), axis)
    if not (
        np.all(np.diff(sweep[:, 0, 0]) < 0)
        and np.all(np.diff(sweep[:, 1, 0]) > 0)
        and np.all(np.abs(sweep[:, 1, 0]) < g.pitch_mm * g.pixels * 0.5)
    ):
        raise ValueError("Nonmonotonic or obstructed central EELS interval")
    return y


def check_strip(beam, *, centre_loss_ev=0.0):
    """Trace the 0.50 eV angle pair through the outer mesh and finite strip."""
    states, losses = _pencils()
    t, _ = beam.trace(states, beam.energy_ev - centre_loss_ev - losses)
    g = beam.geometry
    if (
        np.any(t[:, 0])
        or not np.all(np.abs(t[:, 4]) < g.pitch_mm * g.pixels / 2)
        or not np.all(np.abs(t[:, 5]) <= g.height_mm / 2)
    ):
        raise ValueError("A native EELS calibration pencil misses the strip")
    # Unlike the fast pilot, the full trace switches to outer-grid forces
    # at 5.8 mm. The +0.50 eV pencils end near 6 mm.
    chrom = 0.5 * (t[9, 3:5] - t[8, 3:5] - t[2, 3:5] + t[1, 3:5])
    if not abs(chrom[1]) < 0.005 * beam.target * 0.001:
        raise ValueError("Excess off-energy angular error on the native EELS strip")
    return chrom


def _fit(model, x, gain, sensitivity, vertical=0.0):
    """Gauss-Newton step sequence with scaled minimum-norm drive updates."""
    states, losses = _pencils()
    target = np.array([0, 0, 0, 0, gain, 0, 0, 0, sensitivity])

    def residual(drives):
        paths = model.pilot(drives, states[:8], losses[:8])
        a = paths[:, :, 0]
        anchor, b, d, v, ratio = _response(paths)
        xx = (a[1, 1] + a[2, 1]) * 0.5 - anchor[1]
        yy = a[3, 1] - anchor[1]
        delta = (np.r_[anchor, b, d[1], v, xx, yy, ratio] - target) / _UNITS
        if vertical is None:
            return np.delete(delta, 5)
        delta[5] -= vertical / _UNITS[5]
        return delta

    for _ in range(15):
        y = residual(x)
        if np.max(abs(y)) < 0.0003:
            return x
        jac = []
        for j, weight in enumerate(_WEIGHTS):
            dx = 1.0e-7 if j else 1.0e-9
            z = x.copy()
            z[j] += dx
            jac.append((residual(z) - y) * weight / dx)
        if not np.isfinite(jac).all():
            raise ValueError("Nonfinite EELS current Jacobian")
        step = np.linalg.lstsq(np.array(jac).T, -y, rcond=1.0e-8)[0]
        size = np.max(abs(step))
        if not np.isfinite(size) or size == 0:
            break
        x = x + step * _WEIGHTS * min(1.0, 0.5 / size)
    raise ValueError(f"High-dispersion EELS fit stalled at {gain:g} mm/eV, ratio {sensitivity:g}")


def native(model, drives, dispersion=12000, ratio=POSITION_RATIO):
    """Continue a freshly matched 4800 um/eV joint-FEM orbit to a narrow band.

    Constrain slit and sensor conjugacy but allow slit dispersion to float.
    At fixed sensor gain this permits a reduction in the input-position
    contribution to energy width. Release vertical focus during the stiff
    part of the continuation and restore it before accepting any solution.
    """
    if not (8000 <= dispersion <= 12000 and dispersion % 400 == 0 and 0 < ratio < 3.9):
        raise ValueError("Expected 8000 to 12000 um/eV in steps of 400 and 0 < ratio < 3.9")
    x = _currents(drives).copy()
    for i in range(1 + round((dispersion - 4800) / 400)):
        gain = 4.8 + i * 0.4
        x = _fit(model, x, gain, -4.5)
    start = -4.5
    for i in range(1, 5):
        aim = -4.5 + i * 0.15
        try:
            x = _fit(model, x, gain, aim)
        except ValueError:
            # Start the free-vertical segment at the last converged point.
            break
        start = aim
    for aim in np.linspace(start, -ratio, 1 + max(1, round((-start - ratio) / 0.1)))[1:]:
        x = _fit(model, x, gain, aim, vertical=None)
    height = measures(model, x)[6]
    for goal in np.linspace(height, 0, 1 + max(1, round(abs(height) / 300)))[1:]:
        x = _fit(model, x, gain, -ratio, vertical=goal)
    validate(model, x, dispersion, ratio)
    return x
