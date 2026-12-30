"""Fit one signed 31-current EELS excitation on two independent 3-D field meshes.

The detector target is 480 or 1600 micrometres/eV with -5 at the slit.
Use the operating mesh first, then the transverse-refinement mesh. This is
an optional calibration run. No specimen electrons enter the fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.eels_focus import Match, _measures
from temsim.fem.eels_trace3d import JointFilter
from temsim.fem.eels_volume import DRIVES, read
from temsim.fem.resources import limit_worker


REFERENCE_EV = 300000.5510803412
# Prism, ten quadrupoles, ten dipoles and ten sextupoles, all in amperes.
SCALE = np.r_[0.003, np.ones(10) * 0.24, np.ones(10) * 0.16, np.ones(10) * 0.6]
UNITS = np.array([0.0005, 0.01, 3.0, 40.0, 0.0001, 0.005, 50.0])
LINEAR = np.r_[0:7, 13:20]
NONLINEAR = np.setdiff1d(np.arange(26), LINEAR)


def _linear(model, currents):
    # Remove the expected inverted slit image from the detector coordinates.
    # This separates errors of the relay from upstream deflection.
    gain = getattr(model, "transfer_gain", 96.0)
    y = _measures(model, currents, False)
    return np.r_[y[0], y[1] + gain * y[0], y[2], y[3] + gain * y[2], y[4] + 0.005, y[5] + gain * y[4], y[6]]


def _linear_jacobian(model, currents):
    base = _linear(model, currents)
    columns = []
    h = 1.0e-7
    for i in range(len(SCALE)):
        trial = currents.copy()
        trial[i] += SCALE[i] * h
        columns.append((_linear(model, trial) - base) / h)
    return base / UNITS, np.array(columns).T / UNITS[:, None]


def _align(model, currents, *, guarded=False):
    """Steer the reference pencil onto the slit using the prism alone."""
    aligned = currents.copy()
    for _ in range(3):
        z = _linear(model, aligned)
        trial = aligned.copy()
        trial[0] += 1.0e-8
        difference = _linear(model, trial)[0] - z[0]
        if guarded and abs(difference) < 1.0e-9:
            break
        aligned[0] -= z[0] / difference * 1.0e-8
    return aligned


def _project(model, currents, steps):
    """Restore the seven paraxial constraints on one mesh."""
    for _ in range(steps):
        residual, jac = _linear_jacobian(model, currents)
        if max(abs(residual)) < 1.0e-4:
            return currents
        step = np.linalg.lstsq(jac, -residual, rcond=1.0e-9)[0]
        currents = _align(model, currents + SCALE * step * min(1.0, 0.04 / max(abs(step))))
    return currents


def _common_start(first, second, initial):
    """Move two locally focused solutions together before sharing currents."""
    a = initial.copy()
    b = _project(second, _align(second, initial), 16)
    for iteration in range(110):
        f, j = _linear_jacobian(first, a)
        g, h = _linear_jacobian(second, b)
        distance = (b - a) / SCALE
        print(
            f"Alignment {iteration + 1}: distance {np.linalg.norm(distance):.7g}, "
            f"residuals {max(abs(f)):.5g}, {max(abs(g)):.5g}",
            flush=True,
        )
        if max(abs(f)) > 100 or max(abs(g)) > 100:
            break
        jac = np.vstack([j, h])
        rhs = np.r_[-f, h @ distance - g]
        step = np.linalg.lstsq(jac, rhs, rcond=1.0e-10)[0]
        alpha = min(1.0, 0.28 / max(abs(step)))
        for _ in range(6):
            new_a = _align(first, a + step * SCALE * alpha)
            new_b = _align(second, b + (step - distance) * SCALE * alpha)
            new_a = _project(first, new_a, 5)
            new_b = _project(second, new_b, 5)
            if (
                max(abs(_linear(first, new_a) / UNITS)) < 0.1
                and max(abs(_linear(second, new_b) / UNITS)) < 0.1
                and np.linalg.norm((new_b - new_a) / SCALE) < np.linalg.norm(distance)
            ):
                break
            alpha *= 0.5
        else:
            break
        a, b = new_a, new_b
        if np.linalg.norm(distance) < 1.0e-9:
            break
    return a


def _aberrations(model, currents):
    # Compare the horizontal angular response of ±75 µrad pencils across
    # 0.75 eV. No measured peak positions or spectral labels are supplied.
    t = 0.000075
    losses = np.array([0.0, 0.0, 0.0, 0.75, 0.75, 0.75, 0.75])
    states = np.zeros((7, 4))
    states[1:3, 2] = [-t, t]
    states[3:5, 2] = [-t, t]
    states[6, 3] = t
    x = model.pilot(currents, states, losses)[:, :, 0]
    y = _measures(model, currents, True)
    return np.r_[
        y[6] / 150.0,
        y[7] / 0.0001,
        y[8] / 0.01,
        y[9] / 0.0001,
        y[10] / 0.01,
        (x[4, 1] - x[3, 1] - x[2, 1] + x[1, 1]) / 0.002,
    ]


def _residual(first, second, currents):
    return np.r_[
        _linear(first, currents) / UNITS,
        _aberrations(first, currents),
        _linear(second, currents) / UNITS,
        _aberrations(second, currents),
    ]


def _joint_jacobian(first, second, currents):
    base = _residual(first, second, currents)
    columns = []
    for i in range(len(SCALE)):
        plus, minus = currents.copy(), currents.copy()
        plus[i] += SCALE[i] * 1.0e-7
        minus[i] -= SCALE[i] * 1.0e-7
        columns.append((_residual(first, second, plus) - _residual(first, second, minus)) / 2.0e-7)
    return base, np.array(columns).T


def _restore(first, second, trial, initial_jac):
    for i in range(6):
        trial = _align(first, trial, guarded=True)
        error = np.r_[_linear(first, trial) / UNITS, _linear(second, trial) / UNITS]
        if max(abs(error)) < 0.01:
            break
        if max(abs(error)) > 1.0e3 or not np.isfinite(error).all():
            break
        if i == 0:
            jac = initial_jac
        else:
            jac = np.vstack((_linear_jacobian(first, trial)[1], _linear_jacobian(second, trial)[1]))
        change = np.linalg.lstsq(jac, -error, rcond=2.0e-10)[0]
        if max(abs(change)) > 0.2:
            break
        trial = trial + SCALE * change
    return trial


def _refine(first, second, currents, iterations, trust):
    """Suppress aberrations in the local null space of both linear responses."""
    identity = np.eye(len(SCALE))
    for i in range(iterations):
        q, jac = _joint_jacobian(first, second, currents)
        print(
            f"Correction {i + 1}/{iterations}: linear {max(abs(q[LINEAR])):.5g}, "
            f"nonlinear {max(abs(q[NONLINEAR])):.5g}",
            flush=True,
        )
        if max(abs(q[NONLINEAR])) < 0.1:
            break
        project = identity - np.linalg.pinv(jac[LINEAR], rcond=1.0e-10) @ jac[LINEAR]
        reduced = jac[NONLINEAR] @ project
        step = (
            -project
            @ np.linalg.lstsq(
                np.vstack([reduced, 0.3 * identity]), np.r_[q[NONLINEAR], np.zeros(len(SCALE))], rcond=1.0e-9
            )[0]
        )
        alpha = min(0.9, trust / max(abs(step)))
        for _ in range(7):
            trial = _restore(first, second, currents + SCALE * alpha * step, jac[LINEAR])
            values = _residual(first, second, trial)
            if max(abs(values[LINEAR])) < 0.05 and np.linalg.norm(values[NONLINEAR]) < np.linalg.norm(
                q[NONLINEAR]
            ):
                break
            alpha *= 0.5
        else:
            break
        currents = trial
    return currents


def _narrow_band(first, second, currents):
    """Continue the common 480 µm/eV orbit to higher dispersion in mm/eV."""
    # The high-dispersion strip no longer includes the 17 eV test pencil.
    first.test_loss_ev = second.test_loss_ev = 3.0
    dispersion, increment = 0.48, 0.02
    for i in range(300):
        gain = min(1.6, dispersion + increment) / 0.005
        first.transfer_gain = second.transfer_gain = gain
        start = currents.copy()
        for _ in range(10):
            f, j = _linear_jacobian(first, currents)
            g, h = _linear_jacobian(second, currents)
            residual = np.r_[f, g]
            error = np.max(abs(residual))
            if not np.isfinite(error) or error < 0.006 or error > 1.0e4:
                break
            step = np.linalg.lstsq(np.vstack([j, h]), -residual, rcond=1.0e-10)[0]
            alpha = min(1.0, 0.3 / max(abs(step)))
            currents = _align(first, currents + alpha * SCALE * step, guarded=True)
        if error < 0.01:
            dispersion = gain * 0.005
            print(
                f"Continuation {i + 1}: {1000 * dispersion:.5g} µm/eV, residual {error:.5g}",
                flush=True,
            )
            increment = min(increment * 1.35, 0.05)
            if dispersion >= 1.6 - 1.0e-10:
                return _refine(first, second, currents, iterations=65, trust=0.15)
        else:
            currents = start
            increment *= 0.5
            if increment < 1.0e-5:
                break
    raise ValueError("Shared EELS dispersion failed to reach 1600 µm/eV")


def _check_solution(first, second, currents):
    if not np.isfinite(currents).all():
        raise ValueError("Non-finite shared EELS excitation")
    final = _residual(first, second, currents)
    if not np.isfinite(final).all():
        raise ValueError("Non-finite shared EELS optical residual")
    error = max(abs(final[LINEAR]))
    if error > 0.05:
        raise ValueError(f"Shared EELS linear fit did not converge (scaled residual {error:.6g})")
    print(
        f"Residuals on the two meshes: linear {error:.5g}, nonlinear {max(abs(final[NONLINEAR])):.5g}",
        flush=True,
    )


def _read_start(path, reference_ev, digest, scales):
    profile = json.loads(Path(path).read_text(encoding="utf8"))
    if (
        profile.get("schema") != "eels-paired-480-v1"
        or profile.get("target_um_ev") != 480.0
        or profile.get("reference_ev") != reference_ev
        or profile.get("inputs_sha256") != digest
        or profile.get("section_scales") != scales
        or set(profile.get("drives_a", {})) != set(DRIVES)
    ):
        raise ValueError("The 480 µm/eV start profile must match the input geometry, energy and meshes")
    currents = np.array([profile["drives_a"][name] for name in DRIVES], dtype=float)
    if currents.shape != SCALE.shape:
        raise ValueError("Expected one signed current per winding mode")
    return currents


def fit(
    field_a: Path,
    field_b: Path,
    reference_ev: float = REFERENCE_EV,
    *,
    dispersion: int = 480,
    start_profile: Path | None = None,
):
    if dispersion not in (480, 1600) or (start_profile is not None and dispersion != 1600):
        raise ValueError("Choose 480 or 1600 µm/eV. A start profile is only valid at 1600 µm/eV.")
    meta_a, data_a = read(field_a)
    meta_b, data_b = read(field_b)
    if meta_a["digest"] == meta_b["digest"]:
        raise ValueError("Provide two distinct FEM solutions for the shared-current fit")
    scales = [meta_a["section_scale"], meta_b["section_scale"]]
    first, second = Match(data_a, reference_ev), Match(data_b, reference_ev)
    if start_profile is None:
        initial = JointFilter(meta_a, data_a, reference_ev, 480.0).drives
        currents = _common_start(first, second, initial)
        currents = _refine(first, second, currents, iterations=48, trust=0.07)
        currents = _refine(first, second, currents, iterations=110, trust=0.14)
    else:
        currents = _read_start(start_profile, reference_ev, meta_a["inputs_sha256"], scales)
    _check_solution(first, second, currents)
    if dispersion == 1600:
        currents = _narrow_band(first, second, currents)
        _check_solution(first, second, currents)
    return {
        "schema": f"eels-paired-{int(dispersion)}-v1",
        "reference_ev": reference_ev,
        "target_um_ev": float(dispersion),
        "inputs_sha256": meta_a["inputs_sha256"],
        "section_scales": scales,
        "drives_a": dict(zip(DRIVES, currents.tolist(), strict=True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field_a", type=Path, help="Operating 3-D field archive")
    parser.add_argument("field_b", type=Path, help="Independent refined 3-D field archive")
    parser.add_argument("output", type=Path, help="New JSON file for the 31 signed currents")
    parser.add_argument(
        "--dispersion", type=int, choices=(480, 1600), default=480, help="Detector dispersion in µm/eV"
    )
    parser.add_argument(
        "--start-profile",
        type=Path,
        help="Verified 480 µm/eV JSON for the 1600 fit. Omit to solve the 480 calibration first.",
    )
    parser.add_argument(
        "--reference-ev",
        type=float,
        default=REFERENCE_EV,
        help="Zero-loss reference kinetic energy in eV (default %(default)s)",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output path")
    if args.start_profile is not None and args.dispersion != 1600:
        parser.error("--start-profile requires --dispersion 1600")
    limit_worker()
    result = fit(
        args.field_a,
        args.field_b,
        args.reference_ev,
        dispersion=args.dispersion,
        start_profile=args.start_profile,
    )
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
