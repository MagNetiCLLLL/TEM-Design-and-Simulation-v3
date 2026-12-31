"""Refit the editable air-core illumination at the specimen center.

Use python -m tools.nanoprobe_total_field.calibrate_coil_illumination OUTPUT.
These are local fits, starting on three different focusing branches. The cheap
round-field model is confined to the search. The optional --check re-emits and
transports a small control group at the final drives with the production kernel.
Use check_editor_batch_gui for the independent 100,000-electron census.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import root_scalar

from temsim.editable_optics import set_coil_current
from temsim.editor_illumination import DRIVES
from temsim.gui.calculation_request import apply_request_numerics
from temsim.optics.electron_gun.source import slice_emission, trace_emitted_to_exit
from tools.nanoprobe_total_field.diagnose_coil_waists import (
    OBJECTIVE, PROJECTORS, axis_fields, larmor_factor, setup,
)

# Signed ampere seeds, in DRIVES order. Wide is a diagnostic trial only.
SEEDS = {
    "nano_probe": [12., -5., -7., -80., 100., -120., -1800., -850.],
    "micro_probe": [-2.44642609197453, -10.105531059666298, -17.80205581146661,
                    -10.093612016967825, 28.526065909431736, -775.2680879888469,
                    -1856.7903472269502, -618.9326242622178],
    "wide": [-39.57371746741802, 6.1406155684639, -25.420949509441463,
             -57.575074269959885, 347.9725421445323, -586.33865634515,
             -1650.7417435374969, 525.1252780799441],
}
STEP = .05
EXIT_MM = 450.
CENTER_MM = 1599.2
REF_KV = 300.0003
POPULATION = 100_000


def basis(state):
    """Obtain Bz per ampere and the unchanged OL + projector contribution."""
    if state.beam_voltage_kv != 300. or state.sample.z_mm != CENTER_MM:
        raise ValueError("Fit is for the 300 kV standard C3 + Probe Corrector column")
    z = np.arange(round(EXIT_MM / STEP), round(CENTER_MM / STEP) + 1) / 20.
    fields, info, _ = axis_fields(state, z)
    if set(fields) != {*DRIVES, OBJECTIVE, *PROJECTORS}:
        raise ValueError("Unexpected copper winding set")
    variable = [fields[key] / info[key]["current_a"] for key in DRIVES]
    fixed = sum(fields[k] for k in (OBJECTIVE, *PROJECTORS))
    k = np.vstack([*variable, fixed]) * larmor_factor(REF_KV)
    spline = CubicSpline(z, k, axis=1)
    grid = np.linspace(z[0], z[-1], 2 * len(z) - 1)
    return np.stack([spline(grid, nu=i) for i in range(3)], axis=1)


def launch(state, source, amps):
    for key, value in zip(DRIVES, amps, strict=True):
        set_coil_current(state, key, float(value))
    beam = trace_emitted_to_exit(state, source).exit_bundle
    if not beam.alive.all():
        raise ValueError("Calibration requires an intact gun cohort")
    return np.column_stack((beam.x_m, beam.tx_rad, beam.y_m, beam.ty_rad,
                            beam.flight_time_s,
                            beam.energy_offset_ev + state.electron_gun.nominal_exit_energy_ev))


@njit(cache=True)
def paraxial(k, x, slope):
    """Local constant-field transfer in the rotating frame, 0.1 mm slices."""
    for i in range(0, len(k) - 4, 4):
        rate = (k[i] + k[i+4]) * .5
        angle = rate * .1
        c, s = np.cos(angle), np.sin(angle)
        drift = s / rate if rate != 0. else .1
        x, slope = c*x + drift*slope, c*slope - rate*s*x
    return x, slope


@njit(cache=True)
def integrate(phase, field, factor, step):
    """Near-axis Lorentz RK4. Coordinates in mm and slopes in the lab frame."""
    out = phase.copy()
    for i in range(len(out)):
        x, a, y, b = out[i]
        for j in range(0, len(field)-1, 2):
            u, p, v, q = x, a, y, b
            dx = dy = da = db = 0.
            for stage, offset in enumerate((0, 1, 1, 2)):
                k, dk, ddk = field[j+offset]
                mag = factor[i] * np.sqrt(1+p*p+q*q)
                bz = mag * (k - .25*(u*u+v*v)*ddk)
                radial = -.5 * mag * dk
                bx, by = u * radial, v * radial
                fp = -2. * (q*bz - (1+p*p)*by + p*q*bx)
                fq = 2. * (p*bz - (1+q*q)*bx + p*q*by)
                weight = 2 if offset == 1 else 1
                dx += weight*p
                dy += weight*q
                da += weight*fp
                db += weight*fq
                h = step if stage == 2 else .5 * step
                u, v, p, q = x+h*p, y+h*q, a+h*fp, b+h*fq
            x += dx*step/6.
            y += dy*step/6.
            a += da*step/6.
            b += db*step/6.
        out[i] = x, a, y, b
    return out


def coordinates(beam):
    phase = beam[:, :4].copy()
    phase[:, ::2] *= 1.e3
    return phase


def metrics(phase):
    xy = phase[:, ::2]
    slopes = phase[:, 1::2]
    r = np.linalg.norm(xy - xy.mean(axis=0), axis=1)
    a = np.linalg.norm(slopes - slopes.mean(axis=0), axis=1)
    return dict(d50_nm=float(2.e6 * np.quantile(r, .50)),
                d95_nm=float(2.e6 * np.quantile(r, .95)),
                slope95_mrad=float(1.e3 * np.quantile(a, .95)))


def tune(field_basis, beam, seed, *, parallel):
    phase = coordinates(beam)
    r = phase[:, 0] + 1j * phase[:, 2]
    a = phase[:, 1] + 1j * phase[:, 3]
    x = np.quantile(abs(r), .95)
    # Remove azimuthal motion only for the signed radial paraxial condition.
    slope = x * (np.vdot(r, a) / np.vdot(r, r)).real
    factor = larmor_factor(beam[:, 5] * .001) / larmor_factor(REF_KV)
    constant = np.einsum("i,ijk->jk", np.r_[seed[:-1], 0., 1.], field_basis)
    mini = field_basis[len(DRIVES)-1]

    def residual(current):
        return paraxial(constant[0] + current*mini[0], x, slope)[int(parallel)]

    def trace(current):
        return integrate(phase, (constant + current*mini).T.copy(), factor, STEP)

    fit = root_scalar(residual, x0=seed[-1], x1=seed[-1]+.1, xtol=1.e-9)
    if not fit.converged:
        raise ValueError("No local focus on this branch")
    current = fit.root
    result = trace(current)
    if not parallel:
        # Refine the on-axis RMS using the nonlinear laboratory-frame paths.
        for _ in range(4):
            delta = (trace(current+.01)[:, ::2] - result[:, ::2]) / .01
            current -= np.sum(result[:, ::2] * delta) / np.sum(delta**2)
            result = trace(current)
    return [*seed[:-1], float(current)], metrics(result)


def check(state, initial):
    from temsim import input_io
    from temsim.calculation_manifest import solver_source_snapshot
    from temsim.editor_batch_job import _plan, _transport
    from temsim.physics.instrument_magnetic import active_column_events

    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        events = tuple(active_column_events(state))
        plan = _plan(state, EXIT_MM, CENTER_MM, events, POPULATION)
        final, alive, *_ = _transport(state, plan, initial, True)
        if not alive.all():
            raise ValueError("A trajectory was intercepted in the control group")
        return metrics(coordinates(final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    state = setup("installed")
    apply_request_numerics(state, "High accuracy", POPULATION, STEP)
    source = slice_emission(state.electron_gun.emit(POPULATION), 0, 128)
    fields = basis(state)
    results = {}
    for name, seed in SEEDS.items():
        amps, prediction = tune(fields, launch(state, source, seed), seed,
                                parallel=name == "micro_probe")
        row = dict(current_a=dict(zip(DRIVES, amps, strict=True)), fit_128=prediction)
        if args.check:
            row["transport_128"] = check(state, launch(state, source, amps))
        results[name] = row
        print(name, row, flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
