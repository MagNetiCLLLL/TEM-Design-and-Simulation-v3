"""Audit the incident air-core optics in one stationary GUI batch.

Use check_editor_batch_gui --stationary --keep-gun, then
python -m tools.nanoprobe_total_field.check_coil_condenser REPORT.json --run RUN

The measured angle uses every specimen arrival. The paraxial check follows
the same IDs from the recorded gun exit at one mean kinetic energy. It uses
the whole axial field including the objective and all four projector tails.
No aperture or stop is fitted in the reduced model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from temsim.editor_batch_gun import digest, restore_job
from temsim.editor_batch_job import _verify_gun
from temsim.physics.beam_statistics import transverse_beam_statistics
from tools.nanoprobe_total_field.diagnose_coil_waists import (
    OBJECTIVE, PROJECTORS, axis_fields, larmor_factor,
)


def _classify(roots, start, specimen, window):
    """Keep *all* strict upstream roots visible, including near-terminal ones."""
    before = [float(z) for z in roots if start < z < specimen]
    interior = [z for z in before if z < specimen-window]
    terminal = [float(z) for z in roots if specimen-window <= z <= specimen+window]
    return dict(strictly_before_specimen_mm=before, intermediate_mm=interior,
                intermediate_count=len(interior), near_specimen_mm=terminal)


def paraxial(z, rates, specimen, position, slope, weights):
    """Transport centred complex exit moments in a co-rotating frame.

    y is the signed radial response of the correlated part of the beam.
    B is the response to a unit initial slope. The uncorrelated remainder
    has zero radial covariance with position, so <r^2>/initial = y² + s² B².
    This distinguishes the radial ray zeros from the finite-beam waists.
    """
    z, rates = np.asarray(z), np.asarray(rates)
    if (z.ndim != 1 or len(z) < 3 or z.shape != rates.shape or
            not z[0] < specimen < z[-1] or not np.isfinite(rates).all()):
        raise ValueError("Require resolved axial rates including the specimen neighbourhood")
    q = position - np.average(position, weights=weights)
    # q_lab = exp(i theta) q_rot, theta' = k. The entrance is immersed.
    v = slope - np.average(slope, weights=weights) - 1j*rates[0]*q
    norm = np.sum(weights*abs(q)**2)
    if not norm > 0.:
        raise ValueError("Cannot identify a radial beam from coincident exit positions")
    beta = np.vdot(q, weights*v).real/norm
    residual = v - beta*q
    variance = np.sum(weights*abs(residual)**2)/norm
    k = CubicSpline(z, rates)

    def rhs(x, state):
        y, dy, b, db = state
        power = -float(k(x))**2
        return dy, power*y, db, power*b

    def crossing(x, state):
        return state[0]

    def waist(x, state):
        y, dy, b, db = state
        return y*dy + variance*b*db

    waist.direction = 1
    step = min(1., .1/max(1.e-12, abs(rates).max()))
    sol = solve_ivp(rhs, (z[0], z[-1]), [1., beta, 0., 1.], method="DOP853",
                    atol=1.e-12, rtol=1.e-11, max_step=step, events=(crossing, waist),
                    t_eval=[specimen])
    if not sol.success:
        raise ValueError(sol.message)
    y, dy, b, db = sol.y[:, 0]
    if abs(y*db - b*dy - 1.) > 1.e-6:
        raise ValueError("Unresolved paraxial transfer")
    r = y*q + b*residual
    u = dy*q + db*residual + 1j*float(k(specimen))*r
    # Common rotation has no effect on chief-relative angular containment.
    stats = transverse_beam_statistics(r.real*.001, r.imag*.001, u.real, u.imag, weights=weights)
    # A parallel, constant-radius beam has zero derivative everywhere and
    # no isolated waist. Keep only genuine minima of the second moment.
    minima = []
    for x, (a, c, b, d) in zip(sol.t_events[1], sol.y_events[1], strict=True):
        diverging = c*c+variance*d*d
        focusing = k(x)**2*(a*a+variance*b*b)
        if diverging > focusing + 1.e-9*(diverging+focusing):
            minima.append(x)
    window = float(z[-1]-specimen)
    return dict(gun_exit_z_mm=float(z[0]), specimen_z_mm=specimen,
                terminal_half_window_mm=window, radial_exit_slope_per_mm=beta,
                signed_radial_zeros=_classify(sol.t_events[0], z[0], specimen, window),
                rms_minima=_classify(minima, z[0], specimen, window),
                alpha95_mrad=stats.convergence_95_mrad, rms_radius_nm=stats.radius_rms_m*1.e9)


def matched_exit(folder, gun, ids, weights, exits, arrived, *, clocks=False):
    """Check the recorded gun partitions against the full high-accuracy census."""
    rays = []
    done = 0
    keys = ("x_m", "tx_rad", "y_m", "ty_rad", "energy_offset_ev")
    if clocks:
        keys += ("flight_time_s",)
    for name, checksum, survived, n in gun["parts"]:
        if (name != f"gun-{done:07}.npz" or type(n) is not int or not 0 < n <= gun["width"]
                or done+n > len(ids) or digest(folder/name) != checksum):
            raise ValueError("Invalid gun slice or digest")
        here = slice(done, done+n)
        with np.load(folder/name, allow_pickle=False) as f:
            if (not np.array_equal(f["ray_id"], ids[here]) or
                    not np.array_equal(f["weight"], weights[here]) or
                    not np.array_equal(f["alive"], exits[here]) or exits[here].sum() != survived):
                raise ValueError("Mismatched gun IDs, weights or exits")
            rays.append(np.column_stack([f[key][arrived[here]] for key in keys]))
        done += n
    if done != len(ids) or exits.sum() != gun["exits"]:
        raise ValueError("Incomplete gun census")
    phase = np.concatenate(rays)
    if not np.isfinite(phase).all():
        raise ValueError("Invalid initial phase space")
    return phase


def measured_minima(z, second_moment):
    """Bracket all interior RMS minima and refine on three recorded nodes."""
    from scipy.signal import find_peaks

    z = np.asarray(z)
    variance = np.asarray(second_moment)
    if (z.shape != variance.shape or z.ndim != 1 or not np.all(np.diff(z) > 0.)
            or not np.all(np.isfinite(variance)) or np.any(variance < 0.)):
        raise ValueError("Invalid recorded envelope")
    rows = []
    for i in find_peaks(-variance)[0]:
        h = z[i-1:i+2]-z[i]
        a, b, _ = np.polyfit(h, variance[i-1:i+2], 2)
        estimate = z[i]-b/(2*a) if a > 0 else z[i]
        rows.append(dict(bracket_mm=[float(z[i-1]), float(z[i+1])],
                         estimated_z_mm=float(np.clip(estimate, z[i-1], z[i+1])),
                         node_mm=float(z[i]), node_rms_um=float(np.sqrt(variance[i])*1.e6)))
    return rows


def replay_envelope(state, phase, weights, expected, count):
    """Reintegrate the actual gun exits for all arrivals, matching the GUI endpoint.

    Only positions at stored nodes enter this envelope. Flight time, energy,
    and both transverse slopes are also checked at the specimen for every ID.
    """
    from temsim.editor_batch_job import _plan, _transport
    from temsim.physics.instrument_magnetic import active_column_events
    from temsim.physics.particle_sections import section_limits

    start, _ = section_limits(state)
    plan = _plan(state, start, state.sample.z_mm, tuple(active_column_events(state)), count)
    initial = phase[:, [0, 1, 2, 3, 5, 4]].copy()
    initial[:, 5] += state.electron_gun.nominal_exit_energy_ev
    z = None
    error = np.zeros(6)
    for begin in range(0, len(weights), 8192):
        sel = slice(begin, begin+8192)
        final, alive, _, _, nodes, x, y = _transport(state, plan, initial[sel], True)
        if not alive.all() or not np.isfinite(final).all():
            raise ValueError("A recorded specimen arrival did not survive replay")
        error = np.maximum(error, abs(final-expected[sel]).max(axis=0))
        if z is None:
            z = nodes
            moments = np.zeros((3, len(z)))
        if not np.array_equal(nodes, z):
            raise ValueError("Inconsistent rows between batches")
        w = weights[sel]/weights.sum()
        moments[0] += x @ w
        moments[1] += y @ w
        moments[2] += (x*x+y*y) @ w
    if np.any(error > [1.e-12, 1.e-10, 1.e-12, 1.e-10, 1.e-17, 1.e-6]):
        raise ValueError(f"GUI specimen phase mismatch: {error}")
    variance = moments[2]-moments[0]**2-moments[1]**2
    minima = measured_minima(z, variance)
    return dict(arrivals=len(weights), max_abs_delta_x_tx_y_ty_time_energy=error.tolist(),
                node_count=len(z), largest_record_spacing_mm=float(np.max(np.diff(z))),
                minima=minima, specimen_rms_nm=float(np.sqrt(variance[-1])*1.e9))


def audit(run, gun_dir=None, *, replay=False):
    from temsim import input_io
    from temsim.calculation_manifest import solver_source_snapshot
    from temsim.editor_illumination import DRIVES
    from tools.nanoprobe_total_field.check_editor_batch_gui import specimen_metrics

    folder = run/"data"
    gun_dir = gun_dir or folder
    request = json.loads((run/"job.json").read_bytes())
    result = json.loads((folder/"result.json").read_bytes())
    gun = json.loads((gun_dir/"gun.json").read_bytes())
    if (result["request_sha256"] != digest(run/"job.json") or result["count"] != request["count"]
            or request["context"]["method"] != "coil" or request["step_mm"] != .05):
        raise ValueError("Expected the same Ideal Coil GUI batch at 0.05 mm")
    measured = specimen_metrics(folder, result)
    if measured is None:
        raise ValueError("No measured specimen arrivals")
    with np.load(folder/"electrons.npz", allow_pickle=False) as f:
        sample, w = f["sample"], f["weight"]
        arrived = np.isfinite(sample[:, 0])
        phase = matched_exit(gun_dir, gun, f["source_id"], w, f["gun_exit"], arrived, clocks=replay)
    x, tx, y, ty = sample[arrived, :4].T
    w = w[arrived]
    stats = transverse_beam_statistics(x, y, tx, ty, weights=w)
    measured["tangent_waist_offset_mm"] = stats.waist_offset_m*1.e3
    state = restore_job(request)
    if state.ac_deflector.scan_enabled or state.descan_deflector.scan_enabled:
        raise ValueError("Park scan and descan before checking the centred optics")
    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        _verify_gun(request, state, gun)
        envelope = replay_envelope(state, phase, w, sample[arrived], result["count"]) if replay else None
        start = float(state.electron_gun.exit_plane_z_mm)
        specimen = float(state.sample.z_mm)
        # Inspect both sides of the terminal plane. Neither side changes the GUI run.
        stop = specimen+1.
        z = np.linspace(start, stop, 1+round((stop-start)/request["step_mm"]))
        fields, settings, _ = axis_fields(state, z)
        if set(fields) != {*DRIVES, OBJECTIVE, *PROJECTORS}:
            raise ValueError("Unexpected round winding set")
        energy = state.electron_gun.nominal_exit_energy_ev + np.average(phase[:, 4], weights=w)
    q = (phase[:, 0]+1j*phase[:, 2])*1.e3
    v = phase[:, 1]+1j*phase[:, 3]
    track = paraxial(z, larmor_factor(energy*.001)*sum(fields.values()), specimen, q, v, w)
    return dict(request_sha256=result["request_sha256"], electrons_sha256=result["electrons_sha256"],
                illumination=request["context"]["illumination"], projection=request["context"]["mode"],
                emitted=result["count"], gun_exits=result["gun_exits"], specimen=result["specimen"],
                measured_at_specimen=measured, mean_exit_energy_ev=energy,
                series_currents_a={key: row["current_a"] for key, row in settings.items()},
                replayed_envelope=envelope, paraxial_matched_arrivals=track)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, required=True, help="GUI run containing job.json and data/")
    parser.add_argument("--gun-dir", type=Path, help="Original data/ for a verified gun reuse")
    parser.add_argument("--replay", action="store_true", help="Measure the envelope of every specimen arrival")
    args = parser.parse_args()
    result = audit(args.run, args.gun_dir, replay=args.replay)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Measured alpha95 (mrad)", result["measured_at_specimen"]["alpha95_mrad"])
    print("Signed ray crossings (mm)", result["paraxial_matched_arrivals"]["signed_radial_zeros"])


if __name__ == "__main__":
    main()
