"""Calibrate and audit a common-objective Ideal Coil camera relay.

Use --request with an unmodified GUI batch request to audit the actual state.
Alternatively supply eight signed --illumination currents to fit a pair of
local projection settings. Nothing in the active instrument is overwritten.
The 300 kV paraxial calculation uses the *entire* round-winding field.
Reported camera B includes a separate first-order radial electric check.
--check injects independent same-energy position and angle pairs into the
production high-accuracy specimen-to-camera transport, including its clipping.
--bound evaluates a separate engineering bound for four real intermediates.
"""
import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
from scipy.constants import c, e, m_e
from scipy.integrate import simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, root, root_scalar

from temsim.editor_illumination import DRIVES
from tools.nanoprobe_total_field.diagnose_coil_waists import (
    OBJECTIVE, PROJECTORS, axis_fields, larmor_factor, setup,
)


# Local branches from screening signed DL, IL, P1, P2 currents. The last two
# currents are independently fitted for diffraction. No extra OL exit sheet.
IMAGE_SEED = np.array([-31.5, 3., -29.6, 35.6])
DIFFRACTION_SEED = np.array([-20.3, 27.1])
SAMPLE_MM = 1599.2
CAMERA_MM = 2986.65
STEP_MM = .05


@njit(cache=True)
def meridional(k, step, start):
    """RK4 for y'' = -k(z)^2 y in the Larmor frame. k includes half-steps."""
    a, b, c, d = 1., 0., 0., 1.
    rotation, maximum = 0., 0.
    images = np.empty(len(k)//2)
    count = 0
    for j in range(0, len(k)-1, 2):
        t, mid, end = k[j], k[j+1], k[j+2]
        rotation += step*(t+4*mid+end)/6.
        q, m, w = -t*t, -mid*mid, -end*end
        a0, b0 = q*a, q*b
        a1, b1 = m*(a+c*step/2.), m*(b+d*step/2.)
        a2 = m*(a+c*step/2.+a0*step*step/4.)
        b2 = m*(b+d*step/2.+b0*step*step/4.)
        a3 = w*(a+c*step+a1*step*step/2.)
        b3 = w*(b+d*step+b1*step*step/2.)
        a += c*step+(a0+a1+a2)*step*step/6.
        following = b+d*step+(b0+b1+b2)*step*step/6.
        c += (a0+2.*a1+2.*a2+a3)*step/6.
        d += (b0+2.*b1+2.*b2+b3)*step/6.
        if b != 0. and b*following <= 0.:
            position = start + (j*.5 + b/(b-following))*step
            images[count] = position
            count += 1
        b = following
        maximum = max(maximum, abs(b))
    return a, b, c, d, rotation, maximum, images[:count]


def audit(k, step=STEP_MM, start=SAMPLE_MM):
    """The entrance is immersed. Zero lab slope differs from zero Larmor slope."""
    rates = np.asarray(k, dtype=float)
    if (rates.ndim != 1 or len(rates) < 3 or len(rates) % 2 != 1 or
            not np.isfinite(rates).all() or step <= 0. or max(abs(rates))*step > .1):
        raise ValueError("Need a resolved axial field on a regular grid with half steps")
    a, b, c, d, rotation, peak, roots = meridional(rates, step, start)
    stop = start + step * (len(rates)-1)/2.
    interior = roots[roots < stop-1.e-6]
    factor = np.exp(1j*rotation)
    lab_a = (a-1j*b*rates[0])*factor
    lab_b = b*factor
    if abs(a*d-b*c-1) > 1.e-6:
        raise ValueError("Numerical optical transfer is not resolved")
    return dict(z_mm=[start, stop], transfer=[[a, b], [c, d]], determinant=a*d-b*c,
                intermediate_images_mm=interior.tolist(), peak_abs_b_mm=peak,
                rotation_deg=float(np.rad2deg(rotation) % 360),
                lab_position_gain=[float(lab_a.real), float(lab_a.imag)],
                lab_tilt_gain_mm=[float(lab_b.real), float(lab_b.imag)],
                lab_position_gain_norm=float(abs(lab_a)), camera_length_mm=abs(b),
                image_residual_b_mm=b, diffraction_residual_a_larmor=a,
                sample_larmor_rate_rad_mm=float(rates[0]))


def _radial_shift(z_mm, rates, radial_per_mm2):
    """First variation of camera B for y'' = (-k² + radial) y.

    The response from an angular kick at z to the camera is the unit-slope
    solution started at the camera and run in reverse distance. Multiply
    that signed response by the forward signed ray height and the electric
    coefficient. This also works away from exact image conjugacy.
    """
    curves = CubicSpline(z_mm, np.stack((rates, rates[::-1])), axis=1)

    def rhs(at, rays):
        forward, reverse = curves(at)
        return rays[1], -forward**2*rays[0], rays[3], -reverse**2*rays[2]

    result = solve_ivp(rhs, (z_mm[0], z_mm[-1]), (0., 1., 0., 1.), t_eval=z_mm,
                       method="DOP853", rtol=2.e-12, atol=1.e-13, max_step=1.)
    if not result.success:
        raise ValueError(result.message)
    return float(simpson(result.y[0]*result.y[2, ::-1]*radial_per_mm2, x=z_mm))


def electric_audit(state, rates, transfer):
    """Report the radial contribution from the captured scalar voltage table.

    Keep magnetic transfer and rotation intact. This first-order diagnostic
    holds the beam energy fixed and excludes longitudinal electric forces.
    The small residual includes the interpolation and precision of the
    actual voltage table. It does not imply a separate physical corrector.
    """
    from temsim import input_io
    from temsim.physics.electric_potential_snapshot import ElectricPotentialSnapshot, _BILINEAR
    from temsim.physics.unified_field_runtime import get_unified_field_runtime

    rates = np.asarray(rates, dtype=float)
    start, stop = transfer["z_mm"]
    if (rates.ndim != 1 or len(rates) < 3 or len(rates) % 2 != 1 or not np.isfinite(rates).all()
            or stop <= start or not np.allclose([start, stop], [state.sample.z_mm, state.camera.z_mm],
                                              rtol=0., atol=1.e-8)):
        raise ValueError("Expected magnetic half steps from the specimen to the camera")
    with input_io.input_scope(state, inherit=False):
        rows = [row for row in get_unified_field_runtime(state).snapshot.contributions
                if row.kind == "electric"]
    if (len(rows) != 1 or type(rows[0].potential) is not ElectricPotentialSnapshot
            or rows[0].potential.metadata["basis"] != _BILINEAR):
        raise ValueError("Expected one captured bilinear electric potential")
    scalar = rows[0].potential
    arrays = scalar.arrays
    r, axial, voltage = (arrays[k] for k in ("r", "z", "voltage"))
    z_mm = np.linspace(start, stop, len(rates))
    z_m = .001*z_mm
    bounds = scalar.metadata["instrument_bounds_m"]
    if (r[0] != 0. or not axial[0] <= z_m[0] < z_m[-1] <= axial[-1]
            or (bounds is not None and not bounds[0][2] <= z_m[0] < z_m[-1] <= bounds[1][2])):
        raise ValueError("Electric table must cover the full projection axis")
    # Match single_coil_transport._electric. Subtract the two samples before
    # interpolating in z to retain small differences at large common voltage.
    derivative = np.interp(z_m, axial, (voltage[1]-voltage[0])/(r[1]**2-r[0]**2))
    energy = state.beam_voltage_kv*1.e3*e
    # Electron charge -e, E_r = -2r dPhi/d(r²). Convert m^-2 to mm^-2.
    radial = (2.*e*(energy+m_e*c*c)/(energy*(energy+2.*m_e*c*c))*1.e-6)*derivative
    shift = _radial_shift(z_mm, rates, radial)
    return dict(electric_shift_b_mm=shift,
                image_residual_combined_b_mm=float(transfer["image_residual_b_mm"]+shift),
                electric_radial_audit=dict(
                    source_id=rows[0].source_id, potential_sha256=scalar.digest,
                    basis=scalar.metadata["basis"], first_cell_radius_m=float(r[1]),
                    energy_ev=float(state.beam_voltage_kv*1.e3), axial_samples=len(rates),
                    radial_coefficient_range_per_mm2=[float(radial.min()), float(radial.max())],
                    approximation="First-order radial force at fixed kinetic energy in the Larmor frame"))


def column(state):
    """Compute actual axial coefficients normalized to one signed series ampere."""
    if (not np.isclose(state.sample.z_mm, SAMPLE_MM, rtol=0., atol=1.e-8) or
            not np.isclose(state.camera.z_mm, CAMERA_MM, rtol=0., atol=1.e-8) or
            state.beam_voltage_kv != 300.):
        raise ValueError("This calibration requires the 300 kV column and camera")
    n = round((CAMERA_MM-SAMPLE_MM)/STEP_MM)
    z = np.linspace(SAMPLE_MM, CAMERA_MM, n+1)
    fields, info, owners = axis_fields(state, z)
    keys = (*DRIVES, OBJECTIVE, *PROJECTORS)
    if set(fields) != set(keys):
        raise ValueError("Unexpected winding set")
    current = np.array([info[key]["current_a"] for key in keys])
    if not np.all(current):
        raise ValueError("Use an energized reference to normalize every lens")
    rates = np.array([fields[key] for key in keys]) * larmor_factor(300.) / current[:, None]
    half = np.linspace(SAMPLE_MM, CAMERA_MM, 2*n+1)
    return CubicSpline(z, rates, axis=1)(half), current, owners


def fit_pair(basis, incident, objective):
    """Maximize local image scale at B=0, then match A=0,B=50 mm in diffraction."""
    fixed = np.r_[incident, objective] @ basis[:-4]
    variable = basis[-4:]

    def transfer(projectors):
        return meridional(fixed + projectors @ variable, STEP_MM, SAMPLE_MM)

    match = minimize(lambda v: -np.log(abs(transfer(v)[0])), IMAGE_SEED,
                     method="SLSQP", constraints=[dict(type="eq", fun=lambda v: transfer(v)[1]/200.)],
                     options=dict(ftol=1.e-10, maxiter=80))
    im = match.x.copy()
    polish = root_scalar(lambda x: transfer(np.r_[im[:3], x])[1],
                         x0=im[3], x1=im[3]+.00005, xtol=1.e-12)
    im[3] = polish.root
    image = audit(fixed + im @ variable)
    if (not polish.converged or abs(image["image_residual_b_mm"]) > 1.e-7
            or len(image["intermediate_images_mm"]) != 4):
        raise ValueError("No resolved four-image solution on this branch")

    def residual(last):
        a, b = transfer(np.r_[im[:2], last])[:2]
        return np.array([a, b/50.-1.])

    result = root(residual, DIFFRACTION_SEED, tol=1.e-11)
    if not np.isfinite(result.x).all() or np.linalg.norm(result.fun) > 1.e-8:
        raise ValueError("No matched camera-length solution on this branch")
    return {"imaging": im, "diffraction": np.r_[im[:2], result.x]}


def angular_crossings(z, x, y, tilts_mrad):
    """Locate simultaneous X and Y reversals of the near-axis tilt response.

    Each block holds the +X, -X, +Y, -Y histories from one specimen point.
    Extrapolating the two central differences in slope squared removes the
    leading spherical term. In an axial lens the resulting 2x2 map is a
    scalar times a rotation. Its Frobenius inner product across a small
    bracket changes sign at a conjugate, independent of image rotation.
    Report the measured brackets, including a possible final focus within
    one integration step of the camera. No extrapolation past the sensor.
    """
    z = np.asarray(z, dtype=float)
    angles = np.tan(np.asarray(tilts_mrad)*.001)
    if (angles.shape != (2,) or not 0. < angles[0] < angles[1] or len(z) < 2
            or np.any(np.diff(z) <= 0.) or x.shape != (len(z), 8) or y.shape != x.shape):
        raise ValueError("Need two increasing tilt amplitudes and eight matching paths")
    xy = np.stack((x, y), axis=-1).reshape(len(z), 2, 2, 2, 2)
    if not np.isfinite(xy).all():
        raise ValueError("The near-axis path cohort must reach the detector")
    response = (xy[:, :, :, 0]-xy[:, :, :, 1]) * (500./angles[None, :, None, None])
    ratio = (angles[0]/angles[1])**2
    b = (response[:, 0]-ratio*response[:, 1]) / (1.-ratio)
    norm = np.linalg.norm(b, axis=(1, 2))/np.sqrt(2.)
    nonzero = np.flatnonzero(norm > 0.)
    left, right = nonzero[:-1], nonzero[1:]
    dot = np.sum(b[left]*b[right], axis=(1, 2))
    crossings = []
    for i, j in zip(left[dot < 0.], right[dot < 0.]):
        # The zero may be an exact stored node. Otherwise use local linear
        # interpolation of the opposite-signed magnitudes in this bracket.
        at = z[i+1] if j > i+1 else z[i]+(z[j]-z[i])*norm[i]/(norm[i]+norm[j])
        crossings.append(dict(z_mm=float(at), bracket_mm=[float(z[i]), float(z[j])],
                              distance_to_camera_mm=float(z[-1]-at)))
    return dict(tilts_mrad=list(tilts_mrad), angular_gain_at_camera_mm=float(norm[-1]),
                max_saved_spacing_mm=float(np.diff(z).max()), reversals=crossings)


def native_pairs(state):
    """Same-energy ±X, ±Y, ±tilt pairs sent through the actual camera path.

    Never infer magnification by dividing the radius of an illuminated spot by
    its incident radius. Opposite pairs remove static offsets. Position and
    tilt are independent tests. The objects at finite radius have zero
    mechanical slope at 300 kV in the laboratory frame.
    """
    from temsim import input_io
    from temsim.calculation_manifest import solver_source_snapshot
    from temsim.editor_batch_job import _plan, _transport, _positions
    from temsim.physics.instrument_magnetic import active_column_events

    if not state.camera.inserted:
        raise ValueError("Insert the camera to measure its transfer")
    # Position in nm or ray angle in mrad. Include both signs on both axes.
    positions = [1., 10., 100., 1000., 2500.]
    tilts = [.001, .01, .1, .5, 1., 5., 10., 20., 30.]
    probes = [("radius_nm", x) for x in positions] + [("tilt_mrad", x) for x in tilts]
    phase = np.zeros((1+4*len(probes), 6))
    # A shared timestamp inside the active scan line, away from its flyback.
    # Nominal gun exit time ~4.54 ns plus 1.149 m near 0.777 c.
    phase[:, 4] = 9.475e-9
    phase[:, 5] = state.beam_voltage_kv*1000.
    for j, (key, value) in enumerate(probes):
        offset = int(key == "tilt_mrad")
        amplitude = np.tan(value*.001) if offset else value*1.e-9
        block = phase[1+4*j:5+4*j]
        block[:2, offset] = amplitude, -amplitude
        block[2:, offset+2] = amplitude, -amplitude
    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        events = tuple(active_column_events(state))
        plan = _plan(state, state.sample.z_mm, state.camera.z_mm, events, 100000)
        _, alive, blocked, labels, z, x, y = _transport(state, plan, phase, False)
        xy = _positions(z, x, y, np.where(alive, z[-1], blocked))[:, :2]
    if labels[0] != state.camera.key:
        raise ValueError(f"Axial reference did not reach the camera ({labels[0]})")
    records = []
    for j, (key, value) in enumerate(probes):
        block = slice(1+4*j, 5+4*j)
        names = labels[block]
        row = {key: value, "camera_hits": int(np.sum(names == state.camera.key))}
        records.append(row)
        if row["camera_hits"] != 4:
            row["terminals"] = names.tolist()
            row["terminal_z_mm"] = np.where(alive[block], z[-1], blocked[block]).tolist()
            continue
        amplitude = np.tan(value*.001) if key == "tilt_mrad" else value*1.e-6
        pairs = xy[block].reshape(2, 2, 2)
        matrix = ((pairs[:, 0]-pairs[:, 1]) / (2*amplitude)).T
        gain = float(np.linalg.norm(matrix)/np.sqrt(2.))
        row.update(xy_transfer=matrix.tolist(),
                   singular_values=np.linalg.svd(matrix, compute_uv=False).tolist(),
                   max_center_shift_mm=float(np.max(np.linalg.norm(pairs.mean(axis=1)-xy[0], axis=1))),
                   rotation_deg=float(np.rad2deg(np.arctan2(matrix[1, 0], matrix[0, 0]))))
        if key == "radius_nm":
            row["position_gain"] = gain
        else:
            row["angular_gain_mm"] = gain
            row["rms_offset_mm"] = gain*amplitude
    first = 1+4*len(positions)
    near = slice(first, first+8)
    response = None
    if np.all(labels[near] == state.camera.key):
        response = angular_crossings(z, x[:, near], y[:, near], tilts[:2])
    return dict(energy_ev=float(phase[0, 5]), sample_time_reference_s=float(phase[0, 4]),
                angular_response=response,
                camera_z_mm=state.camera.z_mm, central_xy_mm=xy[0].tolist(),
                pair_order=["+X", "-X", "+Y", "-Y"], projection_trials=records)


def _report(state, mode, basis, currents, check):
    rates = currents @ basis
    paraxial = audit(rates)
    paraxial.update(electric_audit(state, rates, paraxial))
    info = dict(series_currents_a=dict(zip((*DRIVES, OBJECTIVE, *PROJECTORS),
                                           currents.tolist(), strict=True)),
                projection=mode, paraxial=paraxial)
    if check:
        info["finite_pairs"] = native_pairs(state)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path, help="Audit one saved GUI request")
    source.add_argument("--illumination", type=float, nargs=8, metavar="A",
                        help="Fit starting from eight incident series currents in DRIVES order")
    parser.add_argument("--objective", type=float, default=15., help="Shared OL series A for --illumination")
    parser.add_argument("--check", action="store_true", help="Transport physical finite pairs to the camera")
    parser.add_argument("--bound", action="store_true", help="Check an upper estimate with OL held fixed")
    parser.add_argument("--vary-objective", action="store_true", help="Also check a freely varying OL")
    args = parser.parse_args()
    from temsim import input_io
    from temsim.editor_batch_gun import restore_job
    from temsim.editable_optics import set_coil_current
    from temsim.gui.calculation_request import apply_request_numerics
    from tools.nanoprobe_total_field.coil_projection_limit import estimate

    output = {}
    if args.request:
        request = json.loads(args.request.read_bytes())
        if request["context"]["method"] != "coil" or request["step_mm"] != STEP_MM:
            raise ValueError("Expected an Ideal Coil GUI capture at 0.05 mm")
        state = restore_job(request)
        with input_io.input_scope(state, inherit=False):
            basis, current, owners = column(state)
            mode = request["context"]["mode"]
            output[mode] = _report(state, mode, basis, current, args.check)
    else:
        state = setup("installed")
        apply_request_numerics(state, "High accuracy", 100000, STEP_MM)
        # A private calibration instrument. Never alter a user's inserted receivers.
        for detector in state.stem_detectors:
            detector.inserted = detector.readout_enabled = False
        state.camera.inserted = True
        state.ac_deflector.scan_enabled = state.descan_deflector.scan_enabled = False
        state.fluorescent_screen.inserted = False
        for key, value in zip((*DRIVES, OBJECTIVE), [*args.illumination, args.objective], strict=True):
            set_coil_current(state, key, value)
        basis, current, owners = column(state)
        fitted = fit_pair(basis, current[:8], current[8])
        for mode, drives in fitted.items():
            state.projector_mode = "image" if mode == "imaging" else mode
            for key, value in zip(PROJECTORS, drives, strict=True):
                set_coil_current(state, key, float(value))
            output[mode] = _report(state, mode, basis, np.r_[current[:9], drives], args.check)

    if args.bound or args.vary_objective:
        output["fixed_objective_limit"] = estimate(owners, SAMPLE_MM, CAMERA_MM, state.beam_voltage_kv)
    if args.vary_objective:
        output["variable_objective_limit"] = estimate(
            owners, SAMPLE_MM, CAMERA_MM, state.beam_voltage_kv, vary_objective=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
