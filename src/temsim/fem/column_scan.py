"""Small-signal scanning at fixed FEM illumination, specimen, projection and receiver.

The installed static field has zero AC excitation. Superpose the vacuum response
of the two physical saddle pairs on the longitudinal field of that same FEM
trial, then solve a four-channel drive for a translated, untilted pupil. This
is a paraxial scan model, without a magnetic material response to the AC field.
"""
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline

from .profiles import input_file, load_profile, validate_gun_handoff
from .ronchi_records import write_json
from .ronchigram import digest
from ..physics.fei_tip_transport import REST_EV


CHANNELS = ("ac/0/x", "ac/0/y", "ac/1/x", "ac/1/y")
SCHEMA = "fem-column-ac-raster-v1"


def raster(*, nx=3, ny=1, step_nm=.05, x_nm=0., y_nm=0., dwell_us=100., seed=6079):
    """Row-major object-plane samples in laboratory coordinates."""
    if (any(type(n) is not int or n < 1 for n in (nx, ny))
            or not np.isfinite([x_nm, y_nm, step_nm, dwell_us]).all() or step_nm <= 0.
            or dwell_us <= 0. or type(seed) is not int or seed < 0):
        raise ValueError("Choose a positive raster size, pitch and dwell time")
    x = x_nm + step_nm*(np.arange(nx) - (nx-1)/2)
    y = y_nm + step_nm*(np.arange(ny) - (ny-1)/2)
    if np.hypot(abs(x).max(), abs(y).max()) > 1.:
        raise ValueError("Keep the scan inside the 1 nm radius of the small-field model")
    return dict(nx=nx, ny=ny, step_nm=step_nm, x_nm=x_nm, y_nm=y_nm, dwell_us=dwell_us,
                seed=seed, x=x.tolist(), y=y.tolist())


def response(z_mm, bz_t, transverse_t_per_a, energy_ev):
    """Return rows x,y [nm/A] and canonical ux,uy [rad/A] for each winding.

    Each step propagates half a round-lens interval on either side of the
    Lorentz impulse at the midpoint. The phase convention matches the forward
    electron projector with u = dr/dz - i k r.
    """
    z, bz = np.asarray(z_mm, float), np.asarray(bz_t, float)
    field = np.asarray(transverse_t_per_a, float)
    if (z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all() or np.any(np.diff(z) <= 0.)
            or bz.shape != (len(z)-1,) or not np.isfinite(bz).all()
            or field.shape != (len(bz), 4, 2) or not np.isfinite(field).all()
            or not np.isfinite(energy_ev) or energy_ev <= 0.):
        raise ValueError("Invalid grid, energy or field for the AC response")
    rigidity_inv = c*.001/np.sqrt(energy_ev*(energy_ev+2.*REST_EV))
    h = np.diff(z)
    k = .5*bz*rigidity_inv
    phase = .5*h*k
    if np.max(abs(phase)) >= .25*np.pi:
        raise ValueError("AC transport is undersampled")
    rot = np.exp(1j*phase)
    a = rot*np.cos(phase)
    b = rot*h*.5*np.sinc(phase/np.pi)
    d = -k**2*b
    kicks = h[:, None]*rigidity_inv*(field[:, :, 1]-1j*field[:, :, 0])
    r = np.zeros(4, complex)
    u = np.zeros(4, complex)
    for ai, bi, di, delta in zip(a, b, d, kicks, strict=True):
        r, u = ai*r+bi*u, di*r+ai*u+delta
        r, u = ai*r+bi*u, di*r+ai*u
    return np.array((r.real*1.e6, r.imag*1.e6, u.real, u.imag))


def calibration(profile, report, rays):
    """Construct this AC response from just the installed incident trial."""
    from ..physics.transverse_coil_field import TransverseCoilPotential
    from .illumination_mesh import verify_inputs
    from .symmetry import trial_fields

    plan = report["illumination"]
    if (plan.get("mesh_lock") != verify_inputs(profile)
            or any(profile["current_A"][k] or plan["current_A"].get(k, 0.) for k in CHANNELS)):
        raise ValueError("The scan needs the original mesh and a zero-AC static field")
    origin = validate_gun_handoff(profile)
    end = float(report["sample_z_mm"])
    energy = float(np.average(rays["energy_eV"], weights=rays["current_uA"]))
    field, _ = trial_fields(profile, plan)
    z = field["z_m"]*1.e3
    axis = CubicSpline(z, field["polar_field_T"][:, 0, 0, 2], extrapolate=False)
    if not np.isclose(axis(end), float(rays["axial_field_T"]), rtol=1.e-5, atol=1.e-8):
        raise ValueError("The AC background field differs from this illumination")
    # Split native axial intervals for the pencil integrator only. The field
    # nodes, material partitions, interpolation and physical currents are fixed.
    nodes = np.r_[origin, z[(z > origin+1.e-8) & (z < end-1.e-8)], end]
    grid = np.ravel(np.linspace(nodes[:-1], nodes[1:], 4, endpoint=False, axis=1))
    grid = np.r_[grid, end]
    mid = .5*(grid[:-1]+grid[1:])
    sources = load_profile(input_file(profile, "geometry_recipe"))["recipe"]["sources"]
    points = np.zeros((int(np.ceil((end-origin)*2))+1, 3))
    points[:, 2] = np.linspace(0., (end-origin)*.001, len(points))
    fields = []
    for i, key in enumerate(CHANNELS):
        source = sources[key]
        if (source["kind"] != "saddle" or not source["coils"] or any(
                k["station_index"] != i//2 or k["group"] != key[-1] for k in source["coils"])):
            raise ValueError("Wrong scan pair or winding axis in the installed geometry")
        current = (1., 0.) if i % 2 == 0 else (0., 1.)
        coil = TransverseCoilPotential(key, source["coils"], source["turns"], current,
                                       pack_order=4, path_order=12)
        fields.append(coil.field_at_global_positions_t(points)[:, :2])
    bxy = CubicSpline(points[:, 2]*1.e3+origin, np.stack(fields, axis=1))(mid)
    matrix = response(grid, axis(mid), bxy, energy)
    return dict(channels=list(CHANNELS), energy_eV=energy, sample_z_mm=end, response=matrix.tolist(),
                field_sha256=report["field_sha256"], geometry_sha256=profile["assets"]["geometry_recipe"]["sha256"],
                scope="Paraxial AC perturbation in the current axial FEM lens field. "
                      "Closed saddle windings in vacuum, no magnetic material response to AC. "
                      "Zero canonical tilt at mean energy. A rigid shift of the existing pupil is applied "
                      "to all energies without retracing off-axis aberrations or changing any lens.")


def drive(cal, x_nm, y_nm):
    """Solve signed currents at both XY stations for a zero-tilt displacement."""
    matrix = np.asarray(cal["response"])
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.isfinite([x_nm, y_nm]).all()):
        raise ValueError("Invalid AC response or position")
    scales = np.linalg.norm(matrix, axis=1)
    if np.any(scales == 0.) or np.linalg.cond(matrix/scales[:, None]) > 1.e8:
        raise ValueError("The installed AC pairs cannot independently control shift and tilt")
    target = np.array([x_nm, y_nm, 0., 0.])
    currents = np.linalg.solve(matrix/scales[:, None], target/scales)
    actual = matrix@currents
    if not np.allclose(actual, target, atol=1.e-11, rtol=0.):
        raise ValueError("AC shift or tilt residual too large")
    return dict(current_A=currents.tolist(), shift_nm=actual[:2].tolist(), tilt_rad=actual[2:].tolist())


def _points(grid, cal):
    for iy, y in enumerate(grid["y"]):
        for ix, x in enumerate(grid["x"]):
            index = iy*grid["nx"]+ix
            yield dict(index=index, folder=f"point-{index:04d}", seed=grid["seed"]+index,
                       **drive(cal, x, y))


def _summary(folder, point, observation, receipt, specimen, receiver, grid):
    from scipy.constants import elementary_charge

    frame = observation["frame"]
    stats = frame["stats"]
    counts = stats["counts"]
    dwell_ms = grid["dwell_us"]*.001
    if (observation["detector"] != receiver or observation["specimen"] != specimen
            or observation["projection_sha256"] != receipt["path_sha256"]
            or observation["landings_sha256"] != receipt["incident_landings_sha256"]
            or observation["field_sha256"] != receipt["incident_sha256"]
            or observation["wave"]["scan_nm"] != point["shift_nm"]
            or stats["seed"] != point["seed"] or stats["exposure_ms"] != dwell_ms
            or frame["recount"]["status"] != "PASS" or frame["recount"]["counts"] != counts
            or counts["incident"] != sum(counts[k] for k in ("detected", "unresolved", "missed", "blocked"))
            or not np.isclose(stats["detected_pA"], counts["detected"]*elementary_charge*1.e15/dwell_ms)):
        raise ValueError("The scan exposure does not match the requested receiver or position")
    return dict(**point, counts=counts, detected_pA=stats["detected_pA"],
                observation_sha256=digest(folder/"observation.json"),
                positions_sha256=observation["wave"]["positions_sha256"])


def acquire_scan(output, profile, illumination, projection, specimen, receiver, grid, *, projection_sha256):
    """Acquire exactly one ordinary receiver exposure at each commanded position."""
    from .column_receiver import acquire
    from .projector import trial_trace

    output, projection = Path(output), Path(projection)
    receipt = load_profile(projection/"projection.json")
    beam, rays = trial_trace(Path(illumination), profile)
    if (projection_sha256 != receipt["path_sha256"] or projection_sha256 != digest(projection/"paths.npz")
            or receipt["incident_sha256"] != beam["field_sha256"]
            or receipt["incident_landings_sha256"] != beam["landings_sha256"]):
        raise ValueError("The active projection or source changed before scan acquisition")
    print("Computing the two AC saddle pairs in the current illumination field", flush=True)
    cal = calibration(profile, beam, rays)
    output.mkdir(exist_ok=False, parents=True)
    rows = []
    for point in _points(grid, cal):
        index = point["index"]
        print(f"Recording scan point {index+1} of {grid['nx']*grid['ny']} at {receiver}", flush=True)
        folder = output/point["folder"]
        observation = acquire(folder, profile, Path(illumination), projection, specimen, receiver=receiver,
                              scan_nm=point["shift_nm"], exposure_ms=grid["dwell_us"]*.001, shot_seed=point["seed"])
        row = _summary(folder, point, observation, receipt, specimen, receiver, grid)
        if rows and row["positions_sha256"] != rows[0]["positions_sha256"]:
            raise ValueError("The specimen volume changed during the scan")
        rows.append(row)
    result = dict(schema=SCHEMA, grid=grid, calibration=cal, detector=receiver, specimen=specimen,
                  projection_sha256=projection_sha256, mode=receipt["calibration"]["mode"], points=rows)
    write_json(output/"scan.json", result)
    return result


def read_scan(output, receipt, specimen, receiver, grid):
    """Verify scan identity before displaying a completed raster."""
    output = Path(output)
    record = load_profile(output/"scan.json")
    cal = record["calibration"]
    if (record["schema"] != SCHEMA or record["grid"] != grid or record["detector"] != receiver
            or record["specimen"] != specimen or record["projection_sha256"] != receipt["path_sha256"]
            or record["mode"] != receipt["calibration"]["mode"] or cal["channels"] != list(CHANNELS)
            or cal["field_sha256"] != receipt["incident_sha256"]):
        raise ValueError("The scan no longer matches the column")
    for point, saved in zip(_points(grid, cal), record["points"], strict=True):
        folder = output/point["folder"]
        frame = load_profile(folder/"observation.json")
        actual = _summary(folder, point, frame, receipt, specimen, receiver, grid)
        if actual != saved or actual["positions_sha256"] != record["points"][0]["positions_sha256"]:
            raise ValueError("A scan exposure or its counting ledger changed")
    return record
