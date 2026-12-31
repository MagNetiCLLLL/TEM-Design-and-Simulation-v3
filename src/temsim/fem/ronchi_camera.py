"""Project convergent angular probability through the fixed FEM diffraction relay.

The camera records counts. It never selects a feature, fills a missing pixel or
changes a beam parameter to make an expected pattern.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numba import njit

from . import projector_mesh
from .camera_counts import count_camera, audit_camera
from .diffraction import wavelength_nm
from .projector import objective_current, solve_projector

_SCHEMA = "ronchi-camera-v1"


def _pencils(tracer, u, energy):
    q = np.zeros((len(u), 4))
    q[:, 2] = u
    return tracer.trace(q, energy, canonical=True, keep=0)


def _sample(tracer, energy):
    # Include a guard band beyond the FFT corners and check for a re-opening.
    angles = np.r_[np.arange(0., .08, .00005), np.linspace(.0801, .4, 321)]
    test = _pencils(tracer, angles, energy)
    pupil = test.stop_index == -1
    n = int(pupil.sum())
    if n < 20 or n >= len(angles) or not pupil[:n].all():
        raise ValueError("The FEM diffraction pupil must be connected")
    lo, hi = angles[n-1:n+1]
    for _ in range(14):
        mid = .5*(hi+lo)
        if _pencils(tracer, [mid], energy).stop_index[0] == -1:
            lo = mid
        else:
            hi = mid
    # Store one common normalized coordinate so the pupil edge follows energy.
    u = np.linspace(0., lo, 1025)
    result = _pencils(tracer, u, energy)
    if (result.stop_index != -1).any() or not np.isfinite(result.final_mm).all():
        raise ValueError("Invalid diffraction ray map")
    print(f"Ronchigram pupil {energy:.4f} eV / edge {lo*1000:.5f} mrad", flush=True)
    return np.column_stack((u, result.final_mm))


@dataclass(frozen=True)
class Camera:
    receipt: dict
    bz_t: float
    energies: np.ndarray
    samples: np.ndarray


def _identity(profile, report, target):
    """A reusable field transfer depends on the objective and instrument, not on the dose."""
    from temsim.paths import project_root
    from . import illumination_mesh, normal_default
    from .profiles import input_file, validate_objective_currents

    plan = report["illumination"]
    if target != 300 or plan.get("mode") != "nano_probe":
        raise ValueError("Use the 300 mm Normal B Nanoprobe diffraction camera")
    normal_default.check_dual_gap(plan)
    validate_objective_currents(plan["current_A"])
    if plan.get("mesh_lock") != illumination_mesh.verify_inputs(profile):
        raise ValueError("The illumination mesh does not match the active Normal B column")
    ol = objective_current(profile, report)
    root = project_root()/"configs/physics"
    h = sha256(json.dumps([_SCHEMA, plan["reference"], plan["mesh_lock"], ol, float(target)],
                          sort_keys=True, allow_nan=False).encode())
    for key in ("column_manifest", "recording_manifest", "electrodes", "geometry_recipe"):
        h.update(input_file(profile, key).read_bytes())
    for name in ("normal_projector_cartridge.json", "tem_diffraction_zoom.json", "image_hex.json"):
        h.update((root/name).read_bytes())
    for module in ("projector", "projector_field", "projector_transport", "projector_calibration",
                   "projector_geometry", "diffraction_zoom", "camera_adapter", "image_column",
                   "image_joint", "image_bore", "image_cartridge", "sa_mount", "ronchi_camera"):
        h.update(Path(__file__).with_name(module+".py").read_bytes())
    return h.hexdigest()


def _check(camera, profile, report, target):
    from .camera_adapter import adapter_manifest
    from .diffraction_zoom import readout
    from .sa_plane import validate_sa
    from .sa_mount import validate_mount

    data = camera.receipt
    cal, geom = data["calibration"], data["geometry"]
    projector_mesh.verify_receipt(data)
    validate_mount(data)
    validate_sa(cal, geom["planes_mm"])
    if (data["reference"] != report["illumination"]["reference"]
            or data["illumination_mode"] != "nano_probe" or cal["target"] != target
            or (cal["mode"], cal["detector"], geom["detector"]) != ("diffraction", "camera", "camera")
            or data["camera_adapter"] != adapter_manifest(wide=True)
            or cal["diffraction_zoom"] != readout(cal, data["validation"])
            or cal["currents_a"]["OL"] != objective_current(profile, report)
            or (geom["pixels"], geom["pitch_um"]) != (2048, 28.)
            or not np.isfinite(camera.bz_t)):
        raise ValueError("Invalid physical diffraction calibration")
    if (camera.samples.shape != (3, 1025, 3)
            or not np.array_equal(camera.energies, [299996., 300000., 300004.])
            or not np.isfinite(camera.samples).all()
            or not np.allclose(camera.samples[:, 0], 0., atol=1.e-10)
            or not np.allclose(camera.samples[:, :, 0],
                               camera.samples[:, -1:, 0]*np.linspace(0., 1., 1025))
            or not np.all(camera.samples[:, -1, 0] > .14)):
        raise ValueError("Invalid FEM angular pencil table")
    # At very large angles the relay can fold. The supported wave band
    # ends before the first caustic, never extrapolate across one.
    for table in camera.samples:
        radial = np.linalg.norm(table[table[:, 0] <= .14, 1:], axis=1)
        if (np.diff(radial) <= 0.).any():
            raise ValueError("Non-injective diffraction map in calibrated band")


def _digest(archive):
    h = sha256()
    for name in ("key", "bz_t", "energies", "samples", "receipt"):
        h.update(np.ascontiguousarray(archive[name]).tobytes())
    return h.hexdigest()


def _cache(path, key, camera):
    import tempfile

    data = dict(key=key, bz_t=camera.bz_t, energies=camera.energies, samples=camera.samples,
                receipt=json.dumps(camera.receipt, sort_keys=True, allow_nan=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        np.savez(temp, **data, digest=_digest(data))
    Path(temp.name).replace(path)


def calibrate(profile, report, *, cache=None, target=300):
    """Use the shared wide-exit hardware and its real diffraction windings.

    A cached transfer contains only FEM pencil coordinates. Every exposure
    supplies fresh incident voltages, angular probabilities and currents.
    """
    key = _identity(profile, report, target)
    path = Path(cache) if cache is not None else None
    camera = None
    if path is not None and path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        if str(data["digest"]) != _digest(data):
            raise ValueError("Corrupt FEM diffraction transfer")
        if str(data["key"]) == key:
            camera = Camera(json.loads(str(data["receipt"])), float(data["bz_t"]),
                            data["energies"], data["samples"])
    if camera is None:
        tracer, receipt = solve_projector(profile, report, "diffraction", "camera", target=target,
                                          probe_diffraction=True)
        projector_mesh.verify_receipt(receipt)
        energies = np.array([299996., 300000., 300004.])
        samples = np.stack([_sample(tracer, e) for e in energies])
        camera = Camera(receipt, tracer.sample_bz_t, energies, samples)
        _check(camera, profile, report, target)
        if path is not None:
            _cache(path, key, camera)
    _check(camera, profile, report, target)
    # The source can change independently of the post-specimen field.
    camera.receipt["incident_sha256"] = report["field_sha256"]
    camera.receipt["incident_landings_sha256"] = report["landings_sha256"]
    for quantity in ("d95_nm", "alpha95_mrad"):
        camera.receipt["illumination_"+quantity] = report["geometric_probe"][quantity]
    camera.receipt["ronchi_transfer"] = dict(schema=_SCHEMA, calibration_key=key,
        energy_knots_eV=camera.energies.tolist(), max_u_mrad=140.,
        sha256=sha256(camera.samples.tobytes()).hexdigest(),
        scope="On-axis exit momentum. Piecewise linear interpolation in energy and radius, "
              "at fixed excitation. The sampled non-folded band ends at 140 mrad.")
    return camera



@njit(cache=True)
def _clip(src, dst, n, axis, boundary, direction):
    """Intersect a convex polygon with one pixel half-plane."""
    if n == 0:
        return 0
    count = 0
    a = src[n-1, axis]
    b = src[n-1, 1-axis]
    use = (a-boundary)*direction >= 0.
    for j in range(n):
        c = src[j, axis]
        d = src[j, 1-axis]
        take = (c-boundary)*direction >= 0.
        if take != use:
            dst[count, axis] = boundary
            dst[count, 1-axis] = b + (d-b)*((boundary-a)/(c-a))
            count += 1
        if take:
            dst[count, axis] = c
            dst[count, 1-axis] = d
            count += 1
        a, b, use = c, d, take
    return count


@njit(cache=True)
def _area(points, n):
    value = 0.
    for k in range(2, n):
        value += ((points[k-1, 0]-points[0, 0])*(points[k, 1]-points[0, 1])
                  - (points[k-1, 1]-points[0, 1])*(points[k, 0]-points[0, 0]))
    return abs(.5*value)


@njit(inline="always")
def _landing_factor(landing, i, f, u, v):
    """Linear radial interpolation, plus periodic Catmull-Rom for a polar map."""
    n = len(landing)
    if n == 1:
        return landing[0, i] + (landing[0, i+1]-landing[0, i])*f
    phase = np.arctan2(v, u)*(n/(2.*np.pi))
    j = int(np.floor(phase))
    h = phase-j
    # Four consecutive rays, wrapping across the phi=0 seam.
    a, b, c, d = (j-1) % n, j % n, (j+1) % n, (j+2) % n
    p = landing[a, i] + (landing[a, i+1]-landing[a, i])*f
    q = landing[b, i] + (landing[b, i+1]-landing[b, i])*f
    r = landing[c, i] + (landing[c, i+1]-landing[c, i])*f
    s = landing[d, i] + (landing[d, i+1]-landing[d, i])*f
    return q + .5*h*((r-p) + h*((2.*p-5.*q+4.*r-s) + h*(3.*(q-r)+s-p)))


@njit(cache=True, nogil=True)
def _project_cells(power, du, pitch_mm, side, edge, landing, sub):
    """Conservatively intersect mapped FFT bins and square camera pixels.

    The angular density is piecewise constant over each bin. Straight-line
    edges join the projected bin corners, so adjacent cells share boundaries.
    Only cells crossing the aperture boundary require extra area quadrature.
    """
    out = np.zeros((side, side))
    blocked, missed = 0., 0.
    a, b, c = np.empty((4, 2)), np.empty((12, 2)), np.empty((12, 2))
    n = len(power)
    steps = landing.shape[-1]-1
    factors = np.ascontiguousarray(landing).reshape((-1, steps+1))
    for iy in range(n):
        y = (iy-n//2)*du
        for ix in range(n):
            p = power[iy, ix]
            if p == 0.:
                continue
            x = (ix-n//2)*du
            r = np.hypot(x,y)
            if r > edge+.708*du:
                blocked += p
                continue
            count = 8*sub if r >= edge-.708*du else sub
            width = du/count
            mass = p/(count*count)
            for by in range(count):
                y0 = y + by*width - du*.5
                for bx in range(count):
                    x0 = x + bx*width - du*.5
                    if np.hypot(x0+width*.5, y0+width*.5) > edge:
                        blocked += mass
                        continue
                    xmin = ymin = 1.e12
                    xmax = ymax = -1.e12
                    for k in range(4):
                        u = x0 + (width if k == 1 or k == 2 else 0.)
                        v = y0 + (width if k >= 2 else 0.)
                        t = np.hypot(u, v)*steps/edge
                        i = min(int(t),steps-1)
                        # At a partly transmitted cell's edge continue the
                        # derivative very slightly beyond the last pencil.
                        coeff = _landing_factor(factors, i, t-i, u, v)
                        z = complex(u,v)*coeff/pitch_mm
                        xx, yy = z.real+side*.5, z.imag+side*.5
                        a[k,0], a[k,1] = xx, yy
                        xmin, ymin = min(xx,xmin), min(yy,ymin)
                        xmax, ymax = max(xx,xmax), max(yy,ymax)
                    area = _area(a,4)
                    if area <= 0.:
                        raise ValueError("Degenerate projected angular bin")
                    on = 0.
                    for row in range(max(0,int(np.floor(ymin))), min(side,int(np.ceil(ymax)))):
                        for col in range(max(0,int(np.floor(xmin))), min(side,int(np.ceil(xmax)))):
                            m = _clip(a,b,4,0,col,1.)
                            m = _clip(b,c,m,0,col+1,-1.)
                            m = _clip(c,b,m,1,row,1.)
                            m = _clip(b,c,m,1,row+1,-1.)
                            f = _area(c,m)/area
                            out[row,col] += f*mass
                            on += f
                    if on > 1.+1.e-8:
                        raise ValueError("The projected cell folds inside the diffraction pupil")
                    missed += max(0., 1.-on)*mass
    return out, blocked, missed

def _transfer(camera, energy):
    if (not np.isfinite(energy) or energy < camera.energies[0] or energy > camera.energies[-1]):
        raise ValueError("The wave energy is outside the FEM pencil calibration")
    i = min(np.searchsorted(camera.energies, energy, side="right")-1, len(camera.energies)-2)
    ratio = (energy-camera.energies[i])/(camera.energies[i+1]-camera.energies[i])
    table = (1.-ratio)*camera.samples[i] + ratio*camera.samples[i+1]
    if table.ndim == 2:
        u, x, y = table.T
        factor = (x[1:]+1j*y[1:])/u[1:]
        return float(u[-1]), np.r_[factor[0], factor]

    # Remove the incident direction before interpolation so the one-turn
    # phase of a rotated round lens cancels exactly even on a coarse grid.
    if table.ndim != 3 or table.shape[0] < 4 or table.shape[1] < 2 or table.shape[2] != 3:
        raise ValueError("Expected a periodic polar array of FEM angular pencils")
    u = table[0, :, 0]
    if (not np.isfinite(table).all() or u[-1] <= 0.
            or not np.allclose(camera.samples[..., 0], np.linspace(0., u[-1], len(u)), rtol=1.e-10, atol=1.e-13)
            or np.max(np.abs(table[:, 0, 1:])) > 1.e-9):
        raise ValueError("Polar pencils must share a uniform radial grid and a centred origin")
    directions = np.exp(2j*np.pi*np.arange(len(table))/len(table))
    factor = (table[:, 1:, 1]+1j*table[:, 1:, 2])/(directions[:, None]*u[None, 1:])
    return float(u[-1]), np.concatenate((factor[:, :1], factor), axis=1)


def expose(camera, channels, *, pitch_nm, current_pa, exposure_ms, seed, subdivisions=1):
    """Count one exposure from incoherent (energy_eV, fraction, angular_mass) triples.

    Angular mass is |fftshift(fft2(exit_wave, norm='ortho'))|² per incident
    electron on a [y, x] grid. Perform coherent sums before this boundary.
    Any lost norm is booked as unresolved, never reallocated to sensor pixels.
    """
    if not np.isfinite(pitch_nm) or pitch_nm <= 0. or subdivisions not in (1, 2, 4):
        raise ValueError("Check physical wave pitch and camera quadrature")
    geometry = camera.receipt["geometry"]
    size = int(geometry["pixels"])
    pixels = np.zeros((size, size))
    losses = dict(blocked=0., missed=0., unresolved=0.)
    groups = []
    for e, mass, power in channels:
        e, mass = float(e), float(mass)
        p = np.asarray(power)
        if (not 0. < mass <= 1.+1.e-12 or p.ndim != 2 or p.dtype.kind != "f"
                or not p.size or p.shape[0] != p.shape[1] or len(p)%2
                or not np.isfinite(p).all() or p.min() < 0.):
            raise ValueError("Expected finite per-incident angular probabilities and a positive group weight")
        total = float(p.sum(dtype=float))
        if total > 1.+1.e-9:
            raise ValueError("Angular grid contains more than the incident beam")
        edge, factor = _transfer(camera, e)
        step = wavelength_nm(e)/(len(p)*pitch_nm)
        # A high-angle folded field needs coherent multi-path transfer.
        # Keep unsupported high-frequency mass in the loss ledger.
        q2 = ((np.arange(len(p))-len(p)//2)*step)**2
        outside = q2[:, None]+q2[None, :] > (.14-step*.708)**2
        unsupported = float(p[outside].sum(dtype=float))
        if unsupported:
            p = p.copy()
            p[outside] = 0.
        frame, blocked, missed = _project_cells(p, step, geometry["pitch_um"]*.001,
                                                size, edge, factor, int(subdivisions))
        if geometry.get("detector", "camera") != "camera":
            from .column_readout import collect
            frame, outside_sensor = collect(geometry, frame)
            missed += outside_sensor
        unresolved = max(0., 1.-total)+unsupported
        detected = float(frame.sum())
        if abs(detected+blocked+missed+unresolved-1.) > 1.e-9:
            raise ValueError("Camera transfer did not conserve incident flux")
        pixels += mass*frame
        losses["blocked"] += mass*float(blocked)
        losses["missed"] += mass*float(missed)
        losses["unresolved"] += mass*unresolved
        groups.append(dict(energy_eV=e, fraction=mass, pupil_mrad=edge*1000.,
                           detected=detected, blocked=float(blocked), missed=float(missed),
                           unresolved=unresolved, beyond_calibrated_band=unsupported,
                           frequency_bin_mrad=step*1000.))
    if abs(sum(row["fraction"] for row in groups)-1.) > 1.e-10:
        raise ValueError("Incomplete or overlapping energy groups")
    image, events, stats = count_camera(pixels, current_pa=current_pa, exposure_ms=exposure_ms,
                                       seed=seed, **losses)
    from scipy.constants import elementary_charge
    stats.update(audit=audit_camera(image, events, stats), channels=groups,
                 detected_pA=stats["counts"]["detected"]*elementary_charge*1.e15/exposure_ms,
                 subdivisions=int(subdivisions))
    return image, events, stats
