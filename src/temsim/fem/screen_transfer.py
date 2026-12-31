"""Map angular intensity to the receiver of an already calibrated FEM column.

The fluorescent screen is a continuous disk. Count bins span the diameter
of its last vacuum bore. The full active disk remains in the ray geometry.
A phosphor response, if enabled, operates on the recorded counts afterwards.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256

import numpy as np

from . import ronchi_camera
from .diffraction import wavelength_nm

SCHEMA = "fem-live-diffraction-transfer-v1"
_MAX_U = .140
_KNOTS = 281


def _table(tracer, energy):
    """Find the actual stop-limited pupil and the first radial turning point."""
    u = np.linspace(0., _MAX_U, _KNOTS)
    rays = ronchi_camera._pencils(tracer, u, energy)
    passed = rays.stop_index == -1
    if not passed[0]:
        raise ValueError("No on-axis diffraction path through the column")
    limit = _MAX_U
    if not passed.all():
        first = np.flatnonzero(~passed)[0]
        if passed[first:].any():
            # Never treat rays in a disconnected, reopened band as bore losses.
            limit = u[np.flatnonzero(passed[first:])[0]+first-1]
        lo, hi = u[first-1], u[first]
        for _ in range(14):
            mid = (lo+hi)*.5
            if ronchi_camera._pencils(tracer, [mid], energy).stop_index[0] == -1:
                lo = mid
            else:
                hi = mid
        u = np.linspace(0., lo, _KNOTS)
        rays = ronchi_camera._pencils(tracer, u, energy)
    if np.any(rays.stop_index != -1) or not np.isfinite(rays.final_mm).all():
        raise ValueError("Discontinuous angular acceptance in the projector")
    r = np.hypot(*rays.final_mm.T)
    turning = np.flatnonzero(np.diff(r) <= 0.)
    if turning.size:
        limit = min(limit, u[max(0, turning[0]-1)])
    if limit <= 0. or r[0] > 1.e-9:
        raise ValueError("A centred one-to-one angular map is required")
    return np.column_stack((u, rays.final_mm)), float(limit)


def _polar_pencils(tracer, energy, u, phi):
    direction = u[None, :]*np.exp(1j*phi[:, None])
    flat = direction.ravel()
    rays = tracer.trace(np.column_stack((np.zeros((flat.size, 2)), flat.real, flat.imag)),
                        energy, canonical=True, keep=0)
    xy = (rays.final_mm[:, 0]+1j*rays.final_mm[:, 1]).reshape(direction.shape)
    return xy, (rays.stop_index == -1).reshape(direction.shape)


def _polar_transfer(tracer, energies):
    """Map an energized image corrector without assuming azimuthal symmetry."""
    u = np.arange(65)*.001
    phi = np.arange(48)*(2.*np.pi/48)
    samples, checks = [], []
    usable = len(u)
    for energy in energies:
        xy, clear = _polar_pencils(tracer, energy, u, phi)
        if not clear[:, 0].all() or np.max(abs(xy[:, 0])) > 1.e-9:
            raise ValueError("The fixed projection must be centred and clear on axis")
        # A folded angular cell needs coherent multi-path transport. Stop at
        # the first obstructed or inverted cell in any direction or energy.
        dr = np.diff(xy, axis=1)
        dphi = np.roll(xy, -1, axis=0)-xy
        valid = (clear & np.isfinite(xy))[:, 1:]
        for slope in (dr, np.roll(dr, -1, axis=0)):
            valid &= (slope.conj()*dphi[:, 1:]).imag > 0.
            valid[:, 1:] &= (slope[:, 1:].conj()*dphi[:, 1:-1]).imag > 0.
        bad = np.flatnonzero(~valid.all(axis=0))
        if bad.size:
            usable = min(usable, int(bad[0])+1)
        samples.append(np.stack((np.broadcast_to(u, xy.shape), xy.real, xy.imag), axis=-1))
        held = u[:-1:3]+.0005
        angle = phi[::4]+np.pi/len(phi)
        check, passed = _polar_pencils(tracer, energy, held, angle)
        checks.append((check, passed))
    if usable < 3:
        raise ValueError("No connected clear diffraction pupil for the fixed image corrector")
    tables = np.ascontiguousarray(np.stack(samples)[:, :, :usable])
    probe = ronchi_camera.Camera({}, tracer.sample_bz_t, energies, tables)
    worst = 0.
    for energy, (check, passed) in zip(energies, checks):
        edge, factors = ronchi_camera._transfer(probe, energy)
        for j, a in enumerate(angle):
            for i, radius in enumerate(held):
                if radius > edge:
                    break
                if not passed[j, i]:
                    raise ValueError("An independent diffraction pencil was obstructed")
                z = radius*np.exp(1j*a)
                f = ronchi_camera._landing_factor(factors, 3*i, .5, z.real, z.imag)
                worst = max(worst, float(abs(z*f-check[j, i])))
    if not np.isfinite(worst) or worst > .002:
        raise ValueError(f"Polar transfer failed its independent check ({worst:.4g} mm)")
    return tables, float(u[usable-1]), worst


def transfer(tracer, receipt):
    """Use the live projection without changing any lens, aperture or receiver."""
    geometry = tracer.geometry
    cal = receipt["calibration"]
    detector = geometry.detector
    from .column_readout import RECEIVERS, INTEGRATING
    from .projection_state import receiver_transfer_supported
    focus = receipt.get("reference_plane", detector)
    focus_z = geometry.detector_z_mm if focus == detector else geometry.planes_mm[focus]
    if (detector not in RECEIVERS or cal["mode"] != "diffraction"
            or cal["detector"] != focus or not receiver_transfer_supported(receipt)
            or receipt["geometry"] != geometry.summary()
            or not np.isclose(cal["detector_z_mm"], focus_z, atol=1.e-8, rtol=0.)
            or not np.isfinite(tracer.sample_bz_t)):
        raise ValueError("A matching calibrated diffraction screen or camera is required")
    polar = bool(cal.get("fixed_image_insert") or (receipt.get("manual_projector")
                 and cal.get("image_corrector", {}).get("currents_a", {}).get("HP1")))
    if polar and (not cal.get("image_corrector") or tracer.hexes is None):
        raise ValueError("Missing frozen multipole fields in the diffraction relay")
    if not polar and tracer.hexes is not None and np.any(tracer.hexes[:, 3:]):
        raise ValueError("The radial diffraction transfer requires unpowered multipoles")
    data = deepcopy(receipt)
    grid = data["geometry"]
    if detector == "flu_screen":
        # The last propagation step tests this radial bound, including its
        # downstream face. No transmitted electron can leave the count grid.
        radius = float(tracer.radii[-1])
        terminal = min(r for _, end, r, _ in geometry.stops if end == geometry.detector_z_mm)
        if not 0. < radius or geometry.inner_mm != 0. or not np.isclose(radius, terminal, atol=1.e-9, rtol=0.):
            raise ValueError("Invalid fluorescent disk or terminal bore")
        grid.update(pixels=2048, pitch_um=2000.*radius/2048)
    elif detector in INTEGRATING:
        radius = min(float(tracer.radii[-1]), geometry.outer_mm)
        grid.update(pixels=2048, pitch_um=2000.*radius/2048)
    else:
        radius = geometry.outer_mm
    reference = float(cal.get("high_tension_V", cal["energy_ev"]))
    energies = reference+np.array([-4., 0., 4.])
    if polar:
        samples, limit, error = _polar_transfer(tracer, energies)
    else:
        tables, limits = zip(*(_table(tracer, e) for e in energies))
        samples, limit = np.stack(tables), min(limits)
    data["receiver_transfer"] = dict(
        schema=SCHEMA, max_u_mrad=1000.*limit, half_width_mm=float(radius),
        energy_knots_eV=energies.tolist(), sha256=sha256(samples.tobytes()).hexdigest(),
        numerical_bins=detector != "camera",
        scope="Native angular intensities mapped through the active projector. "
              "On-axis exit source, radial interpolation with energy and azimuthal rotation. "
              "Non-injective and unsampled angular bands count as unresolved. "
              "Ideal front-surface landing counts before phosphor or camera response.")
    if polar:
        data["receiver_transfer"].update(
            held_error_mm=error, azimuths=samples.shape[1],
            scope="On-axis angular distribution transported by the fixed multipole field. "
                  "Periodic azimuthal interpolation with linear radius and energy interpolation. "
                  "Angles beyond the connected verified domain are unresolved.")
    return ronchi_camera.Camera(data, float(tracer.sample_bz_t), energies, samples)


def expose(transfer, channels, *, pitch_nm, current_pa, exposure_ms, seed):
    """Record the same incident wave and losses with or without a specimen."""
    meta = transfer.receipt["receiver_transfer"]
    if (meta["schema"] != SCHEMA or not np.array_equal(transfer.energies, meta["energy_knots_eV"])
            or meta["sha256"] != sha256(transfer.samples.tobytes()).hexdigest()
            or not 0. < meta["max_u_mrad"] <= 1000.*_MAX_U):
        raise ValueError("Receiver transfer changed. Recalculate the projector.")
    # The shared camera integrator already accounts for all flux beyond 140
    # mrad. A shorter, folded or reopened branch may require an earlier stop.
    limit = meta["max_u_mrad"]*.001
    unsupported = []

    def supported():
        for energy, mass, power in channels:
            lost = 0.
            if limit < _MAX_U:
                p = np.asarray(power)
                step = wavelength_nm(energy)/(len(p)*pitch_nm)
                axis2 = ((np.arange(len(p))-len(p)//2)*step)**2
                outside = axis2[:, None]+axis2[None, :] > max(0., limit-.708*step)**2
                if np.any(p < 0.) or not np.isfinite(p).all() or p.sum() > 1.+1.e-9:
                    raise ValueError("Invalid angular probabilities")
                lost = float(p[outside].sum())
                power = np.where(outside, 0., p)
            unsupported.append(lost)
            yield energy, mass, power

    image, events, stats = ronchi_camera.expose(
        transfer, supported(), pitch_nm=pitch_nm, current_pa=current_pa, exposure_ms=exposure_ms, seed=seed)
    for group, extra in zip(stats["channels"], unsupported, strict=True):
        group["beyond_calibrated_band"] += extra
    stats["receiver"] = transfer.receipt["geometry"]["detector"]
    return image, events, stats
