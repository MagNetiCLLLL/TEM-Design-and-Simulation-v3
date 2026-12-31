"""Coherent imaging with the unchanged, measured FEM projector.

The diffraction exposure uses angular intensities. Imaging instead needs the
complex exit waves for each source position before averaging. The observation
operator below fits a local two-dimensional pupil to canonical FEM rays from
the specimen. The active field, geometry and magnification stay fixed.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256

import numpy as np
from scipy import fft
from scipy.constants import elementary_charge

from . import tem_angular as angular
from .camera_counts import audit_camera, count_camera
from .diffraction import wavelength_nm
from .ronchi_camera import Camera
from .tem_transfer import _integrate_pixels

SCHEMA = "fem-live-image-transfer-v1"


def _pencils(tracer, energy, radii, phi, sites=(0j,)):
    u, angle, pos = np.meshgrid(radii, phi, sites, indexing="ij")
    direction = u*np.exp(1j*angle)
    states = np.stack([pos.real, pos.imag, direction.real, direction.imag], axis=-1)
    out = tracer.trace(states.reshape(-1, 4), energy, canonical=True, keep=0)
    return out.final_mm.reshape(u.shape+(2,)), out.stop_index.reshape(u.shape)


def _table(tracer, energy, radii, phi):
    xy, stop = _pencils(tracer, energy, radii, phi)
    # Disjoint directions halfway between fitting radii and azimuths.
    held = .5*(radii[1::3]+radii[0:-1:3])
    off = (phi+np.pi/len(phi))[::2]
    test, blocked = _pencils(tracer, energy, held, off)
    return xy[..., 0, :], stop[..., 0], held, off, test[..., 0, :], blocked[..., 0]


def _fit(table, cal, u, phi):
    xy, stops, held, off, test, blocked = table
    k = len(u)
    keep = held <= u[-1]
    if np.any(stops[:k] != -1) or np.any(blocked[keep] != -1):
        return None
    raw = angular.object_vectors(xy[:k], phi, cal)
    control = angular.object_vectors(test[keep], off, cal)
    t = u/u[-1]
    # Fit the two transverse components simultaneously. A radial phase
    # would lose the image corrector's azimuthal terms.
    coeff = angular.gradient_fit(t, raw, harmonics=9, degree=10)
    err = abs(angular.evaluate(coeff, t, phi)[1]-raw)
    check = abs(angular.evaluate(coeff, held[keep]/u[-1], off)[1]-control)
    detail = dict(gradient_error_nm=float(err.max()), held_error_nm=float(check.max()),
                  max_shift_nm=float(np.max(abs(raw))), held_pencils=int(check.size))
    return coeff, detail


def _field_error(tracer, energy, cal, edge):
    sites = np.array([0j, 1., -1., 1j, -1j])*1.e-6
    check, stop = _pencils(tracer, energy, edge*np.array([0., .5, .8, .98]),
                           np.pi*np.arange(4)/2+.13, sites)
    if np.any(stop != -1):
        return np.inf
    mapped = (check[..., 0]+1j*check[..., 1])*np.exp(-1j*cal["rotation_rad"])/cal["a"]
    return float(1.e6*np.max(abs(mapped-mapped[..., :1]-sites)))


def _plane_map(tracer, cal):
    """Measure the local lateral response at this z without moving the image plane."""
    sites = np.array([1., -1., 1j, -1j])*1.e-8
    xy, stops = _pencils(tracer, cal["energy_ev"], np.zeros(1), np.zeros(1), sites)
    scale = np.mean((xy[..., 0]+1j*xy[..., 1])/sites)
    if np.any(stops != -1) or not np.isfinite(scale) or abs(scale) < 1.e-9:
        raise ValueError("The receiver has no measurable local image scale")
    return dict(cal, a=float(abs(scale)), rotation_rad=float(np.angle(scale)))


def transfer(tracer, receipt):
    """Measure a connected clear band in the actual receiver plane.

    No ideal objective aperture is inserted. If the live optics clip or
    depart from a local scalar pupil, the affected outer band is unresolved.
    """
    cal, validation = receipt["calibration"], receipt["validation"]
    from .projection_state import receiver_transfer_supported
    if (cal["mode"] != "imaging" or not receiver_transfer_supported(receipt)
            or not np.isfinite([cal["a"], cal["rotation_rad"], tracer.sample_bz_t]).all()
            or not abs(cal["a"]) > 0. or abs(validation["a_norm"]/abs(cal["a"])-1.) > .001):
        raise ValueError("Imaging requires an active verified magnification and rotation")
    if hasattr(tracer, "geometry"):
        actual = tracer.geometry
        reference = receipt.get("reference_plane", actual.detector)
        z = actual.detector_z_mm if reference == actual.detector else actual.planes_mm[reference]
        if (actual.summary() != receipt["geometry"] or cal["detector"] != reference
                or not np.isclose(cal["detector_z_mm"], z, atol=1.e-8, rtol=0.)):
            raise ValueError("The image receiver or calibration plane moved")
    meta = deepcopy(receipt)
    geometry = meta["geometry"]
    if receipt.get("reference_plane", geometry["detector"]) != geometry["detector"]:
        cal = _plane_map(tracer, cal)
    bore = float(tracer.radii[-1])
    if not np.isfinite(bore) or bore <= 0.:
        raise ValueError("Missing receiver bore")
    if geometry["detector"] != "camera":
        # A continuous receiver needs numerical landing bins. The finite
        # image grid must fit this window. Never shrink the active disk.
        radius = min(bore, abs(cal["a"])*8.e-6)
        geometry.update(pixels=2048, pitch_um=2000.*radius/2048)
    voltage = float(cal.get("high_tension_V", cal["energy_ev"]))
    energies = voltage+np.array([-2., 0., 2.])
    phi = np.arange(24)*(2.*np.pi/24)
    radii = np.arange(25)*.002
    tables = [_table(tracer, e, radii, phi) for e in energies]
    for k in range(len(radii), 10, -1):
        edge = radii[k-1]
        fits = [_fit(table, cal, radii[:k], phi) for table in tables]
        if any(f is None for f in fits):
            continue
        errors = [detail for _, detail in fits]
        if any(d["max_shift_nm"] > 2.4 or max(d["gradient_error_nm"], d["held_error_nm"]) > .05
               for d in errors):
            continue
        field_nm = max(_field_error(tracer, e, cal, edge) for e in energies)
        if not np.isfinite(field_nm) or field_nm > .1:
            continue
        break
    else:
        raise ValueError("The selected imaging relay has no resolved local coherent pupil at this plane")
    coeff = np.stack([c for c, _ in fits])
    meta["receiver_transfer"] = dict(
        schema=SCHEMA, local_a=cal["a"], local_rotation_rad=cal["rotation_rad"], max_u_mrad=float(1000.*edge), bore_mm=bore,
        energy_knots_eV=energies.tolist(), sha256=sha256(coeff.tobytes()).hexdigest(),
        field_error_nm=field_nm, field_test_radius_nm=1., angular_checks=errors,
        numerical_bins=geometry["detector"] != "camera",
        scope="Local scalar pupil from the signed image map and 2D FEM angular gradients. "
              "Off-plane defocus is included in the measured gradient. Angular bands "
              "beyond the fitted domain are unresolved. The image uses the calibrated "
              "local magnification and rotation and neglects higher-order field dependence.")
    return Camera(meta, float(tracer.sample_bz_t), energies, coeff)


class ImageObserver:
    """Accumulate intensities after coherent transfer of each individual mode."""

    def __init__(self, plane, thickness_nm):
        self.plane = plane
        self.thickness_nm = thickness_nm
        self.groups = []
        meta = plane.receipt["receiver_transfer"]
        if (meta["schema"] != SCHEMA or meta["sha256"] != sha256(plane.samples.tobytes()).hexdigest()
                or not np.array_equal(plane.energies, meta["energy_knots_eV"])
                or plane.samples.shape[0] != len(plane.energies)
                or not np.all(np.diff(plane.energies) > 0.) or not 0. < meta["max_u_mrad"] <= 48.):
            raise ValueError("The recorded imaging transfer changed")

    def __call__(self, index, energy, pixels, pitch_nm):
        plane = self.plane
        if index == 0:
            self.groups.clear()
        if index != len(self.groups) or not plane.energies[0] <= energy <= plane.energies[-1]:
            raise ValueError("The specimen energy lies outside the measured image transfer")
        j = np.clip(np.searchsorted(plane.energies, energy)-1, 0, len(plane.energies)-2)
        f = (energy-plane.energies[j])/(plane.energies[j+1]-plane.energies[j])
        coeff = (1.-f)*plane.samples[j]+f*plane.samples[j+1]
        edge = plane.receipt["receiver_transfer"]["max_u_mrad"]*.001
        wavelength = wavelength_nm(energy)
        # The canonical input plane is at the specimen entrance. Undo the
        # free-space part accumulated along the finite specimen thickness.
        coeff[0, 1] -= .5*edge*self.thickness_nm
        axis = (np.arange(pixels)-pixels//2)*wavelength/(pixels*pitch_nm*edge)
        kernel = angular.pupil_kernel(axis, coeff*(2.*np.pi*edge/wavelength)).astype(complex)
        mask = kernel != 0.
        # Correct only roundoff in the single-precision unit phase factor.
        kernel[mask] /= abs(kernel[mask])
        kernel = fft.ifftshift(kernel)
        power = np.zeros((pixels, pixels))
        self.groups.append((energy, pitch_nm, power))

        def observe(exit_wave, weight):
            spectrum = fft.fft2(exit_wave, norm="ortho", workers=1)
            spectrum *= kernel
            field = fft.ifft2(spectrum, norm="ortho", workers=1)
            power[:] += weight*abs(field)**2

        return observe

    def expose(self, channels, *, current_pa, exposure_ms, seed):
        from .column_readout import collect

        plane = self.plane
        geometry = plane.receipt["geometry"]
        cal = plane.receipt["calibration"]
        detail = plane.receipt["receiver_transfer"]
        scale = detail.get("local_a", cal["a"])*1.e-6*np.exp(
            1j*detail.get("local_rotation_rad", cal["rotation_rad"]))
        pitch = geometry["pitch_um"]*.001
        side = geometry["pixels"]
        pixels = np.zeros((side, side))
        groups = []
        losses = dict(missed=0., blocked=0., unresolved=0.)
        for (energy, mass, angular_power), (e, pitch_nm, power) in zip(channels, self.groups, strict=True):
            passed = float(power.sum())
            if energy != e or angular_power.shape != power.shape or passed > angular_power.sum()+1.e-9:
                raise ValueError("Image transfer gained flux or changed the energy grouping")
            guard = max(2, len(power)//32)
            border = passed-float(power[guard:-guard, guard:-guard].sum())
            if not np.isfinite(border) or border > .005:
                raise ValueError("The coherent image extends outside the sampled object window")
            frame, blocked, missed = _integrate_pixels(power, pitch_nm, scale, pitch, side, 6, detail["bore_mm"])
            frame, extra = collect(geometry, frame)
            missed += extra
            unresolved = max(0., 1.-passed)
            detected = float(frame.sum())
            if abs(detected+blocked+missed+unresolved-1.) > 1.e-9:
                raise ValueError("Image pixel integration did not conserve the incident flux")
            pixels += mass*frame
            losses["blocked"] += mass*blocked
            losses["missed"] += mass*missed
            losses["unresolved"] += mass*unresolved
            groups.append(dict(energy_eV=energy, fraction=mass, detected=detected, blocked=blocked,
                               missed=missed, unresolved=unresolved, image_border_fraction=border,
                               beyond_calibrated_band=max(0., float(angular_power.sum())-passed)))
        image, events, stats = count_camera(pixels, current_pa=current_pa, exposure_ms=exposure_ms,
                                          seed=seed, **losses)
        stats.update(receiver=geometry["detector"], audit=audit_camera(image, events, stats),
                     channels=groups, image_transfer=detail, object_pixel_nm=pitch/abs(scale),
                     detected_pA=stats["counts"]["detected"]*elementary_charge*1.e15/exposure_ms)
        return image, events, stats
