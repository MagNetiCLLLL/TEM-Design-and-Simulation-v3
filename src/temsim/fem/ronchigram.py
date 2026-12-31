"""A measured convergent pupil and a finite film, before any camera or interpretation."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import fft

from temsim.fem.diffraction import wavelength_nm
from temsim.fem.large_angle_wave import reconstruct
from temsim.fem.normal_camera import source_nodes


def quadrature(rays, *, pixels, pitch_nm, bins, nodes):
    """Preserve each channel's mass, tilt, phase, residual mean and covariance."""
    modes = []
    total = float(np.sum(rays["current_uA"]))

    def collect(pupil, info, offsets, weights):
        xy, mass = source_nodes(offsets, weights, nodes)
        if not np.isfinite(xy).all() or np.max(abs(xy)) >= .5*pixels*pitch_nm:
            raise ValueError("Source translations exceed the simulated field")
        if not np.isclose(mass.sum(), 1., atol=1.e-12, rtol=0.):
            raise ValueError("Source quadrature changed the beam current")
        iy, ix = np.nonzero(pupil)
        energy, current = info["energy_eV"], info["current_uA"]
        amplitude = pupil[iy, ix]/np.sqrt(current)
        modes.append((energy, current/total, iy, ix, amplitude, xy, mass))

    metrics, _ = reconstruct(rays, pixels=pixels, pitch_nm=pitch_nm, energy_bins=bins,
                              map_order=9, phase_order=12, chromatic_order=3, mode_callback=collect)
    if not np.isclose(sum(row[1] for row in modes), 1., rtol=0., atol=1.e-12):
        raise ValueError("Energy groups changed the delivered current")
    if metrics["max_phase_step_rad"] >= .9*np.pi:
        raise ValueError("Pupil phase undersampled. Increase the real-space field of view.")
    return modes, metrics


def incident(pixels, pitch_nm, mode, *, defocus_nm=0., astig_nm=0., phi_deg=0., shift=(0., 0.)):
    """Return a unit incident wave at the carbon entrance.

    A positive C10 increment adds forward Fresnel phase. A C12 increment
    is a twofold perturbation in the specimen frame. Both are diagnostic
    offsets only. At zero the measured complex pupil is used unchanged.
    """
    energy, _, iy, ix, amplitude, _, _ = mode
    scale = 1./(pixels*pitch_nm)
    x = (ix-pixels//2)*scale
    y = (iy-pixels//2)*scale
    theta = np.deg2rad(2.*phi_deg)
    phase = (defocus_nm*(x*x+y*y)
             + astig_nm*((x*x-y*y)*np.cos(theta) + 2*x*y*np.sin(theta)))
    phase *= -.5*wavelength_nm(energy)
    phase -= shift[0]*x+shift[1]*y
    pupil = np.zeros((pixels, pixels), complex)
    pupil[iy, ix] = amplitude*np.exp(2j*np.pi*phase)
    if not np.isfinite(phase).all() or not np.isclose(np.sum(abs(amplitude)**2), 1., rtol=1.e-10, atol=0.):
        raise ValueError("Need finite, unit-flux illumination")
    return fft.fftshift(fft.ifft2(fft.ifftshift(pupil), norm="ortho", workers=1))


def diffraction(wave):
    """Interfere amplitudes within one coherent mode before taking intensity."""
    return abs(fft.fftshift(fft.fft2(fft.ifftshift(wave), norm="ortho", workers=1)))**2


def propagate(film, mode, pixels, pitch_nm, settings):
    """Return absolute angular masses at the specimen exit and sampling diagnostics."""
    energy, fraction, iy, ix, amplitude, nodes, weights = mode
    wavelength = wavelength_nm(energy)
    radius = np.hypot(ix-pixels//2, iy-pixels//2).max()/(pixels*pitch_nm)
    start, cutoff = film.antialias_mrad(energy)
    if wavelength*radius >= 1. or 1000.*np.arcsin(wavelength*radius) >= start:
        raise ValueError("Sampling clips the incoming pupil. Decrease the wave pitch.")
    half = .5*pixels*pitch_nm
    for setting in settings:
        distance = abs(setting["defocus_nm"])+abs(setting["astig_nm"])
        if np.max(abs(nodes)) + wavelength*radius*distance >= .95*half:
            raise ValueError("Defocused footprint exceeds the cell. Increase the real-space field of view.")
    vacuum = np.zeros((pixels, pixels))
    vacuum[iy, ix] = abs(amplitude)**2
    # Free-space propagation and translations are unit-modulus in the
    # reciprocal plane. Verify the shortcut against an explicit vacuum wave.
    probe = incident(pixels, pitch_nm, mode, shift=nodes[0], **settings[0])
    control = diffraction(film.propagate(probe, energy, vacuum=True))
    error = float(abs(control-vacuum).sum())
    if error > 1.e-8:
        raise ValueError("Vacuum propagation changed the angular intensity")
    results = [vacuum]
    edge = max(2, pixels//32)
    strip = np.s_[edge:-edge, edge:-edge]
    border = []
    for setting in settings:
        power = np.zeros_like(vacuum)
        tail = 0.
        for xy, weight in zip(nodes, weights, strict=True):
            wave = incident(pixels, pitch_nm, mode, shift=xy, **setting)
            tail += weight*(1.-np.sum(abs(wave[strip])**2))
            power += weight*diffraction(film.propagate(wave, energy))
        if not 0. < power.sum() <= 1.+1.e-9:
            raise ValueError("Non-conservative specimen transfer")
        if tail > .005:
            raise ValueError("More than 0.5% incident intensity on grid boundary. Enlarge the wave window.")
        results.append(power)
        border.append(float(tail))
    return results, dict(energy_eV=energy, fraction=fraction, nodes=len(nodes),
                         vacuum_l1=error, edge_fraction=border, antialias_mrad=[start, cutoff],
                         transmitted=[float(a.sum()) for a in results])


def digest(file):
    with Path(file).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def prepare(folder, rays, *, settings, pixels=1024, pitch_nm=.009, bins=7, nodes=8,
            thickness_nm=4., seed=731):
    """Generate an identical carbon realization for every focus, source and energy."""
    from .amorphous import CarbonFilm

    folder = Path(folder)
    if not settings:
        raise ValueError("At least one exposure setting required")
    print("Reconstructing the measured specimen pupil", flush=True)
    modes, metrics = quadrature(rays, pixels=pixels, pitch_nm=pitch_nm, bins=bins, nodes=nodes)
    film = CarbonFilm(pixels, pitch_nm, thickness_nm=thickness_nm, seed=seed)
    np.save(folder/"carbon.npy", film.positions_nm, allow_pickle=False)
    records = []
    for i, mode in enumerate(modes, 1):
        print(f"Carbon multislice {i}/{len(modes)} · {len(mode[5])} source positions", flush=True)
        results, row = propagate(film, mode, pixels, pitch_nm, settings)
        dest = folder/f"angular-{i}.npy"
        np.save(dest, np.stack(results), allow_pickle=False)
        records.append(dict(row, file=dest.name, sha256=digest(dest)))
    return dict(schema="temsim-ronchi-wave-v1", film=film.summary(), pupil=metrics,
                settings=[dict(vacuum=True), *settings], channels=records,
                positions_sha256=digest(folder/"carbon.npy"))


def channels(folder, wave, index):
    """Stream one exposure at a time, retaining the loss outside the represented band."""
    if not 0 <= index < len(wave["settings"]):
        raise ValueError("Missing exposure")
    for group in wave["channels"]:
        path = Path(folder)/group["file"]
        if digest(path) != group["sha256"]:
            raise ValueError("Angular probabilities changed")
        power = np.load(path, mmap_mode="r", allow_pickle=False)[index]
        yield group["energy_eV"], group["fraction"], power
