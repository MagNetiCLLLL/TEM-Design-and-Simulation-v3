"""Angular intensities at the current FEM column specimen exit, before the receiver."""
from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np

from .amorphous import CarbonFilm
from .diffraction import wavelength_nm
from .ronchigram import diffraction, digest, incident, quadrature


SCHEMA = "temsim-fem-column-specimen-v1"
SPECIMENS = ("vacuum", "amorphous_carbon")


def scan_position(scan_nm):
    xy = np.asarray(scan_nm, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Expected a finite specimen scan X and Y in nm")
    return xy


def _intensity(mode, pixels, pitch_nm, film, *, scan_nm=(0., 0.), observe=None):
    energy, _, iy, ix, amplitude, offsets, weights = mode
    power = np.zeros((pixels, pixels))
    position = scan_position(scan_nm)
    shifted = offsets + position
    if np.max(np.abs(shifted)) >= .5*pixels*pitch_nm:
        raise ValueError("Scan position lies outside the simulated specimen window")
    if film is None and observe is None:
        # Free propagation and shifts multiply each angular amplitude by a phase.
        power[iy, ix] = abs(amplitude)**2
        return power, None

    if film is not None:
        freq = np.hypot(ix-pixels//2, iy-pixels//2).max()/(pixels*pitch_nm)
        sine = wavelength_nm(energy)*freq
        start, _ = film.antialias_mrad(energy)
        if sine >= 1. or 1000.*np.arcsin(sine) >= start:
            raise ValueError("The specimen sampling clips the incident pupil. Reduce the wave pitch.")
    edge = max(2, pixels//32)
    border = 0.
    for xy, weight in zip(shifted, weights, strict=True):
        wave = incident(pixels, pitch_nm, mode, shift=xy)
        border += weight*(1.-np.sum(abs(wave[edge:-edge, edge:-edge])**2))
        # Interference is coherent within one source position and energy.
        exit_wave = film.propagate(wave, energy) if film is not None else wave
        power += weight*diffraction(exit_wave)
        if observe is not None:
            observe(exit_wave, weight)
    if border > .005:
        raise ValueError("More than 0.5% of incident flux on the specimen grid boundary. Enlarge the wave window.")
    return power, float(border)


def _save(folder, name, array):
    path = folder/name
    with path.open("xb") as stream:
        np.save(stream, array, allow_pickle=False)
    return digest(path)


def prepare(folder, rays, *, specimen, thickness_nm=4., seed=731,
            pixels=512, pitch_nm=.012, bins=5, nodes=8, refine_on_gain=False,
            scan_nm=(0., 0.), mode_observer=None):
    """Compute one angular distribution for the specimen currently in the beam.

    The folder belongs to the current incident beam. The supplied rays are all
    positive-weight arrivals at the physical object plane. The projector, screen
    position and dose are intentionally absent from this calculation. A
    consumer may receive the complex exit waves before angular averaging.
    """
    folder = Path(folder)
    if specimen not in SPECIMENS:
        raise ValueError("Unknown FEM column specimen")
    if specimen == "amorphous_carbon" and (
            not isinstance(seed, Integral) or seed < 0 or not np.isfinite(thickness_nm) or thickness_nm <= 0.):
        raise ValueError("Need a positive film thickness and nonnegative seed")
    if type(pixels) is not int or pixels % 2:
        raise ValueError("The column wave grid needs an even pixel count")
    print("Reconstructing the current specimen pupil", flush=True)
    modes, pupil = quadrature(rays, pixels=pixels, pitch_nm=pitch_nm, bins=bins, nodes=nodes)
    film = positions = None
    if specimen == "amorphous_carbon":
        film = CarbonFilm(pixels, pitch_nm, thickness_nm=thickness_nm, seed=seed)
    position = scan_position(scan_nm)
    groups, spectra = [], []
    for i, mode in enumerate(modes):
        if film is not None:
            print(f"Propagating through carbon film, energy group {i+1}/{len(modes)}", flush=True)
        kwargs = {"scan_nm": position} if position.any() else {}
        if mode_observer is not None:
            kwargs["observe"] = mode_observer(i, mode[0], pixels, pitch_nm)
        power, edge = _intensity(mode, pixels, pitch_nm, film, **kwargs)
        mass = float(power.sum())
        if film is not None and refine_on_gain and np.isfinite(mass) and mass > 1.+1.e-9:
            # Filtering a discretized transmission function can give a small local gain.
            # Retry the whole exposure once with identical atoms, aperture and field of
            # view. Never normalize the exit wave, or mix grids between energy groups.
            print("Resolving specimen exit flux on a finer wave grid", flush=True)
            refined = prepare(folder, rays, specimen=specimen, thickness_nm=thickness_nm, seed=seed,
                              pixels=2*pixels, pitch_nm=.5*pitch_nm, bins=bins, nodes=nodes,
                              scan_nm=position, mode_observer=mode_observer)
            if refined["film"]["positions_sha256"] != film.summary()["positions_sha256"]:
                raise ValueError("Wave sampling changed the carbon volume")
            refined["sampling_retry"] = dict(pixels=pixels, pitch_nm=pitch_nm, group=i, exit_flux=mass)
            return refined
        if not 0. < mass <= 1.+1.e-9 or (film is None and abs(1.-mass) > 1.e-9):
            raise ValueError("Invalid specimen exit flux")
        name = f"angular-{i}.npy"
        groups.append(dict(energy_eV=float(mode[0]), fraction=float(mode[1]), nodes=len(mode[5]),
                           transmitted=mass, edge_fraction=edge, file=name))
        spectra.append(power)
    if film is not None:
        positions = _save(folder, "carbon.npy", film.positions_nm)
    for row, power in zip(groups, spectra, strict=True):
        row["sha256"] = _save(folder, row["file"], power)
    return dict(schema=SCHEMA, specimen=specimen, thickness_nm=film.thickness_nm if film else 0.,
                seed=film.seed if film else None, film=film.summary() if film else None,
                positions_sha256=positions, sample_pA=pupil["sample_pA"], pupil=pupil,
                pitch_nm=pitch_nm, pixels=pixels, groups=groups, scan_nm=position.tolist())


def channels(folder, s):
    """Stream the verified, unrenormalized angular masses, including bandwidth loss."""
    folder = Path(folder)
    film, pupil = s["film"], s["pupil"]
    if (s["schema"] != SCHEMA or s["specimen"] not in SPECIMENS
            or s["sample_pA"] != pupil["sample_pA"] or s["sample_pA"] <= 0.
            or s["pixels"] != pupil["pixels"] or s["pitch_nm"] != pupil["pitch_nm"]
            or len(s["groups"]) != pupil["modes"]):
        raise ValueError("Inconsistent FEM column wave metadata")
    if s["specimen"] == "amorphous_carbon":
        if (not film or any(s[k] != film[k] for k in ("seed", "thickness_nm", "pixels", "pitch_nm"))
                or digest(folder/"carbon.npy") != s["positions_sha256"]):
            raise ValueError("The inserted carbon film changed")
    elif film or s["positions_sha256"] is not None or s["seed"] is not None or s["thickness_nm"] != 0.:
        raise ValueError("A retracted specimen must use the vacuum pupil")
    for i, (row, mode) in enumerate(zip(s["groups"], pupil["mode_diagnostics"], strict=True)):
        path = folder/f"angular-{i}.npy"
        if (row["file"] != path.name or digest(path) != row["sha256"]
                or row["energy_eV"] != mode["energy_eV"]
                or not np.isclose(row["fraction"]*s["sample_pA"], mode["current_uA"]*1.e6,
                                  rtol=1.e-10, atol=0.)):
            raise ValueError("The angular distribution or incident energy weights changed")
        power = np.load(path, allow_pickle=False)
        if (power.shape != (s["pixels"], s["pixels"]) or power.dtype.kind != "f"
                or not np.isclose(power.sum(), row["transmitted"], rtol=1.e-12, atol=0.)):
            raise ValueError("Invalid angular grid or flux")
        yield row["energy_eV"], row["fraction"], power
