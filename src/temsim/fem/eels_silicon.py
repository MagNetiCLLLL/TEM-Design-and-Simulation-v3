"""CIF-based Si [110] elastic orders and stochastic plural low-loss scattering.

This is a projected, incoherent ray ensemble. The incident tilts index quantum
multislice diffraction probabilities. Each original trajectory has ONE exit
state, including zero, one or several energy losses. The projected interaction
does not describe interference among different launches or ELNES.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256

import numpy as np

from temsim.paths import BUNDLED_SI_CIF
from temsim.specimen.inelastic import _ionisation_mfp_at_energy_nm, _plasmon_mfp_at_energy_nm
from temsim.specimen.presets import load_specimen_preset


def loss_lengths(energy_ev):
    """Scale the measured 200 keV crystalline Si rates with the specimen model."""
    si = load_specimen_preset("si_110").inelastic
    if si is None or not np.isfinite(energy_ev) or not 30000 <= energy_ev < 301000:
        raise ValueError("Si EELS needs a valid high voltage and inelastic data")
    low = _plasmon_mfp_at_energy_nm(
        si.plasmon_mean_free_path_nm,
        si.reference_energy_kev,
        energy_ev / 1000.0,
        si.plasmon_energy_ev,
        si.collection_semiangle_mrad,
    )
    core_ref = 1.0 / (1.0 / si.total_mean_free_path_nm - 1.0 / si.plasmon_mean_free_path_nm)
    core = _ionisation_mfp_at_energy_nm(
        core_ref, si.reference_energy_kev, energy_ev / 1000.0, si.ionisation_energy_ev
    )
    return si, low, core


def _loss_draw(rng, n, si, energy, core):
    if core:
        # Aggregate Si-L edge. Smooth E^-3 tail between threshold and half
        # the beam energy. No claims about measured near-edge fine structure.
        a = si.ionisation_energy_ev
        return a / np.sqrt(1.0 - rng.random(n) * (1.0 - (2.0 * a / energy) ** 2))
    # Egerton 2009, Eq. 12 and Table 2. Normalize over the valence interval.
    x = np.linspace(1.12, si.ionisation_energy_ev, 16385)
    ep, width = si.plasmon_energy_ev, 3.2
    pdf = x * ep**2 * width / ((x * x - ep**2) ** 2 + (x * width) ** 2)
    cdf = np.r_[0.0, np.cumsum(pdf[1:] + pdf[:-1])]
    return np.interp(rng.random(n), cdf / cdf[-1], x)


def inelastic(energy_ev, slopes, thickness_nm, rng):
    """Per-event integrated dipole angular cross section and random azimuth."""
    energy = np.asarray(energy_ev, float)
    slopes = np.asarray(slopes, float)
    if (
        not np.isfinite(thickness_nm)
        or thickness_nm < 0
        or energy.ndim != 1
        or not len(energy)
        or slopes.shape != (len(energy), 2)
        or not np.isfinite(slopes).all()
        or not np.isfinite(energy).all()
        or np.any(energy <= 0)
    ):
        raise ValueError("Invalid Si exit ensemble")
    ref = float(energy.mean())
    si, low, core = loss_lengths(ref)
    path_nm = thickness_nm * np.sqrt(1.0 + np.sum(slopes**2, axis=1))
    loss = np.zeros_like(energy)
    kick = np.zeros_like(slopes)
    channels = {}
    for i, (name, length) in enumerate((("plasmon", low), ("ionisation", core))):
        count = rng.poisson(path_nm / length)
        channels[name] = count
        ids = np.repeat(np.arange(len(energy)), count)
        val = _loss_draw(rng, len(ids), si, ref, i)
        # Egerton table 2 gives 6.5 mrad at 100 keV for Si.
        # Scale the angular cutoff at constant transverse momentum transfer.
        limit = (
            si.collection_semiangle_mrad * 0.001
            if i
            else 0.0065 * np.sqrt(1.0e5 * (1.0e5 + 1022000.0) / (ref * (ref + 1022000.0)))
        )
        e = energy[ids]
        theta_e = val * (e + 511000.0) / (e * (e + 1022000.0))
        theta = theta_e * np.sqrt(np.expm1(rng.random(len(ids)) * np.log1p((limit / theta_e) ** 2)))
        phi = rng.uniform(-np.pi, np.pi, len(ids))
        np.add.at(kick, ids, theta[:, None] * np.column_stack((np.cos(phi), np.sin(phi))))
        np.add.at(loss, ids, val)
    if np.any(loss >= energy):
        raise ValueError("An inelastic interaction exhausted the incident energy")
    meta = dict(
        energy_ev=ref,
        plasmon_mfp_nm=low,
        ionisation_mfp_nm=core,
        plasmon_ev=si.plasmon_energy_ev,
        damping_ev=3.2,
        threshold_ev=si.ionisation_energy_ev,
        material_reference=si.reference,
        low_loss_reference="R. F. Egerton 2009, doi:10.1088/0034-4885/72/1/016502",
        zero=int(np.sum(loss == 0)),
        lost_energy=int(np.sum(loss > 0)),
        single_plasmon=int(np.sum((channels["plasmon"] == 1) & (channels["ionisation"] == 0))),
        plural_plasmon=int(np.sum(channels["plasmon"] > 1)),
        core=int(np.sum(channels["ionisation"] > 0)),
    )
    return dict(loss_ev=loss, kick=kick, **channels), meta


@lru_cache(maxsize=2)
def elastic_orders(energy_ev, repeats=26, grid=32, bins=17):
    """Tilt-dependent, periodic [110] multislice with projected Lobato Si planes."""
    import abtem
    from abtem.core.energy import energy2wavelength
    from ase.build import make_supercell
    from ase.io import read

    if repeats < 1 or grid < 24 or bins < 3:
        raise ValueError("Invalid Si sampling")
    crystal = read(BUNDLED_SI_CIF)
    if len(crystal) != 8 or set(crystal.get_chemical_symbols()) != {"Si"}:
        raise ValueError("Expected an eight-atom cubic silicon unit cell")
    axes = np.array([[0, 0, 1], [1, -1, 0], [1, 1, 0]])
    unit = make_supercell(crystal, axes)
    lengths = unit.cell.lengths()
    unit.positions[:] = unit.positions @ (axes / np.linalg.norm(axes, axis=1)[:, None]).T
    unit.set_cell(lengths)
    unit.positions[:, 2] += lengths[2] / 8.0
    unit.wrap()
    lengths[2] *= 0.5
    atoms = unit[unit.positions[:, 2] < lengths[2]]
    atoms.set_cell(lengths)
    if len(atoms) != 8:
        raise ValueError("Incorrect Si [110] periodic basis")
    with abtem.config.set({"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False}):
        potential = abtem.Potential(
            atoms,
            gpts=(grid, grid),
            slice_thickness=(lengths[2] / 2,) * 2,
            parametrization="lobato",
            projection="infinite",
            periodic=True,
            device="cpu",
        ).build(lazy=False)
        transmission = np.asarray(potential.transmission_function(energy_ev).array, np.complex128)
    wavelength = float(energy2wavelength(energy_ev))
    freq = np.fft.fftfreq(grid) * grid
    gx, gy = np.meshgrid(freq / lengths[0], freq / lengths[1], indexing="ij")
    shifts = np.stack((gx, gy), axis=-1) * wavelength
    theta = np.linspace(-0.036, 0.036, bins)
    u, v = np.meshgrid(theta, theta, indexing="ij")
    u, v = u.reshape(-1, 1, 1), v.reshape(-1, 1, 1)
    # Bloch phase factored out, transverse frequency is relative to the
    # incoming plane wave. Propagation within a half-period is unitary.
    propagator = np.exp(
        -1j * np.pi * lengths[2] / 2 * (wavelength * (gx * gx + gy * gy) + 2.0 * (u * gx + v * gy))
    )
    wave = np.ones_like(propagator)
    for _ in range(repeats):
        for plane in transmission:
            wave = np.fft.ifft2(np.fft.fft2(wave * plane) * propagator)
    weight = abs(np.fft.fft2(wave).reshape(bins * bins, -1) / grid**2) ** 2
    total = weight.sum(axis=1)
    if not np.allclose(total, 1.0, rtol=1.0e-5):
        raise ValueError("Nonconserving Si [110] static elastic scattering")
    cdf = np.cumsum(weight / total[:, None], axis=1)
    cdf[:, -1] = 1.0
    info = dict(
        thickness_nm=float(lengths[2] * repeats / 10.0),
        repeats=int(repeats),
        cif_sha256=sha256(BUNDLED_SI_CIF.read_bytes()).hexdigest(),
        normal="[110]",
        x="[001]",
        y="[1,-1,0]",
        abtem=abtem.__version__,
        potential="Periodic static Si, Lobato, two projected planes per repeat",
        sampling=[grid, grid],
        tilt_bins=bins,
        max_flux_error=float(max(abs(total - 1.0))),
        max_tilt_rad=float(theta[-1]),
        forward_on_axis=float(cdf[len(cdf) // 2, 0]),
    )
    return theta, shifts.reshape(-1, 2), cdf, info


def scatter(end, energy_ev, *, seed=91903, repeats=26):
    """One projected exit per arrival, preserving source order and current."""
    states = np.array(end, dtype=float, copy=True)
    energies = np.asarray(energy_ev, float)
    if (
        states.shape != (len(energies), 4)
        or not np.isfinite(states).all()
        or energies.ndim != 1
        or not np.isfinite(energies).all()
        or np.any(energies <= 0)
    ):
        raise ValueError("Expected finite sample states and kinetic energies")
    rng = np.random.default_rng(seed)
    theta, shifts, cdf, info = elastic_orders(float(energies.mean()), repeats)
    tilt = states[:, 2:]
    coord = (tilt - theta[0]) / (theta[1] - theta[0])
    # Randomized bilinear mixing gives the interpolated probabilities
    # without snapping the ray direction itself to the angular mesh.
    ix = np.floor(coord + rng.random(coord.shape)).astype(int).clip(0, len(theta) - 1)
    which = ix[:, 0] * len(theta) + ix[:, 1]
    r = rng.random(len(which))
    order = np.empty(len(which), np.int32)
    for j in np.unique(which):
        mask = which == j
        order[mask] = np.searchsorted(cdf[j], r[mask])
    events, model = inelastic(energies, tilt, info["thickness_nm"], rng)
    model.update(
        info,
        seed=seed,
        diffracted=int((order != 0).sum()),
        clipped_tilt_inputs=int((abs(tilt) > theta[-1]).any(axis=1).sum()),
        scope="Projected incoherent incident rays, static elastic orders, "
        "independent Poisson valence and aggregate Si-L losses.",
    )
    tilt += shifts[order] + events["kick"]
    return states, dict(order=order, **events), model
