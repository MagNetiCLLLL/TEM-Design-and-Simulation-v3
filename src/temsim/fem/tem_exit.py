"""Coherent, finite, parallel illumination of a static Si [110] slab."""
from __future__ import annotations

import hashlib

import numpy as np

from temsim.paths import BUNDLED_SI_CIF


def silicon_110_unit(length_A):
    """Orient the unstrained CIF as X=[001], Y=[1,-1,0], beam Z=[110]."""
    from ase.build import make_supercell
    from ase.io import read

    crystal = read(BUNDLED_SI_CIF)
    if len(crystal) != 8 or set(crystal.get_chemical_symbols()) != {"Si"} or not np.allclose(
            crystal.cell, np.eye(3) * crystal.cell[0, 0]):
        raise ValueError("Expected a conventional cubic 8-atom Si CIF")
    transform = np.array([[0, 0, 1], [1, -1, 0], [1, 1, 0]])
    unit = make_supercell(crystal, transform)
    basis = transform / np.linalg.norm(transform, axis=1)[:, None]
    a, b, c = unit.cell.lengths()
    unit.set_cell([a, b, c])
    unit.positions[:] = unit.positions @ basis.T
    unit.wrap()
    nx, ny = np.ceil(length_A / (2 * np.array([a, b]))).astype(int)
    atoms = unit * (2 * nx, 2 * ny, 1)
    # Put the central dumbbell at x = +/-a/8 and the four planes at slice centres.
    atoms.positions[:] += [length_A / 2 - a / 8 - nx * a, length_A / 2 - ny * b, c / 8]
    xy = atoms.positions[:, :2]
    atoms = atoms[np.all((xy > 3.) & (xy < length_A - 3.), axis=1)]
    atoms.set_cell([length_A, length_A, c])
    atoms.pbc = False
    near = atoms.positions[:, :2] - length_A / 2
    pair = near[np.linalg.norm(near, axis=1) < a / 4]
    if (len(pair) != 4 or not np.allclose(pair[:, 1], 0.)
            or not np.allclose(np.sort(pair[:, 0]), np.array([-1, -1, 1, 1]) * a / 8)):
        raise ValueError("Projected [110] central pair not found")
    return atoms, a / 8


def _illumination(pixels, pitch_nm):
    """Constant phase, flat central amplitude and a raised cosine edge before the boundary."""
    x = (np.arange(pixels) - pixels // 2) * pitch_nm
    r = np.hypot(x[:, None], x[None, :])
    # The common Si builder leaves a 3 Å vacuum rim. Keep the illumination
    # inside the crystal and leave additional space for scattered waves.
    edge = pixels * pitch_nm / 2. - max(.6, .12 * pixels * pitch_nm)
    flat = .75 * edge
    taper = np.clip((r - flat) / (edge - flat), 0., 1.)
    amplitude = .5 + .5 * np.cos(np.pi * taper)
    area_nm2 = float(np.sum(amplitude**2) * pitch_nm**2)
    return amplitude / np.sqrt(area_nm2) * pitch_nm, flat, edge, area_nm2


def si110_exit(energy_ev, *, pixels=1024, pitch_nm=.008, cells=16, vacuum=False):
    """Return a complex [y,x] wave centred at [n//2,n//2] and its incident-flux ledger.

    A repeat is a/√2 along [110], with two alternating Si planes. Reuse
    their static potential without incoherent averaging between repeats.
    Vacuum propagates over the same distance with an empty potential.
    """
    if (not isinstance(pixels, (int, np.integer)) or pixels % 2 or not 128 <= pixels <= 4096
            or not isinstance(cells, (int, np.integer)) or not 1 <= cells <= 256
            or not np.isfinite([energy_ev, pitch_nm]).all() or energy_ev <= 0
            or not 0 < pitch_nm <= .02 or pixels * pitch_nm < 2.):
        raise ValueError("Use positive energy, 1–256 Si repeats and an even 128–4096 grid "
                         "at least 2 nm wide sampled at 0.02 nm or finer")
    import abtem

    pixels, cells, energy_ev, pitch_nm = int(pixels), int(cells), float(energy_ev), float(pitch_nm)
    incident, flat, edge, area_nm2 = _illumination(pixels, pitch_nm)
    atoms, half_A = silicon_110_unit(10. * pixels * pitch_nm)
    period_A = float(atoms.cell[2, 2] / 2.)
    atoms = atoms[atoms.positions[:, 2] < period_A]
    atoms.cell[2, 2] = period_A
    with abtem.config.set({"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False}):
        wave = abtem.Waves(np.ascontiguousarray(incident.T, dtype=np.complex64),
                           energy=energy_ev, sampling=pitch_nm * 10.)
        potential = abtem.Potential(
            atoms, gpts=(pixels, pixels), slice_thickness=(period_A / 2.,) * 2,
            parametrization="lobato", projection="infinite", periodic=False, device="cpu"
        ).build(lazy=False)
        if vacuum:
            potential.array.fill(0.)
        for _ in range(cells):
            wave = wave.multislice(potential)
        cutoff = min(a * k * .5 for a, k in zip(wave.angular_sampling, wave.antialias_cutoff_gpts))
        exit_wave = np.ascontiguousarray(wave.array.T, dtype=np.complex128)
    transmitted = float(np.vdot(exit_wave, exit_wave).real)
    if (exit_wave.shape != (pixels, pixels) or not np.isfinite(transmitted)
            or not 0.95 <= transmitted <= 1.00005):
        raise ValueError("Invalid Si exit flux. Check the potential, thickness and wave sampling.")
    # abTEM uses single precision. Only remove positive roundoff.
    if transmitted > 1.:
        exit_wave /= np.sqrt(transmitted)
    info = dict(
        energy_eV=energy_ev, pixels=pixels, pitch_nm=pitch_nm, cells=cells, vacuum=bool(vacuum),
        beam="[110]", axis_x="[001]", axis_y="[1,-1,0]", wavelength_nm=float(wave.wavelength / 10.),
        thickness_nm=cells * period_A / 10., lattice_nm=float(8. * half_A / 10.),
        period_nm=period_A / 10., column_separation_nm=float(2. * half_A / 10.),
        slices=2 * cells, abtem=abtem.__version__, cutoff_mrad=float(cutoff),
        illumination="Parallel, coherent, constant phase with raised-cosine edge",
        flat_radius_nm=flat, illumination_radius_nm=edge, effective_area_nm2=area_nm2,
        incident_fraction=1., transmitted_fraction=min(transmitted, 1.),
        positive_roundoff=max(transmitted - 1., 0.),
        cif_sha256=hashlib.sha256(BUNDLED_SI_CIF.read_bytes()).hexdigest(),
        potential="Empty" if vacuum else "Static Si, Lobato, infinite projection by atomic plane",
    )
    return exit_wave, info
