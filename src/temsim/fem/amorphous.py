"""Seeded three-dimensional carbon foil for elastic Ronchigram calculations.

A single disordered volume spans the beam path. The exclusion distance is
a packing assumption, not a fitted carbon bond model. The density follows
the low-density example in https://doi.org/10.1016/S0304-3991(01)00069-9.
"""

from functools import cached_property
import hashlib
from math import ceil
from numbers import Integral

import numpy as np
from scipy import fft
from scipy.constants import Avogadro
from scipy.spatial import cKDTree


_MASS_G_MOL = 12.011
_MIN_SEPARATION_NM = .13
# Keep the abTEM passband explicit across energy groups and machines.
_ABTEM = {"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False,
          "precision": "float64", "antialias.cutoff": .6666666, "antialias.taper": .01}


def _positions(count, width, thickness, seed):
    """Random hard-core packing, periodic in x and y only."""
    rng = np.random.default_rng(seed)
    # An extended z period leaves the entrance and exit surfaces uncoupled.
    box = (width, width, 2*thickness + _MIN_SEPARATION_NM)
    positions = np.empty((count, 3))
    retained = 0
    for _ in range(64):
        trial = rng.random((count-retained, 3)) * (width, width, thickness)
        if retained:
            tree = cKDTree(positions[:retained], boxsize=box)
            distances, _ = tree.query(trial, distance_upper_bound=_MIN_SEPARATION_NM)
            trial = trial[np.isinf(distances)]
        # Keep the earlier proposal of each close pair in this random batch.
        pairs = cKDTree(trial, boxsize=box).query_pairs(_MIN_SEPARATION_NM, output_type="ndarray")
        keep = np.ones(len(trial), dtype=bool)
        keep[pairs[:, 1]] = False
        n = int(keep.sum())
        positions[retained:retained+n] = trial[keep]
        retained += n
        if retained == count:
            positions.setflags(write=False)
            return positions
    raise ValueError("Carbon density too high for the assumed minimum separation")


class CarbonFilm:
    """Independent carbon atoms with fixed coordinates and energy-specific transmission.

    Positions are x, y, z in nm from the box corner, with z=0 on the entrance
    surface. Input/output arrays use a centred real-space [y, x] grid.
    Reuse a film for different energies and defocus values. Consecutive waves
    of one energy share the same transmission and propagation operators.
    """

    def __init__(self, pixels, pitch_nm, *, thickness_nm=4., seed=731, density_g_cm3=2.):
        if (not isinstance(pixels, Integral) or pixels < 32 or pixels % 2
                or not isinstance(seed, Integral) or seed < 0
                or not np.isfinite([pitch_nm, thickness_nm, density_g_cm3]).all()
                or min(pitch_nm, thickness_nm, density_g_cm3) <= 0.):
            raise ValueError("Check carbon film grid, seed, density and thickness")
        self.pixels, self.seed = int(pixels), int(seed)
        self.pitch_nm, self.thickness_nm = float(pitch_nm), float(thickness_nm)
        self.width_nm = self.pixels*self.pitch_nm
        self.density_g_cm3 = float(density_g_cm3)
        self.slice_count = ceil(self.thickness_nm/.5)
        self._volume_cm3 = self.width_nm**2*self.thickness_nm*1.e-21
        count = round(self.density_g_cm3*self._volume_cm3*Avogadro/_MASS_G_MOL)
        if count < 2 or self.width_nm < _MIN_SEPARATION_NM:
            raise ValueError("Carbon film is too small to represent disorder")
        self.positions_nm = _positions(count, self.width_nm, self.thickness_nm, self.seed)
        self._energy = self._kernels = None

    @cached_property
    def _potential(self):
        import abtem
        from ase import Atoms

        atoms = Atoms(numbers=np.full(len(self.positions_nm), 6), positions=self.positions_nm*10.,
                      cell=np.array([self.width_nm, self.width_nm, self.thickness_nm])*10.,
                      pbc=(True, True, False))
        dz = self.thickness_nm*10./self.slice_count
        with abtem.config.set(_ABTEM):
            potential = abtem.Potential(
                atoms, gpts=(self.pixels, self.pixels), slice_thickness=(dz,)*self.slice_count,
                parametrization="lobato", projection="infinite", periodic=False, device="cpu"
            ).build(lazy=False)
        if potential.array.dtype != np.float64 or not np.isfinite(potential.array).all():
            raise ValueError("Invalid double-precision carbon slice potential")
        return potential

    @property
    def _band(self):
        upper = .5*_ABTEM["antialias.cutoff"]/self.pitch_nm
        return upper - _ABTEM["antialias.taper"]/self.pitch_nm, upper

    def antialias_mrad(self, energy_eV):
        """Onset and hard edge of the elastic multislice taper at this energy."""
        from abtem.core.energy import energy2wavelength
        wavelength_nm = .1*energy2wavelength(float(energy_eV))
        return tuple(float(1.e3*np.arcsin(q*wavelength_nm)) for q in self._band)

    def _operators(self, energy):
        import abtem
        from abtem.antialias import AntialiasAperture
        from abtem.multislice import FresnelPropagator

        if self._energy != energy:
            self._energy = self._kernels = None
            potential = self._potential
            shape = (self.pixels, self.pixels)
            with abtem.config.set(_ABTEM):
                waves = abtem.Waves(np.zeros(shape, complex), energy=energy, sampling=10.*self.pitch_nm)
                free = FresnelPropagator().get_array(waves, potential.slice_thickness[0])
                mask = AntialiasAperture()
                # abTEM stores [x, y]. Work one slice at a time to bound FFT memory.
                transmission = np.empty((self.slice_count, *shape), dtype=np.complex128)
                for i, layer in enumerate(potential.generate_slices()):
                    t = mask.bandlimit(layer.transmission_function(energy), in_place=True)
                    transmission[i] = t.array[0].T
            self._kernels = (transmission, free.T.copy())
            self._energy = energy
        return self._kernels

    def propagate(self, wave, energy_eV, *, vacuum=False):
        """Propagate an incident wave to the exit plane without flux normalization.

        The vacuum control is a unitary free-space Fresnel step with no
        aperture. For carbon the finite-grid abTEM antialias losses are
        retained, so the caller can budget the missing angular bandwidth.
        """
        wave = np.array(wave, dtype=np.complex128, copy=True, order="C")
        if (wave.shape != (self.pixels, self.pixels) or not np.isfinite(wave).all()
                or not np.isfinite(energy_eV) or energy_eV <= 0.):
            raise ValueError("Expected a finite [y,x] entrance wave and positive energy in eV")
        if vacuum:
            from abtem.core.energy import energy2wavelength
            q = fft.fftfreq(self.pixels, self.pitch_nm)
            phase = np.exp(-1j*np.pi*.1*energy2wavelength(float(energy_eV))*self.thickness_nm*q*q)
            spectrum = fft.fft2(wave, overwrite_x=True, workers=2)
            spectrum *= phase[:, None]
            spectrum *= phase[None, :]
            return fft.ifft2(spectrum, overwrite_x=True, workers=2)

        transmission, propagator = self._operators(float(energy_eV))
        for layer in transmission:
            wave *= layer
            wave = fft.fft2(wave, overwrite_x=True, workers=2)
            wave *= propagator
            wave = fft.ifft2(wave, overwrite_x=True, workers=2)
        return wave

    def summary(self):
        """Geometry, sampling, and a projected translational-order diagnostic."""
        p, w = self.positions_nm, self.width_nm
        tree = cKDTree(p, boxsize=(w, w, 2*self.thickness_nm + _MIN_SEPARATION_NM))
        nearest = tree.query(p, k=2)[0][:, 1]
        # A resolved reciprocal-lattice spot from a repeated identical motif
        # has coherent amplitude near unity. Ignore DC and grid-scale bins.
        bins = 256
        hist = np.histogram2d(p[:, 0], p[:, 1], bins, range=((0., w), (0., w)))[0]
        fq = fft.fftfreq(bins, w/bins)
        radial = np.hypot(fq[:, None], fq[None, :])
        selected = (radial > 0.) & (radial <= min(12., bins/(3*w)))
        order = float(np.max(abs(fft.fft2(hist))[selected], initial=0.)/len(p))
        return dict(material="amorphous carbon", atomic_number=6, seed=self.seed,
                    atom_count=len(p), width_nm=w, thickness_nm=self.thickness_nm,
                    pixels=self.pixels, pitch_nm=self.pitch_nm, slice_count=self.slice_count,
                    density_g_cm3=self.density_g_cm3,
                    actual_density_g_cm3=len(p)*_MASS_G_MOL/(Avogadro*self._volume_cm3),
                    positions_sha256=hashlib.sha256(p.astype("<f8", copy=False).tobytes()).hexdigest(),
                    exclusion_nm=_MIN_SEPARATION_NM, min_separation_nm=float(nearest.min()),
                    mean_nearest_nm=float(nearest.mean()), max_projected_fourier_fraction=order,
                    order_limit_nm_inv=float(radial[selected].max(initial=0.)),
                    antialias_start_nm_inv=self._band[0], antialias_cutoff_nm_inv=self._band[1],
                    scope="One disordered 3D volume, hard-core packing, no bond relaxation. "
                          "Lobato independent atoms, elastic multislice, periodic transverse FFT. "
                          "Static nuclei, no inelastic scattering. Vacuum uses unrestricted Fresnel propagation.")
