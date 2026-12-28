"""Double-precision rigid-probe STEM multislice using cached abTEM slice operators."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .si110 import _exit_patterns


def fp64_patterns(pupil, energy, potential, pitch_nm, offsets_nm, scan_indices, *, xp, checks):
    """Reuse the energy-specific bandlimited transmission and Fresnel operators.

    The full reciprocal grid stays in the same order as abTEM's CPU calculation.
    Compare three complete diffraction patterns per mode to its native multislice
    before allowing the scan to proceed. No weak source offsets are discarded.
    """
    import abtem
    from abtem.antialias import AntialiasAperture
    from abtem.multislice import FresnelPropagator

    n = len(pupil)
    wave = abtem.Waves(np.zeros((n, n), complex), energy=energy, sampling=pitch_nm*10.)
    transmission = AntialiasAperture().bandlimit(potential.transmission_function(energy))
    slices = potential.slice_thickness
    if len(slices) != 4 or len(set(slices)) != 1:
        raise ValueError("The cached Si [110] kernel requires four equal slices")
    propagation = FresnelPropagator().get_array(wave, slices[0])
    if (potential.array.dtype != np.float64 or transmission.array.dtype != np.complex128
            or propagation.dtype != np.complex128):
        raise ValueError("Require a double-precision abTEM potential and kernels")
    t = xp.asarray(transmission.array)
    f = xp.asarray(propagation)
    spectrum = xp.asarray(np.fft.ifftshift(pupil.T/np.linalg.norm(pupil)), dtype=xp.complex128)
    q = np.fft.fftfreq(n, pitch_nm)
    rows, cols = np.divmod(scan_indices, len(offsets_nm))

    def batch(indices):
        def ramp(axis):
            return xp.asarray(np.exp(-2j*np.pi*offsets_nm[axis[indices], None]*q))

        wavefront = xp.fft.ifft2(spectrum*ramp(cols)[:, :, None]*ramp(rows)[:, None, :])
        wavefront = xp.fft.fftshift(wavefront, axes=(-2, -1))
        for layer in t:
            wavefront = xp.fft.ifft2(f*xp.fft.fft2(layer*wavefront))
        fft = xp.fft.fftshift(xp.fft.fft2(wavefront), axes=(-2, -1))
        intensity = fft.real**2 + fft.imag**2
        return intensity if xp is np else xp.asnumpy(intensity)

    indices = np.unique([0, len(scan_indices)//2, len(scan_indices)-1])
    (reference, cutoff), = _exit_patterns(pupil, energy, potential, pitch_nm, offsets_nm,
                                          scan_indices=scan_indices[indices], dtype=np.complex128)
    validation = batch(indices)
    errors = np.abs(validation-reference.array).sum(axis=(1, 2))
    if reference.array.dtype != np.float64 or not np.isfinite(errors).all() or errors.max() > 1.e-10:
        raise ValueError(f"FP64 multislice disagrees with abTEM's CPU diffraction patterns: {errors}")
    checks.append(dict(energy_eV=energy, positions=len(scan_indices),
                       padded_indices=scan_indices[indices].tolist(), l1_errors=errors.tolist()))
    print(f"Full-pattern FP64 CPU check · maximum L1 error {errors.max():.3g}", flush=True)
    for start in range(0, len(scan_indices), 8):
        array = batch(slice(start, start+8))
        yield SimpleNamespace(array=array, shape=array.shape, fftshift=True,
                              angular_sampling=reference.angular_sampling), cutoff
