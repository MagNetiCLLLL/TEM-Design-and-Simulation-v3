"""Sample the installed gun's electric potential into coupled transverse modes.

Field preparation only: no particles are emitted and no gun-exit state/cache
is published. These matrices own the electrostatic contribution, not magnetic
deflectors/stigmators, the Wien magnetic field, bores, or apertures. A complete
gun operator must compose those operations before claiming a physical output.
The existing analytic radial-order-r^2 potential is not a curved-tip solution.
"""
from dataclasses import dataclass

import numpy as np

from temsim.physics.wave_execution import check_available_memory


@dataclass(frozen=True)
class ElectrostaticChannelLayers:
    q_m2: np.ndarray
    widths_m: np.ndarray
    exit_q_m2: np.ndarray
    record: object


def potential_matrix_v(potential_v, wave_shape, *, maximum_working_bytes=72*1024**3):
    """Non-circular Fourier-Galerkin matrix of an independently sampled field.

    Grids share a centred physical period. Flattened channels are ordered
    ky then kx; Fourier sign is exp(-i*k.x). At least 2x potential quadrature
    resolves distinct retained frequency differences. Converge it separately.
    """
    phi = np.asarray(potential_v)
    if (len(wave_shape) != 2 or any(type(n) is not int or n < 2 for n in wave_shape)
            or phi.ndim != 2 or np.iscomplexobj(phi) or not np.all(np.isfinite(phi))
            or any(m < 2*n for m, n in zip(phi.shape, wave_shape))):
        raise ValueError("Real potential quadrature must have at least twice the wave samples per axis")
    ny, nx = wave_shape
    required = 128*(ny*nx)**2+48*phi.size
    if type(maximum_working_bytes) is not int or maximum_working_bytes <= 0:
        raise ValueError("Potential matrix memory budget must be a positive integer")
    if required > maximum_working_bytes:
        raise MemoryError(f"Potential matrix needs approximately {required} bytes")
    check_available_memory(required)
    ky, kx = np.meshgrid(np.arange(ny)-ny//2, np.arange(nx)-nx//2, indexing="ij")
    ky, kx = ky.ravel(), kx.ravel()
    coefficients = np.fft.fft2(np.fft.ifftshift(phi), norm="forward")
    return coefficients[(ky[:, None]-ky[None, :]) % phi.shape[0],
                        (kx[:, None]-kx[None, :]) % phi.shape[1]]
