"""Two-way stationary scalar wave propagation with transverse mode coupling.

Solve f''(z) + Q(z) f(z) = 0 for piecewise-constant Hermitian Q (m^-2).
The transverse basis is fixed and orthonormal. The left TOTAL complex field
is prescribed; the right half-space is outgoing/decaying. Normal derivatives
and currents are solved, not inferred from |f|^2 or a forward-only launch.

This is an internal boundary operator, not a tip emission law or a gun cache.
Electrostatic callers must enforce the nonrelativistic model's energy domain.
Magnetic covariant derivatives, absorbing bores, curved emitter boundaries,
and matching to the full column are not implicitly supplied by this kernel.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import eigh



@dataclass(frozen=True)
class CoupledBoundaryResult:
    boundary_amplitude: np.ndarray        # (layer boundaries, transverse modes)
    boundary_derivative_per_m: np.ndarray
    current_per_boundary_density_m_per_s: np.ndarray
    record: object


def _hermitian(matrix, name):
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be finite")
    scale = max(float(np.linalg.norm(matrix, ord=np.inf)), np.finfo(float).tiny)
    if np.linalg.norm(matrix-matrix.conj().T, ord=np.inf) > 1e-12*scale:
        raise ValueError(f"{name} must be Hermitian; absorption needs a separate operator")


def _slab(q, width, kappa):
    """Exact uniform-slab scattering in a common positive reference chart.

    f = u+v, f' = i*kappa*(u-v). kappa is a numerical coordinate scale,
    NOT a physical injection energy or a replacement medium.
    Only exp(-Im(k)*d) is formed, never exp(+Im(k)*d).
    """
    values, vectors = eigh(q, check_finite=False)
    k = np.sqrt(values.astype(complex))
    phase = k*width
    attenuation = abs(phase.imag)
    positive, negative = np.exp(1j*phase-attenuation), np.exp(-1j*phase-attenuation)
    cosine = (positive+negative)/2
    s = np.empty_like(k)
    small = abs(phase) < 1e-4
    s[small] = width*np.exp(-attenuation[small])*(1-phase[small]**2/6+phase[small]**4/120)
    np.divide(positive-negative, 2j*k, out=s, where=~small)
    denominator = cosine-.5j*(kappa+values/kappa)*s
    reflected = .5j*(values/kappa-kappa)*s/denominator
    log_transmitted = -attenuation-np.log(denominator)
    if np.any(log_transmitted.real < math.log(np.finfo(float).tiny)):
        raise ValueError("Coupled-channel transmission needs a log-scaled representation; no evanescent channel was clipped")
    transmitted = np.exp(log_transmitted)
    residual = max(float(abs(abs(reflected)**2+abs(transmitted)**2-1).max()),
                   float(abs(2*np.real(reflected.conj()*transmitted)).max()))
    if not math.isfinite(residual) or residual > 1e-10:
        raise ValueError("Uniform coupled slab did not preserve current")
    r = (vectors*reflected)@vectors.conj().T
    t = (vectors*transmitted)@vectors.conj().T
    return r, t, {"evanescent_channels": int(np.count_nonzero(values < 0)),
        "grazing_channels": int(np.count_nonzero(values == 0)),
        "minimum_log_transmission_magnitude": float(log_transmitted.real.min()),
        "slab_unitarity_residual": residual}
