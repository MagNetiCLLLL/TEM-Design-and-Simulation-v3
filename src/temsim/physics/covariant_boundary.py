"""Lossless two-way scalar boundary operator with a longitudinal connection.

Solve (d/dz + i G)^2 f + Q f = 0. Q (m^-2) and G (m^-1) are Hermitian
matrices in a fixed transverse orthonormal basis. For electron charge -e,
G = e A_z/hbar; Q must include the transverse minimal-coupling terms too.
This is not a gun/source model: fields, absorbing components and physical
emission boundary data are owned by the caller, never inferred here.
"""
from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy.linalg import eigh, expm, solve, LinAlgWarning



@dataclass(frozen=True)
class CovariantBoundaryResult:
    boundary_amplitude: np.ndarray
    boundary_covariant_derivative_per_m: np.ndarray
    current_per_boundary_density_m_per_s: np.ndarray
    record: object


def _solve(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("error", LinAlgWarning)
        try:
            x = solve(a, b, check_finite=False)
        except (np.linalg.LinAlgError, LinAlgWarning) as error:
            raise ValueError("Unresolved covariant boundary solve; no channels were removed") from error
    scale = max(float(np.linalg.norm(a)*np.linalg.norm(x)+np.linalg.norm(b)), np.finfo(float).tiny)
    residual = float(np.linalg.norm(a@x-b)/scale)
    if not np.all(np.isfinite(x)) or not math.isfinite(residual) or residual > 1e-12:
        raise ValueError("Covariant boundary linear-solve residual exceeds 1e-12")
    return x


def _unitarity(blocks):
    rl, tr, tl, rr = blocks
    s = np.block([[rl, tr], [tl, rr]])
    residual = float(np.linalg.norm(s.conj().T@s-np.eye(len(s)), ord=np.inf))
    if not math.isfinite(residual) or residual > 1e-9:
        raise ValueError(f"Covariant slab lost current unitarity ({residual:.9g} > 1e-9); "
                         "refine the numerical representation")
    return residual


def _compose(first, second):
    """Redheffer composition in physical left-to-right order."""
    rl, tr, tl, rr = first
    bl, brt, blt, br = second
    eye = np.eye(len(rl))
    through = _solve(eye-rr@bl, tl)
    returning = _solve(eye-bl@rr, brt)
    return (rl+tr@bl@through, tr@returning,
            blt@through, br+blt@rr@returning)


def _slab(q, connection, width, kappa, cancelled, *, maximum_seed_log_growth=.5):
    """Short safe matrix exponential, then current-conserving doubling.

    A long transfer matrix containing exponentially growing evanescent waves
    is never constructed. Both propagation directions remain in the S matrix.
    Seed scaling bounds transient norm growth, not just rapid unitary phase.
    The optional smaller growth bound supports independent numerical checks;
    it does not change either the operator or the unitarity tolerance.
    """
    if (isinstance(maximum_seed_log_growth, bool)
            or not math.isfinite(maximum_seed_log_growth)
            or not 0 < maximum_seed_log_growth <= .5):
        raise ValueError("Seed log-growth bound must be finite and in (0, 0.5]")
    if cancelled():
        raise InterruptedError("Covariant boundary cancelled")
    n = len(q)
    eye = np.eye(n)
    # y=(f, Df/kappa), y = chart @ (u,v). G need not commute with Q.
    chart = np.block([[eye, eye], [1j*eye, -1j*eye]])
    inverse = .5*np.block([[eye, -1j*eye], [eye, 1j*eye]])
    generator = np.block([[-1j*connection, kappa*eye], [-q/kappa, -1j*connection]])
    generator = inverse@generator@chart
    # High-order exponential formulas may use signed numerical substeps.
    # Bound growth with |h|, while exp(A*h) retains its actual sign. Public
    # physical layer widths are still required to be positive below.
    size = float(np.linalg.norm(generator, ord=np.inf))*abs(width)
    if not math.isfinite(size):
        raise ValueError("Covariant slab is outside the finite numerical domain")
    # For Hermitian Q,G, H=(A+A*)/2 has eigenvalues +/- eigenvalues of
    # (kappa I-Q/kappa)/2. The -iG connection is skew-Hermitian and cannot
    # itself grow the norm. ||exp(+/- A h)||_2 <= exp(h ||H||_2), so a
    # log-growth bound of 0.5 keeps seed condition <= e, including transient
    # nonnormal growth. Using ||A||/0.25 instead needlessly doubles rapid
    # phase and amplifies roundoff. A separate ||A h||_inf <= 16 cap keeps
    # the exponential's phase argument moderate; no phase is removed.
    growth = .5*float(np.max(abs(eigh(kappa*eye-q/kappa,
                                     eigvals_only=True, check_finite=False))))
    scale = max(growth*abs(width)/maximum_seed_log_growth, size/16.)
    if not math.isfinite(scale):
        raise ValueError("Covariant slab is outside the finite numerical domain")
    doublings = max(0, math.ceil(math.log2(scale))) if scale else 0
    if doublings > 64:
        raise ValueError("Covariant slab exceeds the supported scattering-doubling range")
    transfer = expm(generator*(width/(2**doublings)))
    a, b = transfer[:n, :n], transfer[:n, n:]
    c, d = transfer[n:, :n], transfer[n:, n:]
    inv_d = _solve(d, eye)
    reflected = -_solve(d, c)
    blocks = (reflected, inv_d, a+b@reflected, b@inv_d)
    error = _unitarity(blocks)
    for _ in range(doublings):
        if cancelled():
            raise InterruptedError("Covariant boundary cancelled")
        blocks = _compose(blocks, blocks)
        error = max(error, _unitarity(blocks))
        if not np.any(blocks[1]) or not np.any(blocks[2]):
            raise ValueError("Coupled transmission underflow requires log-scaled channel transport")
    return blocks, {"scattering_doublings": doublings, "maximum_unitarity_residual": error,
        "seed_scaling": "hermitian-growth-and-phase-v1",
        "maximum_seed_log_growth": maximum_seed_log_growth,
        "seed_log_growth_bound": growth*abs(width)/(2**doublings),
        "seed_generator_norm": size/(2**doublings)}
