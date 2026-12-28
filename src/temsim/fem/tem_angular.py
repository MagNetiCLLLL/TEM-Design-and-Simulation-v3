"""Two-dimensional coherent imaging transfer from the FEM angular ray map.

The local isoplanatic model represents object-referred ray displacement by
the gradient of a single wave aberration. A polar least-squares fit uses
both transverse components. Azimuths are sampled through a full turn
without imposing sixfold or threefold symmetry. The fit residual and a
disjoint angular check quantify the limitations of that representation.
"""
from __future__ import annotations

import numpy as np
from numba import njit


BRANCH = "normal-b-projection-v3"
HARMONICS = 12
DEGREE = 14


def angular_table(tracer, projection, specimen, radial):
    """Trace angular and object-position probes at fixed detector and energy."""
    cal = projection["calibration"]
    energy = specimen["energy_eV"]
    edge = radial["u_rad"][-1]
    owner = radial["first_stop"]
    stops = projection["geometry"]["stops"]
    if (cal["mode"] != "imaging" or cal.get("branch") != BRANCH
            or stops[owner]["key"] != "objective_aperture"):
        raise ValueError("The distributed corrector needs an imaging pupil limited by the objective")

    def trace(u, phi, sites):
        u, phi, site = np.meshgrid(u, phi, sites, indexing="ij")
        direction = u*np.exp(1j*phi)
        states = np.stack([site.real, site.imag, direction.real, direction.imag], axis=-1)
        result = tracer.trace(states.reshape(-1, 4), energy, canonical=True, keep=0)
        return (result.final_mm.reshape(u.shape+(2,)), result.stop_index.reshape(u.shape))

    # The measured opening lies upstream of both multipoles. Bracket its
    # edge on every azimuth and reject any further obstruction in the cone.
    phi = np.arange(36)*(2*np.pi/36)
    angles = np.linspace(0., edge, 33)
    _, stop = trace([edge-1.e-8, edge+1.e-8], phi, [0j])
    if np.any(stop[0] != -1) or np.any(stop[1] != owner):
        raise ValueError("The downstream pupil differs from the circular objective opening")
    xy, stop = trace(angles, phi, [0j])
    if np.any(stop != -1) or not np.all(np.isfinite(xy)):
        raise ValueError("The multipole relay clips a direction inside the objective pupil")
    # Additional directions halfway between fit azimuths include the
    # physical 30 mrad pencil whenever the selected aperture transmits it.
    offsets = phi+np.pi/len(phi)
    held = edge*np.arange(3, 32, 4)/32.
    if np.sin(.030) < edge:
        held = np.unique(np.r_[held, np.sin(.030)])
    check, stop = trace(held, offsets, [0j])
    if np.any(stop != -1) or not np.all(np.isfinite(check)):
        raise ValueError("A held-out multipole pencil did not reach the receiver")
    sites = np.array([0j, 1., -1., 1j, -1j])*specimen["illumination_radius_nm"]*1.e-6
    # A circular stop at finite distance can still be field dependent.
    # Bracket its edge at four off-axis positions, too. The outer test
    # rays must hit this stop rather than a downstream element.
    margin = 5.e-6
    _, outer = trace([edge-margin, edge+margin], phi, sites[1:])
    if np.any(outer[0] != -1) or np.any(outer[1] != owner):
        raise ValueError("The objective pupil changes across the illuminated patch")
    fine = projection.get("fine_sensor", False)
    directions = offsets[::3] if fine else phi[::3]
    field, stop = trace(np.array([.25, .5, .8, .95])*edge, directions, sites)
    if np.any(stop != -1) or not np.all(np.isfinite(field)):
        raise ValueError("Field points are vignetted inside the corrected pupil")
    extra = {}
    if fine:
        from temsim.fem.tem_field_camera import field_table
        extra = field_table(trace, cal, edge, sites, field, directions)
    field = (field[..., 0]+1j*field[..., 1])*np.exp(-1j*cal["rotation_rad"])
    departure = np.abs(field-field[..., :1]-cal["a"]*sites)
    bound = max(radial["edge_field_error_mm"], float(departure.max()))
    if not fine and bound > projection["geometry"]["pitch_um"]*.0005:
        raise ValueError("Image field dependence exceeds half a camera pixel")
    return dict(polar_u_rad=angles, polar_phi_rad=phi, polar_xy_mm=xy[..., 0, :],
                held_u_rad=held, held_phi_rad=offsets, held_xy_mm=check[..., 0, :],
                edge_field_error_mm=bound, field_error_mm=departure,
                tested_edge_margin_rad=margin, field_edge_stop_index=outer, **extra)


def gradient_fit(t, measured, *, harmonics=HARMONICS, degree=DEGREE):
    """Find H(t,φ) = Re Σ c[m,k] t^(m+2k) exp(i m φ), t = u/u_edge.

    H has units of nm. Its polar gradient (H_t, H_phi/t) approximates
    the measured radial and tangential shifts at the specimen. Sampling
    weights approximate equal-area quadrature in the pupil.
    """
    if (harmonics > degree or len(t) < degree+1 or measured.ndim != 2
            or measured.shape[1] <= 2*harmonics or len(t) != len(measured)
            or not np.isfinite(measured).all() or not np.isfinite(t).all()
            or t[0] != 0 or t[-1] != 1 or np.any(np.diff(t) <= 0)):
        raise ValueError("Insufficient or invalid angular rays for a two-dimensional pupil")
    # Real Fourier series with both signs combined at m > 0.
    dr = np.fft.rfft(measured.real, axis=1, norm="forward")
    dt = np.fft.rfft(measured.imag, axis=1, norm="forward")
    weight = np.sqrt(t)
    weight[-1] *= np.sqrt(.5)
    coeff = np.zeros((harmonics+1, degree//2+1), dtype=complex)
    for m in range(harmonics+1):
        k = np.arange(1 if m == 0 else 0, (degree-m)//2+1)
        n = m+2*k
        powers = t[:, None]**(n-1)*weight[:, None]
        matrix = np.vstack([n*powers, 1j*m*powers])
        target = np.r_[dr[:, m]*weight, dt[:, m]*weight]*(2. if m else 1.)
        fit, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        if rank != len(k):
            raise ValueError("Angular pupil gradient fit is rank deficient")
        coeff[m, k] = fit
    return coeff


def evaluate(coeff, t, phi):
    """Return the wave potential and its complex polar gradient."""
    phase = np.zeros((len(t), len(phi)))
    vector = np.zeros(phase.shape, complex)
    for m, row in enumerate(coeff):
        az = np.exp(1j*m*phi)[None, :]
        for k in np.flatnonzero(row):
            n = m+2*k
            term = row[k]*az*t[:, None]**(n-1)
            phase += t[:, None]*term.real
            vector += n*term.real - 1j*m*term.imag
    return phase, vector


def object_vectors(xy, phi, cal):
    """Resolve laboratory hits along and across the input ray azimuth."""
    return (xy[..., 0]+1j*xy[..., 1])*np.exp(-1j*(phi+cal["rotation_rad"]))*1.e6/cal["a"]


def wave_surface(radial, cal, wavelength_nm, underfocus_nm):
    """Fit the measured angular field and quantify its non-gradient part."""
    edge = radial["u_rad"][-1]
    t, phi = radial["polar_u_rad"]/edge, radial["polar_phi_rad"]
    if not np.allclose(phi, np.arange(len(phi))*2*np.pi/len(phi), atol=1.e-12, rtol=0.):
        raise ValueError("Fit azimuths must span a complete turn")
    outer = radial["field_edge_stop_index"]
    if (outer.shape != (2, len(phi), 4) or np.any(outer[0] != -1)
            or np.any(outer[1] != radial["first_stop"])):
        raise ValueError("The measured multipole pupil varies with field position")
    raw = object_vectors(radial["polar_xy_mm"], phi, cal)
    coeff = gradient_fit(t, raw)
    _, prediction = evaluate(coeff, t, phi)
    fit_error = abs(prediction-raw)
    off = radial["held_phi_rad"]
    held = object_vectors(radial["held_xy_mm"], off, cal)
    _, predicted = evaluate(coeff, radial["held_u_rad"]/edge, off)
    held_error = abs(predicted-held)
    if not np.isfinite(held_error).all():
        raise ValueError("Invalid independent angular check")
    # A conservative field has zero circulation around *each* closed
    # curve. Test concentric circles on the original rays, before fitting.
    # Opposite azimuths can cancel on a ring, so also keep the pointwise
    # residuals of the two-component fit and its independent predictions.
    circulation = 2.*np.pi*radial["polar_u_rad"]*np.mean(raw.imag, axis=1)
    # For exp(-i χ), displacement = dχ / (2π dq), q = u / λ.
    coeff[0, 1] -= .5*edge*underfocus_nm
    scale = 2.*np.pi*edge/wavelength_nm
    grid = np.linspace(0., 1., 129)
    surface, gradient = evaluate(coeff, grid, np.arange(180)*(2.*np.pi/180))
    max_shift = max(float(abs(gradient).max()), float(abs(raw-underfocus_nm*radial["polar_u_rad"][:, None]).max()))
    details = dict(angular_model="Scalar wave gradient from 2D laboratory ray hits",
                   azimuth_count=len(phi), radius_count=len(t), harmonic_order=HARMONICS,
                   polynomial_degree=DEGREE, held_pencils=held.size,
                   field_edge_bound_mrad=float(1000.*radial["tested_edge_margin_rad"]),
                   gradient_rms_nm=float(np.sqrt(np.mean(fit_error**2))),
                   gradient_max_nm=float(fit_error.max()),
                   held_rms_nm=float(np.sqrt(np.mean(held_error**2))),
                   held_max_nm=float(held_error.max()),
                   max_ring_phase_mismatch_rad=float(2.*np.pi*abs(circulation).max()/wavelength_nm),
                   max_tangential_nm=float(abs(raw.imag).max()),
                   max_shift_nm=max_shift, phase_edge_rad=float(abs(surface[-1]).max()*scale),
                   cs_mm=float(4.*coeff[0, 2].real/edge**3*1.e-6))
    return coeff*scale, details


@njit(nogil=True, cache=True)
def pupil_kernel(axis, coeff):
    """Evaluate the regular two-dimensional polynomial inside one circular pupil."""
    n = len(axis)
    result = np.zeros((n, n), dtype=np.complex64)
    for j in range(n):
        for i in range(n):
            z = complex(axis[i], axis[j])
            s = z.real**2+z.imag**2
            if s > 1.:
                continue
            value = 0j
            for m in range(len(coeff)-1, -1, -1):
                term = 0j
                for k in range(coeff.shape[1]-1, -1, -1):
                    term = term*s+coeff[m, k]
                value = z*value+term
            result[j, i] = np.exp(-1j*value.real)
    return result
