"""Fine image sensor and first-order field dependence of the coherent transfer.

For object position x and normalized incident momentum t, measured object-
referred hits are y = M(t) x + d(t). In the phase h(t).y - W(t), stationary
phase requires Dh = M^(-T) and grad W = M^(-1) d. Fit both derivatives,
check on independent pencils, then transport the coherent angular amplitude
with the change-of-variables Jacobian. All coordinates below are normalized
to the signed nominal imaging scale and the objective pupil radius.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from numba import njit
from scipy import fft, ndimage

from temsim.fem.tem_angular import BRANCH, evaluate, gradient_fit, object_vectors


FINE_UM = 2.5
STANDARD_UM = 28.


def sensor(tracer, projection, pitch_um=None):
    """Replace only the sensitive square at the calibrated recording plane."""
    cal = projection["calibration"]
    supported = (cal.get("branch") == BRANCH and cal["mode"] == "imaging"
                 and cal["target"] == 100000. and cal["detector"] == "camera")
    if pitch_um is None:
        pitch_um = FINE_UM if supported else STANDARD_UM
    if pitch_um == STANDARD_UM:
        return
    if pitch_um != FINE_UM or not supported:
        raise ValueError("The fine sensor requires 100,000x Normal B distributed imaging")
    g = tracer.geometry
    if g.pixels != 2048 or g.summary() != projection["geometry"]:
        raise ValueError("Fine sensor swap requires the calibrated camera housing")
    tracer.geometry = replace(g, outer_mm=g.pixels*pitch_um/2000.)
    projection.update(geometry=tracer.geometry.summary(), fine_sensor=True)


def field_table(trace, cal, edge, sites, check, offsets):
    """Central differences on the pupil and extra off-axis validation data."""
    phi = np.arange(24)*(2.*np.pi/24.)
    u = np.linspace(0., edge-5.e-6, 13)
    xy, stop = trace(u, phi, sites[1:])
    if np.any(stop != -1) or not np.isfinite(xy).all():
        raise ValueError("The fine sensor cannot represent this vignetted field")
    lab = xy[..., 0]+1j*xy[..., 1]
    y = lab*np.exp(-1j*cal["rotation_rad"])/cal["a"]
    step = sites[1].real
    diff = np.stack((y[..., 0]-y[..., 1], y[..., 2]-y[..., 3]), axis=-1)/(2.*step)
    matrix = np.stack((diff.real, diff.imag), axis=-2)
    return dict(field_u_rad=u, field_phi_rad=phi, field_jacobian=matrix,
                field_test_phi_rad=offsets, field_test_xy_mm=check, field_site_mm=sites)


def _derivative(coeff, t, phi):
    """Cartesian derivatives of a real polynomial on a polar grid."""
    vector = evaluate(coeff, t, phi)[1]*np.exp(1j*phi)
    return np.stack((vector.real, vector.imag), axis=-1)


def _jacobian(h, t, phi):
    return np.eye(2)+np.stack([_derivative(row, t, phi) for row in h], axis=-2)


def _complex(xy):
    return xy[..., 0]+1j*xy[..., 1]


def _xy(z):
    return np.stack((z.real, z.imag), axis=-1)


def _matvec(matrix, vectors):
    return np.einsum("...ij,...j->...i", matrix, vectors)


def fit_field(table, cal, wavelength_nm, underfocus_nm):
    """Return distortion terms, corrected wave phase and independent errors."""
    edge = table["u_rad"][-1]
    u, phi = table["field_u_rad"], table["field_phi_rad"]
    if (np.any(np.linalg.det(table["field_jacobian"]) <= 0.)
            or not np.allclose(phi, np.arange(len(phi))*2.*np.pi/len(phi), rtol=0., atol=1.e-12)):
        raise ValueError("Invalid local magnification or azimuths")
    # Fit g on the grid t' = u / u_max. Rescale h(t) = t + (u_max/edge)
    # g(t edge/u_max), including the small gap between the grids.
    derivative = np.linalg.inv(table["field_jacobian"]).swapaxes(-1, -2)-np.eye(2)
    h = []
    for j in range(2):
        polar = _complex(derivative[..., j, :])*np.exp(-1j*phi)
        coeff = gradient_fit(u/u[-1], polar, harmonics=9, degree=10)
        m, k = np.indices(coeff.shape)
        coeff *= (edge/u[-1])**(m+2*k-1)
        h.append(coeff)
    h = np.array(h)

    # Off-axis test positions and angles are disjoint from the fit grid.
    test_phi = table["field_test_phi_rad"]
    test_j = _jacobian(h, np.array([.25, .5, .8, .95]), test_phi)
    sites = table["field_site_mm"]
    pred = np.einsum("...ij,sj->...si", np.linalg.inv(test_j.swapaxes(-1, -2)), _xy(sites))
    actual = _complex(table["field_test_xy_mm"])*np.exp(-1j*cal["rotation_rad"])/cal["a"]
    local = abs(actual-actual[..., :1]-_complex(pred))*1.e6
    if not np.isfinite(local).all() or local.max() >= .5e3*FINE_UM/abs(cal["a"]):
        raise ValueError(f"Fine field model misses a validation site by {local.max():.5g} nm")

    def rays(prefix):
        phi = table[prefix+"_phi_rad"]
        t = table[prefix+"_u_rad"]/edge
        mat = _jacobian(h, t, phi)
        shift = object_vectors(table[prefix+"_xy_mm"], phi, cal)*np.exp(1j*phi)
        return t, phi, mat, _xy(shift)

    t, phi, mat, shift = rays("polar")
    grad = _matvec(mat.swapaxes(-1, -2), shift)
    potential = gradient_fit(t, _complex(grad)*np.exp(-1j*phi))

    def error(t, phi, jac, shift):
        model = _matvec(np.linalg.inv(jac.swapaxes(-1, -2)), _derivative(potential, t, phi))
        return np.linalg.norm(model-shift, axis=-1)

    fit_error = error(t, phi, mat, shift)
    held = error(*rays("held"))
    worst = max(float(fit_error.max()), float(held.max()))
    if (not np.isfinite(held).all() or not np.isfinite(fit_error).all()
            or worst+local.max() >= .5e3*FINE_UM/abs(cal["a"])):
        raise ValueError("Combined wave and field error exceeds half a fine pixel")
    potential[0, 1] -= .5*edge*underfocus_nm
    details = dict(field_model="Linearized position dependence with a two-dimensional angular map",
                   field_sites=int(local[..., 1:].size),
                   field_max_nm=float(local.max()), field_rms_nm=float(np.sqrt(np.mean(local**2))),
                   remapped_gradient_max_nm=float(fit_error.max()), remapped_held_max_nm=float(held.max()),
                   remapped_held_rms_nm=float(np.sqrt(np.mean(held**2))),
                   raw_field_max_nm=float(table["edge_field_error_mm"]*1.e6/abs(cal["a"])))
    return h, potential*(2.*np.pi*edge/wavelength_nm), details


@njit(cache=True)
def _polynomial(coeff, z):
    """Value and derivatives of Re sum(c[m,k] z^m |z|^(2k))."""
    s = z.real**2+z.imag**2
    value, dz, ds = 0j, 0j, 0j
    for m in range(len(coeff)-1, -1, -1):
        v, d = 0j, 0j
        for k in range(coeff.shape[1]-1, -1, -1):
            d = d*s+v
            v = v*s+coeff[m, k]
        dz = z*dz+value
        ds = z*ds+d
        value = z*value+v
    return value.real, dz.real+2.*z.real*ds.real, -dz.imag+2.*z.imag*ds.real


@njit(nogil=True, cache=True)
def _inverse_grid(axis, turn, h, phase):
    """Map a uniform camera frequency grid to incident directions by Newton iteration."""
    n = len(axis)
    coords = np.zeros((2, n, n))
    weight = np.zeros((n, n), np.complex128)
    for j in range(n):
        for i in range(n):
            q = complex(axis[i], axis[j])*turn
            if abs(q) > 1.2:
                continue
            z = q
            for iteration in range(10):
                x, a, b = _polynomial(h[0], z)
                y, c, d = _polynomial(h[1], z)
                a += 1.
                d += 1.
                det = a*d-b*c
                err = q-z-complex(x, y)
                if not det > .25:
                    raise ValueError("Angular map folds")
                if abs(err) < 1.e-11:
                    break
                z += complex(d*err.real-b*err.imag, a*err.imag-c*err.real)/det
            else:
                raise ValueError("Angular inversion did not converge")
            if abs(z) <= 1.+1.e-13:
                coords[0, j, i] = z.imag
                coords[1, j, i] = z.real
                weight[j, i] = np.exp(-1j*_polynomial(phase, z)[0])/np.sqrt(det)
    return coords, weight


def fine_map(table, cal, specimen, focus, width, details):
    """Coherent camera map with an explicit reciprocal-space sampling margin."""
    edge = table["u_rad"][-1]
    wavelength = specimen["wavelength_nm"]
    h, phase, checks = fit_field(table, cal, wavelength, focus)
    turn = np.sign(cal["a"])*np.exp(-1j*cal["rotation_rad"])
    du = wavelength/(width*specimen["pitch_nm"])
    radius = edge/du
    pad = int(np.ceil(radius))+12
    pixel = FINE_UM*1000./abs(cal["a"])
    cells = int(round(width*specimen["pitch_nm"]/pixel))
    if cells%2 or not np.isclose(cells*pixel, width*specimen["pitch_nm"], rtol=1.e-7, atol=0.):
        raise ValueError("The image window must span an even number of fine camera pixels")
    phi = np.linspace(0., 2*np.pi, 256, endpoint=False)
    displacement = np.array([evaluate(row, np.array([1.]), phi)[0] for row in h])
    bound = float(np.linalg.norm(displacement, axis=0).max())
    if bound > .09:
        raise ValueError("Excessive distortion at the pupil edge")
    margin = int(np.ceil(radius*(1.+bound)))+2
    coords, weight = _inverse_grid(np.arange(-margin, margin+1)/radius, turn, h, phase)
    if np.any(weight[[0, -1]]) or np.any(weight[:, [0, -1]]):
        raise ValueError("The angular map reaches the numerical boundary")
    axis = np.arange(-pad, pad+1)
    aperture = np.hypot(axis[:, None], axis) <= radius
    factor = max(2, int(np.ceil((4*margin+2)/cells)))
    config = dict(coords=pad+coords*radius, weight=weight, pad=pad, aperture=aperture,
                  cells=cells, factor=factor)
    n = cells*factor
    details.update(checks, fine_sensor=True, image_pixels=n, image_pitch_nm=pixel/factor,
                   image_width_nm=width*specimen["pitch_nm"], padding=width/specimen["pixels"],
                   u_step_mrad=du*1000., pupil_samples=len(weight),
                   integration="Exact square-pixel box response on band-limited intensity",
                   angular_interpolation="Quintic spline of complex angular amplitudes before detection")
    return width, config, details


def _integrate_squares(block, n, factor):
    """Integrate a band-limited intensity over lab-aligned square pixels.

    The normalized sinc is the Fourier transform of a unit-area box.
    The phase ramp shifts the samples to half-pixel centres. This takes
    place before any detector event is drawn.
    """
    m = len(block)//2
    if n <= 4*m or n%factor or (n//factor)%2:
        raise ValueError("Insufficient intensity bandwidth for pixel integration")
    grid = np.zeros((n, n), dtype=np.complex128)
    ids = np.arange(-m, m+1)%n
    grid[np.ix_(ids, ids)] = block
    grid = fft.ifft2(grid, norm="ortho", overwrite_x=True, workers=1)
    power = np.abs(grid)**2
    del grid
    freq = fft.rfft2(power, workers=1)
    del power
    a = factor*fft.fftfreq(n)
    b = factor*fft.rfftfreq(n)
    freq *= (np.sinc(a)*np.exp(1j*np.pi*a))[:, None]
    freq *= (np.sinc(b)*np.exp(1j*np.pi*b))[None, :]
    integrated = fft.irfft2(freq, s=(n, n), overwrite_x=True, workers=1)
    return fft.fftshift(integrated[::factor, ::factor])*factor**2


def fine_image(wave, mapping, side, *, refine=False):
    """Transport coherent amplitudes and integrate pixels at physical pitch."""
    from temsim.fem.tem_transfer import _fourier_patch
    width, info, details = mapping
    block = _fourier_patch(wave, width, info["pad"])
    passed = float(np.sum(abs(block[info["aperture"]])**2))
    image = ndimage.map_coordinates(block, info["coords"], order=5)
    image *= info["weight"]
    mapped = float(np.vdot(image, image).real)
    # The finite grids differ at the sampled circular boundary. Preserve
    # exactly the *transmitted* angular norm, never the incident norm.
    if min(passed, mapped) <= 0. or abs(mapped-passed) > 3.e-4:
        raise ValueError(f"Angular quadrature changes transmitted probability by {mapped-passed:g}")
    image *= np.sqrt(passed/mapped)
    factor = info["factor"]+int(refine)
    cells = info["cells"]
    pixels = _integrate_squares(image, cells*factor, factor)
    if not np.isfinite(pixels).all() or pixels.min() < -1.e-12:
        raise ValueError("Non-physical camera pixel probability")
    pixels = np.maximum(0., pixels)
    if abs(pixels.sum()-passed) > 1.e-10:
        raise ValueError("Square-pixel integration changed the transmitted dose")
    frame = np.zeros((side, side))
    half = min(cells, side)//2
    sl = slice(side//2-half, side//2+half)
    crop = slice(cells//2-half, cells//2+half)
    frame[sl, sl] = pixels[crop, crop]
    return frame, passed, mapped-passed, factor
