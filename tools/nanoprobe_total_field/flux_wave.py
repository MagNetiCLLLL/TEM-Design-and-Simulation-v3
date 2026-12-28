"""Adjoint wave merit for the local Large Angle current search.

This is a trial-step model only. It freezes the pupil geometry and the
within-band translation kernels for one linearization. Rebuild the full
wave from the physical ray states before accepting a setting.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.special import expit

from temsim.fem import large_angle_wave as wave


def _phase_response(qmap, targets, points, disk, area):
    """Solve for the phase and all its directional derivatives in one least-squares solve."""
    powers = wave._powers(12)[1:]
    x, y = disk.T
    gradient = np.stack([np.column_stack((i*x**max(i-1, 0)*y**j, j*x**i*y**max(j-1, 0)))
                         for i, j in powers], axis=-1)
    jac = wave._jacobian(qmap, disk)
    model = np.linalg.solve(jac.swapaxes(1, 2), gradient)
    scale = np.sqrt(area[:, None, None])
    coeff, _, rank, _ = np.linalg.lstsq((model*scale).reshape(2*len(disk), -1),
                                        (targets*scale).reshape(2*len(disk), -1), rcond=1.e-11)
    if rank != len(powers):
        raise ValueError("Singular pupil phase response")
    return -2.*np.pi*(wave._basis(points, powers) @ coeff)


def _harmonic_cells(axis, divisions, center=(0., 0.)):
    """Integrate exp(3i theta) over split pixels, preserving ring membership.

    The diagonal is shorter than one annulus. Each pixel therefore needs
    at most two entries, even where the azimuth changes within a pixel.
    """
    pitch = axis[1]-axis[0]
    if not (0. < pitch*np.sqrt(2.) < .025 and type(divisions) is int and 1 <= divisions <= 16):
        raise ValueError("Use 1–16 subdivisions and a diagonal smaller than the 25 pm ring width")
    x, y = axis-center[0], axis-center[1]
    z = x[None, :]+1j*y[:, None]
    low = np.floor(np.maximum(0., abs(z)-pitch/np.sqrt(2.))/.025).astype(int)
    left, right = np.zeros_like(z), np.zeros_like(z)
    offsets = ((np.arange(divisions)+.5)/divisions-.5)*pitch
    for v in offsets:
        for u in offsets:
            point = z+complex(u, v)
            distance = abs(point)
            mode = (point/np.maximum(distance, 1.e-30))**3
            lower = distance < (low+1)*.025
            left += np.where(lower, mode, 0.)
            right += np.where(lower, 0., mode)
    return [(low.ravel(), (left/divisions**2).ravel()), ((low+1).ravel(), (right/divisions**2).ravel())]


def _image_cost(axis, weights, *, angular_subcells=1):
    """Smooth containment, angular structure, and a sixth-norm outer peak ratio."""
    z = axis[None, :]+1j*axis[:, None]
    radius = abs(z)
    outer = expit((radius-.25)/.009)
    core = expit((radius-.085)/.013)
    tail = expit((radius-.29)/.019)
    ring = (radius/.025).astype(int).ravel()
    angle = np.exp(3j*np.angle(z)).ravel()
    angle[radius.ravel() == 0.] = 0.
    entries = ([(ring, angle)] if angular_subcells == 1 else _harmonic_cells(axis, angular_subcells))
    size = max(int(indices.max()) for indices, _ in entries)+1
    a, b, c, harmonic_weight, peak_weight = weights[:5]
    radial = a*core+b*tail+c*outer
    absolute = []
    if len(weights) in (8, 10, 11, 12):
        # Resolve the narrower core and the remote halo of the gap design.
        radial = a*expit((radius-.038)/.008)+b*expit((radius-.19)/.015)+c*outer
        for edge, width, weight in zip((.13, .50, .75), (.015, .026, .035), weights[5:]):
            radial += weight*expit((radius-edge)/width)
        if len(weights) >= 11:
            # Include the full charge outside 1 nm as well as both peak costs.
            radial += weights[10]*expit((radius-1.)/.035)
        if len(weights) >= 10:
            # Cost per unit incident current, independent of peak brightness.
            area = (axis[1]-axis[0])**2
            for cut, weight in zip((.50, 1.), weights[8:]):
                absolute.append((expit((radius-cut)/.008), weight/area))
            if len(weights) == 12:
                absolute.append((expit((radius-.75)/.008), weights[11]/area))
    elif len(weights) != 5:
        raise ValueError("Expected the core merit or its three additional halo weights")

    def evaluate(image):
        h = np.zeros(size, complex)
        for indices, coeff in entries:
            mode = image.ravel()*coeff
            h.real += np.bincount(indices, weights=mode.real, minlength=size)
            h.imag += np.bincount(indices, weights=mode.imag, minlength=size)
        magnitude = np.sqrt(abs(h)**2+1.e-10)
        unit = np.conj(h/magnitude)
        dh = sum((coeff*unit[indices]).real for indices, coeff in entries).reshape(image.shape)
        peak = (image**6).sum()**(1./6.)
        rim = image*outer
        side = (rim**6).sum()**(1./6.)
        ratio = side/peak
        ds = (outer*(rim/side)**5-ratio*(image/peak)**5)/peak
        value = (radial*image).sum()+harmonic_weight*magnitude.sum()+peak_weight*ratio
        grad = radial+harmonic_weight*dh+peak_weight*ds
        for mask, weight in absolute:
            part = image*mask
            norm = (part**6).sum()**(1./6.)
            if norm > 0.:
                value += weight*norm
                grad += weight*mask*(part/norm)**5
        return value, grad

    return evaluate


def _adjoint(shape, ids, amp, phase, kernels, objective):
    """Differentiate through all energy-channel FFTs, translations and the intensity sum."""
    def evaluate(step):
        pupil = np.zeros(shape, complex)
        pupil.ravel()[ids] = amp*np.exp(1j*(phase[:, 0]+phase[:, 1:] @ step))
        field = fft.ifft2(pupil, norm="ortho")
        spectrum = (fft.rfft2(abs(field)**2)*kernels).sum(axis=0)
        image = fft.fftshift(fft.irfft2(spectrum, s=shape[1:]))
        value, weight = objective(image)
        derivative = fft.irfft2(fft.rfft2(fft.ifftshift(weight))*kernels.conj(), s=shape[1:])
        adjoint = fft.fft2(field*derivative, norm="ortho")
        slope = 2.*(adjoint.ravel()[ids].conj()*1j*pupil.ravel()[ids]).real
        return value, slope @ phase[:, 1:]

    return evaluate


def local_merit(entrance, energy, current, bz, end, response, config, *, image_cost=None):
    """Linearize phase at the current-weighted centroid. Response is in nm per scaled drive."""
    n, pitch, bins = config["search_pixels"], config["search_pitch_nm"], config["energy_bins"]
    axis, q = wave._axes(n, pitch)
    w = current/current.sum()
    uv = entrance[:, 2:]-w @ entrance[:, 2:]
    uv /= np.max(np.linalg.norm(uv, axis=1))
    mean = w @ energy
    lam = wave.wavelength_nm(mean)
    slopes = end[:, 2:]
    q0 = slopes/np.sqrt(1.+(slopes**2).sum(axis=1))[:, None]/lam
    q0 += (-.5e-9*wave.e/wave.h*bz)*np.column_stack((-end[:, 1], end[:, 0]))
    pos = (end[:, :2]-w @ end[:, :2])*1.e9
    target = np.concatenate([pos[:, :, None], response], axis=2)
    states = np.column_stack([q0, target.reshape(len(w), -1)])
    base, chromatic, _, _ = wave._fit_map(uv, states, energy-mean, w, 9, 3)
    disk, area = wave._disk()
    label = wave._groups(energy, w, None, bins)
    channels = np.unique(label)
    shape = (len(channels), n, n)
    kernels, ids, amp, phase = [], [], [], []
    for i, channel in enumerate(channels):
        use = label == channel
        mass = w[use].sum()
        wi = w[use]/mass
        center = wi @ energy[use]
        mapping = base+(center-mean)*chromatic
        xmap = mapping[..., [2, 2+target.shape[-1]]]
        shift = (-.5e-18*wave.e/wave.h*bz)*np.stack((-xmap[..., 1], xmap[..., 0]), axis=-1)
        origin = w @ end[:, :2]
        shift[0, 0] += (-.5e-9*wave.e/wave.h*bz)*np.array([-origin[1], origin[0]])
        qmap = (mapping[..., :2]-shift)*(lam/wave.wavelength_nm(center))+shift
        grid, points, jac, _ = wave._grid(qmap, q, disk)
        vals = wave._value(mapping[..., 2:], disk).reshape(len(disk), 2, -1)
        phase.append(_phase_response(qmap, vals, points, disk, area))
        density = wave._density(uv[use], wi, points, 1.)/jac
        amp.append(np.sqrt(density*(mass/density.sum())))
        ids.append(np.ravel_multi_index((i, *grid), shape))
        offsets = pos[use]-wave._value(xmap, uv[use])
        if abs(offsets).max() >= .5*n*pitch:
            raise ValueError("Translation exceeds the trial wave grid")
        kernel = wave._deposit(offsets*4./pitch, wi, 4*n)
        kernels.append(fft.rfft2(kernel)[np.rint(fft.fftfreq(n)*n).astype(int), :n//2+1])
    objective = (image_cost(axis) if image_cost is not None else
                 _image_cost(axis, config["merit_weights"], angular_subcells=config.get("angular_subcells", 1)))
    return _adjoint(shape, np.concatenate(ids), np.concatenate(amp), np.vstack(phase),
                    np.array(kernels), objective)
