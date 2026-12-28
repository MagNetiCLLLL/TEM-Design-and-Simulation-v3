"""Coherent TEM transfer from the complex exit plane to the physical square camera.

Transverse arrays use [y,x]. Momentum u is wavelength times spatial frequency.
Camera rays start at the specimen reference plane with canonical momentum.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import fft
from scipy.interpolate import CubicSpline

from temsim.fem.tem_angular import BRANCH as ANGULAR_BRANCH, pupil_kernel, wave_surface


def sample_projector(tracer, projection, specimen, *, spacing_mrad=.04, channel_energy_ev=None):
    """Measure the on-axis pupil and the aberration of the calibrated FEM column."""
    cal = projection["calibration"]
    # The camera is calibrated only at the design energy. Keep the currents
    # unchanged and retrace the pupil for each transmitted energy group.
    energy = cal["energy_ev"] if channel_energy_ev is None else float(channel_energy_ev)
    if (tracer.geometry.detector != "camera" or cal["detector"] != "camera"
            or projection["validation"]["status"] != "PASS" or energy != specimen["energy_eV"]
            or not np.isfinite(energy) or energy <= 0.
            or tracer.geometry.summary() != projection["geometry"] or not .005 <= spacing_mrad <= .1):
        raise ValueError("A matched, verified TEM camera calibration is required")

    def trace(u):
        states = np.zeros((len(u), 4))
        states[:,2] = u
        return tracer.trace(states, energy, canonical=True, keep=0)

    # Check all the way to the bandwidth limit. A disjoint pupil cannot be
    # represented by one spline through the surviving pencil.
    n = int(np.ceil(specimen["cutoff_mrad"]/spacing_mrad))
    angles = np.linspace(0., specimen["cutoff_mrad"]*.001, n+1)
    rays = trace(angles)
    transmitted = rays.stop_index == -1
    if transmitted.sum() < 4 or np.any(np.diff(transmitted.astype(int)) > 0):
        raise ValueError("The camera requires a resolved, connected pupil containing the optical axis")
    if transmitted[-1]:
        raise ValueError("The pupil reaches the wave sampling limit. Use a smaller objective aperture.")
    i = int(transmitted.sum())
    lo, hi = angles[i-1], angles[i]
    owner = int(rays.stop_index[i])
    for _ in range(18):
        mid = .5*(lo+hi)
        probe = trace([mid])
        if probe.stop_index[0] == -1:
            lo = mid
        else:
            hi = mid
            owner = int(probe.stop_index[0])
    edge = trace([lo])
    u = np.append(angles[:i], lo) if lo > angles[i-1] else angles[:i]
    xy = np.vstack([rays.final_mm[:i], edge.final_mm])[:len(u)]
    if not np.isfinite(xy).all() or lo >= .9*angles[-1]:
        raise ValueError("Non-finite camera map or insufficient angular sampling margin")

    # Bound the isoplanatic approximation over the illuminated area. Trace
    # both signs and both axes, independently of the sampled on-axis spline.
    test = np.linspace(0., .95*lo, 10)
    dr = specimen["illumination_radius_nm"] * 1.e-6
    points = np.array([[0.,0.],[dr,0.],[-dr,0.],[0.,dr],[0.,-dr]])
    states = np.zeros((len(test),len(points),4))
    states[:,:,:2] = points
    states[:,:,2] = test[:,None]
    check = tracer.trace(states.reshape(-1,4), energy, canonical=True, keep=0)
    if np.any(check.stop_index != -1):
        raise ValueError("The illuminated patch is vignetted inside the nominal TEM pupil")
    pos = check.final_mm.reshape(len(test),len(points),2)
    rotated = (pos[...,0]+1j*pos[...,1])*np.exp(-1j*cal["rotation_rad"])
    residual = rotated-rotated[:,:1]-cal["a"]*(points[:,0]+1j*points[:,1])
    field_error = float(np.max(abs(residual)))
    if not projection.get("fine_sensor") and field_error > .5*projection["geometry"]["pitch_um"]*.001:
        raise ValueError("Field dependence exceeds half a camera pixel. Reduce the angular or spatial field.")
    return dict(u_rad=u, x_mm=xy[:,0], y_mm=xy[:,1], first_stop=owner, energy_eV=energy,
                edge_field_error_mm=field_error, tested_u_rad=angles,
                stop_index=rays.stop_index, stop_z_mm=rays.stop_z_mm)


@njit(cache=True, nogil=True)
def _integrate_pixels(power, step, transfer, pitch, side, subdivisions, bore):
    """Conservative integration over rotated image cells, with hard sensor edges."""
    detector = np.zeros((side,side))
    blocked, missed = 0., 0.
    half = len(power)//2
    for j in range(len(power)):
        for i in range(len(power)):
            w = power[j,i]/subdivisions**2
            if w <= 0.:
                continue
            for sy in range(subdivisions):
                y = (j-half+(sy+.5)/subdivisions-.5)*step
                for sx in range(subdivisions):
                    x = (i-half+(sx+.5)/subdivisions-.5)*step
                    X = x*transfer.real-y*transfer.imag
                    Y = x*transfer.imag+y*transfer.real
                    if X*X+Y*Y >= bore*bore:
                        blocked += w
                        continue
                    col = int(np.floor(X/pitch+side*.5))
                    row = int(np.floor(Y/pitch+side*.5))
                    if 0 <= col < side and 0 <= row < side:
                        detector[row,col] += w
                    else:
                        missed += w
    return detector, blocked, missed


def _fourier_patch(wave, width, margin):
    """Centred, unitary DFT on a fine reciprocal grid covering only the pupil.

    The ZoomFFT omits the empty padded real-space area. Correct the phase origin
    before interpolating complex amplitudes between the reciprocal grid points.
    """
    from scipy.signal import ZoomFFT
    n = len(wave)
    transform = ZoomFFT(n, [-margin/width, (margin+1)/width], m=2*margin+1, fs=1.)
    values = transform(transform(wave, axis=0), axis=1)
    phase = np.exp(1j*np.pi*n*np.arange(-margin,margin+1)/width)
    return values * phase[None,:] * phase[:,None] / width


def _diffraction_pixels(wave, radial, du, width, pitch, side, subdivisions, bore):
    """Integrate the physical preimage of each detector pixel in momentum space.

    Let R(u) be the measured landing radius and phi(u) the field rotation.
    The inverse map is u(R) exp(-i phi). Its area Jacobian is u/R du/dR.
    A folded or obstructed mapping cannot use this single-valued inverse.
    """
    from scipy.ndimage import spline_filter, map_coordinates
    u = radial["u_rad"]
    xy = radial["x_mm"] + 1j*radial["y_mm"]
    radius = abs(xy)
    if not np.all(np.diff(radius)>0.) or radius[0] > 1.e-10:
        raise ValueError("The diffraction map folds. Shorten camera length or reduce the aperture.")
    inverse = CubicSpline(radius,u)
    direction = np.conj(xy[1:])/radius[1:]
    rotation = CubicSpline(radius,np.r_[direction[0],direction])
    extent = min(bore,float(radius[-1]))
    half = int(np.ceil(extent/pitch))
    if half > side:
        raise ValueError("Projected pupil is too large for this camera grid")
    # Keep interpolation boundaries well outside the last propagated node.
    pad = int(np.ceil(u[-1]/du))+14
    patch = _fourier_patch(wave,width,pad)
    real = spline_filter(patch.real,order=5)
    imag = spline_filter(patch.imag,order=5)
    del patch
    grid = (np.arange(2*half)-half+.5)*pitch
    frame = np.zeros((2*half,2*half))
    nodes, weights = np.polynomial.legendre.leggauss(subdivisions)
    for sy, wy in zip(nodes,weights):
        for sx, wx in zip(nodes,weights):
            z = (grid[None,:]+sx*pitch*.5) + 1j*(grid[:,None]+sy*pitch*.5)
            good = abs(z)<extent
            r = abs(z[good])
            ratio = inverse(r)/r
            v = z[good]*rotation(r)*ratio
            coords = (pad+v.imag/du, pad+v.real/du)
            intensity = (map_coordinates(real,coords,order=5,prefilter=False)**2
                         + map_coordinates(imag,coords,order=5,prefilter=False)**2)
            jacobian = ratio*inverse(r,1)
            if np.any(jacobian<=0.):
                raise ValueError("Diffraction rays have crossed inside the active pupil")
            frame[good] += intensity*jacobian*(.5*pitch/du)**2*wx*wy
    detector = np.zeros((side,side))
    mid = side//2
    k = min(mid,half)
    detector[mid-k:mid+k,mid-k:mid+k] = frame[half-k:half+k,half-k:half+k]
    # The square outside the sensor has no address, even for a transmitted ray.
    missed = max(0.,float(frame.sum()-detector.sum()))
    return detector, missed


def image_pupil(radial, cal, wavelength_nm, underfocus_nm):
    """Integrate the measured wave-aberration gradient in object coordinates.

    For a phase factor exp(-i chi), the lateral shift is d chi / (2 pi dq).
    q = u/lambda. Positive underfocus subtracts a quadratic phase from chi.
    """
    u = radial["u_rad"]
    endpoints = radial["x_mm"] + 1j*radial["y_mm"]
    ray_nm = endpoints*np.exp(-1j*cal["rotation_rad"])*1.e6/cal["a"]
    shift = ray_nm.real - underfocus_nm*u
    phase = CubicSpline(u, shift).antiderivative()
    chi = 2.*np.pi/wavelength_nm * (phase(u)-phase(0.))
    take = (u > .12*u[-1]) & (u < .6*u[-1])
    # Express the leading cubic transverse aberration in mm, including
    # the small residual linear term in the least squares fit.
    scaled = u[take]/u[-1]
    design = np.column_stack([scaled, scaled**3, scaled**5])
    cs_mm = np.linalg.lstsq(design, ray_nm.real[take], rcond=None)[0][1]*1.e-6/u[-1]**3
    return CubicSpline(u,chi), dict(cs_mm=float(cs_mm), max_shift_nm=float(np.max(abs(shift))),
            max_tangential_nm=float(np.max(abs(ray_nm.imag))), phase_edge_rad=float(chi[-1]))


def wide_image_map(radial, calibration, specimen, underfocus_nm, *, window_factor=1):
    """Build a band-limited image propagator for a convergent incident wave.

    A 30 mrad ray can move tens of nm in object space. Expand the spatial
    window before sampling the aberration function. Only the transmitted
    frequencies need to be stored. The final intensity is sampled above
    twice the full pupil bandwidth before square pixel integration.
    """
    u = radial["u_rad"]
    pitch = specimen["pitch_nm"]
    wavelength = specimen["wavelength_nm"]
    distributed = calibration.get("branch") == ANGULAR_BRANCH
    if distributed:
        if "polar_xy_mm" not in radial:
            raise ValueError("A distributed image corrector requires angular pupil samples")
        coeff, details = wave_surface(radial, calibration, wavelength, underfocus_nm)
    else:
        phase, details = image_pupil(radial, calibration, wavelength, underfocus_nm)
    radius = specimen["illumination_radius_nm"]+details["max_shift_nm"]
    half_width = max(radius*1.12, radius+5., 12.)
    if window_factor not in (1, 2):
        raise ValueError("Use the nominal or doubled image window")
    width = 2*int(np.ceil(half_width/pitch))*window_factor
    if "field_jacobian" in radial:
        # The Normal B source grid has 4 pm samples. Expand in 200 pm
        # increments (50 samples, eight 25 pm pixels) at nonzero focus.
        width = 50*((width+49)//50)
    du = wavelength/(width*pitch)
    m = int(np.ceil(u[-1]/du))
    n = 2*fft.next_fast_len(2*m+2)
    if n > 12288:
        raise ValueError("Convergent image exceeds the wave grid. Reduce the objective opening.")
    index = np.arange(-m, m+1)*du
    if distributed:
        if radial["tested_edge_margin_rad"] >= du:
            raise ValueError("The field-dependent pupil edge needs a finer ray check")
        if "field_jacobian" in radial:
            from temsim.fem.tem_field_camera import fine_map
            return fine_map(radial, calibration, specimen, underfocus_nm, width, details)
        kernel = pupil_kernel(index/u[-1], coeff)
    else:
        kernel = np.zeros((2*m+1, 2*m+1), np.complex64)
        for j in range(0, len(index), 128):
            q = np.hypot(index[None, :], index[j:j+128, None])
            inside = q <= u[-1]
            kernel[j:j+128][inside] = np.exp(-1j*phase(q[inside]))
    details.update(image_pixels=n, image_width_nm=width*pitch,
                   image_pitch_nm=width*pitch/n, u_step_mrad=du*1000.,
                   pupil_samples=2*m+1, padding=width/specimen["pixels"])
    return width, kernel, details


def _wide_image(wave, image_map):
    width, kernel, details = image_map
    n = details["image_pixels"]
    m = len(kernel)//2
    # The zoom transform is unitary in the original padded width. Zero
    # filling the compact pupil then using a unitary inverse transform
    # preserves the mass per cell even though the output pitch changes.
    block = _fourier_patch(wave, width, m)
    block *= kernel
    indices = np.arange(-m, m+1) % n
    array = np.zeros((n, n), np.complex64)
    array[np.ix_(indices, indices)] = block
    del block
    image = fft.ifft2(array, norm="ortho", overwrite_x=True, workers=1)
    return fft.fftshift(np.abs(image)**2)


def transfer_wave(wave, specimen, projection, radial, *, underfocus_nm=0., padding=None,
                  subdivisions=None, image_map=None):
    """Return per-incident-electron pixel masses, absolute losses and map diagnostics."""
    geometry, cal = projection["geometry"], projection["calibration"]
    u = radial["u_rad"]
    n, pitch_nm = specimen["pixels"], specimen["pitch_nm"]
    wavelength = specimen["wavelength_nm"]
    imaging = cal["mode"] == "imaging"
    if padding is None:
        padding = 2 if imaging else 5
    samples = subdivisions if subdivisions is not None else (4 if imaging else 3)
    if not isinstance(samples,int) or not 1 <= samples <= 16:
        raise ValueError("Unsupported camera quadrature")
    if (wave.shape != (n,n) or not np.iscomplexobj(wave) or not np.isfinite(wave).all()
            or n%2 or padding not in range(2,5 if imaging else 9) or geometry["detector"] != "camera"
            or geometry["active_shape"] != "square" or cal["mode"] not in ("imaging","diffraction")
            or not np.isfinite(underfocus_nm) or len(u)<4 or u[0]!=0. or not np.all(np.diff(u)>0)):
        raise ValueError("Invalid exit wave, camera geometry or TEM pupil")
    transmitted = float(np.vdot(wave,wave).real)
    if (not np.isclose(transmitted,specimen["transmitted_fraction"],rtol=1.e-9,atol=1.e-12)
            or not 0. < transmitted <= 1.+1.e-10):
        raise ValueError("The exit wave does not match its absolute incident dose")
    sensor_pitch = geometry["pitch_um"]*.001
    side = geometry["pixels"]
    if abs(side*sensor_pitch-2.*geometry["outer_mm"])>1.e-8:
        raise ValueError("Inconsistent sensor dimensions")
    bore = min(s["radius_mm"] for s in geometry["stops"] if s["end_mm"]==geometry["detector_z_mm"])
    width = n*padding
    du = wavelength/(width*pitch_nm)
    cutoff = float(u[-1])
    detail = dict(pupil_mrad=1000*cutoff, first_stop=geometry["stops"][int(radial["first_stop"])]["key"],
                  edge_error_pixels=float(radial["edge_field_error_mm"]/sensor_pitch),
                  padding=padding, u_step_mrad=du*1000.)
    if imaging:
        if detail["first_stop"] != "objective_aperture":
            raise ValueError("The coherent TEM image requires a resolved objective pupil")
        if projection.get("fine_sensor"):
            from temsim.fem.tem_field_camera import FINE_UM, fine_image
            if (not image_map or not image_map[2].get("fine_sensor") or geometry["pitch_um"] != FINE_UM
                    or bore < np.sqrt(2.)*geometry["outer_mm"]):
                raise ValueError("The fine camera requires its calibrated field transfer and a clear housing")
            prob, passed, mismatch, factor = fine_image(wave, image_map, side, refine=samples == 8)
            if passed > transmitted+1.e-10:
                raise ValueError("Transmitted wave exceeds specimen flux")
            pupil_loss = max(0., transmitted-passed)
            losses = dict(unresolved=max(0., 1.-transmitted), blocked=pupil_loss,
                          missed=max(0., passed-float(prob.sum())))
            scale = cal["a"]*1.e-6*np.exp(1j*cal["rotation_rad"])
            detail.update(**image_map[2])
            detail.update(object_pixel_nm=sensor_pitch/abs(scale), axis_rotation_rad=float(np.angle(scale)),
                          bandwidth_nm_inv=cutoff/wavelength, subdivisions=factor,
                          intensity_oversampling=factor, angular_mass_error=mismatch,
                          balance=float(prob.sum()+sum(losses.values())), objective_pupil_loss=pupil_loss,
                          final_or_angular_clip=losses["missed"],
                          edge_error_pixels=detail["field_max_nm"]*abs(scale)/sensor_pitch)
            return prob, losses, detail
        if cal.get("branch") == ANGULAR_BRANCH:
            if image_map is None or "angular_model" not in image_map[2]:
                raise ValueError("A distributed corrector cannot use a radial imaging transfer")
            diagnostic = image_map[2]
            if max(diagnostic["gradient_max_nm"], diagnostic["held_max_nm"]) > .5e6*sensor_pitch/abs(cal["a"]):
                raise ValueError("The scalar wave gradient misses a multipole ray by over half a pixel")
        if image_map is not None:
            power = _wide_image(wave, image_map)
            aberration = image_map[2]
            pitch_nm = aberration["image_pitch_nm"]
        else:
            phase, aberration = image_pupil(radial, cal, wavelength, underfocus_nm)
            if specimen["illumination_radius_nm"]+aberration["max_shift_nm"] >= width*pitch_nm*.5:
                raise ValueError("Aberration exceeds wave padding. Reduce the aperture or change focus.")
            pad = (width-n)//2
            spectrum = fft.fftshift(fft.fft2(fft.ifftshift(np.pad(wave,pad)), norm="ortho", workers=1))
            axis = (np.arange(width)-width//2)*du
            radius = np.hypot(axis[:,None],axis[None,:])
            live = radius <= cutoff
            spectrum[~live] = 0.
            spectrum[live] *= np.exp(-1j*phase(radius[live]))
            del radius,live
            image = fft.fftshift(fft.ifft2(fft.ifftshift(spectrum),norm="ortho",workers=1))
            del spectrum
            power = np.abs(image)**2
        pupil_loss = max(0.,transmitted-float(power.sum(dtype=float)))
        # The image is sampled in nm before magnification, then rotated into lab axes.
        scale = cal["a"]*1.e-6*np.exp(1j*cal["rotation_rad"])
        prob, clipped, missed = _integrate_pixels(power,pitch_nm,scale,sensor_pitch,side,samples,bore)
        detail.update(**aberration, object_pixel_nm=sensor_pitch/abs(scale),
                      axis_rotation_rad=float(np.angle(scale)),
                      bandwidth_nm_inv=cutoff/wavelength)
    else:
        if underfocus_nm != 0.:
            raise ValueError("Image underfocus is not a diffraction control")
        # A pencil in the +x direction determines both lab components by
        # rotational symmetry. The sign of B and Larmor rotation are retained.
        vector = radial["x_mm"]+1j*radial["y_mm"]
        scale0 = CubicSpline(u,vector)(0.,1)
        prob, missed = _diffraction_pixels(wave,radial,du,width,sensor_pitch,side,samples,bore)
        # The physical preimage above already incorporates the pupil limit.
        # All remaining resolved flux is outside it. Never scale hits to unit flux.
        clipped = max(0.,transmitted-float(prob.sum())-missed)
        pupil_loss = 0.
        detail.update(reciprocal_pixel_nm_inv=float(sensor_pitch/abs(scale0)/wavelength),
                      axis_rotation_rad=float(np.angle(scale0)))
    losses = dict(unresolved=max(0.,1.-transmitted),blocked=pupil_loss+clipped,missed=missed)
    balance = float(prob.sum())+sum(losses.values())
    if abs(balance-1.)>1.e-9:
        raise ValueError(f"TEM camera lost flux in pixel integration ({balance:.12g})")
    detail.update(subdivisions=samples, balance=balance, objective_pupil_loss=pupil_loss,
                  final_or_angular_clip=clipped)
    return prob, losses, detail
