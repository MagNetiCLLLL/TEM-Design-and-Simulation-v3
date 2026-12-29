"""Native, calibrated imaging and diffraction on a translated Si [110] stage.

The same operators run on CPU (NumPy and SciPy) and GPU (CuPy). Every
energy uses its own illumination, Fresnel propagator, transmission matrices,
aberration phase, angular transport and detector pixel integration.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .tem_field_camera import fine_map
from .tem_exit import silicon_110_unit


def backend(gpu):
    if gpu:
        import cupy as cp
        import cupyx.scipy.ndimage as ndi
        return cp, ndi
    from scipy import ndimage
    return np, ndimage


def host(array):
    return array.get() if hasattr(array,"get") else np.asarray(array)


def specimen(pixels, pitch):
    """One [110] period with the same static scattering model as the camera GUI."""
    import abtem
    atoms, half = silicon_110_unit(10.*pixels*pitch)
    period = atoms.cell[2,2]/2.
    atoms = atoms[atoms.positions[:,2] < period]
    atoms.cell[2,2] = period
    potential = abtem.Potential(atoms, gpts=(pixels,pixels), slice_thickness=(period/2.,)*2,
                                parametrization="lobato", projection="infinite",
                                periodic=False, device="cpu").build(lazy=False)
    info = dict(beam="[110]",axis_x="[001]",axis_y="[1,-1,0]",lattice_nm=float(8.*half/10.),
                column_separation_nm=half/5.,cells=2,slices=4,thickness_nm=2.*period/10.,
                potential="Static Si, Lobato, infinite projection by atomic plane",abtem=abtem.__version__,
                pitch_nm=pitch,pixels=pixels,illumination_radius_nm=pixels*pitch*.5)
    return potential,info


def propagators(potential,spec,energy,xp):
    """Evaluate abTEM's transmission and propagation kernels in double precision."""
    import abtem
    from abtem.antialias import AntialiasAperture
    from abtem.multislice import FresnelPropagator
    tr = AntialiasAperture().bandlimit(potential.transmission_function(energy=energy),in_place=False)
    wave = abtem.Waves(np.ones((spec["pixels"],)*2,complex),energy=energy,sampling=10.*spec["pitch_nm"])
    fresnel = FresnelPropagator().get_array(wave,potential.slice_thickness[0])
    cutoff = min(a*k*.5 for a,k in zip(wave.angular_sampling,wave.antialias_cutoff_gpts,strict=True))
    # abTEM x,y becomes array y,x.
    centred = np.fft.ifftshift(tr.array.transpose(0,2,1),axes=(-2,-1))
    return xp.asarray(centred),xp.asarray(fresnel.T.copy()),float(cutoff)


def translated_wave(xp,spectrum,q,node,stage,tr,fresnel,*,vacuum=False):
    """Hold the probe fixed while translating the crystal in specimen coordinates.

    Work in the crystal frame for multislice. Transform back to the nominal
    optical axis at the exit, before field-dependent projection.
    """
    dx,dy = node-stage
    phase = xp.exp((-2j*np.pi*dx)*q)[None,:]*xp.exp((-2j*np.pi*dy)*q)[:,None]
    spec = spectrum*phase
    for _ in range(2):
        for transmission in tr:
            if not vacuum:
                wave = xp.fft.ifft2(spec,norm="ortho")
                spec = xp.fft.fft2(wave*transmission,norm="ortho")
            spec *= fresnel
    if np.any(stage):
        spec *= xp.exp((-2j*np.pi*stage[0])*q)[None,:]*xp.exp((-2j*np.pi*stage[1])*q)[:,None]
    return xp.fft.fftshift(xp.fft.ifft2(spec,norm="ortho"))


def input_wave(xp,pupil,pitch):
    return xp.asarray(np.fft.ifftshift(pupil)/np.linalg.norm(pupil)),xp.asarray(np.fft.fftfreq(len(pupil),pitch))


def fourier_patch(xp,wave,width,pad):
    """Exact centred zero-padded FFT, discarding empty columns between passes."""
    if width < len(wave) or width%2 or len(wave)%2 or 2*pad+1 >= width:
        raise ValueError("Invalid angular support or padding")
    axis = xp.arange(-pad,pad+1)
    ids = axis%width
    line = xp.fft.fft(wave,n=width,axis=1)[:,ids]
    block = xp.fft.fft(line,n=width,axis=0)[ids]
    phase = xp.exp((1j*np.pi*len(wave)/width)*axis)
    return block*phase[:,None]*phase[None,:]/width


def imaging_map(xp,table,projection,spec,width):
    """Use the same inverse angular map and box response as the fine TEM sensor."""
    _,setup,details = fine_map(table,projection["calibration"],spec,0.,width,{})
    m = len(setup["weight"])//2
    n = setup["factor"]*setup["cells"]
    if n <= 4*m:
        raise ValueError("Image intensity is undersampled")
    a = setup["factor"]*np.fft.fftfreq(n)
    b = setup["factor"]*np.fft.rfftfreq(n)
    setup.update(width=width,ids=np.arange(-m,m+1)%n,
                 ay=np.sinc(a)*np.exp(1j*np.pi*a),bx=np.sinc(b)*np.exp(1j*np.pi*b))
    return {k:xp.asarray(v) if isinstance(v,np.ndarray) else v for k,v in setup.items()},details


def camera_power(xp,ndi,wave,mapping):
    """Fine intensity before the linear square-pixel integrator."""
    patch = fourier_patch(xp,wave,mapping["width"],mapping["pad"])
    passed = xp.sum(abs(patch)**2*mapping["aperture"])
    block = ndi.map_coordinates(patch,mapping["coords"],order=5)*mapping["weight"]
    mapped = xp.sum(abs(block)**2)
    factor = mapping["factor"]
    n = mapping["cells"]*factor
    grid = xp.zeros((n,n),dtype=xp.complex128)
    ids = mapping["ids"]
    grid[ids[:,None],ids[None,:]] = block
    power = abs(xp.fft.ifft2(grid,norm="ortho"))**2
    # Enforce the transmitted angular norm only, before pixel integration.
    return power*(passed/mapped),mapped-passed


def integrate(xp,power,mapping):
    """Integrate the incoherent mixture over the sensitive pixel boxes."""
    factor = mapping["factor"]
    n = mapping["cells"]*factor
    spec = xp.fft.rfft2(power)
    spec *= mapping["ay"][:,None]*mapping["bx"][None,:]
    pixels = xp.fft.irfft2(spec,s=(n,n))[::factor,::factor]
    return xp.fft.fftshift(pixels)*factor**2


def diffraction_map(xp,table,projection,spec,width,order=5):
    """Inverse radial detector map with area Jacobian and pixel quadrature."""
    geometry = projection["geometry"]
    pitch = geometry["pitch_um"]*.001
    u = table["u_rad"]
    xy = table["x_mm"]+1j*table["y_mm"]
    r = abs(xy)
    if not np.all(np.diff(r)>0.) or r[0]>1.e-10:
        raise ValueError("Non-invertible diffraction transfer")
    bore = min(s["radius_mm"] for s in geometry["stops"] if s["end_mm"]==geometry["detector_z_mm"])
    if r[-1]>=min(geometry["outer_mm"],bore):
        raise ValueError("The diffraction aperture reaches the sensor edge")
    half = int(np.ceil(r[-1]/pitch))
    inv = CubicSpline(r,u)
    turn = np.conjugate(xy[1:])/r[1:]
    rot = CubicSpline(r,np.r_[turn[0],turn])
    du = spec["wavelength_nm"]/(width*spec["pitch_nm"])
    pad = int(np.ceil(u[-1]/du))+14
    nodes,w = np.polynomial.legendre.leggauss(order)
    # The radial inverse and its Jacobian depend only on radius. Evaluate
    # those in one quadrant and use all four physical angular directions.
    q = ((np.arange(half)[:,None]+.5)+.5*nodes).ravel()*pitch
    z = q[None,:]+1j*q[:,None]
    rr = abs(z)
    iy,ix = np.nonzero(rr<r[-1])
    rho = rr[iy,ix]
    ratio = inv(rho)/rho
    scale = rot(rho)*ratio
    jac = ratio*inv(rho,1)
    if not np.all(jac>0.):
        raise ValueError("Folded diffraction plane")
    weight = jac*(.5*pitch/du)**2*w[iy%order]*w[ix%order]
    y,x = xp.asarray(iy),xp.asarray(ix)
    v = xp.asarray(z[iy,ix])*xp.asarray(scale)
    # Rotate the actual direction by multiples of 90 degrees in the lab.
    # Scalar throughput is identical, but all wave amplitudes are distinct.
    rotated = xp.stack((v,1j*v,-v,-1j*v))
    coords = xp.stack((pad+rotated.imag/du,pad+rotated.real/du))
    mid = half*order
    iy = xp.stack((mid+y,mid+x,mid-1-y,mid-1-x))
    ix = xp.stack((mid+x,mid-1-y,mid-1-x,mid+y))
    return dict(width=width,pad=pad,coords=coords,weights=xp.asarray(weight),
                indices=(iy,ix),side=2*half,order=order)


def diffract(xp,ndi,wave,mapping):
    block = fourier_patch(xp,wave,mapping["width"],mapping["pad"])
    samples = ndi.map_coordinates(block,mapping["coords"],order=5)
    n,k = mapping["side"],mapping["order"]
    grid = xp.zeros((n*k,n*k))
    grid[mapping["indices"]] = abs(samples)**2*mapping["weights"]
    return grid.reshape(n,k,n,k).sum(axis=(1,3))
