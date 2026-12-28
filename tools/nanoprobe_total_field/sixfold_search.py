"""Full-opening Normal optimization using an energy-resolved local phase response.

The coarse trial model freezes the angular map within a step, averages the
entrance density over the rotational quadrature and retains all incident
current. The final measurement uses normal_transport and normal_wave.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import fft, ndimage
from scipy.special import expit
from scipy.signal import resample

from temsim.fem import large_angle_wave as wave
from temsim.fem.profiles import default_fem_profile, load_profile

if __package__:
    from . import normal_focus_fit as nf
    from .flux_wave import _phase_response
else:
    import normal_focus_fit as nf
    from flux_wave import _phase_response

PRIOR = nf.PRIOR.parent/"normal_focus"


def angular_density(uv, weights):
    """Tabulate the pre-relay angular density of antipodal pairs with 16 azimuths."""
    a = np.linspace(-1.25, 1.25, 321)
    bins = a[1]-a[0]
    sigma = max(.015, .38*(weights @ weights/16.)**(1./6.))
    z = (uv[:, 0]+1j*uv[:, 1])[:, None]*np.exp(1j*np.pi*np.arange(16)/16.)
    pos = np.column_stack([z.real.ravel(), z.imag.ravel()])
    hist = wave._deposit((pos-a[0])/bins, np.repeat(weights/16., 16), len(a))
    smooth = ndimage.gaussian_filter(hist, sigma/bins, mode="constant")
    support = ndimage.gaussian_filter((np.hypot(a[:, None],a) <= 1.).astype(float),
                                      sigma/bins, mode="constant")
    return smooth/np.maximum(support, 1.e-12)


class TrialPupil:
    """Grouped illumination with a common mean-energy angular map in the search only."""
    def __init__(self, fit, bins, pixels=432, width=6.144, *, cuda=False, measured=False):
        self.f = fit
        self.n, self.pitch = pixels, width/pixels
        self.x, self.q = wave._axes(pixels, self.pitch)
        w, energy = fit.weights, fit.trace.energy
        self.mean = w @ energy
        self.disk, self.areas = wave._disk()
        uv = fit.trace.initial[:, 2:]-w @ fit.trace.initial[:, 2:]
        self.uv = uv/np.linalg.norm(uv, axis=1).max()
        lab = wave._groups(energy, w, None, bins, max_bins=128)
        self.groups = []
        for key in np.unique(lab):
            i = np.flatnonzero(lab==key)
            mass = w[i].sum()
            wi = w[i]/mass
            density = None if measured else angular_density(self.uv[i], wi)
            self.groups.append((i, mass, wi, wi @ energy[i]-self.mean, density))
        if len(self.groups) != bins:
            raise ValueError("Energy coverage insufficient for the trial pupil")
        self.cuda = cuda

    def model(self, end, bz, response, *, geometric_only=False):
        """Fit derivatives with nuisance energy terms, without a chromatic penalty."""
        f, n, pitch, weights = self.f, self.n, self.pitch, self.f.weights
        lam = wave.wavelength_nm(self.mean)
        slope = end[:, 2:]
        q0 = slope/np.sqrt(1.+(slope*slope).sum(axis=1))[:, None]/lam
        q0 += (-.5e-9*wave.e/wave.h*bz)*np.column_stack((-end[:, 1], end[:, 0]))
        pos = (end[:, :2]-weights @ end[:, :2])*1.e9
        targets = np.concatenate([pos[..., None], response], axis=2)
        t = targets.shape[-1]
        states = np.column_stack((q0, targets.reshape(len(pos), -1)))
        ef = f.trace.energy-self.mean
        base, chromatic, _, _ = wave._fit_map(self.uv, states, ef, weights, 9, 3)
        grid, pts, jac, _ = wave._grid(base[..., :2], self.q, self.disk)
        values = [wave._value(p[..., 2:], self.disk).reshape(len(self.disk), 2, t)
                  for p in (base, chromatic)]
        phase = _phase_response(base[..., :2], np.concatenate(values, axis=2),
                                pts, self.disk, self.areas)
        if geometric_only:
            # Freeze derivatives of the energy-dependent phase only. Each
            # channel retains its actual weight and baseline dispersion.
            phase[:, t+1:] = 0.
        constants = [wave._value(p[..., [2, 2+t]], self.uv) for p in (base, chromatic)]
        amp, de, kernels = [], [], []
        for i, mass, w, d, density in self.groups:
            if density is None:
                field = wave._density(self.uv[i], w, pts, 1.)/jac
            else:
                field = ndimage.map_coordinates(density, ((pts+1.25)*128.).T[::-1], order=1)/jac
            amp.append(np.sqrt(field*(mass/field.sum())))
            de.append(d)
            offsets = pos[i]-constants[0][i]-d*constants[1][i]
            # Low-frequency Fourier transform of the distribution of residual translations.
            # Compute only the occupied patch of a 4x finer deposition grid.
            if abs(offsets).max() >= .5*n*pitch:
                raise ValueError("Residuals extend beyond the trial image")
            half = int(np.ceil(abs(offsets).max()*4./pitch))+1
            size = 2*half+1
            kernel = wave._deposit(offsets*4./pitch+half, w, size)
            axis = np.arange(-half, half+1)*pitch/4.
            v = np.exp(-2j*np.pi*fft.ifftshift(self.q)[:, None]*axis)
            kernels.append((v @ kernel) @ v.T)
        return response_wave(n, grid, phase, np.asarray(amp), np.asarray(de), np.asarray(kernels),
                             cuda=self.cuda)


def response_wave(n, grid, phase, amp, de, kernels, *, cuda=False):
    """FFT adjoint for affine phase at fixed angular sampling. CPU and optional CUDA."""
    if cuda:
        import cupy as xp
        transform = xp.fft
    else:
        xp = np
        transform = fft
    idx = xp.asarray(np.ravel_multi_index(grid, (n, n)))
    amplitudes = xp.asarray(amp)
    energies = xp.asarray(de[:, None])
    kernels = xp.asarray(kernels)
    shape = (len(de), n, n)
    def evaluate(step, cost=None):
        first, second = np.split(phase, 2, axis=1)
        v = np.r_[1., step]
        angles = xp.asarray(first @ v)+energies*xp.asarray(second @ v)
        values = amplitudes*xp.exp(1j*angles)
        pupil = xp.zeros((len(de),n*n), dtype=xp.complex128)
        pupil[:, idx] = values
        field = transform.ifft2(pupil.reshape(shape), norm="ortho")
        spectrum = (transform.fft2(abs(field)**2)*kernels).sum(axis=0)
        image = transform.fftshift(transform.ifft2(spectrum).real)
        if cuda:
            image = image.get()
        if cost is None:
            return image
        loss, grad = cost(image)
        back = transform.fft2(transform.ifftshift(xp.asarray(grad)))
        derivative = transform.ifft2(back*kernels.conj()).real
        adj = transform.fft2(field*derivative, norm="ortho").reshape(len(de),-1)[:, idx]
        slope = 2.*(adj.conj()*1j*values).real
        partial = xp.stack([slope.sum(axis=0), (energies*slope).sum(axis=0)])
        if cuda:
            partial = partial.get()
        return loss, partial[0] @ first[:, 1:]+partial[1] @ second[:, 1:]
    return evaluate


def image_merit(axis, radial, h3, h6, peak, power=16):
    """Use a Fourier-interpolated core to resolve 25 pm annuli and the sixth harmonic."""
    n = len(axis)
    pitch = axis[1]-axis[0]
    r = np.hypot(axis, axis[:, None])
    cuts = (.0575, .275, .25, .5, .75, 1., 1.25, 1.5, 2.)
    widths = (.0055, .014, .015, .017, .014, .009, .025, .025, .035)
    profile = sum(w*expit((r-cut)/s) for w, cut, s in zip(radial, cuts, widths, strict=True))
    outer = (r > .985) & (r < 1.55)
    gate = expit((r[outer]-1.)/.003)/pitch**2
    samples = 2*round(n*pitch/.008)
    span = round(.475*samples/(n*pitch))
    op = resample(np.eye(n), samples, axis=0)[samples//2-span:samples//2+span+1]*n/samples
    x = np.arange(-span, span+1)*pitch*n/samples
    z = x+1j*x[:, None]
    radius = abs(z)
    ring = np.floor(radius/.025).astype(int).ravel()
    phase = (z/np.maximum(radius, 1.e-30)).ravel()**3
    end = int(x[-1]/.025+1.e-8)
    modes = [(h3, phase), (h6, phase**2)]

    def merit(image):
        val = np.sum(image*profile)
        grad = profile.copy()
        core = (op @ image @ op.T).ravel()
        dc = np.zeros_like(core)
        for weight, mode in modes:
            a = core*mode
            grouped = np.bincount(ring, a.real)+1j*np.bincount(ring, a.imag)
            grouped[end:] = 0.
            height = np.sqrt(abs(grouped)**2+1.e-12)
            val += weight*height[:end].sum()
            dc += weight*((grouped.conj()/height)[ring]*mode).real
        grad += op.T @ dc.reshape(len(x),len(x)) @ op
        v = image[outer]*gate
        norm = np.linalg.norm(v, ord=power)
        val += peak*norm
        grad[outer] += peak*gate*(v/max(norm, 1.e-30))**(power-1)
        return val, grad
    return merit


def trial_cost(pupil, **weights):
    cost = image_merit(pupil.x, **weights)
    def prepare(y, bz, jac):
        evaluate = pupil.model(y, bz, jac)
        return lambda d: evaluate(d, cost)
    return prepare


def settings(profile, record):
    """Verify the prior operating point and return pre-trim and final excitations."""
    if (record["schema"] != "normal-sixfold-v1" or record["controls"] != list(nf.SCALES)
            or record["seed"] != 28197 or record["count"] != 65536
            or nf.recipe(profile, np.asarray(record["start_A"])) != load_profile(PRIOR/"relay.json")):
        raise ValueError("Expected the previous Normal focus setting and installed controls")
    amps = np.array(record["stages"][-1]["accepted_A"][-1], float)
    before = nf.recipe(profile, amps)
    amps[nf.OL] += record["fine_ol_A"]
    return before, nf.recipe(profile, amps)


def refit_stages(fit, record, *, cuda=False):
    """Each stage starts with a clean field table, as in independent branch runs."""
    def configure(f, cfg):
        if "pupil" in cfg:
            pupil = TrialPupil(f, cuda=cuda, **cfg.pop("pupil"))
            cfg["trial_cost"] = trial_cost(pupil, **cfg.pop("merit"))

    trace = fit.trace
    field, last = trace.inner.copy(), trace.last.copy()
    amps = np.array(record["start_A"])
    stages = []
    for stage in record["stages"]:
        # Reusing incrementally updated Taylor coefficients across stages adds
        # roundoff to the very small steps used in the current Jacobian.
        trace.inner[:] = field
        trace.last[:] = last
        amps, result = nf.search(fit, amps, [stage], configure=configure)
        stages.extend(result)
    return dict(record, stages=stages)


def replay(out, record, *, refit=False, cache=None, cuda=False):
    profile = load_profile(default_fem_profile())
    before, final = settings(profile, record)
    if refit:
        if cache is None:
            raise ValueError("Refitting needs an entrance population cache path")
        fit, _ = nf.prepare(profile, cache, seed=record["seed"], count=record["count"])

        record = refit_stages(fit, record, cuda=cuda)
        before, final = settings(profile, record)
    out.mkdir(parents=True, exist_ok=True)
    # The validation program calls the secondary (pre-trim) setting "shifted".
    for key, data in (("checkpoint", record), ("shifted", before), ("relay", final)):
        with (out/(key+".json")).open("x", encoding="utf8") as file:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    from temsim.fem.resources import limit_worker
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=PRIOR.parent/"normal_sixfold/checkpoint.json")
    parser.add_argument("--refit", action="store_true", help="Repeat the local optimization")
    parser.add_argument("--gun-cache", type=Path)
    parser.add_argument("--cuda", action="store_true", help="Use CuPy for the trial FFTs during refit")
    args = parser.parse_args()
    if not args.cuda:
        limit_worker()
    replay(args.out, load_profile(args.checkpoint), refit=args.refit, cache=args.gun_cache, cuda=args.cuda)
