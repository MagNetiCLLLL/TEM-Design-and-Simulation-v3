"""Refine the fixed-aperture Normal relay against the unrotated 100k pupil.

The checkpoint stores a feasible starting step from the earlier sixfold
relay, two solutions of a local geometric search and their interpolation.
The fit uses FFT adjoints. Only a fresh illumination and wave replay measures
the final probe, since changing drives also changes the angular support.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.signal import resample
from scipy.special import j1

from temsim.fem import large_angle_wave as wave
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.paths import bundled_root

if __package__:
    from . import normal_focus_fit as nf
    from .geometric_fit import GeometricResidual
    from .normal_halo_audit import BASELINE, _trace
    from .sixfold_search import TrialPupil
else:
    import normal_focus_fit as nf
    from geometric_fit import GeometricResidual
    from normal_halo_audit import BASELINE, _trace
    from sixfold_search import TrialPupil


CHECKPOINT = bundled_root()/"docs/nanoprobe/data/normal_halo/checkpoint.json"
WIDTH = 6.144
CUTS = (.0558, .2815, .5, .75, 1., 1.25, 1.5, 2.)


def recipe(profile, record):
    """Recover the selected physical currents without repeating an optimizer."""
    if (record["schema"] != "normal-halo-v1" or record["controls"] != list(nf.SCALES)
            or (record["seed"], record["count"]) != (28197, 65536)
            or nf.recipe(profile, record["start_A"]) != load_profile(BASELINE/"relay.json")):
        raise ValueError("Wrong initial Normal solution or training population")
    nf.recipe(profile, record["base_A"])
    f = record["fraction"]
    a, b = (np.asarray(branch["accepted_A"], float) for branch in record["branches"])
    for values in (a, b):
        nf.recipe(profile, values)
    if not 0. <= f <= 1.:
        raise ValueError("Extrapolation outside the fitted relay pair")
    return nf.recipe(profile, (1.-f)*a+f*b)


def transfer(fit, rays):
    """Map changes from the training trace to the measured entrance coordinates."""
    radius = np.linalg.norm(fit.trace.initial[:, 2:], axis=1).max()
    energy = fit.weights @ fit.trace.energy

    def basis(entrance, energies):
        b = wave._basis(entrance[:, 2:]/radius, wave._powers(9))
        return np.column_stack([b, b[:, :10]*(energies-energy)[:, None]])

    target = basis(rays["entrance"], rays["energy_eV"])
    training = basis(fit.trace.initial, fit.trace.energy)
    root = np.sqrt(fit.weights[:, None])
    back = np.linalg.pinv(training*root)*root.T

    def project(delta):
        values = target @ (back @ delta.reshape(len(training), -1))
        return values.reshape(len(target), *delta.shape[1:])

    return project


def disk_gradients(n, cx, cy):
    """Derivative of current outside each circle for a fixed unit-flux image."""
    freq = np.fft.fftfreq(n, WIDTH/n)
    u = 2*np.pi*np.hypot(freq, freq[:, None])
    phase = np.exp(2j*np.pi*(cx*freq+cy*freq[:, None]))
    gradients = []
    for radius in CUTS:
        j = 2*j1(u*radius)/np.maximum(u*radius, 1.e-30)
        j[0, 0] = 1.
        gradients.append(-np.fft.fftshift(np.fft.fft2(phase*j).real)*np.pi*radius**2/WIDTH**2)
    return np.array(gradients)


def peak_operators(image, cx, cy):
    """Freeze a set of local maximum locations, including maxima at the 1 nm cut."""
    m, n = 1536, len(image)
    axis = (np.arange(m)-m//2)*WIDTH/m
    fine = resample(resample(image, m, axis=0), m, axis=1)*(n/m)**2
    r = np.hypot(axis-cx, axis[:, None]-cy)
    outer = np.where(r >= 1., fine, 0.)
    iy, ix = np.where((outer == ndimage.maximum_filter(outer, size=7)) & (outer > .71*outer.max()))
    ids = np.argsort(-outer[iy, ix])[:32]
    dx, dy = axis[ix[ids]]-cx, axis[iy[ids]]-cy
    radius = np.hypot(dx, dy)
    scale = np.where(radius < 1.004, 1./radius, 1.)
    freq = np.fft.fftfreq(n, WIDTH/n)

    def op(x):
        return np.fft.fftshift(np.fft.fft(np.exp(2j*np.pi*x[:, None]*freq)), axes=1).real/WIDTH

    return op(dx*scale+cx), op(dy*scale+cy)


def merit(gradients, operators, *, core, tail, peak):
    """Use continuous disk integrals and a smooth maximum over the outer lobes."""
    factors = [core, 3., 4., 9., tail*105., tail*15., tail*38., tail*36.]
    profile = np.einsum("i,ijk->jk", factors, gradients)
    a, b = operators

    def loss(image):
        samples = (b @ image*a).sum(axis=1)
        height = np.linalg.norm(samples, ord=48)
        coeff = peak*(samples/max(height, 1.e-30))**47
        return (profile*image).sum()+peak*height, profile+b.T @ (coeff[:, None]*a)

    return loss


def refine(fit, rays, record, *, cuda=False):
    """Repeat the two local searches starting at the recorded nonlinear step."""
    start = np.asarray(record["start_A"])
    fit.anchor(start)
    project = transfer(fit, rays)
    # Reuse the actual baseline landing for each ray. Project only the change.
    amps = np.asarray(record["base_A"])
    y, jac, waist, dz = fit.derivative(amps, symmetric_step=1.e-5)
    end = rays["end"]+project(y-fit.base)
    response = project(jac)
    w = rays["current_uA"]/rays["current_uA"].sum()
    source = SimpleNamespace(initial=rays["entrance"], energy=rays["energy_eV"])
    pupil = SimpleNamespace(trace=source, weights=w, merit=GeometricResidual(source.initial, source.energy, w))
    trial = TrialPupil(pupil, 128, pixels=400, width=WIDTH, cuda=cuda, measured=True)
    # Eight well-conditioned geometric directions, approximately one pm per unit.
    flat = (response[:, :2]*np.sqrt(w[:, None, None])).reshape(-1, len(amps))
    penalty = np.diag([.001]*8+[.00001]+[.001]*6)
    transform = np.linalg.inv(np.linalg.qr(np.vstack([flat, penalty]), mode="r"))
    small = transform @ np.linalg.svd(flat @ transform, full_matrices=False)[2].T[:, :8]*.001
    third = nf.terms(pupil, end, response @ small)[2]
    fit.trace(amps, fit.ids[:1])
    adjoint = trial.model(end, fit.trace.inner[-1, 0, 2], response[:, :2] @ small, geometric_only=True)
    im = adjoint(np.zeros(8))
    center = im.sum(0) @ trial.x, im.sum(1) @ trial.x
    gradients = disk_gradients(len(im), *center)
    operators = peak_operators(im, *center)
    branches = []
    for branch in record["branches"]:
        cost = merit(gradients, operators, **{k: branch[k] for k in ("core", "tail", "peak")})

        def objective(x):
            value, slope = adjoint(x, cost)
            weight = branch["trust"]*1.e-3
            t = third[:, 0]+third[:, 1:] @ x
            penalty3 = branch["third"]*2/.01
            return (value+weight*(x @ x)+penalty3*(t @ t),
                    slope+2*weight*x+2*penalty3*(t @ third[:, 1:]))

        result = minimize(objective, np.zeros(8), jac=True, method="BFGS",
                          tol=1.e-7, options=dict(maxiter=18))
        if not np.isfinite(result.fun) or result.fun > objective(np.zeros(8))[0]:
            raise ValueError("Unsuccessful local halo refinement")
        candidate = nf.restore(fit, amps, (y, jac, waist, dz), small @ result.x)
        branches.append(dict(branch, accepted_A=candidate.tolist()))
    return dict(record, branches=branches)


def main():
    from temsim.fem.resources import limit_worker
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--refit", action="store_true", help="Recompute the local optimization at the base currents")
    parser.add_argument("--gun-cache", type=Path)
    parser.add_argument("--cuda", action="store_true", help="Use CuPy for trial FFTs")
    args = parser.parse_args()
    if not args.cuda:
        limit_worker()
    profile = load_profile(default_fem_profile())
    record = load_profile(args.checkpoint)
    final = recipe(profile, record)
    if args.refit:
        if not args.gun_cache:
            parser.error("--refit needs a separate --gun-cache path for the training population")
        _, _, rays = _trace(BASELINE/"default_100k")
        fit, _ = nf.prepare(profile, args.gun_cache, seed=record["seed"], count=record["count"])
        record = refine(fit, rays, record, cuda=args.cuda)
        final = recipe(profile, record)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("checkpoint", record), ("relay", final)):
        (args.out/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
