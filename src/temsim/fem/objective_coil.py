"""Round objective lens with a solved main winding and auxiliary annuli.

The P2 magnetostatic solution supplies A_phi at 2.82 mm inside the bore.
Regular Fourier–Bessel modes recover the flux and both magnetic components.
Only the incident objective field is replaced. Other lenses keep their own responses.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import betainc, i0e, i1e

from temsim.paths import bundled_root


SCHEMA = "objective-coil-fem-v1"
CENTER_MM = 1599.2
START_MM = 1588.2273271070312
BASIS = bundled_root() / "docs/nanoprobe/data/large_angle_coil/basis.npz"


def read_basis(path=BASIS):
    with np.load(path, allow_pickle=False) as data:
        details = json.loads(str(data["metadata"]))
        radius = float(data["radius_mm"])
        length = float(data["period_mm"])
        samples = data["a_Tm"]
    if (details["center_mm"] != CENTER_MM or details["support_mm"][0] != START_MM
            or details["model"] != "isolated-linear-axisymmetric-P2"
            or radius != 2.82 or length != 64. or samples.shape != (4096, 8)
            or not np.isfinite(samples).all() or max(details["relative_residuals"]) > 1.e-7):
        raise ValueError("Invalid objective coil FEM response")
    # Positive frequencies for exp(i k z). A_phi(r) is proportional
    # to I1(k r) with a linear-in-r zero mode. The high-frequency
    # cutoff guards against amplifying element noise at the last ring.
    fft = np.fft.rfft(np.fft.ifftshift(samples, axes=0), axis=0)[:321]*(2./len(samples))
    fft[0] *= .5
    return fft


def response(z_mm, r_mm, spectrum):
    """Return radial, axial and A-phi responses in T, T and T m."""
    z = np.asarray(z_mm, float)-CENTER_MM
    r = np.asarray(r_mm, float)
    if (z.ndim != 1 or r.ndim != 1 or np.any(abs(z) >= 32.) or np.any(r < 0.)
            or np.any(r > 2.880001) or not np.isfinite(r).all() or not np.isfinite(z).all()):
        raise ValueError("Outside objective field export")
    k = np.arange(1, len(spectrum))*2.*np.pi/64.
    p = np.exp(1j*np.outer(z, k))*spectrum[None, 1:]
    kr = np.outer(k, r)
    kw = k[:, None]*2.82
    scale = np.exp(kr-kw)/i1e(kw)
    radial = scale*i1e(kr)
    base = spectrum[0].real/2.82
    az = p.real @ radial+base*r
    br = p.imag @ (k[:, None]*1000.*radial)
    bz = p.real @ (k[:, None]*1000.*scale*i0e(kr))+2000.*base
    return br, bz, az


def component(nodes, radii, angles, spectrum):
    """Apply the objective window to A_phi, retaining the radial edge term."""
    z = np.asarray(nodes)*1.e3
    br, bz, az = response(z, np.asarray(radii)*1.e3, spectrum)
    # A one-mm C5 ramp inside the hard window. Derivatives through
    # order five vanish at both ends, including between field knots.
    x = np.clip(z-START_MM, 0., 1.)[:, None]
    w = betainc(6, 6, x)
    br = br*w-1000.*2772.*(x*(1.-x))**5*az
    theta = np.arange(angles)*(2*np.pi/angles)
    out = np.empty((*br.shape, angles, 3))
    out[..., 0] = br[..., None]*np.cos(theta)
    out[..., 1] = br[..., None]*np.sin(theta)
    out[..., 2] = (w*bz)[..., None]
    return out


def specification(main, coil_at, *, substeps=4, path=BASIS):
    values = np.asarray(coil_at, float)
    if (values.shape != (7,) or not np.isfinite(values).all()
            or isinstance(main, bool) or not isinstance(main, (int, float, np.floating)) or not np.isfinite(main)
            or type(substeps) is not int or substeps not in (1, 2, 4, 8, 16)):
        raise ValueError("Require a finite series current, seven ring ampere-turns and a valid step count")
    return dict(schema=SCHEMA, main_A=float(main), coil_at=values.tolist(), rk_substeps=substeps,
                basis_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def apply_coils(study, settings, spec, *, path=BASIS):
    """Zero both archived OL packs before inserting the complete P2 response."""
    main = {k: v for k, v in settings.items() if k.startswith("objective_lens/")}
    if (not isinstance(spec, dict) or len(main) != 2
            or any(value != spec.get("main_A") for value in main.values())
            or spec != specification(spec["main_A"], spec.get("coil_at"),
                                     substeps=spec.get("rk_substeps"), path=path)):
        raise ValueError("The FEM response, OL series current or auxiliary specification has changed")
    for key in main:
        w = study.windows[key]
        if (w["window_from_tip_mm"][0] != START_MM or w["bore_radius_mm"] != 2.88
                or w["gap_from_tip_mm"] != [1596.5, 1601.9]):
            raise ValueError("Rebuild the coil response for this lens")
    table = study.compose(settings | dict.fromkeys(main, 0.))
    spectrum = read_basis(path) @ np.r_[spec["main_A"], spec["coil_at"]]
    z = table["z_m"]
    first = np.searchsorted(z, .001*START_MM)
    field = table["polar_field_T"].copy()
    field[first:] += component(z[first:], table["radii_m"], field.shape[2], spectrum)
    identity = json.dumps([str(table["field_sha"]), spec], sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return dict(table, polar_field_T=field, field_sha=np.array(digest), objective_field=spec,
                coil_spectrum=spectrum, winding_only_T=table["polar_field_T"])
