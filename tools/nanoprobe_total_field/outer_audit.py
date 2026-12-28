"""Integrate the full mapped-pupil intensity over a continuous circular detector.

This checks subpixel containment using the periodic trigonometric interpolant
on the original field of view. It does not add any new physical information.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, fftfreq, ifftshift
from scipy.optimize import brentq
from scipy.special import j1

if __package__:
    from .geometric_wave import _paired, _read_wave
else:
    from geometric_wave import _paired, _read_wave


def disk_integrator(x, current, center):
    """Group Fourier coefficients by integer squared radius, preserving centroid phase."""
    n = len(x)
    pitch = float(x[1]-x[0])
    width = pitch*n
    if (n % 2 or current.shape != (n, n) or pitch <= 0.
            or not np.allclose(x, np.arange(-n//2, n//2)*pitch, rtol=0., atol=1.e-10)
            or not np.isfinite(current).all() or current.min() < 0. or current.sum() <= 0.
            or not np.isfinite(center).all()):
        raise ValueError("Use an even square field with centered uniform physical coordinates")
    indices = np.rint(fftfreq(n)*n).astype(int)
    transform = fft2(ifftshift(current))/current.sum()
    if np.max(np.abs(transform[n//2])) > 1.e-10 or np.max(np.abs(transform[:, n//2])) > 1.e-10:
        raise ValueError("Resolve the intensity bandwidth before continuous interpolation")
    for dim, shift in enumerate(center):
        phase = np.exp(2j*np.pi*indices*shift/width)
        transform *= phase if dim == 0 else phase[:, None]
    k2 = indices*indices
    grouped = np.bincount((k2[:, None]+k2).ravel(), weights=transform.real.ravel())
    if not np.isclose(grouped[0], 1., rtol=1.e-12, atol=1.e-14):
        raise ArithmeticError("The zero-frequency term lost beam current")
    # The disk average of exp(i k.r) is 2 J1(|k| R)/(|k| R), bounded by one.
    # Discard only numerical roundoff with a known bound on the missing mass.
    keep = abs(grouped) >= 1.e-14
    omitted = float(np.sum(abs(grouped[~keep])))
    if omitted > 1.e-8:
        raise ArithmeticError("Insufficient precision for enclosed current")
    freq = np.sqrt(np.flatnonzero(keep)[1:])*2*np.pi/width
    amplitudes = grouped[keep][1:]
    limit = width*.5-max(abs(float(v)) for v in center)

    def enclosed(radius):
        if not 0. <= radius <= limit:
            raise ValueError("The requested circle crosses the edge of the field")
        if radius == 0.:
            return 0.
        kr = freq*radius
        return float(np.pi*(radius/width)**2*(grouped[0]+amplitudes @ (2*j1(kr)/kr)))

    return enclosed, omitted


def describe(row, raw):
    x, current, center = raw
    enclosed, bound = disk_integrator(x, current, center)
    tails = {}
    for key in ("0.25", "0.50", "0.75", "1.00", "1.25", "1.50", "2.00"):
        fraction = 1.-enclosed(float(key))
        tails[key] = dict(fraction=fraction, current_pA=fraction*row["source"]["sample_pA"])
    result = {}
    for p in (50, 80, 95, 99):
        r = brentq(lambda r: enclosed(r)-p*.01, 0., 2., xtol=1.e-12)
        result[f"d{p}_nm"] = 2*r
    return dict(result, outer=tails, roundoff_omission_bound=bound,
                wave_sha256=row["wave_sha256"], landings_sha256=row["landings_sha256"])


def audit(before, after):
    old, first = _read_wave(before)
    new, second = _read_wave(after)
    _paired(old, new)
    return dict(schema="outer-continuous-disk-v1",
                scope="Integrate the periodic Fourier interpolant of each stored intensity around its "
                      "own current centroid. The original fields and intensities stay unchanged. "
                      "The omission bound covers dropped coefficients only, excluding model and grid errors.",
                before=describe(old, first), after=describe(new, second))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report path")
    report = audit(args.before, args.after)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
