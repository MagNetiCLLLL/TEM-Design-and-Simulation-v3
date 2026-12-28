"""Integrate angular harmonics directly in polar coordinates on the stored square."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

if __package__:
    from .sixfold_validation import PRIOR, fv, nw
else:
    from sixfold_validation import PRIOR, fv, nw


def integrate(x, current, center, *, angles=2048, order=10, refine=2, width=.025, higher=False):
    """Clip each angular ray at the image boundary. Retain the common total current."""
    step = x[1]-x[0]
    size = len(x)*refine
    density = current/(current.sum()*step**2)
    if refine != 1:
        density = signal.resample(signal.resample(density, size, axis=0), size, axis=1)
    coeff = ndimage.spline_filter(density, order=5, mode="grid-wrap")
    cx, cy = center
    theta = (np.arange(angles)+.5)*(2.*np.pi/angles)
    mode = np.exp(3j*theta)
    harmonics = [mode, mode*mode]
    if higher:
        harmonics.extend((mode**3, mode**4))
    co, si = np.cos(theta), np.sin(theta)

    def edge(c, direction):
        lo, hi = x[0]-.5*step-c, x[-1]+.5*step-c
        return np.where(direction < 0., lo, hi)/direction

    boundary = np.minimum(edge(cx, co), edge(cy, si))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    rows = []
    for start in np.arange(0., boundary.max(), width):
        half = .5*np.clip(boundary-start, 0., width)
        r = start+(1.+nodes[:, None])*half
        coords = np.stack([cy-x[0]+r*si, cx-x[0]+r*co])*(refine/step)
        values = ndimage.map_coordinates(coeff, coords, order=5, mode="grid-wrap", prefilter=False)
        power = (weights @ (r*values))*half*(2.*np.pi/angles)
        rows.append((power.sum(), *(abs(power @ m) for m in harmonics)))
    sums = np.sum(rows, axis=0)
    if not np.all(np.isfinite(sums)) or abs(sums[0]-1.) > 1.e-6:
        raise ValueError(f"Polar quadrature recovered {sums[0]:.10f} of the image current")
    result = dict(angles=angles, radial_nodes=order, refinement=refine, width_nm=width,
                  power_fraction=sums[0], third_fraction=sums[1], sixth_fraction=sums[2])
    if higher:
        result.update(ninth_fraction=sums[3], twelfth_fraction=sums[4])
        # Sum complete annuli only when the 1 nm cut is an annulus boundary.
        cut = round(1./width)
        if abs(cut*width-1.) < 1.e-12:
            keys = ("power_fraction", "third_fraction", "sixth_fraction", "ninth_fraction", "twelfth_fraction")
            result["outside_1nm"] = dict(zip(keys, np.sum(np.asarray(rows)[cut:], axis=0)))
    return result


def audit(root):
    data = {}
    for name, path in (("previous", PRIOR/"wave_after"), ("final", root/"wave_after"),
                       ("previous_alternate", PRIOR/"check_after"), ("final_alternate", root/"check_after"),
                       ("pretrim", root/"wave_pretrim")):
        report = fv.checked(path)
        with np.load(path/"wave.npz", allow_pickle=False) as file:
            args = (file["x_nm"], file["intensity_uA"], file["centroid_xy_nm"])
        coarse = integrate(*args, angles=1536, order=8)
        fine = integrate(*args)
        print(name, coarse, fine, flush=True)
        data[name] = dict(wave_sha256=report["wave_sha256"], coarse=coarse, fine=fine)
    nw._save(root/"analysis/polar.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    nw.limit_worker()
    audit(args.root)
