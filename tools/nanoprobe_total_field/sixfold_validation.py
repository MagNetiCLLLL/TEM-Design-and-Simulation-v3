"""Measure the fixed-current Normal probe and isolate its series objective trim."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import fft, ndimage
from scipy.optimize import minimize

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker

if __package__:
    from . import focus_validation as fv, normal_wave as nw, normal_column, normal_figures, sixfold_figure
    from .sixfold_search import PRIOR, settings
else:
    import focus_validation as fv
    import normal_wave as nw
    import normal_column
    import normal_figures
    import sixfold_figure
    from sixfold_search import PRIOR, settings


def verify_settings(root):
    before, final = settings(load_profile(default_fem_profile()), load_profile(root/"checkpoint.json"))
    if before != load_profile(root/"shifted.json") or final != load_profile(root/"relay.json"):
        raise ValueError("The installed drives do not match the selected checkpoint")


def measure(root, case):
    verify_settings(root)
    if case == "check":
        return nw.solve(root, "after", alternate=True)
    if case not in ("after", "pretrim"):
        raise ValueError("Expected a full-power pre-trim or final population")
    rays, row, state = fv.population(root, shifted=case == "pretrim")
    waist, _ = fv.center(state, rays)
    row.update(dz_nm=0., specimen_z_mm=state.z_m*1.e3, observation_mm=state.z_m*1.e3,
               rms_focus_offset_nm=waist)
    print("RMS focus relative to the specimen (nm)", waist, flush=True)
    return nw.evaluate(root/("wave_"+case), rays, row, case)


def refine_peak(path, threshold=1.):
    """Refine sampled outer maxima by local Fourier interpolation including the cut."""
    with np.load(path/"wave.npz", allow_pickle=False) as data:
        x = data["x_nm"]
        cx, cy = data["centroid_xy_nm"]
        step = x[1]-x[0]
        density = data["intensity_uA"]*1.e6/step**2
    dx, dy = x-cx, x-cy
    radius = np.hypot(dx, dy[:, None])
    outer = np.where(radius > threshold, density, 0.)
    if outer.max() <= 0.:
        raise ValueError("No peak in the outer region")
    iy, ix = np.where((outer == ndimage.maximum_filter(outer, size=5)) & (outer > .65*outer.max()))
    ids = np.argsort(-outer[iy, ix])[:25]
    iy, ix = iy[ids], ix[ids]
    starts = np.c_[radius[iy, ix], np.arctan2(dy[iy], dx[ix])]
    freq = fft.fftfreq(len(x), step)
    use = np.flatnonzero(abs(freq) < 34.)
    spectrum = fft.fft2(density, norm="forward")
    coeff = spectrum[np.ix_(use, use)]
    spectrum[np.ix_(use, use)] = 0.
    freq = 2j*np.pi*freq[use]

    def objective(v):
        r, angle = v
        co, si = np.cos(angle), np.sin(angle)
        ex = np.exp((cx-x[0]+r*co)*freq)
        ey = np.exp((cy-x[0]+r*si)*freq)
        w = coeff @ ex
        fx, fy = (ey @ (coeff @ (freq*ex))).real, ((freq*ey) @ w).real
        return -(ey @ w).real, -np.array([co*fx+si*fy, r*(co*fy-si*fx)])

    peaks = []
    for r, theta in starts:
        result = minimize(objective, [r, theta], method="L-BFGS-B", jac=True,
                          bounds=[(max(threshold, r-.012), r+.012), (theta-.020, theta+.020)],
                          options=dict(ftol=1.e-14))
        peaks.append((-float(result.fun), *result.x))
    height, r, theta = max(peaks)
    omitted = float(abs(spectrum).sum())
    if omitted > 1.e-6 or height+omitted+1.e-10 < outer.max():
        raise ValueError("Insufficient spatial bandwidth for the peak check")
    return dict(pixel_pA_nm2=outer.max(), interpolated_pA_nm2=height, radius_nm=r,
                angle_deg=np.degrees(theta), candidates=len(peaks), omitted_bound_pA_nm2=omitted)


def through_focus(root):
    """Refit aberrations at matched offsets from the two geometric RMS waists."""
    verify_settings(root)
    out = root/"analysis"
    out.mkdir(exist_ok=True)
    offsets = np.array([-100., -50., -10., -1., 0., 1., 10., 50., 100.])
    results = {}
    for case in ("pretrim", "final"):
        rays, info, field = fv.population(root, shifted=case == "pretrim")
        center, _ = fv.center(field, rays)
        fits = fv.planes.scan(field, rays, center+offsets, spots=False)
        results[case] = dict(ol_A=info["ol_A"], rms_focus_offset_nm=center,
                             field_sha256=info["field_sha256"], landings_sha256=info["landings_sha256"],
                             audit=fv.planes.audit(field, rays), fits=fits)
        print(case, center, flush=True)
        del rays
    nw._save(out/"focus.json", dict(offsets_from_waist_nm=offsets.tolist(), **results))


def compare(root):
    verify_settings(root)
    folder = root/"analysis"
    folder.mkdir(exist_ok=True)
    paths = dict(previous=PRIOR/"wave_after", pretrim=root/"wave_pretrim", final=root/"wave_after",
                 previous_alternate=PRIOR/"check_after", final_alternate=root/"check_after")
    rows = {name:fv.checked(path) for name, path in paths.items()}
    comparison = nw.paired(rows["previous"], rows["final"])
    alternate = nw.paired(rows["previous_alternate"], rows["final_alternate"])
    nw.paired(rows["pretrim"], rows["final"])
    checks = {k:refine_peak(p) for k, p in paths.items()}
    for k, v in rows.items():
        if abs(checks[k]["pixel_pA_nm2"]-v["wave"]["tails"]["1.00"]["peak_pA_nm2"]) > 1.e-8:
            raise ValueError("Archived and remeasured outer peaks disagree")
    shift = rows["final"]["rms_focus_offset_nm"]-rows["pretrim"]["rms_focus_offset_nm"]
    delta = rows["final"]["ol_A"]-rows["pretrim"]["ol_A"]
    if (not np.isclose(delta, load_profile(root/"checkpoint.json")["fine_ol_A"], rtol=0., atol=2.e-15)
            or not np.isfinite(shift) or shift*delta <= 0.):
        raise ValueError("The isolated series adjustment did not move the RMS focus as expected")
    report = dict(objective_delta_A=delta, rms_focus_shift_nm=shift, peak_checks=checks,
                  wave_sha256={k:v["wave_sha256"] for k, v in rows.items()})
    nw._save(folder/"verification.json", report)
    nw._save(folder/"comparison.json", comparison)
    nw._save(folder/"unrotated.json", alternate)


def figures(root):
    names = ("C50 and focus", "Sixfold and halo")
    normal_figures.draw_comparison(root, previous=PRIOR, names=names)
    normal_column.draw(root, previous=PRIOR, names=names)
    sixfold_figure.draw(root, PRIOR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case", choices=["after", "pretrim", "check", "focus", "compare", "figures"])
    args = parser.parse_args()
    limit_worker()
    if args.case == "compare":
        compare(args.root)
    elif args.case == "focus":
        through_focus(args.root)
    elif args.case == "figures":
        figures(args.root)
    else:
        measure(args.root, args.case)
