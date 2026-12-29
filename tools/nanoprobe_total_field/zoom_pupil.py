"""Independent 30 mrad field checks on the current Normal B projector."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_zoom import TARGETS
from temsim.fem.resources import limit_worker
from temsim.fem.zoom_survey import survey


def measure(tracer, cal, diameter_um):
    """16 object directions, each with a chief ray and 16 mechanical inclinations."""
    if not np.isfinite(diameter_um) or diameter_um < 0.:
        raise ValueError("Invalid specimen diameter")
    target = cal["target"]
    phase = np.deg2rad(cal["zoom"]["target_rotation_deg"])
    unit = np.exp(2j*np.pi*np.arange(16)/16)
    obj = unit * (diameter_um/2000.)
    ideal = obj*target*np.exp(1j*phase)
    states = np.zeros((16, 17, 4))
    states[:, :, 0] = obj.real[:, None]
    states[:, :, 1] = obj.imag[:, None]
    states[:, 1:, 2] = unit.real*np.tan(.03)
    states[:, 1:, 3] = unit.imag*np.tan(.03)
    rays = tracer.trace(states.reshape(-1, 4), cal["energy_ev"], keep=0, check_turns=True)
    xy = rays.final_mm.reshape(16, 17, 2)
    camera = xy[:, :, 0]+1j*xy[:, :, 1]
    mask = rays.hit.reshape(16, 17)
    chief = mask[:, 0]
    hits = mask[:, 1:]
    paired = chief[:, None] & hits
    relative = abs(camera[:, 1:]-camera[:, :1])[paired]*1.e6/target
    absolute = abs(camera[:, 1:]-ideal[:, None])[hits]*1.e6/target
    ratio = camera[chief, 0]/ideal[chief] if diameter_um else np.empty(0)
    return dict(diameter_um=diameter_um, chief_hits=int(chief.sum()), hits=int(hits.sum()),
                rays=hits.size, paired=int(paired.sum()),
                radial_error_pct=100.*float(abs(abs(ratio)-1.).max()) if ratio.size else None,
                angle_error_deg=float(abs(np.angle(ratio, deg=True)).max()) if ratio.size else None,
                peak_nm=float(relative.max()) if relative.size else None,
                rms_nm=float(np.mean(relative**2)**.5) if relative.size else None,
                ideal_peak_nm=float(absolute.max()) if absolute.size else None,
                ideal_rms_nm=float(np.mean(absolute**2)**.5) if absolute.size else None)


def sweep(tracer, cal, diameter_um):
    """Probe interior field rings with pupil azimuths halfway between the edge checks."""
    if not np.isfinite(diameter_um) or diameter_um <= 0.:
        raise ValueError("No clear field to test")
    unit = np.exp(2j*np.pi*np.arange(16)/16)
    radii = np.arange(1, 5)*diameter_um/8000.
    tilts = np.array([10., 20., 30.])
    pos = radii[:, None]*unit
    slope = np.tan(tilts[:, None]*.001)*unit*np.exp(1j*np.pi/16)
    states = np.empty((4, 3, 16, 16, 4))
    states[..., 0] = pos.real[:, None, :, None]
    states[..., 1] = pos.imag[:, None, :, None]
    states[..., 2] = slope.real[:, None, :]
    states[..., 3] = slope.imag[:, None, :]
    rays = tracer.trace(states.reshape(-1, 4), cal["energy_ev"], keep=0, check_turns=True)
    counts = rays.hit.reshape(4, 3, 256).sum(axis=2)
    return [dict(target=cal["target"], radius_um=r*1000., tilt_mrad=tilt,
                 hits=int(counts[i, j]), rays=256)
            for i, r in enumerate(radii) for j, tilt in enumerate(tilts)]


def _write(output, rows):
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(profile, report, targets, output, *, selected_area_um=None, sweep_output=None):
    rows = []
    grid = []
    for m, comparison in targets.items():
        tracer, receipt = solve_projector(profile, report, "imaging", "camera", target=m,
                                          selected_area_um=selected_area_um)
        cal = receipt["calibration"]
        if cal.get("zoom", {}).get("band") != TARGETS[m]:
            raise ValueError("Expected the installed dual-gap Normal B beam")
        field = survey(tracer, receipt)
        clear = field["clear_30mrad_diameter_um"]
        for key, d in (("axis", 0.), ("half_reference", comparison/2.),
                       ("reference", comparison), ("clear", clear)):
            row = dict(target=m, plane=key, **measure(tracer, cal, d))
            if key == "clear" and (not clear or row["paired"] != row["rays"]):
                raise ValueError(f"Clipping at the reported 30 mrad field for {m}x")
            rows.append(row)
        print(m, rows[-2], rows[-1], flush=True)
        if sweep_output:
            grid.extend(sweep(tracer, cal, clear))
    _write(output, rows)
    if sweep_output:
        _write(sweep_output, grid)
        if any(r["hits"] != r["rays"] for r in grid):
            raise ValueError("Clipping within the sampled field. Inspect the sweep output.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incident", type=Path, help="Normal B illumination directory")
    parser.add_argument("output", type=Path, help="Pupil check CSV file")
    parser.add_argument("diameters", nargs="+", type=float,
                        help="Comparison diameters in micrometres, in ascending magnification order")
    parser.add_argument("--targets", nargs="+", type=int, choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--sa-aperture-um", type=float, help="Insert a selected-area aperture of this diameter")
    parser.add_argument("--sweep", type=Path, help="Also test 10, 20 and 30 mrad across the clear field")
    args = parser.parse_args()
    if (args.targets != sorted(set(args.targets)) or len(args.targets) != len(args.diameters)
            or args.output == args.sweep):
        parser.error("Use one diameter per ascending target and separate CSV outputs")
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    report, _ = trial_trace(args.incident, profile)
    check(profile, report, dict(zip(args.targets, args.diameters, strict=True)), args.output,
          selected_area_um=args.sa_aperture_um, sweep_output=args.sweep)


if __name__ == "__main__":
    main()
