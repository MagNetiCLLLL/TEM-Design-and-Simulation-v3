"""Open-beam census and waist survey on the separate 50 mm HAADF branch."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_crossovers import trace_with_crossovers
from temsim.fem.projector_turns import TURNED
from temsim.fem.resources import limit_worker


def summary(survey):
    """Keep minima and their brackets instead of the full envelope arrays."""
    return {k:v for k,v in survey.items() if k not in ("z_mm","rms_um")}


def evaluate(directory):
    profile = load_profile(default_fem_profile())
    report, arrivals = trial_trace(directory, profile)
    states = arrivals["end"].copy()
    states[:,:2] *= 1000.
    energy = arrivals["energy_eV"]
    weights = arrivals["current_uA"]
    if (states.shape != (report["sample"],4) or energy.shape != weights.shape
            or len(np.unique(arrivals["ray_ids"])) != len(states) or np.any(weights < 0.)
            or not np.isfinite(states).all() or not np.isfinite(energy).all()):
        raise ValueError("Invalid specimen arrivals")
    tracer, receipt = solve_projector(profile,report,"diffraction","haadf",target=50.)
    calibration, geometry = receipt["calibration"], tracer.geometry
    if ("image_corrector" in calibration or geometry.detector != "haadf"
            or (geometry.inner_mm,geometry.outer_mm)!=(2.,11.)):
        raise ValueError("Expected the independent 2-11 mm HAADF branch")
    print("Calibration",calibration["intermediate_planes"],receipt["validation"],flush=True)
    print("Open beam",len(states),"rays",len(tracer.z),"steps",flush=True)
    # Change only the receiver hit mask to measure the entire disk. All physical
    # bore and aperture checks are retained. Restore the true annulus below.
    tracer.geometry = replace(geometry,inner_mm=0.)
    try:
        tracks, disk = trace_with_crossovers(tracer,states,energy,weights,calibration,keep=0,batch=1024)
    finally:
        tracer.geometry = geometry
    arrived = tracks.stop_index == -1
    radius = np.hypot(*tracks.final_mm.T)
    annulus = arrived & geometry.active(*tracks.final_mm.T)
    hole = arrived & (radius < geometry.inner_mm)
    outside = arrived & (radius > geometry.outer_mm)
    stopped = tracks.stop_index >= 0
    turned = tracks.stop_index == TURNED
    if (not np.array_equal(tracks.hit,annulus|hole)
            or not np.all(stopped|turned|hole|annulus|outside)):
        raise ValueError("Incomplete HAADF census")
    def count(which):
        return dict(rays=int(np.count_nonzero(which)),current_pA=float(weights[which].sum()*1.e6))
    census = dict(specimen=count(np.ones(len(weights),bool)), blocked=count(stopped), turned=count(turned),
                  beyond_outer_edge=count(outside), central_hole=count(hole), detected=count(annulus),
                  envelope_disk=count(tracks.hit))
    print(census,flush=True)
    active = dict(count(annulus),status="UNRESOLVED",reason="Fewer than three positive-current HAADF hits")
    if np.count_nonzero(annulus & (weights>0.))>=3:
        # Trace only the true annulus subset a second time to recover its
        # history moments. Do not add these rays to the physical census.
        again, selected = trace_with_crossovers(tracer,states[annulus],energy[annulus],weights[annulus],
                                               calibration,keep=0,batch=1024)
        if not again.hit.all() or not np.allclose(again.final_mm, tracks.final_mm[annulus],atol=1.e-10,rtol=0.):
            raise ValueError("HAADF histories did not reproduce")
        active = summary(selected)
    return dict(schema="legacy-haadf-open-beam-v1",
                scope="Separate straight 50 mm HAADF diffraction branch. No projection insert or Si scattering. "
                      "Lab scale from independent symmetric pencils. Imaging conjugates are B=0, diffraction "
                      "conjugates are A=0. The full-disk survey includes central-hole rays for envelope analysis "
                      "only. Physical counts and current are restricted to the 2-11 mm annulus.",
                incident_landings_sha256=report["landings_sha256"], field_sha256=report["field_sha256"],
                receiver=dict(inner_mm=geometry.inner_mm,outer_mm=geometry.outer_mm,z_mm=geometry.detector_z_mm),
                calibration=calibration, laboratory=receipt["validation"], census=census,
                receiver_disk_waists=summary(disk), physical_annulus_waists=active,
                radius_range_mm=[float(radius[arrived].min()),float(radius[arrived].max())] if arrived.any() else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path,help="Current GUI illumination output")
    parser.add_argument("output",type=Path,help="New JSON report path")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    result = evaluate(args.illumination)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
