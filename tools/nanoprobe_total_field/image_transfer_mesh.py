"""Check independent refinement of the five transfer-lens fields with the objective held fixed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from temsim.fem import image_column as col, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root

if __package__:
    from .image_corrector_audit import ring
    from .image_corrector_fit import fit
else:
    from image_corrector_audit import ring
    from image_corrector_fit import fit


def check(profile, report, pitch):
    ol = pj.objective_current(profile, report)
    settings = load_profile(project_root()/"configs/physics/normal_projector_3d.json")
    entry = next(row for row in settings["branches"] if row["mode"] == "imaging")
    geometry = col.geometry(profile, "camera")
    _, spec = col.assemble(profile, geometry, ol, entry)
    base = col.blank(profile, geometry, ol)

    def strengths(step):
        return np.array([trapezoid(data[:,0]**2,base.z_mm[index])
                         for index,data in col.local_profiles(base.z_mm,step)])

    # Reproduce the integrated focusing of each round stage after remeshing.
    gains = np.sqrt(strengths(.5)/strengths(pitch))
    drives = {k: spec["currents_a"][k]*v for k,v in zip(col.ROUND,gains,strict=True)}
    fine = col.with_transfer(base,ol,drives,pitch)
    spec["currents_a"].update(drives)
    fine.meta["image_insert"] = spec
    solution = pj.calibrate(fine,geometry,"imaging",target=1.e5,objective_a=ol,drives=entry["drives_A"])
    tracer = pj.ProjectorTransport(fine,geometry,solution.currents_a,subdivide=2)
    cal = dict(solution.report(),image_corrector=spec)
    if len(cal["intermediate_planes"]["images"]) != 4:
        raise ValueError("Real image count changed")
    check = pj.verify_projector(tracer,solution)
    x = [spec["currents_a"]["HP1"],spec["currents_a"]["HP2"],spec["rotation_rad"]["HP2"]]
    return dict(pitch_mm=pitch,original_pitch_mm=.5,normalization="Fixed integral of Bz squared by stage",
                gains=dict(zip(col.ROUND,gains)),drives_A=drives,projection_A=solution.currents_a,
                focus=check,real_images=cal["intermediate_planes"]["images"],mesh=fine.meta["transfer_fem"],
                original_hex_nm=ring(tracer,cal),hex_fit=fit(tracer,cal,initial=x),
                refitted_hex_nm=ring(tracer,cal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report, _ = pj.trial_trace(args.illumination,profile)
    result = check(profile,report,.35)
    with args.output.open("x",encoding="utf8") as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
        fp.write("\n")
    print(result["original_hex_nm"],result["refitted_hex_nm"])


if __name__ == "__main__":
    main()
