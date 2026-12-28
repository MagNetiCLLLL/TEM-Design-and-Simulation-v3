"""Measure image-side transfer matrices and the signed radial part of the corrected aberration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import image_column as col, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker

if __package__:
    from .image_corrector_fit import rays
else:
    from image_corrector_fit import rays


def coefficients(tr, cal):
    # Fourier zeroth component of the complex polar ray displacement. Include
    # defocus in the regression so residual first-order error stays separate.
    phi = np.arange(24)*np.pi/12
    u = np.linspace(.001,.030,30)
    frame = rays(tr,cal,u[:,None],phi,cal["energy_ev"])[0]
    orders = [1,3,5,7,9]
    design = (u[:,None]/.030)**orders
    radial = np.mean(frame.real,axis=1)
    fit = np.linalg.lstsq(design,radial,rcond=None)[0]
    terms = fit*1.e-6/.030**np.array(orders)
    return dict(radial_mm={f"C{n}0": v for n,v in zip(orders,terms,strict=True)},
                fitted_radial_rms_nm=float(np.mean((radial-design@fit)**2)**.5),
                canonical_mrad=(1000*u).tolist(),radial_nm=radial.tolist(),
                nonradial_rms_nm=np.sqrt(np.mean(abs(frame-radial[:,None])**2,axis=1)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report,_ = pj.trial_trace(args.illumination,profile)
    settings = pj._normal_settings(profile,report,"imaging","camera",1.e5,
                                   pj.objective_current(profile,report),300000.,original_insert=True)
    if settings is None or settings[0]["schema"] != "normal-b-projection-v3":
        raise ValueError("Use the Normal B physical column")
    config,row = settings
    ol = config["objective_A"]
    geometry = col.geometry(profile,"camera")
    field, _ = col.assemble(profile,geometry,ol,row)
    sol = pj.calibrate(field,geometry,"imaging",objective_a=ol,drives=row["drives_A"])
    tr = pj.ProjectorTransport(field, geometry, sol.currents_a,subdivide=2)
    result = dict(scope="Signed radial Fourier mean of the co-rotating object displacement. "
                        "A polynomial fit on the stated angular interval, with C10 as defocus. "
                        "Anisotropic terms are outside this fit. Matrices use mm and unit momentum.")
    matrices = {}
    for name,plane in col.CENTRES.items():
        block = np.array([np.interp(plane,sol.z_mm,v) for v in
                         (sol.a,sol.b_mm,sol.c_per_mm,sol.d)]).reshape(2,2)
        matrices[name] = block.tolist()
    result.update(sample_to_stage=matrices,
                  HP1_to_HP2=(matrices["HP2"]@np.linalg.inv(matrices["HP1"])).tolist())
    result["powered"] = coefficients(tr,sol.report())
    tr.hexes[:,3:] = 0.
    result["unpowered"] = coefficients(tr,sol.report())
    with args.output.open("x",encoding="utf8") as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
        fp.write("\n")
    print(result["powered"]["radial_mm"],result["unpowered"]["radial_mm"])


if __name__ == "__main__":
    main()
