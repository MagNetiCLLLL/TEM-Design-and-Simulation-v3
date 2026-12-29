"""Quantify sensitivity to the bore interpolation and compare fixed-current Cc."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem import image_bore, image_cartridge as mc
from temsim.fem.resources import limit_worker

if __package__:
    from .cartridge_fit import (starting, installed, initial, ImagingFit, load,
                                evaluate, chromatic_terms)
else:
    from cartridge_fit import (starting, installed, initial, ImagingFit, load,
                               evaluate, chromatic_terms)


def check(basis):
    base,ref,ol,g,old=starting()
    entry=installed()["branches"][0]
    x,y=initial(entry)
    output=dict(model=basis[1]["bore_sha256"], local=basis[1]["local_sha256"],
                scope="Installed and unmatched use the same drives and same axial flux density. "
                      "Unmatched removes only the constraint on the external spline point. "
                      "Only the installed condition is used in transport. Cc uses kinetic energy.")
    for label,match in (("installed",True),("unmatched",False)):
        field=mc.apply(base,ol,entry["cartridge_A"],basis[2],match_axis=match)
        if match:
            axial=field.bz_t_per_a
        elif not np.array_equal(axial,field.bz_t_per_a):
            raise ValueError("Unexpected change in the axis field")
        s=base.radii_mm**2
        tube=(field.bz_t_per_a_r[:,:,0]-base.bz_t_per_a_r[:,:,0])*ol
        full=CubicSpline(s,tube,axis=1)
        bore=CubicSpline(s[:4],tube[:,:4],axis=1)
        r2=np.linspace(0.,mc.hardware()["inner_mm"],65)**2
        study=ImagingFit(field,g,ol,entry["hp2_rad"],basis[:2],x,y,energy=entry["reference_energy_eV"])
        result=evaluate(study,x,y)
        output[label]=dict(max_bore_error_T=float(abs(full(r2)-bore(r2)).max()),
                           max_derivative_error_T_mm2=float(abs(full(0.,1)-bore(0.,1)).max()),
                           terms=chromatic_terms(study,x,y),axial=result["axial"],lab=result["lab"])
        del study
    if output["installed"]["max_bore_error_T"]>1.e-10:
        raise ValueError("The inner bore polynomial is inconsistent")
    x,y=initial(old)
    joint=image_bore.basis(old["hp2_rad"],old.get("joint_scale",image_bore.SCALE),True)
    study=ImagingFit(ref,g,ol,old["hp2_rad"],joint,x,y,energy=old["reference_energy_eV"])
    output["prior"]=dict(terms=chromatic_terms(study,x,y),model=joint[1]["bore_sha256"])
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basis",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    limit_worker()
    result=check(load(args.basis))
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    for key in ("prior","installed","unmatched"):
        print(key,result[key]["terms"]["abs_Cc_mm"],result[key].get("axial"))
