"""Compare installed and compact projector circuits without changing the active instrument."""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import verify_projector
from temsim.fem.projector_calibration import calibrate, transport, validate_setting
from temsim.fem.projector_field import _extract, compact_section, projector_field
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_nonlinear import NAMES, OperatingPoint, _branch
from temsim.fem.projector_transport import ProjectorTransport
from temsim.fem.resources import limit_worker


def evaluate(p, ref, geom, ol, pitch, compact, target, raw=None):
    from temsim.physics.nonlinear_magnetostatics import _solution
    op = OperatingPoint(p, ref, geom, ol, 300000., pitch, compact=compact)
    if raw is not None:
        history = []
        state = op.solver.solve([raw.currents_a[k] for k in NAMES], tolerance=2.e-9)
        field = op.fixed_field(state, history)
        transfer = transport(field, geom, field.meta["current_A"])
        check = dict(status="DIAGNOSTIC", message="Linear currents held fixed without retuning")
    else:
        history = []
        seed = _branch(compact, "imaging", "camera", target)
        state = op.correct(seed, "imaging", target, trace=history)
        field = op.fixed_field(state, history)
        transfer = validate_setting(field, geom, "imaging", target, 300000., np.array(field.currents_a))
        tracer = ProjectorTransport(field, geom, transfer.currents_a, subdivide=2)
        check = verify_projector(tracer, transfer)
    origin, _, windows, edge, recipe = _extract(p)
    spec = json.loads(recipe)
    if compact:
        compact_section(spec, origin, windows, edge)
    peak_density = {}
    for k in NAMES:
        w, = spec["packs"][k]
        area = (w["outer"]-w["inner"])*(w["stop"]-w["start"])
        peak_density[k] = abs(transfer.currents_a[k])*w["turns"]/area
    mesh = op.solver.mesh
    mag = _solution(mesh, state.potential, state.relative_residual)
    maps = dict(z_mm=mesh.z*1000+origin, r_mm=mesh.r*1000, magnitude_T=np.hypot(mag.br_t, mag.bz_t),
                psi=mag.a_phi_tm*mesh.r[:,None], axis_T=field.bz_t)
    summary = dict(field=field.meta, transfer=transfer.report(), verification=check,
                   pack_average_A_per_mm2=peak_density,
                   iron={k:v for k,v in spec["iron"].items() if not k.startswith(("mini_", "objective_"))},
                   packs={k:spec["packs"][k] for k in NAMES}, origin_mm=origin)
    return summary, maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pitch-mm", type=float, default=.5)
    args = parser.parse_args()
    limit_worker()
    out = args.directory
    out.mkdir(parents=True, exist_ok=False)
    p = load_profile(default_fem_profile())
    geom = projector_geometry(p, "camera", objective_um=30.)
    ol = -11.714
    ref = projector_field(p, geom.detector_z_mm)
    linear = calibrate(ref, geom, "imaging", target=400000., objective_a=ol)
    curves = dict(z_mm=ref.z_mm, linear_T=ref.bz_t_per_a@np.array([linear.currents_a[k] for k in ref.names]))
    summary = dict(linear=linear.report(), pitch_mm=args.pitch_mm,
                   scope="300 kV. Fixed incident 3-D OL. Downstream B-H trial only. No heat or supply model.")
    for key, compact, target, raw in [("installed_same_current", False, None, linear),
                                      ("installed_lower_magnification",False,10000.,None),
                                      ("compact",True,400000.,None)]:
        print(key, flush=True)
        record,maps = evaluate(p,ref,geom,ol,args.pitch_mm,compact,target,raw)
        summary[key] = record
        curves.update({key+"_"+k:v for k,v in maps.items()})
        print(record["verification"], record["field"]["signed_peak_t"],flush=True)
    np.savez_compressed(out/"field_maps.npz", **curves)
    (out/"study.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
