"""Specimen-free TEM weak-phase transfer for the installed Normal B imaging relay."""

import argparse
import copy
import json
from pathlib import Path

from temsim.fem import illumination_mesh, normal_default, projector_mesh
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.tem_camera import TEM_B_IMAGE_APERTURE_UM
from temsim.fem.tem_evidence import hrtem_transfer, transfer_summary
from temsim.fem.tem_field_camera import FINE_UM, STANDARD_UM, sensor


def measure(illumination, target, objective_um, underfocus_nm, fine_control):
    """Keep the energised FEM column fixed during an optional analytical sensor swap."""
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    mesh = illumination_mesh.verify_inputs(profile)
    report, rays = trial_trace(illumination, profile)
    plan = report["illumination"]
    if not normal_default.matches_tem_b(report, profile) or plan.get("mesh_lock") != mesh:
        raise ValueError("Run fresh --mode micro_probe --tem-b illumination with the installed mesh")
    if fine_control and target != 100000.:
        raise ValueError("The optional sensor comparison is restricted to 100,000x")
    print("Calibrating the fixed Microprobe B camera projection", flush=True)
    tracer, receipt = solve_projector(profile, report, "imaging", "camera", target=target,
                                      objective_um=objective_um or None)
    projector_mesh.verify_receipt(receipt)
    if receipt["geometry"]["pitch_um"] != STANDARD_UM:
        raise ValueError("The installed Microprobe readout must use the standard camera")
    options = dict(energy_eV=rays["energy_eV"], current_uA=rays["current_uA"], underfocus_nm=underfocus_nm)
    primary = hrtem_transfer(tracer, receipt, **options)
    print("Installed camera", transfer_summary(primary), flush=True)
    out = dict(schema="microprobe-hrtem-v1", target=target, objective_um=objective_um,
               camera_pitch_um=STANDARD_UM, installed=primary, projection=receipt, mesh_lock=mesh,
               landings_sha256=report["landings_sha256"], emitted=report["emitted"], sample=report["sample"])
    if fine_control:
        test_tracer, test_projection = copy.copy(tracer), copy.deepcopy(receipt)
        sensor(test_tracer, test_projection, FINE_UM)
        alternative = hrtem_transfer(test_tracer, test_projection, **options)
        print("Hypothetical fine camera", transfer_summary(alternative), flush=True)
        out["hypothetical_sensor"] = dict(pitch_um=FINE_UM, transfer=alternative,
            scope="Numerical control only. Same optics, smaller square sensor and pixels. No hardware change.")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("illumination", type=Path, help="Microprobe B illumination directory")
    p.add_argument("output", type=Path, help="New JSON file")
    p.add_argument("--target", type=float, default=100000.)
    p.add_argument("--objective-um", type=float, default=TEM_B_IMAGE_APERTURE_UM)
    p.add_argument("--underfocus-nm", type=float, default=0.)
    p.add_argument("--fine-control", action="store_true", help="Also test a hypothetical 2.5 um-pitch chip")
    args = p.parse_args()
    output = vars(args).pop("output")
    if output.exists():
        p.error("Choose a new transfer record")
    limit_worker()
    data = measure(**vars(args))
    with output.open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
