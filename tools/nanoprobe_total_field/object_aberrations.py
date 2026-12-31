"""Report object-plane aberrations and two independent monoenergetic control pencils.

Use a freshly traced, untrimmed Normal B directory from the illumination worker.
The control pencils sample the same installed fields. They never replace the
physical source population or set detector intensities.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from temsim.fem import illumination_mesh, normal_default
from temsim.fem.illumination import compose_field, restrict_aperture
from temsim.fem.object_aberrations import measure, summary
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.split_condenser import SplitCondenser
from temsim.fem.window_study import WindowStudy
from temsim.physics.cold_feg_sampling import MATCH_NM, gun_gain_ev
from temsim.physics.fei_tip_transport import field_at, REST_EV
from temsim.physics.fem_source_sampling import angular_budgets
from tools.nanoprobe_total_field.cc_measure import _pencil, _trace, pencil_record
from tools.nanoprobe_total_field.population_trace import _gun, _column, GUN_STEP_SCALE
from tools.nanoprobe_total_field.sampling_study import prepare_launches


def exit_pencil(mesh, field, plan, cc):
    """Measure the isolated post-gun response about the recorded effective source."""
    lever = mesh["z"][0] - .001*plan["effective_source_mm"]
    angle = cc["pencils"][-1]
    size = 30.*angle["exit_radius_um"]/angle["rms_angle_mrad"]*1.e-6
    point, weight = disk(size)
    states = np.zeros((len(point), 10))
    states[:, 0], states[:, 1] = point.real, point.imag
    states[:, 2] = mesh["z"][0]
    kinetic = 300000.
    slopes = point/lever
    u0 = np.sqrt(kinetic*(kinetic+2.*REST_EV))/REST_EV
    uz = u0/np.sqrt(1.+abs(slopes)**2)
    states[:, 3], states[:, 4], states[:, 5] = uz*slopes.real, uz*slopes.imag, uz
    out = {}
    end, loss, _ = _column(mesh, field, states, mesh["observations"], specimen=out)
    keep = loss == -1
    return dict(index=np.flatnonzero(keep), end=end[keep], current_uA=weight[keep],
                parent_ids=groups(np.flatnonzero(keep)), **out), size*1.e6


def disk(radius):
    x, weights = np.polynomial.legendre.leggauss(24)
    azimuth = np.exp(1j*np.arange(64)*(2.*np.pi/64.))
    return (np.sqrt((x[:, None]+1.)/2.)*azimuth*radius).ravel(), np.repeat(weights, 64)


def groups(index):
    return index//64*32+index%32


def controls(profile, regulated, mean_ev, plan):
    """Launch on the axis at the same matching surface as the selected gun."""
    # A pilot radial sweep at each emitter found these transverse momenta
    # cover about 30 mrad at the specimen without filling blocked sectors.
    limit = 168.e-6 if regulated else 96.e-6
    u, weight = disk(limit)

    def emit(phase, weights, electric, magnetic, stops, exit_m):
        gap = MATCH_NM*1.e-9 if regulated else 0.
        k = mean_ev-gun_gain_ev()+field_at(0., 0., gap, electric)[0]
        uz = np.sqrt(k*(k+2*REST_EV)/REST_EV**2 - abs(u)**2)
        starts = np.zeros((len(u), 6))
        starts[:, 2] = gap
        starts[:, 3], starts[:, 4], starts[:, 5] = u.real, u.imag, uz
        return _gun(starts, np.ones(len(u)), electric, magnetic, stops, exit_m, record=False)

    mesh, table, exits, entering, *_ = prepare_launches(
        profile, angular_budgets(len(u)), 1, 1249, gun_trace=emit, mg_feg=regulated)
    illumination_mesh.check_transport(mesh["z"], GUN_STEP_SCALE)
    request = load_profile(input_file(profile, "electrodes"))["request"]
    foil, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
    restrict_aperture(mesh, foil, plan["foil_diameter_um"])
    split = SplitCondenser(profile, table, pitch_mm=normal_default.DUAL_PITCH_MM, return_plate=True)
    field = compose_field(WindowStudy(profile, table), plan["current_A"], split, round_only=False)
    if str(field["field_sha"]) != plan["field_sha256"] or split.summary()["basis_sha256"] != plan["split"]["basis_sha256"]:
        raise ValueError("Control and physical probe must use identical lens fields")
    specimen = {}
    end, loss, _ = _column(mesh, field, exits, mesh["observations"], specimen=specimen)
    live = loss == -1
    ids = entering[live]
    point = dict(end=end[live], current_uA=weight[ids], parent_ids=groups(ids), **specimen)
    source = plan["effective_source_mm"]
    check = _pencil(mesh["z"][0] - .001*source)
    cc, _, _ = _trace(profile, mesh, exits[:0], plan, check, .25,
                      prepared=(field, plan["foil_diameter_um"]))
    record = pencil_record(cc, source, plan["field_sha256"])
    post, size = exit_pencil(mesh, field, plan, cc)
    return diagnostics(point, post, record, limit, size)


def diagnostics(point, post, record, limit, size):
    return dict(
        axial_tip=measure(point, mono=True), axial_exit=measure(post, mono=True), fixed_exit_cc=record,
        tip_transverse_momentum_edge_mc=limit, exit_pencil_radius_um=size, pencils_launched_each=1536,
        notes="Both monoenergetic controls sample 24 Gauss radii in squared radius and 64 azimuths. "
              "Weights describe pupil area, not emitted current. Opposite rays share a jackknife group. "
              "axial_tip starts at the axial emitter matching point at the population mean energy. "
              "axial_exit instead uses a virtual axial point at the measured effective source plane, with radii "
              "chosen for a nominal 30 mrad specimen cone in the paraxial limit at 300 keV. "
              "fixed_exit_cc is a separate paraxial derivative holding the input coordinates fixed.")


def verified(path):
    profile = load_profile(default_fem_profile())
    plan = load_profile(path/"proposal.json")
    regulated = plan.get("relay_id") == normal_default.MG_RELAY
    lock = illumination_mesh.verify_inputs(profile, gun_step=GUN_STEP_SCALE)
    if lock != plan.get("mesh_lock"):
        raise ValueError("Illumination mesh differs from the installed reference")
    result = normal_default.verify(path, profile, dual_gap=True, emitted=plan["count"],
                                   seed=plan["seed"], mg_feg=regulated)
    with np.load(path/"landings.npz", allow_pickle=False) as archive:
        actual = measure(archive)
    report = dict(schema="normal-b-object-plane-v1", mesh_lock=lock, source=result["source_sampling"]["method"],
                  emitted=result["emitted"], seed=plan["seed"], field_sha256=plan["field_sha256"],
                  landings_sha256=result["landings_sha256"], specimen_z_mm=result["sample_z_mm"],
                  aperture_um=plan["foil_diameter_um"], population=actual)
    return report, (profile, regulated, actual["energy_eV"], plan)


def save(path, report):
    if path.suffix != ".json" or path.exists() or path.with_suffix(".csv").exists():
        raise ValueError("Choose fresh .json and .csv paths")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    with path.with_suffix(".csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["distribution", "term", "value", "unit", "azimuth_deg", "radial_30_mrad_pm",
                         "jackknife_pm", "change_at_order_11_pm", "above_sensitivity"])
        for name in ("population", "axial_tip", "axial_exit"):
            for key, row in report[name]["terms"].items():
                power = min(5, row["order"]//2)
                writer.writerow([name, key, row["value_nm"]/1000**power,
                                 ("nm", "um", "mm", "m", "km", "Mm")[power], row["azimuth_deg"],
                                 row["radial_pm"], row["jackknife_pm"], row["order_change_pm"],
                                 row["above_sensitivity"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Choose fresh .json and .csv paths")
    limit_worker()
    report, inputs = verified(args.illumination)
    print(summary(report["population"]), flush=True)
    report.update(controls(*inputs))
    save(args.output, report)
    print("Fixed-exit Cc (mm)", report["fixed_exit_cc"]["cc_mm"])


if __name__ == "__main__":
    main()
