"""Trace independent, exactly opposite single electrons. No beam current is assigned to a fan."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common import read
import numpy as np
from scipy.constants import c

from fresh import _apply_currents, _write
from trial import _individual_planes
from temsim.fem.edge_angles import subdivide
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.optical_controls import load_defaults, read_controls
from temsim.fem.profiles import (default_fem_profile, gun_inputs, input_file, validate_fem_fields,
                                 validate_gun_handoff)
from temsim.fem.single_electron import Emission, trace_electrons
from temsim.fem.transport_geometry import column_reference_grid, gun_transport_geometry
from temsim.physics.fei_tip_transport import REST_EV, transport
from temsim.physics.fem_column_geometry import column_grid, column_stops, foil_intervals
from temsim.physics.fem_source_sampling import INWARD_PER_NM
from temsim.physics.joint_fem_column import propagate

N_PHI = 32
# The inner grid samples the transmitting pupil, the outer points test actual clipping.
RADII = np.r_[np.arange(2., 45., 2.), 48., 55., 70.] * 1e-6
OPPOSITE = np.array([-1., -1., 1., -1., -1., 1.])


def live_fields(directory, *, settings=None, winding_half_turn=False):
    manifest = default_fem_profile()
    point = read(manifest)
    if not point.get("inputs_only") or "result" in point["assets"]:
        raise ValueError("A field-only installation is required")
    receipt = validate_fem_fields(point)
    defaults = load_defaults(manifest, point)
    _apply_currents(point, directory, defaults if settings is None else defaults | settings, receipt,
                    winding_half_turn=winding_half_turn)
    excitation = read(input_file(point, "excitation"))
    excitation["static_currents_A"] = point["current_A"]
    point["assets"]["excitation"] = _write(directory / "excitation.json", excitation)
    validate_fem_fields(point)
    validate_gun_handoff(point)
    return point


def launches(cathode, controls, *, interleaved=False):
    """Rotate a real launch on the cap. Each partner reverses x,y and px,py exactly."""
    sets = [(0., .30)]
    if controls:
        sets += [(0., .15), (0., .60), (.5, .30), (2., .30)]
    phase, labels = [], []
    scan = np.arange(1., 41., 2.) * 1e-6 if interleaved else RADII
    for radius, energy in sets:
        e = energy / REST_EV
        u = np.sqrt(e * (2. + e))
        for k, q in enumerate(scan):
            # At a finite source radius, centre the scan on the inward proposal.
            tangent = q - radius*INWARD_PER_NM
            polar = float(np.degrees(np.arcsin(abs(tangent)/u)))
            local_phi = 0. if tangent >= 0 else 180.
            origin = Emission(radius, 0., energy, polar, local_phi).phase(cathode)
            for j in range(N_PHI//2):
                phi = 2*np.pi*(j + .5*interleaved)/N_PHI
                a = origin.copy()
                for t in (0, 3):
                    a[t:t+2] = [[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]] @ a[t:t+2]
                phase.extend([a, a*OPPOSITE])
                for index in (j, j + N_PHI//2):
                    labels.append((radius, energy, k, index, polar, q))
    phase.append(Emission(0., 0., .30, 0., 0.).phase(cathode))
    labels.append((0., .30, -1, -1, 0., 0.))
    phase = np.array(phase)
    np.testing.assert_array_equal(phase[1:-1:2], phase[:-1:2]*OPPOSITE)
    return phase, np.asarray(labels)


def shoot(point, output, label, *, splits=1, gun_scale=.5, controls=False, interleaved=False,
          subset=None, differential=None):
    """Re-emit on every call. Use native gun time integration and full RK4 column states."""
    request = read(input_file(point, "electrodes"))["request"]
    phase, tags = launches(request["cathode_geometry"], controls, interleaved=interleaved)
    if subset is not None:
        keep = np.asarray(subset(tags))
        if (keep.dtype.kind != "b" or keep.shape != (len(tags),) or not keep[-1]
                or not np.any(keep[:-1]) or not np.array_equal(keep[:-1:2], keep[1:-1:2])):
            raise ValueError("Keep whole opposite pairs and the axial reference")
        phase, tags = phase[keep], tags[keep]
    print(label, len(phase), "new independent launches", flush=True)
    states, at, c2, destination, names, z_mm = trace_launches(
        point, request, phase, splits=splits, gun_scale=gun_scale, differential=differential)
    _write_fan(point, output, label, phase, tags, states, at, c2, destination,
               names, z_mm, splits, gun_scale, interleaved)
    return tags, states, at


def trace_launches(point, request, phase, *, splits, gun_scale, differential=None, recorder=None,
                   plane_selector=None):
    """Transport a newly emitted population with physical stops at unchanged positions."""
    if type(splits) is not int or splits not in (1, 2, 4, 8):
        raise ValueError("Use 1, 2, 4 or 8 subdivisions per native interval")
    if not 0 < gun_scale <= .5:
        raise ValueError("Use native gun steps or a positive refinement")
    geometry = gun_transport_geometry(request)
    exit_z = geometry["gun_exit_m"]
    with np.load(input_file(point, "electric_fem"), allow_pickle=False) as electric:
        if str(electric["sha"]) != point["electrode_request_sha256"]:
            raise ValueError("Different electrode definition")
        ef, bf, metal = gun_inputs(geometry, electric, load_bore_table(point, "gun"))
        if recorder is None:
            event, ends, _ = transport(phase, ef, bf, metal, np.empty(0), 0, gun_scale, gun_exit_m=exit_z)
        else:
            if differential is not None:
                raise ValueError("A beam recorder cannot be used with differential tracking")
            event, ends = recorder.gun(phase, ef, bf, metal, gun_scale, exit_z)
        ids = np.flatnonzero(event == -1)
        if np.any(event < -2) or np.any(ends[ids, 5] <= 0):
            raise ValueError("Invalid gun transport")
        table = load_bore_table(point, "column")
        ref = column_reference_grid(request, point["specimen_upper_surface_z_mm"])
        native = column_grid(ref, exit_z, magnetic_z_m=table["z_m"])
        radius, keys, owner = column_stops(native, request)
        selector = _individual_planes if plane_selector is None else plane_selector
        indices, names = selector(native, request, read(input_file(point, "table_receipt")))
        if (len(indices) != len(names) or len(indices) < 2 or indices[0] != 0
                or indices[-1] != len(native)-1 or np.any(np.diff(indices) <= 0)
                or names[-1] != "specimen"):
            raise ValueError("Observation planes must be ordered native nodes ending at the specimen")
        ring, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
        foil_end = int(foil_intervals(native, ring)[-1]+1)*splits
        z = native
        for _ in range(splits.bit_length()-1):
            z, radius, owner = subdivide(z, radius, owner, 2)
        nodes = np.empty(2*len(z)-1)
        nodes[::2], nodes[1::2] = z, .5*(z[:-1]+z[1:])
        ez = electric["z"]
        j = np.searchsorted(ez, nodes, side="right")-1
        dz = ez[j+1]-ez[j]
        mesh = dict(z=z, radius=radius, observations=indices*splits,
                    electric_r=electric["r"], electric_v=electric["voltage"],
                    electric_index=j, electric_dz=dz, electric_fraction=(nodes-ez[j])/dz,
                    reference_factor=c/(2*np.sqrt(300000.*(300000.+2*REST_EV))))
        if recorder is None:
            end, loss, _, _, records = propagate(mesh, table, ends[ids], plane_indices=indices*splits,
                                                 differential=differential)
        else:
            end, loss, records = recorder.column(mesh, table, ends[ids], indices*splits, ids)
    states = np.full((len(phase), len(names), 5), np.nan)
    states[ids] = records["plane_states"]
    at = np.zeros(len(phase), bool)
    at[ids[loss == -1]] = True
    np.testing.assert_array_equal(states[at, -1, :4], end[loss == -1])
    c2 = at.copy()
    c2[ids[loss >= foil_end]] = True
    destination = np.full(len(phase), "specimen", dtype="U100")
    destination[event == -2] = "emitter_tip"
    for code in np.unique(event[event >= 0]):
        destination[event == code] = geometry["gun_stops"][code]["key"]
    destination[ids[loss >= 0]] = keys[owner[loss[loss >= 0]]]
    return states, at, c2, destination, names, records["plane_z"]*1e3


def _write_fan(point, output, label, phase, tags, states, at, c2, destination,
               names, z_mm, splits, gun_scale, interleaved):
    with (output/f"{label}-launches.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow("id opposite_id radius_nm energy_eV ring azimuth_index polar_local_deg q_mc "
                        "x_nm y_nm z_nm ux_mc uy_mc uz_mc through_c2 stop x_sample_nm y_sample_nm "
                        "tx_sample ty_sample final_eV".split())
        for i, (a, tag, b) in enumerate(zip(phase, tags, states[:, -1])):
            writer.writerow([i, i ^ 1 if i < len(phase)-1 else "", *tag, *(a[:3]*1e9), *a[3:],
                             int(c2[i]), destination[i], *(b[:2]*1e9), *b[2:]])
    print(label, "C2", c2.sum(), "sample", at.sum(), "one-sided",
          (at[:-1:2] != at[1:-1:2]).sum(), "reference nm", states[-1,-1,:2]*1e9, flush=True)
    np.savez_compressed(output/f"{label}-planes.npz", tags=tags, states=states, names=names,
                        z_mm=z_mm, passed=c2, arrived=at, phase=phase, destination=destination,
                        field=point["solution_sha256"], splits=splits, gun_scale=gun_scale,
                        azimuth_offset_deg=180./N_PHI if interleaved else 0.)


def check_individual(point, output, tags, states, at):
    """Independent per-step single-electron code path, including fresh physical emission."""
    candidates = np.flatnonzero((tags[:,0]==0) & (tags[:,1]==.3) & (tags[:,3]==0) & at)
    chosen = candidates[[0, len(candidates)//2, -1]]
    chosen = np.column_stack((chosen, chosen+1)).ravel()
    launches = [Emission(0., 0., .30, float(tags[i,4]), float(tags[i,3]*360/N_PHI)) for i in chosen]
    single = trace_electrons(launches, profile=point)
    checks = []
    for index, (path, data) in zip(chosen, single, strict=True):
        if data["outcome"] != "reached_specimen" or data["field_sha256"] != point["solution_sha256"]:
            raise ValueError("Independent single electron endpoint mismatch")
        err = np.linalg.norm(path[-1,:2]*1e6 - states[index,-1,:2]*1e9)
        checks.append(dict(id=int(index), end_difference_nm=float(err), steps=len(path)-1))
    np.savez_compressed(output/"individual-steps.npz", **{f"ray_{i}": s[0] for i, s in zip(chosen,single)})
    print("Independent single-electron engine", checks, flush=True)
    return checks


def run(output, *, refine=False):
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output) as temp:
        point = live_fields(Path(temp).resolve())
        report = dict(field=point["solution_sha256"], electrodes=point["electrode_request_sha256"],
                      currents_A=read_controls(point["current_A"]), azimuths=N_PHI,
                      specimen_z_mm=point["specimen_upper_surface_z_mm"])
        if refine:
            shoot(point, output, "quarter-column", splits=4)
            shoot(point, output, "quarter-gun", gun_scale=.125)
            shoot(point, output, "quarter-both", splits=4, gun_scale=.125)
            shoot(point, output, "blind-refined", splits=4, gun_scale=.125, interleaved=True)
        else:
            t, s, a = shoot(point, output, "native", controls=True)
            report["single_checks"] = check_individual(point, output, t, s, a)
            shoot(point, output, "half-column", splits=2)
            shoot(point, output, "half-gun", gun_scale=.25)
            shoot(point, output, "blind", interleaved=True)
        _write(output/"field.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refine", action="store_true", help="Repeat with quarter steps")
    args = parser.parse_args()
    run(args.output.resolve(), refine=args.refine)
