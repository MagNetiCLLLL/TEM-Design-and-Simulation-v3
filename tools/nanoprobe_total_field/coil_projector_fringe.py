"""Isolate projector fringe fields on the incident beam in paired GUI runs.

Hold the measured imaging gun exits fixed and replay them in the diffraction
column. Only the cohort reaching the specimen in both runs enters this test.
This is a control calculation, never a replacement for either full GUI trace.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim import input_io
from temsim.calculation_manifest import solver_source_snapshot
from temsim.editor_batch_gun import digest, restore_job
from temsim.editor_batch_job import _plan, _transport, _verify_gun
from temsim.physics.beam_statistics import _weighted_quantile, transverse_beam_statistics
from temsim.physics.instrument_magnetic import active_column_events
from temsim.physics.particle_sections import section_limits
from tools.nanoprobe_total_field.check_coil_condenser import matched_exit
from tools.nanoprobe_total_field.check_editor_batch_gui import specimen_metrics


def spot(phase, w):
    x, tx, y, ty = phase[:, :4].T
    stats = transverse_beam_statistics(x, y, tx, ty, weights=w)
    r = np.hypot(x-stats.mean_x_m, y-stats.mean_y_m)
    return dict(d50_um=float(2.e6*_weighted_quantile(r, w/w.sum(), .5)),
                d95_um=float(2.e6*stats.radius_95_m), waist_offset_um=float(stats.waist_offset_m*1.e6))


def capture(path, mode):
    request = json.loads((path/"job.json").read_bytes())
    result = json.loads((path/"measurement.json").read_bytes())
    data = path/"data"
    gun = json.loads((data/"gun.json").read_bytes())
    if (result["mode"] != mode or result["method"] != "coil" or result["step_mm"] != .05
            or not result["stationary"] or result["request_sha256"] != digest(path/"job.json")
            or not specimen_metrics(data, result)):
        raise ValueError(f"Expected a stationary {mode} coil job with arrivals")
    state = restore_job(request)
    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        _verify_gun(request, state, gun)
    with np.load(data/"electrons.npz", allow_pickle=False) as f:
        sample, ids, w = f["sample"], f["source_id"], f["weight"]
        ok = np.isfinite(sample[:, 0])
        exit_phase = matched_exit(data, gun, ids, w, f["gun_exit"], ok, clocks=True)
    return state, result, ids[ok], w[ok], sample[ok], exit_phase


def compare(imaging, diffraction):
    from temsim.coil_projector import OBJECTIVE
    from temsim.editor_illumination import DRIVES
    from tools.nanoprobe_total_field.coil_gradient_audit import KEYS, signed_fields

    a, ri, ids, weights, si, gi = capture(imaging, "imaging")
    b, rd, dids, dw, sd, gd = capture(diffraction, "diffraction")
    if (ri["illumination"] != rd["illumination"] or ri["count"] != rd["count"]
            or ri["mesh"] != rd["mesh"] or not np.array_equal(ids, dids)
            or not np.array_equal(weights, dw) or a.sample.z_mm != b.sample.z_mm
            or a.electron_gun.nominal_exit_energy_ev != b.electron_gun.nominal_exit_energy_ev):
        raise ValueError("Expected identical incident cohort and beam settings")
    start, _ = section_limits(b)
    z = np.array([start, b.sample.z_mm])
    with input_io.input_scope(a, inherit=False), solver_source_snapshot():
        first, _ = signed_fields(a, z)
    with input_io.input_scope(b, inherit=False), solver_source_snapshot():
        second, _ = signed_fields(b, z)
        for key in (*DRIVES, OBJECTIVE):
            if not np.array_equal(first[KEYS.index(key)], second[KEYS.index(key)]):
                raise ValueError(f"Incident field changed at {key}")
        plan = _plan(b, start, b.sample.z_mm, tuple(active_column_events(b)), rd["count"])
        initial = gi[:, [0, 1, 2, 3, 5, 4]].copy()
        initial[:, 5] += b.electron_gun.nominal_exit_energy_ev
        switched = np.empty_like(sd)
        for begin in range(0, len(ids), 4096):
            batch = slice(begin, begin+4096)
            output, alive, *_ = _transport(b, plan, initial[batch], True)
            if not alive.all() or not np.isfinite(output).all():
                raise ValueError("Switch changed transmission for the matched cohort")
            switched[batch] = output
    delta = (second[:, 0]-first[:, 0])*1.e6
    return dict(imaging_sha256=ri["request_sha256"], diffraction_sha256=rd["request_sha256"],
                matched_arrivals=len(ids), z_mm=z.tolist(), field_delta_ut=delta.sum(axis=0).tolist(),
                field_delta_by_drive_ut=dict(zip(KEYS, delta.tolist(), strict=True)),
                max_exit_delta_x_tx_y_ty_ev_s=np.max(abs(gi-gd), axis=0).tolist(),
                imaging=spot(si, weights), fixed_imaging_exit_diffraction_column=spot(switched, weights),
                diffraction=spot(sd, weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--imaging", type=Path, required=True)
    parser.add_argument("--diffraction", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.imaging, args.diffraction)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print("D50 (um)", *(report[k]["d50_um"] for k in
                        ("imaging", "fixed_imaging_exit_diffraction_column", "diffraction")))


if __name__ == "__main__":
    main()
