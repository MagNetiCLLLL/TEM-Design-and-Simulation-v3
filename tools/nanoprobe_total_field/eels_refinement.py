"""Repropagate the same EELS entrance IDs on new meshes with the physical drives frozen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from temsim.fem.eels import channels
from temsim.fem.eels_joint import load_result
from temsim.fem.eels_sensor import sensor
from temsim.fem.eels_trace3d import JointFilter
from temsim.fem.eels_volume import DRIVES, read
from temsim.fem.resources import limit_worker


def instrument(r, field, step=None):
    """No orbit control, slit calibration, shift of origins or rematching here."""
    meta, data = read(field)
    drive = np.array([r["drives_a"][k] for k in DRIVES])
    beam = JointFilter(
        meta,
        data,
        r["column"]["reference_ev"],
        r["target_um_ev"],
        drives=drive,
        stable_focus=r.get("stable_focus", False),
        step=step or r["path_step_mm"],
    )
    opening = r["slit_centre_mm"] + np.array([-0.5, 0.5]) * r["slit_gap_um"] * 0.001
    return beam, opening


def measure(r, a, beam, blade, ids, energy=None, lines=None):
    energy = a["energy_ev"][ids] if energy is None else energy
    trace, _ = beam.trace(a["entrance"][ids], energy, blade=blade)
    x, y = trace[:, 4], trace[:, 5]
    pix, counts = channels(x, y, 0.001 * r["pitch_um"], r["pixels"], r["active_height_mm"])
    if ((trace[:, 0] != 0) & (pix >= 0)).any():
        raise ValueError("Intercepted trajectory in spectrum")
    data = dict(
        calibrated=a["calibrated"],
        loss_axis_ev=a["loss_axis_ev"],
        detector_x_mm=x,
        detector_y_mm=y,
        pixel=pix,
        counts=counts,
        slit_x_mm=trace[:, 2],
    )
    rep = dict(r, detected=int(counts.sum()), emitted=len(ids))
    stats, extra = sensor(rep, data, loss_ev=beam.energy_ev - energy, lines_ev=lines)
    return data, stats, extra


def compare(r, a, field, stride=1, step=None):
    beam, blade = instrument(r, field, step)
    ids = np.arange(0, len(a["energy_ev"]), stride)
    b, stats, _ = measure(r, a, beam, blade, ids)
    p = a["pixel"][ids]
    t = b["pixel"]
    common = (t >= 0) & (p >= 0)
    shift = (b["detector_x_mm"][common] - a["detector_x_mm"][ids[common]]) * 1000 / r["pitch_um"]
    at_slit = abs(a["slit_x_mm"][ids] - b["slit_x_mm"]) * 1000
    cfg = beam.meta
    return dict(
        field=cfg["digest"],
        scale=cfg["scale"],
        section_scale=cfg["section_scale"],
        max_layer_mm=cfg["max_layer_mm"],
        subdivisions=cfg["subdivisions"],
        transverse_nodes=cfg["transverse_nodes"],
        residual=cfg["residual"],
        step_mm=step or r["path_step_mm"],
        stride=stride,
        n=len(p),
        reference_hits=int((p >= 0).sum()),
        detected=int((t >= 0).sum()),
        common_hits=int(common.sum()),
        lost=int(np.sum((t < 0) & (p >= 0))),
        gained=int(np.sum((p < 0) & (t >= 0))),
        changed_channel=int(np.sum((p != t) & common)),
        shift_px_p50_p95_max=np.percentile(abs(shift), [50, 95, 100]).tolist() if shift.size else None,
        slit_shift_um_p50_p95_max=np.nanpercentile(at_slit, [50, 95, 100]).tolist()
        if np.isfinite(at_slit).any()
        else None,
        current_pA=float(a["current_uA"][ids[t >= 0]].sum() * 1.0e6) if stride == 1 else None,
        fwhm_ev=stats["fwhm_ev"],
        selection=stats["selection"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exposure", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("fields", nargs="+", type=Path)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--step", type=float, choices=(0.25, 0.5, 1.0))
    args = p.parse_args()
    if args.stride < 1:
        p.error("Expected a positive stride")
    if args.output.exists():
        p.error("Choose a new report path")
    limit_worker()
    r, a = load_result(args.exposure)
    rows = []
    for field in args.fields:
        row = compare(r, a, field, args.stride, args.step)
        print(row, flush=True)
        rows.append(row)
    report = dict(
        reference=r["sha256"],
        reference_field=r["field"]["digest"],
        drives_a=r["drives_a"],
        slit_gap_um=r["slit_gap_um"],
        slit_centre_mm=r["slit_centre_mm"],
        reference_fwhm_ev=r["sensor"]["fwhm_ev"],
        experiments=rows,
    )
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
