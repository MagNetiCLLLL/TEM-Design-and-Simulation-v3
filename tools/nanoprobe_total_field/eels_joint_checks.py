"""Test fixed-current transport and energy separation independently of Si peak fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.eels import acquire, channels
from temsim.fem.eels_joint import load_result
from temsim.fem.eels_sensor import sensor
from temsim.fem.eels_trace3d import JointFilter
from temsim.fem.eels_volume import DRIVES, read, _bore
from temsim.fem.resources import limit_worker


def check(exposure, field, coarse, output):
    r, a = load_result(exposure)
    m, data = read(field)
    if r["field"]["digest"] != m["digest"] or r.get("guard_gap_mm") is None:
        raise ValueError("Supply the 480 um/eV survey and its exact field")
    amps = np.array([r["drives_a"][k] for k in DRIVES])
    e = r["column"]["reference_ev"]
    _, fit = _bore(data["points"][data["free"]], data["potential"] @ amps[:, None])
    result = dict(relative_bore_fit=float(fit[0]), field=m["digest"], fixed_currents=[], doublets=[])
    ids = np.arange(0, len(a["energy_ev"]), 23)
    ref = a["pixel"][ids]
    gap = r["guard_gap_mm"]
    for (meta, mesh), step in (((m, data), 0.25), (read(coarse), 0.5)):
        f = JointFilter(meta, mesh, e, 480.0, drives=amps, step=step)
        out, _ = f.trace(a["entrance"][ids], a["energy_ev"][ids], blade=[-gap / 2, gap / 2])
        pix, counts = channels(
            out[:, 4], out[:, 5], r["pitch_um"] * 0.001, r["pixels"], r["active_height_mm"]
        )
        common = (ref >= 0) & (pix >= 0)
        diff = np.abs(out[common, 4] - a["detector_x_mm"][ids[common]]) * 1000 / r["pitch_um"]
        result["fixed_currents"].append(
            dict(
                mesh_scale=meta["scale"],
                step_mm=step,
                n=len(ids),
                detected=int(counts.sum()),
                reference_hits=int(np.sum(ref >= 0)),
                common_hits=int(common.sum()),
                changed_channels=int(np.sum(pix != ref)),
                abs_dx_px_p50_p95_max=np.percentile(diff, [50, 95, 100]).tolist() if len(diff) else [],
            )
        )
    # Separate calibration experiment at the entrance. Preserve the sampled source
    # spread and transverse states, shift one random half to make each test doublet.
    ids = np.random.default_rng(8231).choice(np.flatnonzero(a["loss_ev"] == 0), 12_000, replace=False)
    f = JointFilter(m, data, e, 480.0, drives=amps, step=r["path_step_mm"])
    for spacing in (0.5, 0.75, 1.0, 1.5, 2.0):
        energies = a["energy_ev"][ids].copy()
        energies[::2] -= spacing
        report, rays = acquire(f, a["entrance"][ids], energies, guard_gap_mm=gap)
        peak = r["sensor"]["peak_ev"]
        stats, _ = sensor(report, rays, lines_ev=[peak, peak + spacing])
        result["doublets"].append(dict(spacing_ev=spacing, hits=report["detected"], **stats["calibration"]))
    with Path(output).open("x", encoding="utf8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("exposure", "field", "coarse", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    limit_worker()
    print(check(**vars(args)))


if __name__ == "__main__":
    main()
