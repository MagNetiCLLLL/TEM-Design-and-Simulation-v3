"""Full-size spacing controls for the locked 400k Si [110] study. Run from the checkout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem.eels_joint import load_result
from temsim.fem.resources import limit_worker
from tools.nanoprobe_total_field.eels_doublet import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("high", type=Path)
    parser.add_argument("field", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    report, arrays = exposure = load_result(args.high)
    if report["target_um_ev"] != 4800 or report["column"]["emitted"] != 400000:
        parser.error("Expected the high-dispersion exposure of 400,000 launches")
    base = np.flatnonzero(arrays["loss_ev"] == 0)
    measurements = []
    data = dict(axis_ev=arrays["loss_axis_ev"])
    for seed, intervals in [(8231, [.55, .60, .65, .75]), (8232, [.50]), (8233, [.50])]:
        ids = np.random.default_rng(seed).choice(base, 240000, replace=False)
        digest = hashlib.sha256(arrays["source_ids"][ids].astype("<i8").tobytes()).hexdigest()
        for row, axis, counts, readout in evaluate(exposure, args.field, ids, intervals):
            assert np.array_equal(axis, data["axis_ev"])
            key = f"{seed}_{round(1000 * row['spacing_ev'])}meV"
            measurements.append(dict(row, seed=seed, launches_sha256=digest, key=key))
            data[key + "_hits"] = counts
            data[key + "_readout"] = readout
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "scan.npz", **data)
    (args.output / "scan.json").write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n",
                                           encoding="utf8")


if __name__ == "__main__":
    main()
