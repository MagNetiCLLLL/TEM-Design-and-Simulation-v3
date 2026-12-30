"""Rebuild the fixed-mesh matched EELS settings from signed drives and entrance pencils."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temsim.fem import eels_native, eels_volume
from temsim.fem.eels import calibrate
from temsim.fem.eels_focus import Match
from temsim.fem.eels_stable import CENTRE_LOSS_EV, HIGH_GAIN
from temsim.fem.eels_trace3d import JointFilter
from temsim.fem.eels_transport import rigidity
from temsim.fem.profiles import load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root

from .eels_band_match import selected
from .eels_detail_match import match

# These parameters describe ideal reference pencils. Never fit individual
# detector records or use their loss labels in the magnetic transfer.
BAND = {"conjugate_mm": 2.45, "x_ev": 0.022, "y_ev": 0.016, "slit_magnification": -1.55}
# Use the same meV-to-eV conversion as in the training scan. Small
# numerical changes in a target can select different current vectors.
DETAIL_MEV = {"X": 3.70, "B": -4.87, "Cuu": 1.09, "Cvv": -0.95, "CuE": 4.16}
DETAIL = {"D": HIGH_GAIN / 1000, **{key: value * 0.001 for key, value in DETAIL_MEV.items()}}


def solve(field):
    meta, data = eels_volume.read(field, require_fixed=True)
    energy = load_profile(project_root() / "configs/physics/eels_relay.json")["reference_ev"]
    model = Match(data, energy)
    a = selected(model, JointFilter(meta, data, energy, 480).drives, **BAND)
    b = match(model, eels_native.installed(meta, energy), **DETAIL)
    # Scale the full linear solution for the rigidity of the central orbit.
    # This gives the asymmetric zero-loss distribution more strip on its
    # high kinetic-energy side. No offsets are applied to any electron.
    b *= rigidity(energy - CENTRE_LOSS_EV) / rigidity(energy)
    result = {
        "schema": "eels-matched-band-and-detail-v1",
        "inputs_sha256": meta["inputs_sha256"],
        "mesh_sha256": meta["mesh_sha256"],
        "reference_ev": energy,
        "high_gain": HIGH_GAIN,
        "centre_loss_ev": CENTRE_LOSS_EV,
    }
    for name, gain, targets, x in (("band", 480, BAND, a), ("detail", HIGH_GAIN, DETAIL, b)):
        # Use free current input for the independent sweep. The production
        # loader additionally checks both schedules and the finite strip.
        offset = CENTRE_LOSS_EV if name == "detail" else 0.0
        beam = JointFilter(meta, data, energy - offset, 480, drives=x)
        r, _, arrays = calibrate(beam)
        # A few empty edge channels below -30 eV in the survey lie
        # outside the monotonic sweep. Require support for the whole
        # scientific window here and for every actual impact at exposure.
        lo, hi = (-1.5, 22.0) if gain == 480 else (-0.85, 0.85)
        support = arrays["loss_axis_ev"][arrays["calibrated"]] + offset
        if not (abs(r["dispersion_um_ev"] - gain) < 0.25 and support[0] < lo and support[-1] > hi):
            raise ValueError(f"Invalid detector calibration at {gain} µm/eV")
        result[name] = {
            "targets": targets,
            "drives_a": dict(zip(eels_volume.DRIVES, x.tolist(), strict=True)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    result = solve(args.field)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
