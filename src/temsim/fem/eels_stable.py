"""Matched zero-loss and plasmon-band profiles for the fixed EELS mesh."""

from __future__ import annotations

import json

import numpy as np

from temsim.paths import project_root

from . import eels_mesh
from .eels_volume import DRIVES

HIGH_GAIN = 13280
# Kinetic energy at strip centre is 0.15 eV above the projector reference.
# Shift the magnet setpoints, never the incident electron energies.
CENTRE_LOSS_EV = -0.15
GUARD_UM = 22
BAND_TRIM_UM = (-0.51, -0.34)


def installed(meta, energy_ev, dispersion):
    """Use only the two winding schedules bound to the installed operating mesh."""
    profile = json.loads((project_root() / "configs/physics/eels_stable.json").read_text(encoding="utf8"))
    if (
        not eels_mesh.is_fixed(meta)
        or profile["schema"] != "eels-matched-band-and-detail-v1"
        or profile["mesh_sha256"] != meta["mesh_sha256"]
        or profile["inputs_sha256"] != meta["inputs_sha256"]
        or not abs(energy_ev - profile["reference_ev"]) <= 1.0e-6
        or dispersion not in (480, HIGH_GAIN)
        or profile["high_gain"] != HIGH_GAIN
        or profile["centre_loss_ev"] != CENTRE_LOSS_EV
    ):
        raise ValueError("Incompatible matched EELS profile, mesh or energy")
    schedule = profile["band" if dispersion == 480 else "detail"]["drives_a"]
    if set(schedule) != set(DRIVES):
        raise ValueError("Incomplete EELS winding schedule")
    x = np.array([schedule[key] for key in DRIVES], dtype=float)
    if x.shape != (31,) or not np.isfinite(x).all():
        raise ValueError("Expected 31 finite EELS currents")
    return x


def validate(beam, model):
    """Repeat calibration pencils in the solved field, including the outer grid."""
    from . import eels_native

    detail = beam.target == HIGH_GAIN
    gain = beam.target / 1000
    y = eels_native.measures(model, beam.drives)
    if (
        not np.isfinite(y).all()
        or abs(y[0]) >= 0.00003
        or abs(y[1]) >= 0.0007
        or y[4] >= -0.001
        or abs(y[5] - gain) >= 0.00025
    ):
        raise ValueError("Matched EELS orbit or dispersion failed")
    if detail:
        states, loss = eels_native._pencils()
        g = beam.geometry
        t, _ = beam.trace(
            states, beam.energy_ev - CENTRE_LOSS_EV - loss, blade=np.array([-1, 1]) * GUARD_UM / 2000
        )
        if (
            t[:, 0].any()
            or not np.all(np.abs(t[:, 4]) < g.pitch_mm * g.pixels / 2)
            or not np.all(np.abs(t[:, 5]) <= g.height_mm / 2)
            or abs(y[6]) >= 10
            or np.max(abs(t[1:4, 4] - t[0, 4])) > 0.008 * gain
            or abs(t[7, 4] - t[6, 4]) > 0.02 * gain
        ):
            raise ValueError("Matched zero-loss focus or acceptance failed")
        y[11:13] = eels_native.check_strip(beam)
    else:
        if abs(y[4] + 0.005) >= 0.00002 or abs(np.diff(beam.slit_positions_um)[0] + 2.50) >= 0.02:
            raise ValueError("Matched blade dispersion or incidence failed")
        t, _ = beam.trace(np.zeros((5, 4)), beam.energy_ev - np.array([0, 15.1, 16.7, 18.3, 22]))
        if t[:, 0].any() or not (np.all(np.diff(t[:, 3]) < 0) and np.all(np.diff(t[:, 4]) > 0)):
            raise ValueError("Si low-loss interval is obstructed or non-monotonic")
    return y
