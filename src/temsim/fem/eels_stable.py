"""Matched zero-loss and plasmon-band profiles for the fixed EELS mesh."""

from __future__ import annotations

import json

import numpy as np
from scipy.interpolate import PchipInterpolator

from temsim.paths import project_root
from temsim.physics.fei_tip_transport import REST_EV

from . import eels_mesh
from .eels_transport import parts, rigidity
from .eels_volume import DRIVES

HIGH_GAIN = 13280
# Kinetic energy at strip centre is 0.15 eV above the projector reference.
# Shift the magnet setpoints, never the incident electron energies.
CENTRE_LOSS_EV = -0.15
GUARD_UM = 22
BAND_TRIM_UM = (-0.51, -0.34)


def strip_centre(energy_ev, dispersion, requested):
    """Resolve a high-gain scan on the same 300 kV branch as the installed focus."""
    if requested is None:
        return CENTRE_LOSS_EV if dispersion == HIGH_GAIN else 0.0
    if (
        dispersion != HIGH_GAIN
        or isinstance(requested, (bool, np.bool_))
        or not isinstance(requested, (float, int, np.floating, np.integer))
        or not 299900.0 < energy_ev - requested < 300100.0
    ):
        raise ValueError("A strip offset requires matched high gain and a finite centre near 300 kV")
    return float(requested)


def installed(meta, energy_ev, dispersion, *, strip_centre_loss_ev=None):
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
    centre = strip_centre(energy_ev, dispersion, strip_centre_loss_ev)
    if dispersion == HIGH_GAIN and centre != CENTRE_LOSS_EV:
        # Linear FEM: scale every winding so B/(p/e) on the new central
        # trajectory is unchanged. The incident momenta are never shifted.
        x *= rigidity(energy_ev - centre) / rigidity(energy_ev - CENTRE_LOSS_EV)
    return x


def _relative_slope(energy):
    """d(log rigidity)/dE controls dispersion at an unchanged reference orbit."""
    return (energy + REST_EV) / (energy * (energy + 2 * REST_EV))


def _detail_gain(energy_ev, centre):
    """Nominal mm/eV after rigidity scaling, before finite-pencil calibration."""
    return HIGH_GAIN / 1000 * _relative_slope(energy_ev - centre) / _relative_slope(
        energy_ev - CENTRE_LOSS_EV
    )


def verify_strip(report, arrays):
    """Check archived high-gain setpoints and reconstruct channel energies from calibration pencils."""
    energy = report["column"]["reference_ev"]
    centre = report.get("strip_centre_loss_ev")
    if (
        centre is None or report.get("target_um_ev") != HIGH_GAIN
        or not report.get("stable_focus") or not report.get("corrected")
        or report.get("slit_ev") is not None or abs(report["path_step_mm"] - 0.5) > 1e-9
    ):
        raise ValueError("Expected a calibrated fixed-mesh high-gain exposure")
    expected = installed(report["field"], energy, HIGH_GAIN, strip_centre_loss_ev=centre)
    drives = report["drives_a"]
    if set(drives) != set(DRIVES) or not np.allclose(
        [drives[k] for k in DRIVES], expected, rtol=1e-14, atol=0.0
    ):
        raise ValueError("High-gain EELS currents do not match the selected strip centre")

    sensor = parts()["zebra"]
    n = sensor["pixels_per_strip"]
    pitch = sensor["strip_pixel_pitch_um"] * 0.001
    half = n * pitch / 2
    x = np.asarray(arrays["reference_x_mm"])
    gain = report["dispersion_um_ev"] / 1000
    if (
        not abs(gain - _detail_gain(energy, centre)) < 0.00025
        or report["pixels"] != n or report["pitch_um"] != sensor["strip_pixel_pitch_um"]
        or report["active_height_mm"] != sensor["strip_active_height_mm"]
        or x.shape != (257,) or not np.all(np.diff(x) > 0)
        or abs(x[128]) >= 0.1 * pitch or x[0] > -half or x[-1] < half
    ):
        raise ValueError("Inconsistent high-gain detector or calibration support")
    sweep = np.linspace(-half / gain * 1.02, half / gain * 1.02, 257)
    channel_x = (np.arange(n) + 0.5) * pitch - half
    axis = PchipInterpolator(x, sweep)(channel_x) + centre
    if (
        not np.array_equal(arrays["calibrated"], np.ones(n, dtype=bool))
        or not np.allclose(arrays["reference_loss_ev"], sweep + centre, rtol=0, atol=1e-11)
        or not np.allclose(arrays["loss_axis_ev"], axis, rtol=0, atol=1e-11)
    ):
        raise ValueError("High-gain channel calibration disagrees with the magnetic offset")


def validate(beam, model):
    """Repeat calibration pencils in the solved field, including the outer grid."""
    from . import eels_native

    detail = beam.target == HIGH_GAIN
    gain = _detail_gain(beam.energy_ev, beam.centre_loss_ev) if detail else beam.target / 1000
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
            states, beam.energy_ev - beam.centre_loss_ev - loss, blade=np.array([-1, 1]) * GUARD_UM / 2000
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
        # Keep the original default check at the projector reference. A
        # shifted window needs its own local +0.50 eV pair on the strip.
        offset = beam.centre_loss_ev if beam.centre_loss_ev != CENTRE_LOSS_EV else 0.0
        y[11:13] = eels_native.check_strip(beam, centre_loss_ev=offset)
    else:
        if abs(y[4] + 0.005) >= 0.00002 or abs(np.diff(beam.slit_positions_um)[0] + 2.50) >= 0.02:
            raise ValueError("Matched blade dispersion or incidence failed")
        t, _ = beam.trace(np.zeros((5, 4)), beam.energy_ev - np.array([0, 15.1, 16.7, 18.3, 22]))
        if t[:, 0].any() or not (np.all(np.diff(t[:, 3]) < 0) and np.all(np.diff(t[:, 4]) > 0)):
            raise ValueError("Si low-loss interval is obstructed or non-monotonic")
    return y
