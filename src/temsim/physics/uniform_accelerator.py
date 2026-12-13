"""Uniform (pure-acceleration) model of the FEG accelerator for Hard-Edge Lens FEM.

Mode ``uniform`` (user decision 2026-12-06): the accelerator only accelerates.

* Gun-lens region, from the tip to the downstream face of the exit anode: the electrode
  FEM field is used unchanged (non-uniform). It is solved with every accelerator ring and
  sleeve segment at the exit-anode potential, so no accelerating field leaks back through
  the anode aperture into the gun-lens region.
* Accelerator, from the exit-anode face to the grounded outlet: the potential rises
  linearly in z at every radius. The field is purely axial (E_r = 0), so the accelerator
  adds no lens action. A beam already converging at entry can still pass through
  a waist in the accelerator. The entrance and exit aperture lenses
  of a real accelerator (Davisson-Calbick, f = 4V / dE) are deliberately omitted; a
  future non-uniform mode will keep them.
* Downstream of the outlet the potential is the full high tension: a field-free column.

Electrode geometry is unchanged: rings, sleeve segments and liners still stop particles.
"""

import numpy as np

MODES = ("uniform", "fem")


def accelerator_mode(config):
    mode = (config or {}).get("accelerator_field", "fem")
    if mode not in MODES:
        raise ValueError(f"Unknown accelerator field mode {mode!r}; use one of {MODES}")
    return mode


def uniform_window(request):
    """Start and end (m from the tip) and potentials (V from the tip) of the uniform accelerator."""
    anode = [row for row in request["rings"] if row.get("role") == "exit_anode"]
    if len(anode) != 1:
        raise ValueError("The uniform accelerator needs exactly one exit anode")
    start, v_start = float(anode[0]["stop_m"]), float(anode[0]["potential_rise_v"])
    stop, v_stop = float(request["grounded_liner"][0]["start_m"]), float(request["high_tension_v"])
    if not (0 < start < stop and 0 <= v_start < v_stop):
        raise ValueError("The uniform accelerator needs the exit anode upstream of the grounded outlet")
    return dict(start_m=start, stop_m=stop, start_potential_v=v_start, stop_potential_v=v_stop,
                gradient_v_per_m=(v_stop - v_start) / (stop - start))


def hold_accelerator_at_anode(request):
    """Set every accelerator ring and sleeve segment to the exit-anode potential (FEM solve input)."""
    anode = next(row["potential_rise_v"] for row in request["rings"] if row.get("role") == "exit_anode")
    held = []
    for row in request["rings"]:
        if row.get("role") in ("voltage_ring", "divider_tube"):
            row["potential_rise_v"] = anode
            held.append(row["key"])
    if not held:
        raise ValueError("No accelerator electrodes to hold at the exit-anode potential")
    return held


def uniform_potential(z_m, window):
    """Axial potential of the uniform model: linear inside the window, high tension after it."""
    z = np.asarray(z_m, dtype=float)
    t = np.clip((z - window["start_m"]) / (window["stop_m"] - window["start_m"]), 0.0, 1.0)
    return window["start_potential_v"] + t * (window["stop_potential_v"] - window["start_potential_v"])


def apply_uniform_accelerator(z_m, voltage, window):
    """Replace every node at or after the exit-anode face by the radius-independent potential.

    ``voltage`` is the nodal grid (radius, z). Upstream nodes keep the FEM solution.
    """
    voltage = np.array(voltage, dtype=float, copy=True)
    z = np.asarray(z_m, dtype=float)
    downstream = z >= window["start_m"] - 1e-12
    voltage[:, downstream] = uniform_potential(z[downstream], window)[None, :]
    return voltage
