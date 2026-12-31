"""Live control of the signed DL, IL, P1 and P2 drives of an installed B column."""
from __future__ import annotations

from math import isfinite
from numbers import Real

from temsim.fem.projection_state import DRIVES


def live_projector_currents(bar):
    """Return only drives previously accepted for these inputs and selector values."""
    if (not bar.inputs or not bar._held or not bar._normal_b or bar._pending_edit
            or bar._controls() != bar._held[0] or bar.material.currentData() != "linear"
            or bar._live_projection_inputs is not bar.inputs):
        return {}
    setting = bar._held[1]
    return {name: setting["currents_a"][name] for name in DRIVES[1:]}


def apply_live_projector(bar, edits):
    """Retrace the accepted specimen arrivals at the requested currents without refitting."""
    active = live_projector_currents(bar)
    if not active or bar.worker is not None or not bar.isEnabled():
        raise ValueError("Finish the active job and calibrate the installed linear B projection first.")
    if not isinstance(edits, dict) or not edits or not edits.keys() <= active.keys():
        raise ValueError("Only DL, IL, P1 and P2 can be tuned on the projection side.")
    if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) for x in edits.values()):
        raise ValueError("Enter finite signed projector winding currents in A.")
    held = bar._held[1]
    drives = {**held["currents_a"], **{name: float(v) for name, v in edits.items()}}
    bar.run(manual_setting=dict(held, currents_a=drives, manual_projector=True))
