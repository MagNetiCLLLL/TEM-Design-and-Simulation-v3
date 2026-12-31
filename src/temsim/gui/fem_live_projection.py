"""Signed downstream lens and image corrector controls of an installed B column."""
from __future__ import annotations

from math import isfinite
from numbers import Real

from temsim.fem import projection_state


def live_projector_currents(bar):
    """Return only drives previously accepted for these inputs and selector values."""
    if (not bar.inputs or not bar._held or not bar._normal_b or bar._pending_edit
            or bar._controls() != bar._held[0] or bar.material.currentData() != "linear"
            or bar._live_projection_inputs is not bar.inputs):
        return {}
    setting = bar._held[1]
    # OL belongs to the incident command. Both sides use its series current.
    return {name: value for name, value in projection_state.live_drives(setting).items() if name != "OL"}


def apply_live_projector(bar, edits):
    """Retrace the accepted specimen arrivals at the requested currents without refitting."""
    active = live_projector_currents(bar)
    if not active or bar.worker is not None or not bar.isEnabled():
        raise ValueError("Finish the active job and calibrate the installed linear B projection first.")
    if not isinstance(edits, dict) or not edits or not edits.keys() <= active.keys():
        raise ValueError("Choose an installed projection lens or image corrector drive.")
    if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) for x in edits.values()):
        raise ValueError("Enter finite signed projector winding currents in A.")
    held = bar._held[1]
    bar.run(manual_setting=projection_state.edit_drives(held, edits))
