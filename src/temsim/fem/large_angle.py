"""Apply the fitted Large Angle relay to the original shared-gap assembly."""
from __future__ import annotations

import math

import numpy as np

from temsim.fem.illumination import LENSES, read_lenses
from temsim.fem.profiles import load_profile
from temsim.fem.relay import reference
from temsim.paths import bundled_root

SCHEMA = "installed-large-angle-corrector-v1"
CORRECTOR = frozenset({
    "probe_hp1_hexapole", "probe_hp2_hexapole", "probe_hpol_hexapole_x", "probe_hpol_hexapole_y",
    "probe_hpc_hexapole_x", "probe_hpc_hexapole_y", "qpolx", "qpoly",
})
RELAY = frozenset(LENSES[k] for k in ("ADL", "TL22", "TL21", "TL12", "Mini", "OL"))


def c1_insert(stops, ring, diameter_um):
    """Narrow the physical C1 stop without moving either face or changing its fields."""
    previous = np.array([ring[k] for k in ("start_m", "stop_m", "inner_m", "outer_m")])
    radius = diameter_um*.5e-6
    if ring["key"] != "C1_aperture" or not 0. < radius <= previous[2]:
        raise ValueError("C1 insert must fit the installed opening")
    index, = np.flatnonzero(np.isclose(stops, previous, atol=1.e-12, rtol=0).all(axis=1))
    revised = stops.copy()
    revised[index, 2] = radius
    return revised, int(index)


def apply_correction(profile, settings, fit=None):
    """Change only the downstream windings. Keep the gun, aperture and C1–C3 fit."""
    if fit is None:
        fit = load_profile(bundled_root() / "docs/nanoprobe/data/large_angle_corrected/fit.json")
    if (fit.get("schema") != SCHEMA or fit.get("reference") != reference(profile)
            or profile["refinement"]["magnetic"]["material_model"] != "linear"):
        raise ValueError("Large Angle calibration requires its original linear FEM basis and source")
    updates = fit.get("current_A")
    required = {k for k in profile["current_A"] if k.partition("/")[0] in CORRECTOR | RELAY}
    if (not isinstance(updates, dict) or updates.keys() != required or not required <= settings.keys()
            or {k.partition("/")[0] for k in required} != CORRECTOR | RELAY
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in updates.values())):
        raise ValueError("Invalid or incomplete Large Angle relay currents")
    result = settings | updates
    read_lenses(result)  # Validate all series packs, including the two OL packs.
    return result, dict(schema=SCHEMA, fitted_current_A=updates.copy(), target_alpha95_mrad=35.,
                        reference_foil_um=13., reference_count=4096, reference_seed=1249)
