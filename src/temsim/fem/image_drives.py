"""Signed, independent excitations of the installed joint image corrector."""
from __future__ import annotations

import math

import numpy as np

from .image_column import ROUND


# Order agrees with image_joint's five m=0 packs, two clocked m=3 pole sets,
# the two m=6 windings and the four auxiliary m=3 windings.
QUADRATURES = {"DP": 6, "HX1": 3, "HX2": 3}
POLAR = ("HP1", "HP2")
PAIRED = tuple(f"{key} {axis}" for key in QUADRATURES for axis in ("X", "Y"))
CHANNELS = ROUND + POLAR + PAIRED
LABELS = {name: f"Image {name}" for name in CHANNELS}


def check(drives):
    if (not isinstance(drives, dict) or set(drives) != set(CHANNELS)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in drives.values())):
        raise ValueError("Invalid joint image corrector winding currents")


def read(stage):
    """Evaluate the original signed phasors once. Never round-trip a manual X/Y pair."""
    currents, angles = stage["currents_a"], stage["rotation_rad"]
    explicit = stage.get("winding_currents_a")
    if explicit is not None:
        check(explicit)
        if any(explicit[k] != currents[k] for k in ROUND + POLAR):
            raise ValueError("Image corrector winding metadata changed")
        for key, order in QUADRATURES.items():
            pair = explicit[key+" X"], explicit[key+" Y"]
            if (currents[key], angles[key]) != (math.hypot(*pair), math.atan2(pair[1], pair[0])/order):
                raise ValueError("Image corrector winding quadratures changed")
        return explicit.copy()
    drives = {k: currents[k] for k in ROUND + POLAR}
    for key, order in QUADRATURES.items():
        phasor = currents[key]*np.exp(order*1j*angles[key])
        drives[key+" X"] = float(phasor.real)
        drives[key+" Y"] = float(phasor.imag)
    check(drives)
    return drives


def manual_entry(entry, drives):
    """Retain magnitudes and phases for display and exact signed currents for transport."""
    check(drives)
    currents = {k: drives[k] for k in ROUND + POLAR}
    angles = {}
    for key, order in QUADRATURES.items():
        x, y = drives[key+" X"], drives[key+" Y"]
        currents[key] = math.hypot(x, y)
        angles[key] = math.atan2(y, x)/order
    return dict(entry, insert_A=currents, dp_rad=angles.pop("DP"), trim_rad=angles,
                winding_currents_a=drives.copy())
