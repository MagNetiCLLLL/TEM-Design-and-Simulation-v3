"""Measured field profiles from the original linear FEM projector winding basis."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from temsim.fem.projector_field import LENSES, _extract


def principal_lobe(z, b):
    """Find the first half-height crossing on either side of the absolute maximum."""
    y = np.abs(b)
    if (y.ndim != 1 or z.shape != y.shape or not y.size or not np.isfinite(y).all()
            or not np.isfinite(z).all() or np.any(np.diff(z) <= 0.)):
        raise ValueError("Invalid projector field samples")
    peak = int(y.argmax())
    half = y[peak]/2
    lower = np.flatnonzero(y[:peak] < half)
    upper = np.flatnonzero(y[peak:] < half)
    if not lower.size or not upper.size:
        raise ValueError("Field samples do not bracket the principal lobe")
    left, right = int(lower[-1]), peak + int(upper[0])
    zl = np.interp(half, y[[left, left+1]], z[[left, left+1]])
    zr = np.interp(half, y[[right, right-1]], z[[right, right-1]])
    return peak, left, right, float(zr-zl)


def installed_lens_profiles(profile, field, currents):
    """Pair each windowed, isolated Bz contribution with its own FEM pole polygons.

    Compute widths at full resolution. Only the plot samples are thinned.
    Lens labels refer to the installed gap centres, in mm from the tip.
    """
    if (field.meta.get("material_model") != "linear" or field.meta.get("compact") is not False
            or field.names != tuple(LENSES)):
        raise ValueError("The installed linear geometry and field basis are required")
    origin, _, windows, _, recipe = _extract(profile)
    if (hashlib.sha256(recipe.encode()).hexdigest() != field.meta["section_sha256"]
            or hashlib.sha256(field.bz_t_per_a.tobytes()).hexdigest() != field.meta["basis_sha256"]):
        raise ValueError("Projector sections or sampled fields differ from the calibrated geometry")
    spec = json.loads(recipe)
    shift = float(field.meta.get("projection_shift_mm", 0.))
    if not np.isfinite(shift) or shift < 0.:
        raise ValueError("Invalid projection column extension")
    # The objective stays fixed. Translate all downstream hardware together,
    # including field windows and winding endpoints, in emitter coordinates.
    origin += shift
    z = field.z_mm
    profiles = {}
    for j, name in enumerate(field.names[1:], 1):
        lens = LENSES[name]
        current = float(currents[name])
        gap_z = np.asarray(windows[name]["gap_from_tip_mm"])+shift
        lo, hi = (v+shift for v in windows[name]["window_from_tip_mm"])
        if (not np.isfinite(current) or [lo, hi] != field.meta["windows_mm"][name]
                or not lo < gap_z[0] < gap_z[1] < hi):
            raise ValueError(f"Inconsistent {name} geometry, support or drive")
        sections = {}
        for side, end in (("upper", 0), ("lower", 1)):
            pole = spec["iron"][f"{lens}_{side}_pole/body"]
            zr = np.array(pole["zr_mm"], dtype=float)
            zr[:, 0] += origin
            face = zr[np.isclose(zr[:, 0], gap_z[end], atol=1.e-7, rtol=0), 1]
            if not len(face):
                raise ValueError(f"{name} {side} pole does not meet its own gap")
            sections[f"{side}_zr_mm"] = zr.tolist()
            sections[f"{side}_radius_mm"] = float(face.min())
        pack, = spec["packs"][name]
        installed, = field.meta["packs_mm"][name]
        if {**pack, "start": pack["start"]+shift, "stop": pack["stop"]+shift} != installed:
            raise ValueError(f"Inconsistent {name} winding position")
        unit = field.bz_t_per_a[:, j]
        peak, left, right, width = principal_lobe(z, unit)
        start = max(0, int(np.searchsorted(z, lo))-1)
        stop = min(len(z)-1, int(np.searchsorted(z, hi)))
        if not start <= left < peak < right <= stop or np.any(unit[:start]) or np.any(unit[stop+1:]):
            raise ValueError(f"Field outside the installed {name} window")
        step = max(1, int(np.ceil((stop-start)/480)))
        indices = np.unique(np.r_[start:stop:step, start+1, stop-1, stop, left, left+1, peak, right-1, right])
        profiles[name] = dict(**sections, gap_mm=float(np.diff(gap_z)[0]), gap_center_mm=float(gap_z.mean()),
            window_mm=[lo, hi], turns=pack["turns"], coil_inner_mm=pack["inner"], coil_outer_mm=pack["outer"],
            coil_start_mm=pack["start"]+origin, coil_stop_mm=pack["stop"]+origin,
            coil_length_mm=pack["stop"]-pack["start"], current_a=current,
            fwhm_mm=width, peak_t=float(current*unit[peak]), peak_z_mm=float(z[peak]),
            z_mm=z[indices].tolist(), bz_t=(current*unit[indices]).tolist())
    return profiles
