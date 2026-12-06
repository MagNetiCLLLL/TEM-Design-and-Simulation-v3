"""Impose the rotational symmetry of round lenses on sampled bore field tables.

Modelling assumption (2026-12-05): every round lens is continuous and
rotationally symmetric, without openings. Azimuthal harmonics m >= 1 of a
3-D FEM bore table are then numerical, except the multipole orders of the
installed multipole windings near those windings.

Tables have shape (z, r, azimuth, 3) with Cartesian (Bx, By, Bz) on a
uniform azimuth grid; radius 0 holds the on-axis value. Filtering is done on
cylindrical components: an axisymmetric field has m = 0 in (Br, Bz) but
appears as m = +-1 in Cartesian (Bx, By).
"""
from __future__ import annotations

import numpy as np


def multipole_windows_m(sources, gun_exit_mm, margin_mm):
    """Axial windows (m) of excited multipole windings, with their harmonic order.

    Raises if a dipole (saddle) channel carries current: its m = 1 field is
    physical and must not be removed by the round-lens symmetry.
    """
    windows = []
    for key, row in sources.items():
        kind = row.get("kind")
        if kind == "round":
            continue
        current = row.get("current_A")
        coils = row.get("coils", ())
        if kind == "saddle":
            if current:
                raise ValueError(f"Dipole channel {key} is excited; the m = 1 field cannot be removed")
            continue
        order = {"quadrupole": 2, "hexapole": 3}.get(kind)
        if order is None:
            raise ValueError(f"Unknown winding kind {kind!r} for {key}")
        if not current or not coils:
            continue
        lo = min(c["center_z_mm"] - c["outer_height_mm"] / 2 for c in coils)
        hi = max(c["center_z_mm"] + c["outer_height_mm"] / 2 for c in coils)
        windows.append(((gun_exit_mm + lo - margin_mm) * 1e-3, (gun_exit_mm + hi + margin_mm) * 1e-3, order))
    return windows


def symmetrize(z_m, azimuth_rad, table, windows=(), axis_at_index0=True):
    """Return a copy keeping m = 0 everywhere and each window's own order inside it.

    Set axis_at_index0=False for tables whose first radius is not the axis
    (for example a single wall ring).
    """
    table = np.asarray(table, float)
    z_m = np.asarray(z_m, float)
    a = np.asarray(azimuth_rad, float)
    na = len(a)
    if table.ndim != 4 or table.shape[0] != len(z_m) or table.shape[2] != na or table.shape[3] != 3:
        raise ValueError("Expected a (z, r, azimuth, 3) field table")
    if not np.allclose(a, np.arange(na) * 2 * np.pi / na, atol=1e-12):
        raise ValueError("The azimuth grid must be uniform and start at zero")
    cos, sin = np.cos(a), np.sin(a)
    bx, by, bz = table[..., 0], table[..., 1], table[..., 2]
    br = bx * cos + by * sin
    bt = -bx * sin + by * cos
    spectra = [np.fft.rfft(c, axis=2) for c in (br, bt, bz)]
    keep = np.zeros((len(z_m), spectra[0].shape[2]), bool)
    keep[:, 0] = True
    for lo, hi, order in windows:
        if order < keep.shape[1]:
            keep[(z_m >= lo) & (z_m <= hi), order] = True
    br, bt, bz = (np.fft.irfft(s * keep[:, None, :], n=na, axis=2) for s in spectra)
    # No axial current crosses the bore, so an m = 0 azimuthal field is numerical.
    bt -= bt.mean(axis=2, keepdims=True)
    out = np.empty_like(table)
    out[..., 0] = br * cos - bt * sin
    out[..., 1] = br * sin + bt * cos
    out[..., 2] = bz
    if not axis_at_index0:
        return out
    # On the axis the field is the m = 0 limit: no transverse component.
    out[:, 0, :, 0] = 0.0
    out[:, 0, :, 1] = 0.0
    out[:, 0, :, 2] = table[:, 0, :, 2].mean(axis=1, keepdims=True)
    return out
