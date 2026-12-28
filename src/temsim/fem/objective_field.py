"""Axisymmetric objective-gap field targets on the signed FEM column.

The trial boundary data describe a redistribution of Bz along the bore
wall at fixed integrated magnetic potential difference. The extra field
solves the vacuum Laplace equation inside the cylinder. A pole and winding
design that produces these boundary values would require a separate solve.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.special import i0e, i1e


SCHEMA = "objective-gap-wall-v2"
CENTER_MM = 1599.2
WALL_MM = 2.88
HALF_GAP_MM = 2.7
WIDTH_MM = .9
CENTERS_MM = np.arange(-2, 3)*WIDTH_MM
PERIOD_MM = 80.
MODES = 480
START_MM = CENTER_MM-32.


def specification(weights):
    values = np.asarray(weights, dtype=float)
    if values.shape != (5,) or not np.all(np.isfinite(values)) or abs(values.sum()) > 1.e-10:
        raise ValueError("Require five finite wall amplitudes with zero sum")
    return dict(schema=SCHEMA, center_mm=CENTER_MM, bore_radius_mm=WALL_MM,
                gap_mm=2*HALF_GAP_MM, offsets_mm=CENTERS_MM.tolist(), half_width_mm=WIDTH_MM,
                wall_delta_T=values.tolist(), period_mm=PERIOD_MM, harmonics=MODES,
                propagation="direct-harmonic-at-rk-nodes")


def boundary(z_mm, weights):
    """Overlapping cosine-squared bumps, zero beyond the pole faces."""
    u = (np.asarray(z_mm)[..., None]-CENTER_MM-CENTERS_MM)/WIDTH_MM
    return np.where(abs(u) < 1., np.cos(.5*np.pi*u)**2, 0.) @ np.asarray(weights)


def continuation(z_mm, radius_mm, weights, *, modes=MODES, period=PERIOD_MM):
    """Return Br and Bz on a tensor mesh, including the regular solution at r=0.

    The Fourier transform of each bump is analytic. For positive k,
    Bz = Re(c exp(ikz)) I0(kr)/I0(kR) and Br has the same coefficient
    multiplied by -i I1(kr)/I0(kr). Zero wall integral removes k=0.
    """
    w = np.asarray(specification(weights)["wall_delta_T"])
    z = np.asarray(z_mm, dtype=float)-CENTER_MM
    r = np.asarray(radius_mm, dtype=float)
    if (z.ndim != 1 or r.ndim != 1 or not np.isfinite(z).all() or not np.isfinite(r).all()
            or np.any(r < 0.) or np.any(r > WALL_MM+1.e-6) or np.any(abs(z) >= period/2)):
        raise ValueError("Coordinates outside the objective bore continuation")
    k = (2*np.pi/period)*np.arange(1, modes+1)
    u = k*WIDTH_MM/np.pi
    envelope = np.sinc(u)+.5*(np.sinc(u-1)+np.sinc(u+1))
    coeff = (2*WIDTH_MM/period)*envelope*(np.exp(-1j*np.outer(k, CENTERS_MM)) @ w)
    phase = np.exp(1j*np.outer(z, k))*coeff
    kr = np.outer(k, np.minimum(r, WALL_MM))
    wall = (k*WALL_MM)[:, None]
    scale = np.exp(kr-wall)/i0e(wall)
    return phase.imag @ (scale*i1e(kr)), phase.real @ (scale*i0e(kr))


def polar_delta(table, weights):
    """Compute only the objective end of the sampled column."""
    z = 1000*table["z_m"]
    section = slice(int(np.searchsorted(z, START_MM)), None)
    if not (z[0] < START_MM and CENTER_MM < z[-1] < CENTER_MM+HALF_GAP_MM
            and abs(1000*table["radii_m"][-1]-WALL_MM) < 1.e-6):
        raise ValueError("The objective target requires its original FEM column grid")
    return section, direct_field(table["z_m"][section], table["radii_m"],
                                 table["polar_field_T"].shape[2], weights)


def direct_field(nodes, radii, angles, weights):
    """Evaluate the addition in SI at the requested positions, without z interpolation."""
    br, bz = continuation(nodes*1.e3, radii*1.e3, weights)
    theta = np.arange(angles)*(2*np.pi/angles)
    result = np.empty((*br.shape, angles, 3))
    result[..., 0] = br[..., None]*np.cos(theta)
    result[..., 1] = br[..., None]*np.sin(theta)
    result[..., 2] = bz[..., None]
    return result


def add_at_nodes(table, nodes, field):
    """Add the boundary solution once, for either a complete or a blocked RK4 trace."""
    if "coil_spectrum" in table:
        from temsim.fem.objective_coil import START_MM as first, component
        start = int(np.searchsorted(nodes, .001*first))
        if start < len(nodes):
            field[start:] += component(nodes[start:], table["radii_m"], field.shape[2],
                                       table["coil_spectrum"])
        return
    start = int(np.searchsorted(nodes, .001*START_MM))
    if start < len(nodes):
        field[start:] += direct_field(nodes[start:], table["radii_m"], field.shape[2],
                                      table["objective_field"]["wall_delta_T"])


def apply_target(study, table, spec):
    """Superpose the design field on a fresh, series-excited FEM trial."""
    if not isinstance(spec, dict):
        raise ValueError("Invalid objective field design")
    expected = specification(spec.get("wall_delta_T"))
    if "rk_substeps" in spec:
        if type(spec["rk_substeps"]) is not int or spec["rk_substeps"] not in (1, 2, 4, 8, 16):
            raise ValueError("Invalid objective subdivision")
        expected["rk_substeps"] = spec["rk_substeps"]
    if (spec != expected
            or "objective_field" in table):
        raise ValueError("Invalid or repeated objective field design")
    windows = [v for k, v in study.windows.items() if k.startswith("objective_lens/")]
    if len(windows) != 2 or any(w["gap_from_tip_mm"] != [CENTER_MM-HALF_GAP_MM, CENTER_MM+HALF_GAP_MM]
                                or w["bore_radius_mm"] != WALL_MM for w in windows):
        raise ValueError("Recalculate the design for the new pole geometry")
    section, delta = polar_delta(table, spec["wall_delta_T"])
    field = table["polar_field_T"].copy()
    field[section] += delta
    identity = json.dumps([str(table["field_sha"]), spec], sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return dict(table, polar_field_T=field, field_sha=np.array(digest), objective_field=spec,
                winding_only_T=table["polar_field_T"])
