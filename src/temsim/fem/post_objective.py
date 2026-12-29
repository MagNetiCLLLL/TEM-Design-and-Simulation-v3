"""Post-specimen OL trim in the linear Normal B projection model.

Inside the aperture, each cosine-I0 mode solves the axisymmetric vacuum
field equation. Apply the hard-edge transition to A_phi so that the
transport's radial flux reconstruction retains the associated fringe.
The isolated downstream support is an idealized boundary condition.
No independent physical winding or magnetic shielding is assumed proven.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib

import numpy as np
from scipy.special import betainc, i0


SCHEMA = "normal-b-post-objective-v1"
CURRENT_A = -11.961822103187144
LENGTH_MM = 10.97267539
RADIUS_MM = 2.88
TRANSITION_MM = 1.5
# Axis amplitudes in T. The fit holds the OL exit B,D at 300 kV fixed.
# See tools/nanoprobe_total_field/post_objective_fit.py.
COEFFICIENTS_T = (
    -0.002978739149347538, -0.002178016542265069, 0.007834465437697622,
    -0.0026599170905040304, -0.017673411207269597, -0.0010108955227825715,
    0.016024321333032637, 0.01194032964576876, -0.00021366053137722934,
    -0.005084626627499085, -0.002709635243146798, -0.0010068738627179977,
    -0.0002833406395890939,
)


def modes(offset_mm, radii_mm):
    """Bz response per tesla of each on-axis harmonic, before summation."""
    z = np.asarray(offset_mm)
    k = np.arange(len(COEFFICIENTS_T))*np.pi/LENGTH_MM
    radial = i0(np.outer(np.minimum(radii_mm, RADIUS_MM), k))
    ramp = betainc(6, 6, np.clip(np.minimum(z, LENGTH_MM-z)/TRANSITION_MM, 0., 1.))
    return (ramp[:, None]*np.cos(np.outer(z, k)))[:, None, :]*radial[None, :, :]


def apply_trim(field, ol_a, *, coefficients=None):
    """Return a new field with the downstream trim tied to the frozen OL."""
    meta = deepcopy(field.meta)
    z = field.z_mm
    end = meta["windows_mm"]["OL"][1]
    if (field.names[0] != "OL" or meta["material_model"] != "linear"
            or meta.get("compact") or "post_objective" in meta or "objective_field" in meta
            or abs(meta["objective_bore_mm"]-RADIUS_MM) > 2.e-7
            or abs(z[0]-1599.1999975) > 1.e-8 or abs(end-z[0]-LENGTH_MM) > 1.e-8
            or ol_a != CURRENT_A):
        raise ValueError("The post-objective trim needs the unmodified Normal B objective")
    region = z < end
    local = z[region]
    bore = field.bz_t_per_a_r.copy()
    axis = field.bz_t_per_a.copy()
    values = np.asarray(COEFFICIENTS_T if coefficients is None else coefficients, dtype=float)
    if values.shape != (len(COEFFICIENTS_T),) or not np.isfinite(values).all():
        raise ValueError("Invalid downstream objective harmonics")
    trim = modes(local-z[0], field.radii_mm) @ values
    if not np.isfinite(trim).all() or np.any(trim[0] != 0.) or np.max(abs(trim)) > 5.:
        raise ValueError("Invalid post-objective correction field")
    before = axis[region, 0]*ol_a
    bore[region, :, 0] += trim/ol_a
    axis[region, 0] = bore[region, 0, 0]
    after = axis[region, 0]*ol_a
    peak = np.argmax(abs(after))
    meta["peak_z_mm"]["OL"] = float(local[peak])
    meta["peak_t_per_a"]["OL"] = float(abs(after[peak]/ol_a))
    meta["post_objective"] = dict(
        schema=SCHEMA, z_mm=local.tolist(), before_t=before.tolist(), after_t=after.tolist(),
        main_A=ol_a, length_mm=LENGTH_MM, bore_radius_mm=RADIUS_MM,
        transition_mm=TRANSITION_MM, axis_coefficients_T=values.tolist(),
        peak_axis_trim_T=float(np.max(abs(after-before))),
        peak_bore_trim_T=float(np.max(abs(trim))),
        base_basis_sha256=meta["basis_sha256"], base_radial_basis_sha256=meta["radial_basis_sha256"],
        scope="Cosine-I0 bore harmonics with C5 axial flux tapers. Ideal post-specimen "
              "support, with no solved winding, return leakage or shield hardware.")
    if coefficients is not None:
        meta["post_objective"]["design"] = "chromatic-imaging-v1"
    meta.update(basis_sha256=hashlib.sha256(axis.tobytes()).hexdigest(),
                radial_basis_sha256=hashlib.sha256(bore.tobytes()).hexdigest(),
                scope="Linear A-phi projector with reflected OL base plus a downstream harmonic trim. "
                      "OL overlap diagnostics apply to the base field.")
    return replace(field, bz_t_per_a=axis, bz_t_per_a_r=bore, meta=meta)
