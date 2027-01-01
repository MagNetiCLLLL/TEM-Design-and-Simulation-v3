"""Screen signed Ideal Coil sections for low spherical aberration.

This is a local, paraxial design search. It produces candidate currents, never
changes the active instrument and does not certify transmission. Re-match
illumination and diffraction and test native rays before adopting a candidate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize

from temsim import input_io
from temsim.coil_projector import OBJECTIVE, PROJECTORS
from temsim.editor_batch_gun import restore_job
from tools.nanoprobe_total_field.coil_fifth_order import angular_terms
from tools.nanoprobe_total_field.coil_gradient_audit import KEYS, objective_pairs
from tools.nanoprobe_total_field.diagnose_coil_waists import larmor_factor


# The breaks are numerical matching stations, not field cutoffs or added lenses.
BREAKS_MM = (1599.2, 1814.4, 1960., 2160., 2340., 2986.65)
LENSES = (OBJECTIVE, *PROJECTORS)
LENGTH = 50.  # scales the radial coordinate relative to radial slope, in mm


@njit(cache=True)
def intervals(k, dd, spacing, cuts, theta):
    """Normalized launch at each station prevents growth of the transfer error."""
    rows = np.zeros((len(theta), 5))
    for m, angle in enumerate(theta):
        r, p = LENGTH*np.sin(angle), np.cos(angle)
        count = int(np.floor(angle/np.pi))
        peak, phase, cs = abs(r), 0., 0.
        for i in range(cuts[m], cuts[m+1]):
            a = .5*spacing[i]*k[i]
            c, s = np.cos(a), np.sin(a)
            b = s/k[i] if k[i] else .5*spacing[i]
            # Exact solenoid advance for each half of the midpoint cell.
            u, v = c*r+b*p, c*p-k[i]*s*r
            cs += .5*spacing[i]*((v*v+(k[i]*u)**2)**2-k[i]*dd[i]*u**4)
            end, p = c*u+b*v, c*v-k[i]*s*u
            if r*end < 0.:
                count += 1
            r = end
            peak = max(peak, abs(r))
            phase += 2.*abs(a)
        rows[m, 0] = count*np.pi + np.arctan2(abs(r), LENGTH*p*(-1 if count % 2 else 1))
        rows[m, 1] = np.log(np.hypot(r/LENGTH, p))
        rows[m, 2] = peak
        rows[m, 3] = phase
        rows[m, 4] = cs
    return rows


def observables(rows):
    amp = np.exp(np.r_[0., np.cumsum(rows[:-1, 1])])
    # The action is homogeneous of degree four in ray height and slope.
    return (float(np.dot(rows[:, 4], amp**4)), rows[:, 2]*amp,
            float(np.exp(-rows[:, 1].sum())))


def basis(state, z, *, include_fourth=False):
    """Bind each variable to an actual group of turns, pairing the OL packs."""
    from temsim.physics.copper_coil_field_provider import CopperCoilAssemblyPotential
    from temsim.physics.unified_field_runtime import get_unified_field_runtime

    sources = get_unified_field_runtime(state).snapshot.contributions
    owners = {r.source_id: r.potential for r in sources if isinstance(r.potential, CopperCoilAssemblyPotential)}
    if set(owners) != set(KEYS):
        raise ValueError("Expected the C3 and Probe Corrector round windings")
    objective_pairs(owners[OBJECTIVE], state.sample.z_mm)
    factor = larmor_factor(state.beam_voltage_kv)

    def center(p):
        return p.center_z_m+p.registration.origin_array_m[2]

    def field(p):
        if np.any(p.registration.origin_array_m[:2]) or not np.array_equal(p.registration.rotation_array, np.eye(3)):
            raise ValueError("Expected a centered axial winding")
        derivatives = p.axial_derivatives(z*.001-p.registration.origin_array_m[2],
                                           maximum_order=4 if include_fourth else 2)
        # The winding provider differentiates with respect to metres.
        terms = [factor*derivatives[0], factor*1.e-6*derivatives[2]]
        if include_fourth:
            terms.append(factor*1.e-12*derivatives[4])
        return np.stack(terms)

    fixed = sum(field(p) for key in KEYS if key not in LENSES for p in owners[key].coils)
    variables, seed, sizes = [], [], []
    for key in LENSES:
        owner = owners[key]
        packs = sorted(owner.coils, key=center)
        cells = sorted(owner.provenance.get("internal_current_distribution", {}).get("cells", ()),
                       key=lambda c: c["start_z_mm"])
        if not cells or len(cells) != len(packs):
            raise ValueError(f"{key} needs the installed axial section layout")
        first = len(cells)//2 if key == OBJECTIVE else 0
        sizes.append(len(cells)-first)
        for j in range(first, len(cells)):
            current = cells[j]["current_a"]
            if not current or not np.isclose(current*cells[j]["turn_count"], packs[j].ampere_turns):
                raise ValueError(f"Cannot normalize the {key} section current")
            column = field(packs[j])
            if key == OBJECTIVE:
                column += field(packs[len(packs)-1-j])
            variables.append(column/current)
            seed.append(current)
    return fixed, np.ascontiguousarray(np.stack(variables).transpose(1, 0, 2)), np.array(seed), sizes


def cancellation_rows(response, sizes):
    """Require P1 and P2 to cancel their *own* field at each upstream station.

    Distant sections produce nearly parallel field vectors. Orthonormalizing
    each block makes all independent constraints visible at the same scale.
    Keeping the two blocks separate also preserves cancellation when either
    master current changes sign or magnitude during a projection switch.
    """
    response = np.asarray(response, dtype=float)
    if (response.ndim != 2 or len(sizes) != len(LENSES) or sum(sizes) != len(response)
            or not np.isfinite(response).all() or response.shape[1] == 0):
        raise ValueError("Expected one upstream response per section and station")
    start = sum(sizes[:-2])
    constraints = []
    for count in sizes[-2:]:
        block = response[start:start+count]
        if count <= block.shape[1] or np.linalg.matrix_rank(block) < block.shape[1]:
            raise ValueError("Insufficient independent winding sections for leakage constraints")
        q, _ = np.linalg.qr(block)
        rows = np.zeros((block.shape[1], len(response)))
        rows[:, start:start+count] = q.T
        constraints.append(rows)
        start += count
    return np.vstack(constraints)


def search(state, gain, pitch=.8, ol_limit=2000., relay_limit=2010., c5_weight=.02):
    if not np.isfinite(c5_weight) or c5_weight < 0.:
        raise ValueError("Specify a non-negative C5 weight")
    if not np.isfinite([gain, pitch, ol_limit, relay_limit]).all() or min(gain, pitch, ol_limit, relay_limit) <= 0.:
        raise ValueError("Specify positive gain, step and section limits")
    if not np.allclose([state.sample.z_mm, state.camera.z_mm], [BREAKS_MM[0], BREAKS_MM[-1]], atol=1.e-7, rtol=0.):
        raise ValueError("Unexpected axial extent")
    parts = [np.linspace(a, b, 1+int(np.ceil((b-a)/pitch)))[:-1] for a, b in zip(BREAKS_MM, BREAKS_MM[1:])]
    z = np.concatenate([*parts, [BREAKS_MM[-1]]])
    cuts, spacing = np.searchsorted(z, BREAKS_MM), np.diff(z)
    # A null at the specimen alone can hide a large field between anchors.
    # Use a separate upstream sampling grid for design, then audit at 0.05 mm.
    upstream = np.linspace(0., BREAKS_MM[0], 257)
    fixed, fields, seed, sizes = basis(state, np.r_[upstream, (z[1:]+z[:-1])*.5], include_fourth=True)
    response = fields[0, :, :len(upstream)]
    constraints = cancellation_rows(response[:, ::128], sizes)
    influence_nt = response * (1.e9 / larmor_factor(state.beam_voltage_kv))
    # Remove the constrained row space for a well-scaled search derivative.
    # The final report below uses the original, unprojected fields.
    free_nt = influence_nt - constraints.T @ (constraints @ influence_nt)
    groups_p = (slice(-sum(sizes[-2:]), -sizes[-1]), slice(-sizes[-1], None))
    caps_nt = np.array([4.5, 1.3])

    def peaks_nt(currents, influence):
        return np.array([np.max(abs(currents[s] @ influence[s])) for s in groups_p])

    fixed = fixed[:, len(upstream):]
    fields = np.ascontiguousarray(fields[:, :, len(upstream):])
    scale = 180.
    groups = len(sizes)

    def evaluate(x, *, differential=False):
        currents = scale*x[:len(seed)]
        k = fixed[0]+currents @ fields[0]
        dd = fixed[1]+currents @ fields[1]
        theta = np.r_[0., x[len(seed):]]
        if differential:
            fourth = fixed[2]+currents @ fields[2]
            return angular_terms(k, dd, fourth, spacing, cuts, theta, LENGTH)
        return intervals(k, dd, spacing, cuts, theta)

    def loss(x):
        c3, radial, tangential = evaluate(x, differential=True)
        amps = x[:len(seed)]*scale
        # Penalize both components so a change of image rotation at large
        # tilt cannot evade the C5 objective. The reference scale is 110 mm.
        fifth = c5_weight*((radial/110.)**2+(tangential/110.)**2)
        return c3/100.+fifth+.0005*np.sum((amps/1000.)**2)+.001*np.sum(((amps-seed)/400.)**2)

    def continuity(x):
        rows = evaluate(x)
        # Four interior zeros and the fifth angular zero on the camera.
        return np.r_[rows[:, 0]-np.r_[x[len(seed):], 5*np.pi], rows[:, 1].sum()+np.log(gain),
                     constraints @ x[:len(seed)]]

    def limits(x):
        rows = evaluate(x)
        _, peak, _ = observables(rows)
        leakage = peaks_nt(x[:len(seed)]*scale, free_nt)
        return np.r_[1.-peak/[59., 80., 70., 90., 85.], 3.6-rows[0, 3], 1.-leakage/caps_nt]

    x = np.r_[seed/scale, np.zeros(groups-1)]
    # The upstream angular ray can magnify a small matching error by
    # thousands at the camera. Seed the matching phases from the camera.
    rev = np.zeros(groups)
    k = (fixed[0]+seed @ fields[0])[::-1].copy()
    dd = (fixed[1]+seed @ fields[1])[::-1].copy()
    for j in range(groups-1):
        rev[j+1] = intervals(k, dd, spacing[::-1], len(spacing)-cuts[::-1], rev)[j, 0]
    x[len(seed):] = 5*np.pi-rev[1:][::-1]
    caps = np.repeat([ol_limit]+[relay_limit]*(groups-1), sizes)/scale
    bounds = [(-cap, cap) for cap in caps]+[(.01, 5*np.pi-.01)]*(groups-1)
    result = minimize(loss, x, method="SLSQP", bounds=bounds,
                      constraints=({"type": "eq", "fun": continuity}, {"type": "ineq", "fun": limits}),
                      options=dict(ftol=5.e-9, maxiter=360, eps=2.e-7))
    # Recover matching conditions without spending further current on
    # reducing aberrations. A fractional error can move the last crossing by mm.
    seed_fit = result.x
    matched = minimize(lambda u: np.sum((u-seed_fit)**2), seed_fit,
                       jac=lambda u: 2.*(u-seed_fit), method="SLSQP", bounds=bounds,
                       constraints=({"type": "eq", "fun": continuity}, {"type": "ineq", "fun": limits}),
                       options=dict(ftol=1.e-12, maxiter=120, eps=1.e-8))
    sol = matched.x
    c3, peak, estimate = observables(evaluate(sol))
    _, radial, tangential = evaluate(sol, differential=True)
    drives = np.split(sol[:len(seed)]*scale, np.cumsum(sizes)[:-1])
    residual = float(np.max(abs(continuity(sol))))
    leakage = peaks_nt(sol[:len(seed)]*scale, influence_nt)
    violation = float(max(0., -np.min(limits(sol)), np.max(leakage/caps_nt-1.)))
    return dict(search_message=result.message, objective_converged=bool(result.success),
                matching_message=matched.message, matching_converged=bool(matched.success),
                constraints_met=bool(residual <= 1.e-6 and violation <= 1.e-6),
                max_equality_residual=residual, max_limit_violation=violation,
                target_gain=gain, integration_pitch_mm=pitch, estimated_gain=estimate,
                cancellation_stations_mm=upstream[::128].tolist(), upstream_samples=len(upstream),
                p1_p2_peak_nt=leakage.tolist(), p1_p2_limit_nt=caps_nt.tolist(),
                ol_limit_a=ol_limit, relay_limit_a=relay_limit, c5_weight=c5_weight,
                estimated_c3_mm=c3, estimated_c5_radial_mm=radial, estimated_c5_tangential_mm=tangential,
                estimated_c5_norm_mm=float(np.hypot(radial, tangential)), peak_angular_response_mm=peak.tolist(),
                candidate_section_currents_a={name: a.tolist() for name, a in zip(LENSES, drives, strict=True)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, default=4500.)
    parser.add_argument("--pitch", type=float, default=.8, help="Design quadrature only, in mm")
    parser.add_argument("--ol-limit", type=float, default=2000., help="Absolute current limit per objective group (A)")
    parser.add_argument("--relay-limit", type=float, default=2010., help="Absolute current limit per projector group (A)")
    parser.add_argument("--c5-weight", type=float, default=.02,
                        help="Weight on squared C5 magnitude divided by (110 mm)^2. Zero for C3 only.")
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    if request["context"]["method"] != "coil" or request["context"]["mode"] != "imaging":
        raise ValueError("Use an Ideal Coil imaging request")
    state = restore_job(request)
    with input_io.input_scope(state, inherit=False):
        report = search(state, args.gain, args.pitch, args.ol_limit, args.relay_limit, args.c5_weight)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(report["search_message"], report["matching_message"], "Constraints met", report["constraints_met"])


if __name__ == "__main__":
    main()
