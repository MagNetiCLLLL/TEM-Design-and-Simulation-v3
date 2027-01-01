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


def diffraction_currents(currents, sizes, ratios):
    """Scale only P1 and P2 while retaining all section ratios."""
    values = np.asarray(currents, dtype=float).copy()
    if (len(sizes) != len(LENSES) or values.shape != (sum(sizes),)
            or np.shape(ratios) != (2,) or not np.isfinite(ratios).all()):
        raise ValueError("Need a complete relay and two signed P1/P2 ratios")
    offset = sum(sizes[:-2])
    values[offset:] *= np.repeat(ratios, sizes[-2:])
    return values


def diffraction_match(rows, phases):
    """Match a unit-slope ray traced backwards from the camera.

    For unit determinant, the reverse transfer in increasing reverse distance
    has second column (B, A). A phase of 4.5 pi and final unit amplitude in
    (r / LENGTH, p) require A=0 and B=+50 mm with four interior crossings.
    """
    return np.r_[rows[:, 0]-np.r_[phases, 4.5*np.pi], rows[:, 1].sum()]


def search(state, gain, pitch=.8, ol_limit=1550., relay_limit=1750., c5_weight=.02,
           *, c5_limit=21.6, diffraction_ratios=None):
    if not np.isfinite(c5_limit) or c5_limit <= 0.:
        raise ValueError("Specify a positive differential C5 limit")
    dual = diffraction_ratios is not None
    if dual and (np.shape(diffraction_ratios) != (2,) or not np.isfinite(diffraction_ratios).all()
                 or np.any(np.abs(diffraction_ratios) > 2.)):
        raise ValueError("Supply two initial P1/P2 ratios within [-2, 2]")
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
    caps_nt = np.array([4.35, 1.24])

    def peaks_nt(currents, influence):
        return np.array([np.max(abs(currents[s] @ influence[s])) for s in groups_p])

    fixed = fixed[:, len(upstream):]
    fields = np.ascontiguousarray(fields[:, :, len(upstream):])
    scale = 180.
    groups = len(sizes)
    phases = slice(len(seed), len(seed)+groups-1)
    reverse_spacing, reverse_cuts = spacing[::-1].copy(), len(spacing)-cuts[::-1]

    def evaluate(x, *, differential=False):
        currents = scale*x[:len(seed)]
        k = fixed[0]+currents @ fields[0]
        dd = fixed[1]+currents @ fields[1]
        theta = np.r_[0., x[phases]]
        if differential:
            fourth = fixed[2]+currents @ fields[2]
            return angular_terms(k, dd, fourth, spacing, cuts, theta, LENGTH)
        return intervals(k, dd, spacing, cuts, theta)

    def reverse_rows(currents, angles):
        k = fixed[0]+currents @ fields[0]
        dd = fixed[1]+currents @ fields[1]
        return intervals(k[::-1], dd[::-1], reverse_spacing, reverse_cuts, angles)

    def switched(x):
        return diffraction_currents(x[:len(seed)]*scale, sizes, x[-6:-4])

    def loss(x):
        c3, radial, tangential = evaluate(x, differential=True)
        amps = x[:len(seed)]*scale
        # Penalize both components so a change of image rotation at large
        # tilt cannot evade the C5 objective. The reference scale is 110 mm.
        fifth = c5_weight*((radial/110.)**2+(tangential/110.)**2)
        drive = np.sum((amps/1000.)**2)
        if dual:
            drive += np.sum((switched(x)[sum(sizes[:-2]):]/1000.)**2)
        return c3/100.+fifth+.0005*drive+.001*np.sum(((amps-seed)/400.)**2)

    def continuity(x):
        rows = evaluate(x)
        # Four interior zeros and the fifth angular zero on the camera.
        error = np.r_[rows[:, 0]-np.r_[x[phases], 5*np.pi], rows[:, 1].sum()+np.log(gain),
                      constraints @ x[:len(seed)]]
        if dual:
            reverse = reverse_rows(switched(x), np.r_[0., x[-4:]])
            error = np.r_[error, diffraction_match(reverse, x[-4:])]
        return error

    def limits(x):
        rows = evaluate(x)
        _, peak, _ = observables(rows)
        leakage = peaks_nt(x[:len(seed)]*scale, free_nt)
        _, radial, tangential = evaluate(x, differential=True)
        # The first interval includes a 2.88 mm bore. Keep the marginal
        # angular response below 65.8 mm for the approximately 43 mrad edge.
        remaining = np.r_[1.-peak/[65.8, 80., 70., 90., 85.], 3.6-rows[0, 3],
                          1.-leakage/caps_nt, 1.-(radial**2+tangential**2)/c5_limit**2]
        if dual:
            diff = switched(x)
            caps = np.repeat(np.minimum([730., 1410.], relay_limit), sizes[-2:])
            span = sum(sizes[:-2])
            change = (diff-x[:len(seed)]*scale) @ free_nt
            remaining = np.r_[remaining, 1.-(diff[span:]/caps)**2,
                              1.-peaks_nt(diff, free_nt)/[1.59, .88], 1.-np.max(abs(change))/3.1]
        return remaining

    x = np.r_[seed/scale, np.zeros(groups-1)]
    # The upstream angular ray can magnify a small matching error by
    # thousands at the camera. Seed the matching phases from the camera.
    rev = np.zeros(groups)
    for j in range(groups-1):
        rev[j+1] = reverse_rows(seed, rev)[j, 0]
    x[phases] = 5*np.pi-rev[1:][::-1]
    caps = np.repeat([ol_limit]+[relay_limit]*(groups-1), sizes)/scale
    bounds = [(-cap, cap) for cap in caps]+[(.01, 5*np.pi-.01)]*(groups-1)
    if dual:
        diff = diffraction_currents(seed, sizes, diffraction_ratios)
        target = np.zeros(groups)
        for j in range(groups-1):
            target[j+1] = reverse_rows(diff, target)[j, 0]
        x = np.r_[x, diffraction_ratios, target[1:]]
        bounds += [(-2., 2.)]*2+[(.01, 4.5*np.pi-.01)]*(groups-1)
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
    diffraction = None
    if dual:
        diff = switched(sol)
        original = sol[:len(seed)]*scale
        peaks = peaks_nt(diff, influence_nt)
        switch = float(np.max(abs((diff-original) @ influence_nt)))
        violation = max(violation, float(np.max(peaks/[1.59, .88]-1.)), switch/3.1-1.)
        reverse = reverse_rows(diff, np.r_[0., sol[-4:]])
        radius = np.exp(reverse[:, 1].sum())
        diffraction = dict(p1_p2_ratios=sol[-6:-4].tolist(), p1_p2_peak_nt=peaks.tolist(),
                           switch_peak_nt=switch, estimated_a=float(radius*np.cos(reverse[-1, 0])),
                           estimated_b_mm=float(LENGTH*radius*np.sin(reverse[-1, 0])),
                           p1_p2_peak_a=[float(np.max(abs(diff[s]))) for s in groups_p])
    return dict(search_message=result.message, objective_converged=bool(result.success),
                matching_message=matched.message, matching_converged=bool(matched.success),
                constraints_met=bool(residual <= 1.e-6 and violation <= 1.e-6),
                max_equality_residual=residual, max_limit_violation=violation,
                target_gain=gain, integration_pitch_mm=pitch, estimated_gain=estimate,
                cancellation_stations_mm=upstream[::128].tolist(), upstream_samples=len(upstream),
                p1_p2_peak_nt=leakage.tolist(), p1_p2_limit_nt=caps_nt.tolist(),
                ol_limit_a=ol_limit, relay_limit_a=relay_limit, c5_weight=c5_weight,
                c5_limit_mm=c5_limit, diffraction=diffraction,
                estimated_c3_mm=c3, estimated_c5_radial_mm=radial, estimated_c5_tangential_mm=tangential,
                estimated_c5_norm_mm=float(np.hypot(radial, tangential)), peak_angular_response_mm=peak.tolist(),
                candidate_section_currents_a={name: a.tolist() for name, a in zip(LENSES, drives, strict=True)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, default=4700.)
    parser.add_argument("--pitch", type=float, default=.8, help="Design quadrature only, in mm")
    parser.add_argument("--ol-limit", type=float, default=1550., help="Absolute current limit per objective group (A)")
    parser.add_argument("--relay-limit", type=float, default=1750., help="Absolute current limit per projector group (A)")
    parser.add_argument("--c5-weight", type=float, default=.02,
                        help="Weight on squared C5 magnitude divided by (110 mm)^2. Zero for C3 only.")
    parser.add_argument("--c5-limit", type=float, default=21.6, help="Maximum differential C5 magnitude (mm)")
    parser.add_argument("--diffraction-ratios", type=float, nargs=2, metavar=("P1", "P2"),
                        help="Also match +50 mm using these initial diffraction/imaging current ratios")
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    if request["context"]["method"] != "coil" or request["context"]["mode"] != "imaging":
        raise ValueError("Use an Ideal Coil imaging request")
    state = restore_job(request)
    with input_io.input_scope(state, inherit=False):
        report = search(state, args.gain, args.pitch, args.ol_limit, args.relay_limit, args.c5_weight,
                        c5_limit=args.c5_limit, diffraction_ratios=args.diffraction_ratios)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(report["search_message"], report["matching_message"], "Constraints met", report["constraints_met"])


if __name__ == "__main__":
    main()
