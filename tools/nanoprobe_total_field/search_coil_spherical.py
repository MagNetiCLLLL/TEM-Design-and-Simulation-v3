"""Screen signed Ideal Coil sections for low spherical aberration.

This is a local, paraxial design search. It produces candidate currents, never
changes the active instrument and does not certify transmission. Re-match
illumination and diffraction and test native rays before adopting a candidate.

--regional adds signed C3 windows and limits the relative image height at
P1, P2 and the DPA. These paraxial ratios screen for beam expansion. They
do not predict a current-weighted diameter, lost charge or aperture clearance.

--entrance minimizes cumulative C3 at the DL center, IL entrance and camera
under the supplied job's peak IL, P1 and P2 current limits. With this option,
--diffraction-ratios specifies the reference P1/P2 master ratios as well as
initializing the reverse match. The fine reference grid is for the captured
field only. The optimized currents still need an independent native check.
"""
import argparse
from functools import lru_cache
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
from tools.nanoprobe_total_field.coil_regional_c3 import planes
from tools.nanoprobe_total_field.diagnose_coil_waists import larmor_factor


# The breaks are numerical matching stations, not field cutoffs or added lenses.
BREAKS_MM = (1599.2, 1814.4, 1960., 2160., 2340., 2986.65)
LENSES = (OBJECTIVE, *PROJECTORS)
LENGTH = 50.  # scales the radial coordinate relative to radial slope, in mm


STATIONS = ("1900", "DL_IL_midpoint", "IL", "P1", "P1_P2_midpoint", "P2", "DPA", "camera")
STATIONS_MM = (1900., 1981.9, 2066.9, 2246.9, 2348.15, 2449.4, 2586.9, BREAKS_MM[-1])
REGION_NAMES = ("IL_to_P1", "midpoints", "1900_to_camera", "specimen_to_camera")
C3_CAPS_MM = np.array([.03072, 1.835, 2.223, 48.827])
HEIGHT_CAPS = np.array([.0085, .0620, .1455])
ENTRANCE_STATIONS = ("DL", "IL_start", "P1", "P2", "DPA", "camera")
ENTRANCE_WINDOWS = ("specimen_to_DL", "specimen_to_IL_start", "specimen_to_camera")
ENTRANCE_WEIGHTS = (.05, .1, .85)
LEAKAGE_FRACTION = .997


def check_stations(state):
    cuts = planes(state)
    aperture, = (a for a in state.apertures if a.key == "projection_chamber_dpa_aperture")
    cuts["DPA"] = aperture.z_mm
    if not np.allclose([cuts[k] for k in STATIONS], STATIONS_MM, rtol=0., atol=1.e-8):
        raise ValueError("Unexpected projector or DPA position for the regional screen")
    return cuts


def design_grid(pitch, regional):
    """Insert reporting nodes without adding matching phases or cutting fields."""
    return sampling_grid(pitch, STATIONS_MM if regional else ())


def sampling_grid(pitch, positions):
    knots = np.union1d(BREAKS_MM, positions) if len(positions) else BREAKS_MM
    parts = [np.linspace(a, b, 1+int(np.ceil((b-a)/pitch)))[:-1] for a, b in zip(knots, knots[1:])]
    z = np.concatenate([*parts, [BREAKS_MM[-1]]])
    return z, np.searchsorted(z, BREAKS_MM), np.searchsorted(z, positions)


@njit(cache=True)
def _march(k, dd, spacing, cuts, theta, stations):
    """Normalized launch at each station prevents growth of the transfer error."""
    rows = np.zeros((len(theta), 5))
    samples = np.empty((len(stations), 2))
    j = 0
    # A is the signed height for a unit-height, zero-slope Larmor launch.
    height, slope = 1., 0.
    cumulative, amplitude4 = 0., 1.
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
            if len(stations):
                # Apply the same two half-cell maps to A, without resetting
                # this independent ray at the angular matching stations.
                h, t = c*height+b*slope, c*slope-k[i]*s*height
                height, slope = c*h+b*t, c*t-k[i]*s*h
                if j < len(stations) and i+1 == stations[j]:
                    samples[j, 0] = cumulative+amplitude4*cs
                    samples[j, 1] = height
                    j += 1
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
        if len(stations):
            cumulative += amplitude4*cs
            amplitude4 *= ((r/LENGTH)**2+p*p)**2
    if j != len(stations):
        raise ValueError("Missing or unordered regional sampling nodes")
    return rows, samples


@njit(cache=True)
def intervals(k, dd, spacing, cuts, theta):
    return _march(k, dd, spacing, cuts, theta, np.empty(0, np.int64))[0]


def camera_transfer(k, spacing):
    """Recompute signed A and B without any fitted shooting phases."""
    end = len(k)
    rows, sample = _march(k, np.zeros_like(k), spacing, np.array([0, end]), np.zeros(1), np.array([end]))
    angle, log_amplitude = rows[0, :2]
    return float(sample[0, 1]), float(LENGTH*np.exp(log_amplitude)*np.sin(angle))


def regional_metrics(samples):
    """Signed C3 differences and absolute position transfer relative to the camera."""
    if samples.shape != (len(STATIONS), 2) or not np.isfinite(samples).all() or samples[-1, 1] == 0.:
        raise ValueError("Expected finite station values and nonzero camera height")
    reference, left, il, p1, right, _, _, total = samples[:, 0]
    return np.array([p1-il, right-left, total-reference, total]), abs(samples[[3, 5, 6], 1]/samples[-1, 1])


def entrance_metrics(samples):
    """Cumulative magnetic C3 from the specimen, retaining signed values."""
    if samples.shape != (len(ENTRANCE_STATIONS), 2) or not np.isfinite(samples).all() or samples[-1, 1] == 0.:
        raise ValueError("Expected finite entrance samples and nonzero camera height")
    return samples[[0, 1, 5], 0], abs(samples[[2, 3, 4], 1]/samples[-1, 1])


def entrance_reference(state, positions):
    """Trace the unmodified reference once on a fine grid without any fitted phases.

    Applying a coarse design step to the original currents can defocus
    the angular ray and strongly bias its fifth-order coefficient.
    """
    z, _, stations = sampling_grid(.05, positions)
    spacing = np.diff(z)
    fixed, fields, seed, _ = basis(state, (z[1:]+z[:-1])*.5, include_fourth=True)
    k, dd, fourth = fixed+seed @ fields
    cuts, phase = np.array([0, len(k)]), np.zeros(1)
    _, samples = _march(k, dd, spacing, cuts, phase, stations)
    _, radial, tangent = angular_terms(k, dd, fourth, spacing, cuts, phase, LENGTH)
    c3, _ = entrance_metrics(samples)
    norm = float(np.hypot(radial, tangent))
    if not np.isfinite(norm) or norm <= 0. or np.any(c3 <= 0.):
        raise ValueError("Expected a positive C3 and nonzero C5 imaging reference")
    return c3, norm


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


def diffraction_phases(k, dd, spacing, cuts):
    """Seed reverse shooting from the forward, zero-slope specimen ray.

    For A=0 and B=+50 mm, (50, 0) maps to (0, -1). Reversing the
    drift coordinate changes the slope sign, mapping phase t to 5 pi - t.
    Starting at the specimen avoids amplifying an initial P1 or P2
    mismatch back through the relay.
    """
    forward = np.zeros(len(cuts)-1)
    forward[0] = .5*np.pi
    for j in range(len(forward)-1):
        forward[j+1] = intervals(k, dd, spacing, cuts, forward)[j, 0]
    return 5*np.pi-forward[1:][::-1]


def search(state, gain, pitch=.8, ol_limit=1550., relay_limit=1750., c5_weight=.02,
           *, c5_limit=21.6, diffraction_ratios=None, regional=False, c5_radial_max=None, entrance=False):
    if regional and entrance:
        raise ValueError("Choose either the regional or the entrance objective")
    screened = regional or entrance
    if not np.isfinite(c5_limit) or c5_limit <= 0.:
        raise ValueError("Specify a positive differential C5 limit")
    if c5_radial_max is not None and (not np.isfinite(c5_radial_max) or c5_radial_max < -c5_limit):
        raise ValueError("Specify a finite radial ceiling compatible with the C5 magnitude limit")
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
    if entrance:
        if dual and np.any(np.asarray(diffraction_ratios) == 0.):
            raise ValueError("Entrance diffraction reference ratios must be nonzero")
        locations = check_stations(state)
        station_names = ENTRANCE_STATIONS
        # Avoid a duplicate final cell from the assembly's floating-point z.
        station_mm = tuple(locations[name] for name in station_names[:-1])+(BREAKS_MM[-1],)
        window_names = ENTRANCE_WINDOWS
        metrics = entrance_metrics
        z, cuts, stations = sampling_grid(pitch, station_mm)
        c3_caps, reference_c5 = entrance_reference(state, station_mm)
        c5_limit = min(c5_limit, reference_c5)
        if c5_radial_max is not None and c5_radial_max < -c5_limit:
            raise ValueError("The radial ceiling conflicts with the reference C5 magnitude")
    else:
        if regional:
            check_stations(state)
        station_names, station_mm, window_names = STATIONS, STATIONS_MM, REGION_NAMES
        metrics, c3_caps = regional_metrics, C3_CAPS_MM
        z, cuts, stations = design_grid(pitch, regional)
    spacing = np.diff(z)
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
    caps_nt = np.array([3.59, .958] if screened else [4.35, 1.24])
    diff_nt = np.array([1.303, .85] if screened else [1.59, .88])
    switch_nt = 2.39 if screened else 3.1
    diff_a = np.minimum([800., 1650.] if screened else [730., 1410.], relay_limit)
    angular_caps = np.array([65.85 if screened else 65.8, 80., 70., 90., 85.])

    def peaks_nt(currents, influence):
        return np.array([np.max(abs(currents[s] @ influence[s])) for s in groups_p])

    current_caps = np.array([ol_limit]+[relay_limit]*(len(sizes)-1), dtype=float)
    if entrance:
        seed_peak = np.array([max(abs(a)) for a in np.split(seed, np.cumsum(sizes)[:-1])])
        current_caps[2:] = np.minimum(current_caps[2:], seed_peak[2:])
        # Leave margin for peaks between the 257 upstream design samples.
        caps_nt = np.minimum(caps_nt, LEAKAGE_FRACTION*peaks_nt(seed, influence_nt))
        if dual:
            initial = diffraction_currents(seed, sizes, diffraction_ratios)
            diff_a = np.minimum(diff_a, seed_peak[-2:]*np.abs(diffraction_ratios))
            diff_nt = np.minimum(diff_nt, LEAKAGE_FRACTION*peaks_nt(initial, influence_nt))
            switch_nt = min(switch_nt, LEAKAGE_FRACTION*np.max(abs((initial-seed) @ influence_nt)))
        if np.min(caps_nt) <= 0. or np.min(diff_nt) <= 0. or switch_nt <= 0.:
            raise ValueError("Expected nonzero reference leakage and switch budgets")

    fixed = fixed[:, len(upstream):]
    fields = np.ascontiguousarray(fields[:, :, len(upstream):])
    scale = 180.
    groups = len(sizes)
    phases = slice(len(seed), len(seed)+groups-1)
    reverse_spacing, reverse_cuts = spacing[::-1].copy(), len(spacing)-cuts[::-1]

    # The objective and both constraints use the same finite-difference
    # probes. Cache the tracing results, never the large field arrays.
    @lru_cache(maxsize=160)
    def evaluate(key):
        x = np.frombuffer(key, dtype=float)
        currents = scale*x[:len(seed)]
        k = fixed[0]+currents @ fields[0]
        dd = fixed[1]+currents @ fields[1]
        theta = np.r_[0., x[phases]]
        fourth = fixed[2]+currents @ fields[2]
        terms = angular_terms(k, dd, fourth, spacing, cuts, theta, LENGTH)
        rows, samples = _march(k, dd, spacing, cuts, theta, stations)
        return rows, terms, samples

    def reverse_rows(currents, angles):
        k = fixed[0]+currents @ fields[0]
        dd = fixed[1]+currents @ fields[1]
        return intervals(k[::-1], dd[::-1], reverse_spacing, reverse_cuts, angles)

    def switched(x):
        return diffraction_currents(x[:len(seed)]*scale, sizes, x[-6:-4])

    def loss(x):
        _, (c3, radial, tangential), samples = evaluate(x.tobytes())
        amps = x[:len(seed)]*scale
        # Penalize both components so a change of image rotation at large
        # tilt cannot evade the C5 objective. The reference scale is 110 mm.
        fifth = c5_weight*((radial/110.)**2+(tangential/110.)**2)
        drive = np.sum((amps/1000.)**2)
        if dual:
            drive += np.sum((switched(x)[sum(sizes[:-2]):]/1000.)**2)
        change = np.sum(((amps-seed)/400.)**2)
        if entrance:
            windows, height = metrics(samples)
            # A reduction at either upstream station must survive the relay.
            objective = np.dot(ENTRANCE_WEIGHTS, (windows/c3_caps)**2)
            return 10.*(objective+fifth+.0005*np.sum((height/HEIGHT_CAPS)**2)
                        +.00001*drive+.00002*change)
        if regional:
            windows, height = regional_metrics(samples)
            # Give the three partial windows equal weight relative to their
            # caps, retaining the full-column C3 and C5 objectives.
            local = np.sum((windows[:3]/C3_CAPS_MM[:3])**2)
            footprint = np.sum((height/HEIGHT_CAPS)**2)
            # Scale the composite loss to order ten for SLSQP.
            return 20.*(c3/100.+fifth+.002*local+.001*footprint+.02*(.0005*drive+.001*change))
        return c3/100.+fifth+.0005*drive+.001*change

    def continuity(x):
        rows = evaluate(x.tobytes())[0]
        # Four interior zeros and the fifth angular zero on the camera.
        error = np.r_[rows[:, 0]-np.r_[x[phases], 5*np.pi], rows[:, 1].sum()+np.log(gain),
                      constraints @ x[:len(seed)]]
        if dual:
            reverse = reverse_rows(switched(x), np.r_[0., x[-4:]])
            error = np.r_[error, diffraction_match(reverse, x[-4:])]
        return error

    def limits(x):
        rows, (_, radial, tangential), samples = evaluate(x.tobytes())
        _, peak, _ = observables(rows)
        leakage = peaks_nt(x[:len(seed)]*scale, free_nt)
        # The first interval includes a 2.88 mm bore. Keep the marginal
        # angular response near 65.8 mm for the approximately 43 mrad edge.
        remaining = np.r_[1.-peak/angular_caps, 3.6-rows[0, 3],
                          1.-leakage/caps_nt, 1.-(radial**2+tangential**2)/c5_limit**2]
        if c5_radial_max is not None:
            # A norm cap alone can let the signed radial term move positive.
            # The finite-aperture fit must still be checked with native rays.
            remaining = np.r_[remaining, (c5_radial_max-radial)/c5_limit]
        if screened:
            windows, height = metrics(samples)
            remaining = np.r_[remaining, 1.-abs(windows)/c3_caps, 1.-height/HEIGHT_CAPS]
        if dual:
            diff = switched(x)
            caps = np.repeat(diff_a, sizes[-2:])
            span = sum(sizes[:-2])
            change = (diff-x[:len(seed)]*scale) @ free_nt
            remaining = np.r_[remaining, 1.-(diff[span:]/caps)**2,
                              1.-peaks_nt(diff, free_nt)/diff_nt, 1.-np.max(abs(change))/switch_nt]
        return remaining

    x = np.r_[seed/scale, np.zeros(groups-1)]
    # The upstream angular ray can magnify a small matching error by
    # thousands at the camera. Seed the matching phases from the camera.
    rev = np.zeros(groups)
    for j in range(groups-1):
        rev[j+1] = reverse_rows(seed, rev)[j, 0]
    x[phases] = 5*np.pi-rev[1:][::-1]
    caps = np.repeat(current_caps, sizes)/scale
    bounds = [(-cap, cap) for cap in caps]+[(.01, 5*np.pi-.01)]*(groups-1)
    if dual:
        diff = diffraction_currents(seed, sizes, diffraction_ratios)
        target = np.zeros(groups)
        if screened:
            target[1:] = diffraction_phases(fixed[0]+diff @ fields[0], fixed[1]+diff @ fields[1], spacing, cuts)
        else:
            for j in range(groups-1):
                target[j+1] = reverse_rows(diff, target)[j, 0]
        x = np.r_[x, diffraction_ratios, target[1:]]
        bounds += [(-2., 2.)]*2+[(.01, 4.5*np.pi-.01)]*(groups-1)
    result = minimize(loss, x, method="SLSQP", bounds=bounds,
                      constraints=({"type": "eq", "fun": continuity}, {"type": "ineq", "fun": limits}),
                      options=dict(ftol=5.e-9, maxiter=1200 if screened else 360,
                                   eps=1.5e-8 if screened else 2.e-7))
    # Recover matching conditions without spending further current on
    # reducing aberrations. A fractional error can move the last crossing by mm.
    seed_fit = result.x
    matched = minimize(lambda u: np.sum((u-seed_fit)**2), seed_fit,
                       jac=lambda u: 2.*(u-seed_fit), method="SLSQP", bounds=bounds,
                       constraints=({"type": "eq", "fun": continuity}, {"type": "ineq", "fun": limits}),
                       options=dict(ftol=1.e-12, maxiter=120, eps=1.e-8))
    sol = matched.x
    rows, (_, radial, tangential), samples = evaluate(sol.tobytes())
    c3, peak, estimate = observables(rows)
    drives = np.split(sol[:len(seed)]*scale, np.cumsum(sizes)[:-1])
    residual = float(np.max(abs(continuity(sol))))
    leakage = peaks_nt(sol[:len(seed)]*scale, influence_nt)
    violation = float(max(0., -np.min(limits(sol)), np.max(leakage/caps_nt-1.),
                          np.max(abs(sol[:len(seed)])/caps)-1.))
    diffraction = None
    if dual:
        diff = switched(sol)
        original = sol[:len(seed)]*scale
        peaks = peaks_nt(diff, influence_nt)
        switch = float(np.max(abs((diff-original) @ influence_nt)))
        violation = max(violation, float(np.max(peaks/diff_nt-1.)), switch/switch_nt-1.)
        reverse = reverse_rows(diff, np.r_[0., sol[-4:]])
        radius = np.exp(reverse[:, 1].sum())
        diffraction = dict(p1_p2_ratios=sol[-6:-4].tolist(), p1_p2_peak_nt=peaks.tolist(),
                           switch_peak_nt=switch, estimated_a=float(radius*np.cos(reverse[-1, 0])),
                           estimated_b_mm=float(LENGTH*radius*np.sin(reverse[-1, 0])),
                           p1_p2_peak_a=[float(np.max(abs(diff[s]))) for s in groups_p])
    report = dict(
        search_message=result.message, objective_converged=bool(result.success),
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

    if c5_radial_max is not None:
        report["c5_radial_max_mm"] = float(c5_radial_max)
    if screened:
        windows, height = metrics(samples)
        positions = ("P1", "P2", "DPA")
        a, b = camera_transfer(fixed[0]+sol[:len(seed)]*scale @ fields[0], spacing)
        section = "entrance" if entrance else "regional"
        report[section] = dict(
            direct_camera=dict(a=a, b_mm=b, gain_error=abs(a)-gain),
            objective_iterations=int(result.nit), matching_iterations=int(matched.nit),
            stations_mm=dict(zip(station_names, station_mm, strict=True)),
            cumulative_c3_mm=dict(zip(station_names, samples[:, 0].tolist(), strict=True)),
            signed_c3_mm=dict(zip(window_names, windows.tolist(), strict=True)),
            absolute_c3_limit_mm=dict(zip(window_names, c3_caps.tolist(), strict=True)),
            position_transfer=dict(zip(station_names, samples[:, 1].tolist(), strict=True)),
            height_ratio=dict(zip(positions, height.tolist(), strict=True)),
            height_ratio_limit=dict(zip(positions, HEIGHT_CAPS.tolist(), strict=True)),
            angular_response_limit_mm=angular_caps.tolist(),
            equality_residuals=continuity(sol).tolist(),
            definition="Signed C3 differences use the whole round field. Height ratios are |A(z)/A(camera)| "
                       "for a unit-height Larmor ray. They screen transverse expansion only. Current-weighted "
                       "footprints, charge and clearance require a full native beam trace.")
        if entrance:
            report[section].update(
                reference_max_step_mm=.05, reference_c5_norm_mm=reference_c5,
                reference_peak_a=dict(zip(LENSES, seed_peak.tolist(), strict=True)),
                reference_p1_p2_peak_nt=peaks_nt(seed, influence_nt).tolist(),
                leakage_limit_fraction=LEAKAGE_FRACTION,
                normalized_c3_weights=dict(zip(window_names, ENTRANCE_WEIGHTS, strict=True)),
                current_limit_a=dict(zip(LENSES, current_caps.tolist(), strict=True)),
                candidate_peak_a={k: float(max(abs(a))) for k, a in zip(LENSES, drives, strict=True)})
            if dual:
                diffraction.update(reference_p1_p2_ratios=np.asarray(diffraction_ratios).tolist(),
                                   reference_p1_p2_peak_nt=peaks_nt(initial, influence_nt).tolist())
        if dual:
            a, b = camera_transfer(fixed[0]+diff @ fields[0], spacing)
            diffraction.update(p1_p2_limit_a=diff_a.tolist(), p1_p2_limit_nt=diff_nt.tolist(),
                               switch_limit_nt=switch_nt, direct_camera=dict(a=a, b_mm=b, length_error_mm=b-50.))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, default=4800.)
    parser.add_argument("--pitch", type=float, default=.8, help="Design quadrature only, in mm")
    parser.add_argument("--ol-limit", type=float, default=1550., help="Absolute current limit per objective group (A)")
    parser.add_argument("--relay-limit", type=float, default=2320., help="Absolute current limit per projector group (A)")
    parser.add_argument("--c5-weight", type=float, default=.02,
                        help="Weight on squared C5 magnitude divided by (110 mm)^2. Zero for C3 only.")
    parser.add_argument("--c5-limit", type=float, default=21.6, help="Maximum differential C5 magnitude (mm)")
    parser.add_argument("--diffraction-ratios", type=float, nargs=2, metavar=("P1", "P2"),
                        help="Also match +50 mm using these initial diffraction/imaging current ratios")
    parser.add_argument("--c5-radial-max", type=float,
                        help="Signed upper bound on differential radial C5 (mm), in addition to the norm limit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--regional", action="store_true",
                       help="Bound IL to P1 C3, surrounding windows and relative P1/P2/DPA image heights")
    group.add_argument("--entrance", action="store_true",
                       help="Reduce C3 at DL, IL entrance and camera with per-lens reference current limits")
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    if request["context"]["method"] != "coil" or request["context"]["mode"] != "imaging":
        raise ValueError("Use an Ideal Coil imaging request")
    state = restore_job(request)
    with input_io.input_scope(state, inherit=False):
        report = search(state, args.gain, args.pitch, args.ol_limit, args.relay_limit, args.c5_weight,
                        c5_limit=args.c5_limit, diffraction_ratios=args.diffraction_ratios, regional=args.regional,
                        c5_radial_max=args.c5_radial_max, entrance=args.entrance)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(report["search_message"], report["matching_message"], "Constraints met", report["constraints_met"])


if __name__ == "__main__":
    main()
