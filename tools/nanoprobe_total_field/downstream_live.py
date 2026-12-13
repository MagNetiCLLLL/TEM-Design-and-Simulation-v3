"""Continue this launch's specimen states in the axial FEM projector basis.

This is a first-order, vacuum optical reference. It does not continue the
upstream three-dimensional field grid beyond its support or scatter in matter.
"""

import math

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from common import sha
from temsim.fem.live_trace import _check_run, _station_slice
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_objective_currents
from temsim.fem.projector import receiver_planes
from temsim.optics.direct_alignment import PROJECTOR_KEYS
from temsim.physics.condenser_response import _transport
from temsim.physics.fem_source_sampling import larmor_factor
from temsim.physics.hard_edge_lens import window_mask


KEYS = ("objective_lens", *PROJECTOR_KEYS)
LABELS = ("OL", "D", "I", "P1", "P2")
DPA = "projection_chamber_dpa_aperture"
DRIFT = "@vacuum_drift:project_and_recording_system:noenergyfilter"


def _handoff(directory, point, result):
    case = point["case"]
    path = directory / f"{case}-ray-paths.npz"
    if sha(path) != result["ray_paths_sha256"]:
        raise ValueError("The representative rays do not match this emission")
    with np.load(directory / f"{case}-trace.npz", allow_pickle=False) as column, \
            np.load(path, allow_pickle=False) as rays:
        _check_run(result, column, rays)
        rows = np.flatnonzero(column["loss"] == -1)
        ids = column["ids"][rows]
        w = column["weights"][ids]*1e6  # microampere to pA
        shown = rays["source_ids"][rays["groups"] == 3]
        if (len(ids) != result["sample"] or np.any(np.diff(ids) <= 0)
                or not np.isin(shown, ids).all() or np.any(w <= 0)
                or not np.isclose(w.sum(), result["sample_nA"]*1e3, rtol=1.e-10, atol=0.)):
            raise ValueError("Inconsistent downstream source IDs or current ledger")
        if (column["plane_names"][-1] != "specimen"
                or abs(column["plane_z"][-1]*1e3-result["sample_z_mm"]) > 1e-8):
            raise ValueError("Missing specimen exit state")
        states = _station_slice(column, "plane_states", rows, [-1], 5)[:, 0]
        if (not np.isfinite(states).all() or np.any(states[:, 4] <= 0.)
                or not np.array_equal(states[:, :4], column["end"][rows])):
            raise ValueError("Invalid specimen position, direction or energy")
    return ids, w, states, shown


def _boundaries(point, sample, receivers):
    """Use the same placed mechanical primitives as the incident FEM column."""
    from temsim.optics.column import default_state
    from temsim.physics.potential_geometry import capture_potential_geometry
    from temsim.physics.unified_particle_contacts import compile_contact_geometry

    state = default_state()
    assembly = state._resolved_assembly
    selected = {str(file).replace("\\", "/").split("/")[-1] for _, file in assembly.selected_module_paths}
    if not all(input_file(point, name).name in selected for name in
               ("gun_manifest", "column_manifest", "recording_manifest")):
        raise ValueError("Downstream optics require the installed projector assembly")
    geometry = compile_contact_geometry(capture_potential_geometry(
        state, sample*.001, receivers["camera"]*.001))
    boundaries = []
    for i, (owner, _) in enumerate(geometry.rows):
        lo = max(sample, geometry.axial_lower_m[i]*1000.)
        hi = min(receivers["camera"], geometry.axial_upper_m[i]*1000.)
        if hi < lo:
            continue
        if not geometry.native[i] or np.any(geometry.origins_mm[i, :2]):
            raise ValueError(f"Unsupported non-coaxial projector stop {owner}")
        boundaries.append((owner, lo, hi, float(geometry.radii_mm[i])))
    widths = {}
    for name, key, shape in (("screen", "flu_screen", "disk"), ("camera", "camera", "square")):
        part = assembly.part(key)
        if part.data["mechanical_footprint_shape"] != shape:
            raise ValueError("Unexpected receptor geometry")
        widths[name] = float(part.data["outer_width_mm"])
    return boundaries, widths


def _fields(archive, point, edge, sample, receivers):
    validate_objective_currents(point["current_A"])
    if edge["edge_smoothing_mm"] != 0.:
        raise ValueError("An axial hard-edge FEM basis is required")
    sections, currents = [], {}
    planes = [("specimen", "Specimen", sample)]
    with np.load(archive, allow_pickle=False) as data:
        if (str(data["mesh_sha256"]) != point["assets"]["mesh"]["sha256"]
                or str(data["basis_sha256"]) != edge["basis_sha256"]):
            raise ValueError("Downstream FEM response and active mesh or winding basis differ")
        for key, label in zip(KEYS, LABELS, strict=True):
            windows = [row for row in edge["windows"] if row["source"].startswith(key+"/")]
            names = {k for k in point["current_A"] if k.startswith(key+"/")}
            if (names != {w["source"] for w in windows} or len(names) != (2 if label == "OL" else 1)
                    or len({tuple(w["window_from_tip_mm"]) for w in windows}) != 1):
                raise ValueError(f"Unresolved downstream winding {key}")
            current = currents[label] = float(point["current_A"][sorted(names)[0]])
            lo, hi = windows[0]["window_from_tip_mm"]
            start = max(sample, lo)
            z, response, mask = data[key+"_0.015625"].T
            if (not np.isfinite(current) or (sections and start < sections[-1][1])
                    or not z[0]*1e3 <= start < hi <= z[-1]*1e3
                    or not np.array_equal(mask, window_mask(z, windows, edge["shield_planes_from_tip_mm"]))):
                raise ValueError(f"Invalid hard-edge support for {key}")
            sections.append((start, hi, CubicSpline(z*1e3, current*response, extrapolate=False)))
            centre = .5*sum(windows[0]["gap_from_tip_mm"])
            planes.append((key, "OL exit" if label == "OL" else label, hi if label == "OL" else centre))
    if sections[-1][1] >= receivers["screen"]:
        raise ValueError("The projector extends beyond the selected screen")
    planes.extend((key, key.title(), receivers[key]) for key in ("screen", "camera"))
    return sections, currents, planes


def _grid(sections, planes, boundaries, inset, substeps):
    """Include both mechanical faces and all field endpoints exactly."""
    z = [v for _, _, v in planes]
    z.extend(face for _, lo, hi, _ in boundaries for face in (lo, hi))
    z.extend(np.arange(planes[0][2], planes[-1][2], 2.))
    for i, (lo, hi, _) in enumerate(sections):
        pitch = .02 if i == 0 else .2
        z.extend(np.linspace(lo, hi, 1+math.ceil((hi-lo)/pitch)))
    z = np.unique(z)
    # Each drift is exact. The solver samples fields more densely than the
    # display, preserving field-free intervals outside the physical windows.
    middle = (z[1:]+z[:-1])*.5
    steps = np.ones(len(middle), np.int64)
    for lo, hi, _ in sections:
        active = (lo <= middle) & (middle < hi)
        steps[active] = np.maximum(1, np.ceil(np.diff(z)[active]*substeps/.005)).astype(np.int64)
    slots = np.r_[0, np.cumsum(steps)]
    nodes = np.interp(np.arange(slots[-1]+1), slots, z)
    mid = .5*(nodes[1:]+nodes[:-1])
    bz = np.zeros(len(mid))
    for i, (lo, hi, field) in enumerate(sections):
        inside = (lo <= mid) & (mid < hi)
        zz = mid[inside]
        values = field(zz)
        if inset:
            # The specimen cuts the objective internally, so do not taper
            # the start of its downstream half.
            distance = hi-zz if i == 0 else np.minimum(zz-lo, hi-zz)
            values *= .5*(1.-np.cos(np.pi*np.minimum(distance/inset, 1.)))
        bz[inside] = values
    if not np.isfinite(bz).all():
        raise ValueError("Missing material field within a downstream window")
    radius = np.full(len(z), np.inf)
    owner = np.full(len(z), -1, dtype=np.int64)
    for i, (_, lo, hi, r) in enumerate(boundaries):
        use = (z >= lo) & (z <= hi) & (r < radius)
        owner[use], radius[use] = i, r
    return z, slots, nodes*.001, bz, radius, owner


def _map(nodes, bz, slots, energy):
    k = larmor_factor(energy)*bz
    matrix = _transport(nodes, k)[slots]
    phase = np.r_[0., np.cumsum(np.diff(nodes)*k)][slots]
    return np.column_stack((matrix[:, 0, 0], matrix[:, 0, 1]*1e3, phase)), matrix


def _camera_root(nodes, k, left, right, entrance, limit):
    """Find the nearest same-polarity zero of camera B for one winding."""
    # Only rescale the requested window on a private copy. Keep the nominal
    # entrance matrix, all subsequent fields and the actual grid unchanged.
    tail = k[left:].copy()

    def response(scale):
        tail[:right-left] = scale*k[left:right]
        return _transport(nodes[left:], tail)[:, 0, :] @ entrance

    def crossings(row):
        # B solves B'' + k^2 B = 0. On this resolved grid each interval has
        # at most one zero. Increasing |I| increases k^2 on the chosen support,
        # so the zero count increases at every camera focus (Sturm comparison).
        b = row[:, 1]
        signs = np.signbit(b[b != 0.])
        return np.count_nonzero(signs[1:] != signs[:-1]) + .5*(b[-1] == 0.)

    initial = crossings(response(1.))
    roots = []
    for edge in (1.-limit, 1.+limit):
        near, far, probe = 1., edge, edge
        # Isolate the first focus in either direction, even if several
        # branches lie inside the search range and endpoint signs agree.
        for _ in range(48):
            row = response(probe)
            difference = abs(crossings(row)-initial)
            if difference == 0:
                if probe == edge:
                    break
                near = probe
            elif difference <= 1:
                lo, hi = sorted((near, probe))
                root = brentq(lambda s: response(s)[-1, 1], lo, hi, xtol=1.e-13, rtol=1.e-13)
                roots.append(root)
                break
            else:
                far = probe
            probe = .5*(near+far)
        else:
            raise ValueError("Unresolved camera focus branches")
    if not roots:
        return None
    scale = min(roots, key=lambda s: abs(s-1.))
    a, b = response(scale)[-1]
    return scale, float(a), float(1000.*b)


def _projector_match(z, slots, nodes, bz, sections, currents, energy, base, matrices):
    """A matrix-only recommendation, independent of particle selection and stops."""
    current = dict(A=float(base[-1, 0]), B_mm=float(base[-1, 1]),
                   P1_A=currents["P1"], P2_A=currents["P2"])
    limit, tolerance = .2, 1.e-6
    report = dict(status="no_local_solution", current=current, suggestion=None,
                  target="Specimen to camera B=0", camera_z_mm=float(z[-1]),
                  nominal_energy_eV=energy, search_relative_limit=limit, tolerance_B_mm=tolerance,
                  note="First-order transfer matrix only. The local search range is not a hardware rating. "
                       "No settings changed. Verify any suggestion with a fresh emission and ray diagram.")
    if abs(current["B_mm"]) <= tolerance:
        report["status"] = "already_matched"
        return report
    k = larmor_factor(energy)*bz
    for label in ("P2", "P1"):
        amps = currents[label]
        if not amps:
            continue
        lo, hi, _ = sections[LABELS.index(label)]
        start, end = np.searchsorted(z, [lo, hi])
        try:
            root = _camera_root(nodes, k, slots[start], slots[end], matrices[start], limit)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            report["status"] = "unavailable"
            report.setdefault("errors", {})[label] = str(exc)
            continue
        if root is None:
            continue
        scale, a, b = root
        if not (1.-limit <= scale <= 1.+limit and math.isfinite(a) and a != 0. and abs(b) <= tolerance):
            report["status"] = "unavailable"
            report.setdefault("errors", {})[label] = "Unresolved camera matrix at candidate focus"
            continue
        suggestion = dict(lens=label, current_A=amps, proposed_A=amps*scale, relative_change=scale-1.,
                          A=a, B_mm=b, P1_A=currents["P1"], P2_A=currents["P2"])
        suggestion[label+"_A"] = amps*scale
        report.update(status="suggested", suggestion=suggestion)
        break
    return report


@njit(inline="always")
def _position(coeff, j, f, x, y, tx, ty):
    a = coeff[j, 0, 0] + f*(coeff[j, 1, 0]+f*coeff[j, 2, 0])
    b = coeff[j, 0, 1] + f*(coeff[j, 1, 1]+f*coeff[j, 2, 1])
    return a*x + b*tx, a*y + b*ty


@njit(nogil=True)
def _follow(z, coeff, radius, start, delta, station_index, shown_index, plane_xy, paths):
    """Follow all rays and store their first contact. Radius is rotation invariant."""
    stops = np.full(len(start), -1, np.int64)
    for i in range(len(start)):
        x, y, tx, ty = start[i]
        f = delta[i]
        row = shown_index[i]
        for j in range(len(z)):
            u, v = _position(coeff, j, f, x, y, tx, ty)
            hit = u*u + v*v >= radius[j]*radius[j]
            if row >= 0 or (station_index[j] >= 0 and not hit):
                phi = coeff[j, 0, 2] + f*(coeff[j, 1, 2]+f*coeff[j, 2, 2])
                c, s = math.cos(phi), math.sin(phi)
                xx, yy = c*u-s*v, s*u+c*v
                if row >= 0:
                    paths[row, j, 0], paths[row, j, 1] = xx, yy
                if station_index[j] >= 0 and not hit:
                    plane_xy[i, station_index[j], 0], plane_xy[i, station_index[j], 1] = xx, yy
            if hit:
                stops[i] = j
                break
    return stops


@njit(nogil=True)
def _clearance_states(coeff, start, delta, limits, record):
    """First encounter with each family, even when a different wall was hit earlier.

    These unblocked continuations are conditional diagnostics of the same linear
    map. They never replace a trajectory, detector current or physical stop.
    """
    hits = np.full((len(start), 3), len(coeff), np.int64)
    xy = np.empty((len(start), 4, 2))
    peak2 = np.zeros((len(start), 2, 2))
    for i in range(len(start)):
        x, y, tx, ty = start[i]
        f = delta[i]
        dpa = drift = 0.
        for j in range(len(coeff)):
            u, v = _position(coeff, j, f, x, y, tx, ty)
            r2 = u*u + v*v
            for k in range(3):
                if r2 >= limits[j, k]*limits[j, k] and hits[i, k] > j:
                    hits[i, k] = j
            if np.isfinite(limits[j, 1]):
                dpa = max(dpa, r2)
            if np.isfinite(limits[j, 2]):
                drift = max(drift, r2)
            slot = record[j]
            if slot >= 0:
                phi = coeff[j, 0, 2] + f*(coeff[j, 1, 2]+f*coeff[j, 2, 2])
                c, s = math.cos(phi), math.sin(phi)
                xy[i, slot, 0], xy[i, slot, 1] = c*u-s*v, s*u+c*v
                if slot >= 2:
                    peak2[i, slot-2, 0], peak2[i, slot-2, 1] = dpa, drift
    return hits, xy, np.sqrt(peak2)


def _radius_distribution(radius, w):
    values = dict(count=len(w), current_pA=float(w.sum()), r95_mm=None, r99_mm=None, rmax_mm=None)
    if len(w):
        order = np.argsort(radius)
        cumulative = np.cumsum(w[order])
        i, j = order[np.searchsorted(cumulative, cumulative[-1]*np.array([.95, .99]))]
        values.update(r95_mm=float(radius[i]), r99_mm=float(radius[j]), rmax_mm=float(radius[order[-1]]))
    return values


def _clearance(z, coeff, start, delta, boundaries, receivers, widths, w, stops, rows, actual_xy):
    # Rebuild the minimum separately in each family. Simply dropping a
    # previously winning owner would remove any wider coincident bore too.
    limits = np.full((len(z), 3), np.inf)
    dpa = []
    for key, lo, hi, radius in boundaries:
        k = 1 if key == DPA else 2 if key == DRIFT else 0
        if key == DPA:
            dpa.append((lo, hi, radius))
        active = (lo <= z) & (z <= hi)
        limits[active, k] = np.minimum(limits[active, k], radius)
    if len(dpa) != 1 or not np.isfinite(limits[:, 2]).any():
        return dict(status="unavailable", reason="Missing or ambiguous DPA or recording-module drift")
    front, back, bore = dpa[0]
    keys = ("dpa_in", "dpa_out", "screen", "camera")
    coordinates = np.array([front, back, receivers["screen"], receivers["camera"]])
    indices = np.searchsorted(z, coordinates)
    if np.any(np.diff(indices) <= 0) or not np.array_equal(z[indices], coordinates):
        raise ValueError("Missing clearance measurement faces")
    record = np.full(len(z), -1, dtype=np.int64)
    record[indices] = np.arange(len(keys))
    hits, xy, peaks = _clearance_states(coeff, start, delta, limits, record)
    if (not np.isfinite(xy).all() or not np.isfinite(peaks).all()
            or not np.array_equal(hits.min(axis=1), np.where(stops < 0, len(z), stops))):
        raise ValueError("Independent clearance check differs from the physical stop history")
    radii = np.hypot(xy[:, :, 0], xy[:, :, 1])
    free = {name: dict(z_mm=float(coordinates[i]), **_radius_distribution(radii[:, i], w))
            for i, name in enumerate(keys)}
    scenarios = {}
    for name, groups in (("both", [0, 1, 2]), ("dpa_only", [0, 1]),
                         ("drift_only", [0, 2]), ("neither", [0])):
        first = hits[:, groups].min(axis=1)
        cases = scenarios[name] = {}
        for j, key in enumerate(keys[2:]):
            passed = first > indices[2+j]
            points = xy[:, 2+j]
            footprint = radii[:, 2+j] if key == "screen" else np.max(abs(points), axis=1)
            accepted = passed & (footprint <= .5*widths[key])
            case = cases[key] = dict(count=int(passed.sum()), current_pA=float(w[passed].sum()),
                                     accepted_count=int(accepted.sum()), accepted_pA=float(w[accepted].sum()))
            if name == "both":
                actual = actual_xy[:, j-2]
                if (not np.array_equal(passed, np.isfinite(actual).all(axis=1))
                        or not np.allclose(actual[passed], points[passed], atol=1.e-12, rtol=1.e-12)
                        or any(case[k] != rows[j-2][k] for k in case)):
                    raise ValueError(f"Downstream clearance and {key} statistics disagree")
            elif name in ("dpa_only", "drift_only"):
                # Conditional peak over the omitted family's entire support
                # up to this receiver, restricted to otherwise accepted rays.
                omitted = "drift" if name == "dpa_only" else "dpa"
                case[omitted+"_peak"] = _radius_distribution(
                    peaks[accepted, j, int(omitted == "drift")], w[accepted])
    return dict(status="complete", dpa_radius_mm=float(bore),
                drift_radii_mm=np.unique(limits[np.isfinite(limits[:, 2]), 2]).tolist(),
                unclipped=free, scenarios=scenarios,
                scope="Unclipped radii use every specimen arrival. Scenarios retain all other boundaries "
                      "and active receiver footprints. Only 'both' describes installed transmission.",
                owners=dict(dpa=DPA, drift=DRIFT))


def _statistics(key, label, z, nominal, xy, w, displayed, widths):
    active = np.isfinite(xy).all(axis=1)
    r = np.hypot(xy[:, 0], xy[:, 1])
    row = dict(key=key, label=label, z_mm=float(z), count=int(active.sum()),
               shown=int(active[displayed].sum()), current_pA=float(w[active].sum()),
               A=float(nominal[0]), B_mm=float(nominal[1]), rotation_deg=math.degrees(nominal[2]),
               r95_um=None, rmax_um=None)
    if active.any():
        order = np.flatnonzero(active)[np.argsort(r[active])]
        cumulative = np.cumsum(w[order])
        row.update(r95_um=float(1000.*r[order[np.searchsorted(cumulative, .95*cumulative[-1])]]),
                   rmax_um=float(1000.*r[order[-1]]))
    if key in widths:
        size = widths[key]
        inside = (r <= size*.5 if key == "screen" else np.max(abs(xy), axis=1) <= size*.5)
        row.update(width_mm=size, accepted_count=int(inside.sum()), accepted_pA=float(w[inside].sum()),
                   accepted_shown=int(inside[displayed].sum()))
    return row


def extend_to_camera(directory, point, result):
    """Only called by fresh.py, immediately after the new specimen calculation."""
    ids, w, states, shown = _handoff(directory, point, result)
    archive = default_fem_profile().with_name("projector-fields.npz")
    # Drop sub-picometre conversion noise so the displayed camera coordinate
    # (e.g. 2986.65 mm) is also selectable as the final point of a trajectory.
    receivers = {name: round(value, 10) for name, value in receiver_planes(archive, point).items()}
    edge = load_profile(input_file(point, "table_receipt"))["hard_edge_lens"]
    sample = float(result["sample_z_mm"])
    sections, currents, planes = _fields(archive, point, edge, sample, receivers)
    boundaries, widths = _boundaries(point, sample, receivers)
    audit = point.get("audit_settings", {})
    z, slots, nodes, bz, radius, owner = _grid(
        sections, planes, boundaries, audit.get("inset_mm", 0.), audit.get("substeps", 1))
    nominal = float(point["electrostatic"]["high_tension_kV"])*1000.
    # Account for the energy of each individual ray. The narrow eV-scale gun
    # bandwidth permits a quadratic interpolation of the three response
    # functions. Check it at an independent energy within the actual interval.
    spread = max(1., float(np.max(abs(states[:, 4]-nominal), initial=0.)))
    if spread > nominal*.001:
        raise ValueError("Specimen energies exceed the narrow-band projector approximation")
    base, matrices = _map(nodes, bz, slots, nominal)
    low, high, check = [_map(nodes, bz, slots, nominal+q*spread)[0] for q in (-1., 1., .5)]
    slope, curve = .5*(high-low), .5*(high+low)-base
    error = np.max(abs(check-(base+.5*slope+.25*curve)), axis=0)
    if not np.isfinite(error).all() or np.any(error > [1.e-6, 1.e-5, 1.e-7]):
        raise ValueError("Narrow-band interpolation of the downstream response is unresolved")
    # Convert kinetic slopes at the immersed specimen to Larmor slopes once.
    # The incident field table is the authority for this conversion.
    initial = states[:, :4].copy()
    sample_field = float(result["geometric_probe"]["axial_field_T"])
    omega = np.array([larmor_factor(e) for e in states[:, 4]])*sample_field
    initial[:, 2] += omega*initial[:, 1]
    initial[:, 3] -= omega*initial[:, 0]
    initial[:, :2] *= 1000.
    which = np.searchsorted(z, [v for _, _, v in planes])
    station_index = np.full(len(z), -1, dtype=int)
    station_index[which] = np.arange(len(planes))
    displayed = np.searchsorted(ids, shown)
    shown_index = np.full(len(ids), -1, dtype=int)
    shown_index[displayed] = np.arange(len(shown))
    paths = np.full((len(shown), len(z), 2), np.nan)
    xy = np.full((len(ids), len(planes), 2), np.nan)
    coeff = np.stack((base, slope, curve), axis=1)
    delta = (states[:, 4]-nominal)/spread
    stops = _follow(z, coeff, radius, initial, delta, station_index, shown_index, xy, paths)
    if (not np.array_equal(paths[:, 0], initial[displayed, :2])
            or np.any(np.diff(shown) <= 0) or np.any(np.diff(z) <= 0)
            or np.any(np.diff(np.isfinite(paths[:, :, 0]).astype(int), axis=1) > 0)):
        raise ValueError("Discontinuous projector trajectories")
    rows = [_statistics(key, label, pos, base[which[i]], xy[:, i], w, displayed, widths)
            for i, (key, label, pos) in enumerate(planes)]
    clearance = _clearance(z, coeff, initial, delta, boundaries, receivers, widths, w, stops, rows, xy)
    projector_match = _projector_match(z, slots, nodes, bz, sections, currents, nominal, base, matrices)
    stop_z = np.where(stops >= 0, z[stops], np.nan)
    hit_index = np.where(stops >= 0, owner[stops], -1)
    losses = []
    for index in np.unique(hit_index[hit_index >= 0]):
        hit = hit_index == index
        losses.append(dict(key=boundaries[index][0], radius_mm=boundaries[index][3],
                           count=int(hit.sum()), current_pA=float(w[hit].sum()),
                           first_mm=float(stop_z[hit].min()), last_mm=float(stop_z[hit].max())))
    losses.sort(key=lambda row: row["first_mm"])
    if (sum(loss["count"] for loss in losses)+rows[-1]["count"] != len(ids)
            or not np.isclose(sum(loss["current_pA"] for loss in losses)+rows[-1]["current_pA"],
                              w.sum(), rtol=1e-10, atol=0.)):
        raise ValueError("Incomplete downstream current ledger")
    target = directory / (point["case"]+"-downstream.npz")
    with target.open("xb") as stream:
        np.savez_compressed(stream, z_mm=z, xy_mm=paths, source_ids=shown, all_source_ids=ids,
                            stop_z_mm=stop_z, plane_xy_mm=xy, current_pA=w, energy_eV=states[:, 4],
                            plane_z_mm=z[which], plane_keys=[p[0] for p in planes],
                            field_sha=result["field_sha256"], electric_sha=result["electrode_request_sha256"],
                            source_sha=result["source_phase_current_sha256"], source_sampling=result["source_sampling"])
    return dict(status="complete" if len(ids) else "no_arrivals", currents_A=currents,
                model="First-order axial FEM, vacuum reference", path_sha256=sha(target),
                basis_sha256=sha(archive), planes=rows, losses=losses, clearance=clearance,
                projector_match=projector_match,
                specimen_incident_Bz_T=sample_field, specimen_projector_Bz_T=float(sections[0][2](sample)),
                interpolation_max_error_A_Bmm_phase_rad=error.tolist(),
                limitations=["No specimen scattering, downstream multipoles or high-order aberrations.",
                             "Current-weighted radii are measured from the axis. First wall hits are sampled.",
                             "Screen is a non-intercepting reference. Retractable detectors are withdrawn.",
                             "Receiver acceptance is geometric and excludes detector response."])
