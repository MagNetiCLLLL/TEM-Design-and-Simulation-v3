"""Intermediate-waist counts relative to the active instrument."""
from functools import lru_cache
import tomllib

import numpy as np

from temsim.paths import OPERATING_MODE_CONFIG_ROOT


@lru_cache(maxsize=2)
def relative_rules(large_angle=False):
    path = OPERATING_MODE_CONFIG_ROOT / "topology_references.toml"
    with path.open("rb") as stream:
        rows = tomllib.load(stream)["feg_c3_probe_corrector_nanoprobe"]["rules"]
    return tuple((key, left, right, large if large_angle else normal)
                 for key, left, right, normal, large in rows)


def _regions(landmarks, large_angle=False):
    rows = {}
    for key, left, right, count in relative_rules(large_angle):
        start, stop = float(landmarks[left]), float(landmarks[right])
        if not np.isfinite([start, stop]).all() or not start < stop:
            raise ValueError(f"Invalid order for {left} and {right}")
        rows[key] = dict(between=[left, right], bounds_mm=[start, stop], expected_count=count)
    spans = [row["bounds_mm"] for row in rows.values()]
    if any(a[1] > b[0] for a,b in zip(spans, spans[1:])):
        raise ValueError("Relative crossover regions overlap")
    return rows


def state_landmarks(state):
    lenses = {part.key:part for part in state.lenses if getattr(part, "installed", True)}
    keys = ("condenser_lens_1", "condenser_lens_2", "condenser_lens_3", "adapter_lens",
            "probe_tl22_lens", "probe_tl21_lens", "probe_tl12_lens", "mini_condenser")
    if not set(keys) <= lenses.keys():
        raise ValueError("The relative Nanoprobe reference requires the three-condenser probe-corrector column")
    c1, c2, c3, adl, tl22, tl21, tl12, mini = keys
    surface = float(state.sample.upper_surface_z_mm)
    from temsim.optics.beam_path_audit import optical_component_planes
    c2_aperture = float(dict(optical_component_planes(state))["condenser_aperture_2"])
    if state.simulation_mode == "ideal_thin":
        planes = state.thin_lens_planes
        def plane(key):
            return float(planes.get(key, {}).get("z_mm", lenses[key].z_mm))
        lower = planes.get("_transverse_stations", {}).get("ac_deflector:1", {})
        return dict(c1_exit=plane(c1), c2_entrance=plane(c2), c2_exit=plane(c2), c2_aperture=c2_aperture,
                    c3_entrance=plane(c3), c3_exit=plane(c3), adl_entrance=plane(adl),
                    tl22_exit=plane(tl22), tl21_entrance=plane(tl21), tl12_plane=plane(tl12),
                    lower_scan_exit=lower.get("z_mm", state.ac_deflector.lower_z_mm),
                    mini_entrance=plane(mini), specimen_surface=surface)
    assembly = state._resolved_assembly
    if state.simulation_mode == "unified" and state.round_lens_field_model == "copper_coil":
        # In vacuum-coil mode the installed (or edited) winding envelopes define each end.
        inputs = state.ideal_coil_inputs
        def pack(key):
            intervals = []
            edited = inputs.get(key, {}).get("windings", {})
            for part in assembly.parts:
                if (part.data.get("field_source_key") != key
                        or part.data.get("mechanical_profile") != "magnetic_excitation_coil"):
                    continue
                spans = part.data.get("material_intervals_mm", [(part.start_z_mm, part.end_z_mm)])
                intervals.extend(edited.get(part.key, {}).get("axial_intervals_mm", spans))
            return min(a for a,_ in intervals), max(b for _,b in intervals)
        lower = inputs.get("_transverse_stations", {}).get("ac_deflector:1", {})
        length = lower.get("length_mm", state.ac_deflector.mechanical_coil_length_mm)
        c1_pack, c2_pack, c3_pack, adl_pack, tl22_pack, tl21_pack, tl12_pack, mini_pack = map(pack, keys)
        return dict(c1_exit=c1_pack[1], c2_entrance=c2_pack[0], c2_exit=c2_pack[1], c2_aperture=c2_aperture,
                    c3_entrance=c3_pack[0], c3_exit=c3_pack[1], adl_entrance=adl_pack[0],
                    tl22_exit=tl22_pack[1], tl21_entrance=tl21_pack[0], tl12_plane=sum(tl12_pack)/2,
                    lower_scan_exit=float(state.ac_deflector.lower_z_mm) + .5*length,
                    mini_entrance=mini_pack[0], specimen_surface=surface)
    def face(key, right=False):
        part = assembly.part(key)
        return part.end_z_mm if right else part.start_z_mm
    return dict(c1_exit=face("condenser_lens_1_excitation_coil",True),
                c2_entrance=face("condenser_lens_2_upper_pole"), c2_exit=face(c2,True),
                c2_aperture=c2_aperture,
                c3_entrance=face(c3), c3_exit=face(c3,True), adl_entrance=face(adl),
                tl22_exit=face(tl22,True), tl21_entrance=face(tl21), tl12_plane=float(lenses[tl12].z_mm),
                lower_scan_exit=face("ac_deflector",True), mini_entrance=face(mini),
                specimen_surface=surface)


def _microprobe_regions(state):
    from temsim.optics.beam_path_audit import optical_component_planes
    installed = dict(state._resolved_assembly.selected_module_paths)
    if (str(installed.get("gun", "")).replace(chr(92), "/") != "gun/FEG.toml"
            or str(installed.get("column", "")).replace(chr(92), "/") != "column/C3_ProbeCorrector.toml"
            or "beam_blanker" in installed):
        raise ValueError("No scoped relative Microprobe reference for the selected instrument")
    planes = dict(optical_component_planes(state))
    if state.simulation_mode == "ideal_thin":
        for key, row in state.thin_lens_planes.items():
            if key in planes and "z_mm" in row:
                planes[key] = row["z_mm"]
    return _microprobe_plane_regions(planes, float(state.sample.upper_surface_z_mm))


def _microprobe_plane_regions(planes, surface):
    """Apply the same optical-centre rules to the editor and the FEM instrument."""
    with (OPERATING_MODE_CONFIG_ROOT / "illumination_targets.toml").open("rb") as stream:
        target = tomllib.load(stream)["crossover_baselines"]["feg_c3_probe_corrector_microprobe"]
    rows = {}
    previous = "gun_exit"
    z0 = planes[previous]
    for kind, upstream, downstream in target["intervals"]:
        key = "_to_".join(("+".join(upstream), "+".join(downstream)))
        if key in rows:
            rows[key]["expected_count"] += 1
            continue
        if kind != "between":
            raise ValueError("Unsupported relative Microprobe rule")
        lo, hi = max(planes[name] for name in upstream), min(surface, min(planes[name] for name in downstream))
        if not z0 <= lo < hi:
            raise ValueError("Microprobe hardware references are out of order")
        if lo > z0:
            rows["upstream_of_"+key] = dict(between=[previous, upstream[0]], bounds_mm=[z0,lo], expected_count=0)
        rows[key] = dict(between=[upstream[0], downstream[0]], bounds_mm=[lo,hi], expected_count=1)
        previous, z0 = downstream[0], hi
    if z0 < surface:
        rows["last_to_specimen"] = dict(between=[previous,"specimen_surface"],
                                        bounds_mm=[z0,surface], expected_count=0)
    return rows


def state_regions(state):
    from temsim.operating_modes import condenser_mode_key, is_nanoprobe_mode
    mode = condenser_mode_key(state)
    if mode == "micro_probe":
        return _microprobe_regions(state)
    if not is_nanoprobe_mode(mode):
        raise ValueError("No relative crossover reference for this illumination")
    return _regions(state_landmarks(state), mode == "nano_probe_large_angle")


def _fem_recipe(geometry, gun_exit_mm, c2_aperture_mm):
    if c2_aperture_mm is None:
        raise ValueError("The C2 aperture plane is required for the relative crossover regions")
    recipe = geometry["recipe"]
    # Archived format v1 uses a 450 mm origin when the field is omitted (magnetic_coordinates.py).
    if not np.isclose(float(recipe.get("gun_exit_from_tip_mm", 450.0)), gun_exit_mm, atol=1e-8, rtol=0):
        raise ValueError("The archived mesh and observed gun exit have different origins")
    return recipe


def fem_microprobe_regions(geometry, gun_exit_mm, surface_mm, c2_aperture_mm=None):
    """Microprobe regions for a validated FEG / C3 probe-corrector FEM profile.

    DP22 and DP11 are absent from the magnetic mesh. Use the active profile's
    manifest optical planes, including the virtual objective reference, and
    the actual C2 plane from the solved electrode request. Coordinates are
    millimetres from the tip.
    """
    from temsim.module_manifest import MODULE_ROOT, read_document

    recipe = _fem_recipe(geometry, gun_exit_mm, c2_aperture_mm)
    sources = {key.split("/")[0] for key in recipe["sources"]}
    if not {"condenser_lens_1", "condenser_lens_2", "condenser_lens_3",
            "probe_tl22_lens", "mini_condenser", "objective_lens"} <= sources:
        raise ValueError("Microprobe FEM requires the three-condenser probe-corrector column")
    if not np.isfinite([gun_exit_mm, c2_aperture_mm, surface_mm]).all():
        raise ValueError("Microprobe reference planes must be finite")
    column = read_document(MODULE_ROOT / "column/C3_ProbeCorrector.toml")
    origin = gun_exit_mm - float(column["ports"]["entrance"]["local_z_mm"])
    planes = {}
    for part in column["parts"]:
        key = part["key"]
        field = "virtual_reference_local_z_mm" if key == "objective_lens" else "optical_reference_local_z_mm"
        if field in part:
            planes[key] = origin + float(part[field])
    planes.update(gun_exit=gun_exit_mm, condenser_aperture_2=float(c2_aperture_mm))
    return _microprobe_plane_regions(planes, surface_mm)


def fem_regions(geometry, gun_exit_mm, surface_mm, c2_aperture_mm=None, *, large_angle=False):
    """Read Nanoprobe reference faces from the solved mesh for the selected range.

    The C2 aperture is not a magnetic solid; pass its plane (mm from the tip) from the
    solved electrode request.
    """
    recipe = _fem_recipe(geometry, gun_exit_mm, c2_aperture_mm)
    solids = {geometry["region_names"][int(s["name"][1:])]:s for s in recipe["solids"]}
    def face(region, right=False):
        shape = solids[region + "/body"]["shape"]
        if shape["kind"] != "revolve":
            raise ValueError(f"Unsupported magnetic reference shape for {region}")
        z = [row[0] for row in shape["section_zr_mm"]]
        return gun_exit_mm + (max(z) if right else min(z))
    sources = recipe["sources"]
    c1_spans = [span for key, s in sources.items() if key.split("/")[0] == "condenser_lens_1" for span in s["intervals"]]
    tl12 = sources["probe_tl12_lens"]["intervals"]
    return _regions(dict(c1_exit=gun_exit_mm+max(b for _,b in c1_spans),
                         c2_entrance=face("condenser_lens_2_upper_pole"),
                         c2_exit=face("condenser_lens_2_yoke",True),
                         c2_aperture=float(c2_aperture_mm),
                         c3_entrance=face("condenser_lens_3_yoke"),
                         c3_exit=face("condenser_lens_3_yoke",True),
                         adl_entrance=face("adapter_lens_upper_pole"),
                         tl22_exit=face("probe_tl22_lens_lower_pole",True),
                         tl21_entrance=face("probe_tl21_lens_upper_pole"),
                         tl12_plane=gun_exit_mm+.5*(min(a for a,_ in tl12)+max(b for _,b in tl12)),
                         mini_entrance=face("mini_condenser_upper_pole"),
                         specimen_surface=surface_mm), large_angle=large_angle)


def _unresolved(message):
    return dict(status="UNRESOLVED", message=message, intervals={})


def _covariance(plane, live, normalized_weights):
    x, y, _ = plane
    points = np.empty((len(normalized_weights), 2), dtype=float)
    if len(normalized_weights) == len(x):
        points[:, 0], points[:, 1] = x, y
    else:
        points[:, 0], points[:, 1] = x[live], y[live]
    points -= normalized_weights @ points
    return points.T @ (normalized_weights[:,None] * points)


def _triplet(planes, positive, weights, prior=None):
    """Return covariances and their common support. None signals reappearance, () a support gap."""
    left, mid, right = (p[2] for p in planes)
    if np.any(positive & ((~left & mid) | (~mid & right))):
        return None, None, None
    live = positive & left & mid & right
    if np.count_nonzero(live) < 3:
        return (), None, None
    if prior is not None and prior[1] is not None and np.array_equal(live, prior[1]):
        moments, _, w = prior
        return (*moments[1:], _covariance(planes[2], live, w)), live, w
    w = weights[live]
    w = w / w.sum()
    return tuple(_covariance(p, live, w) for p in planes), live, w


class CrossoverMoments:
    """Share one immutable particle history across the three FEM interval surveys.

    Keep only the small covariance triples for each center. The rolling support
    masks expire after the first pass. A directional search reconstructs that
    center's exact mask when needed, including any intervening aperture loss.
    """

    def __init__(self, xy_m, weights):
        self.xy_m = xy_m
        self.weights = weights
        self.triples = None

    def _prepare(self, plane, positive, weights, count):
        if self.triples is not None:
            return
        def survey(bounds):
            first, last = bounds
            previous, current = plane(first-1), plane(first)
            triples = []
            prior = None
            for i in range(first, last):
                following = plane(i+1)
                prior = _triplet((previous, current, following), positive, weights, prior)
                triples.append(prior[0])
                previous, current = current, following
            return triples

        workers = 1
        if len(weights)*count >= 2_000_000:
            from numba import get_num_threads
            workers = min(get_num_threads(), 6, count-2)
        if workers <= 1:
            self.triples = [None, *survey((1, count-1))]
            return
        # Only divide up the observation planes. Each covariance still sees
        # all the live particles in their original order. Recompute both
        # overlapping planes on entry to a chunk, even across aperture losses.
        from concurrent.futures import ThreadPoolExecutor
        edges = np.linspace(1, count-1, workers+1, dtype=int)
        with ThreadPoolExecutor(workers) as pool:
            parts = pool.map(survey, zip(edges, edges[1:]))
            self.triples = [None] + [item for group in parts for item in group]


def _observed_side(z, plane_at, center, direction, bounds, live, w, covariance):
    """Find a wider, wholly contracting/expanding side inside this radial basin."""
    previous = covariance
    for i in range(center+direction, -1 if direction < 0 else len(z), direction):
        if not bounds[0] < z[i] < bounds[1]:
            break
        sample = plane_at(i)
        if not np.all(sample[2][live]):
            break
        current = _covariance(sample, live, w)
        change, growth = current-previous, current-covariance
        noise = 64*np.finfo(float).eps * max(float(np.trace(current)), float(np.trace(previous)))
        if np.trace(change) < -noise:
            break
        if np.linalg.eigvalsh(change)[0] > noise and np.linalg.eigvalsh(growth)[0] > noise:
            return float(z[i])
        previous = current
    return None


def _sampled(z_mm, weights, regions, plane, *, maximum_spacing_mm=None, cache=None):
    """Use identical live source IDs on all three planes of each measured minimum."""
    z, weights = np.asarray(z_mm, float), np.asarray(weights, float)
    if (z.ndim != 1 or len(z) < 3 or np.any(~np.isfinite(z)) or np.any(np.diff(z) <= 0)
            or weights.ndim != 1 or not np.isfinite(weights).all() or np.any(weights < 0)):
        return _unresolved("Invalid axial sampling or particle weights.")
    if not regions:
        return _unresolved("No relative crossover intervals are defined.")
    intervals = {k:dict(v, waist_z_mm=[], waist_brackets_mm=[], boundary_or_directional_candidates_mm=[], support_gaps=0)
                 for k,v in regions.items()}
    positive = weights > 0
    if cache is None:
        previous, current = plane(0), plane(1)
    else:
        cache._prepare(plane, positive, weights, len(z))
    for i in range(1,len(z)-1):
        if cache is None:
            following = plane(i+1)
        left, mid, right = z[i-1:i+2]
        relevant = [row for row in intervals.values() if row["bounds_mm"][0] < right and left < row["bounds_mm"][1]]
        if relevant:
            if cache is None:
                moments, live, w = _triplet((previous, current, following), positive, weights)
            else:
                moments, live, w = cache.triples[i], None, None
            if moments is None:
                return _unresolved("A lost positive-current particle reappears inside the surveyed intervals.")
            if not moments:
                for row in relevant:
                    row["support_gaps"] += 1
            else:
                before, after = moments[0]-moments[1], moments[2]-moments[1]
                eps = 64*np.finfo(float).eps * max(float(np.trace(v)) for v in moments)
                # A minimum that spans two equal samples needs a finer observation.
                # A wholly flat trace is a drift, not a localized crossing.
                d0, d1 = np.trace(before), np.trace(after)
                possible = (d0 >= -eps and d1 >= -eps and (d0 > eps or d1 > eps))
                if possible:
                    point_minimum = d0 > eps and d1 > eps
                    strict = point_minimum and all(np.linalg.eigvalsh(m)[0] > eps for m in (before,after))
                    for row in relevant:
                        a,b = row["bounds_mm"]
                        bracket = None
                        if point_minimum and a <= left and right <= b:
                            if strict:
                                bracket = [float(left), float(right)]
                            else:
                                # A finite 2D waist can have distinct principal-axis minima.
                                if live is None:
                                    live = positive & plane(i-1)[2] & plane(i)[2] & plane(i+1)[2]
                                    w = weights[live]
                                    w = w / w.sum()
                                sides = [_observed_side(z, plane, i, step, (a,b), live, w, moments[1])
                                         for step in (-1,1)]
                                if all(value is not None for value in sides):
                                    bracket = sides
                        if bracket is None:
                            row["boundary_or_directional_candidates_mm"].append(float(mid))
                        else:
                            row["waist_z_mm"].append(float(mid))
                            row["waist_brackets_mm"].append(bracket)
        if cache is None:
            previous, current = current, following
    for row in intervals.values():
        left,right = row["bounds_mm"]
        window = z[max(0, np.searchsorted(z, left, side="right")-1):min(len(z), np.searchsorted(z, right)+1)]
        row["observation_planes"] = len(window)
        row["maximum_sample_spacing_mm"] = float(np.max(np.diff(window))) if len(window)>1 else None
        enough = z[0] <= left and right <= z[-1] and np.count_nonzero((z>=left)&(z<=right)) >= 3 and not row["support_gaps"]
        if maximum_spacing_mm is not None:
            enough = enough and row["maximum_sample_spacing_mm"] <= maximum_spacing_mm + 1e-9
        n = len(row["waist_z_mm"])
        if n > row["expected_count"]:
            row["status"] = "FAIL"
        elif not enough or row["boundary_or_directional_candidates_mm"]:
            row["status"] = "UNRESOLVED"
        else:
            row["status"] = "PASS" if n == row["expected_count"] else "FAIL"
    status = next((s for s in ("FAIL","UNRESOLVED") if any(r["status"]==s for r in intervals.values())), "PASS")
    return dict(schema="relative-crossover-counts-v3", status=status, intervals=intervals,
                message=f"{status} at the recorded observation planes.",
                method="A current-weighted radial minimum with transverse covariance growth in both directions on two measured sides in the same radial basin. Each bracket follows the same particle IDs.")


def checkpoint_relative_crossover_report(checkpoints, masks, weights, *, regions, maximum_spacing_mm=None):
    z = np.asarray(checkpoints.z_mm)
    x, y = np.asarray(checkpoints.x_m), np.asarray(checkpoints.y_m)
    live = np.asarray(masks)
    if live.dtype.kind != "b" or live.shape != (len(z), len(weights)) or x.shape != live.shape or y.shape != live.shape:
        return _unresolved("Checkpoint positions, source weights and live masks are inconsistent.")
    def plane(i):
        return x[i], y[i], live[i] & np.isfinite(x[i]) & np.isfinite(y[i])
    return _sampled(z, weights, regions, plane, maximum_spacing_mm=maximum_spacing_mm)


def sampled_relative_crossover_report(z_mm, xy_m, weights, *, regions, cache=None):
    xy = np.asarray(xy_m)
    if xy.shape != (len(weights),len(z_mm),2):
        return _unresolved("The particle history does not match its source weights and observation planes.")
    if cache is not None and (cache.xy_m is not xy_m or cache.weights is not weights):
        raise ValueError("Crossover moments belong to another particle history or weight vector")
    def plane(i):
        p = xy[:,i,:]
        return p[:,0], p[:,1], np.isfinite(p[:,0]) & np.isfinite(p[:,1])
    return _sampled(z_mm, weights, regions, plane, cache=cache)


def branch_relative_crossover_report(state, branch):
    try:
        regions = state_regions(state)
        def values(primary, alternate):
            return np.asarray(getattr(branch, primary) if hasattr(branch, primary) else getattr(branch, alternate))
        z = values("z", "z_mm")
        x, y = values("x", "x_m"), values("y", "y_m")
        weights = np.asarray(branch.ray_weight)
        blocked = values("blocked_z", "blocked_z_mm")
        if x.shape != y.shape or x.shape != (len(z),len(weights)) or blocked.shape != weights.shape:
            return _unresolved("No complete weighted particle history for the selected column.")
        def plane(i):
            return x[i],y[i],(np.isfinite(x[i]) & np.isfinite(y[i])
                              & (np.isnan(blocked) | (z[i]<blocked)))
        return _sampled(z, weights, regions, plane)
    except (AttributeError, KeyError, ValueError, TypeError, IndexError) as exc:
        return _unresolved(str(exc))


@lru_cache(maxsize=1)
def gun_rules():
    path = OPERATING_MODE_CONFIG_ROOT / "topology_references.toml"
    with path.open("rb") as stream:
        return tuple(tuple(row) for row in tomllib.load(stream)["feg_gun"]["rules"])


def axis_crossings(relative, hysteresis=0.02):
    """Planes after which each particle has crossed the beam axis.

    ``relative`` is (particles, planes, 2), measured from the beam centroid. Each
    particle is projected on its own direction at the last plane; a crossing is a sign
    change of that projection. Stretches where the particle is closer than
    ``hysteresis`` of its own largest excursion are ignored, so a particle that only
    grazes the axis is not counted twice.
    """
    end = relative[:, -1]
    norm = np.linalg.norm(end, axis=1)
    unit = np.divide(end, norm[:, None], out=np.zeros_like(end), where=norm[:, None] > 0)
    s = np.einsum("ijk,ik->ij", relative, unit)
    size = np.abs(s)
    sign = np.where(size > hysteresis * size.max(axis=1, keepdims=True), np.sign(s), 0.0)
    crossings, last = [[] for _ in range(len(s))], np.zeros(len(s))
    for j in range(s.shape[1]):
        flip = np.flatnonzero((sign[:, j] != 0) & (last != 0) & (sign[:, j] != last))
        for i in flip:
            crossings[i].append(j)
        last = np.where(sign[:, j] != 0, sign[:, j], last)
    return crossings


def gun_crossover_report(z_mm, xy_m, weights, *, gun_exit_mm):
    """Count axis crossings of the gun-exit beam from the emitting tip to the gun exit.

    Only particles alive on every plane (the gun-exit survivors) are used. Each particle's
    crossings are counted (see ``axis_crossings``); the beam's crossover count is the
    current-weighted median. The current share of every count is reported, so marginal
    rays that cross more often (aberrations) stay visible.
    """
    try:
        rules = gun_rules()
        if len(rules) != 1 or tuple(rules[0][1:3]) != ("tip", "gun_exit"):
            raise ValueError("The gun rule must span the tip to the gun exit")
        key, _, _, expected = rules[0]
    except (KeyError, ValueError, TypeError) as exc:
        return _unresolved(f"Could not resolve the gun crossover interval: {exc}")
    z, xy, w = np.asarray(z_mm, float), np.asarray(xy_m, float), np.asarray(weights, float)
    inside = (z > 0) & (z <= float(gun_exit_mm) + 1e-9)
    z, xy = z[inside], xy[:, inside]
    if xy.shape[:2] != (len(w), len(z)) or len(z) < 3:
        return _unresolved("The gun particle history does not match its weights and planes.")
    live = np.isfinite(xy).all(axis=(1, 2)) & (w > 0)
    if np.count_nonzero(live) < 3:
        return _unresolved("Fewer than three weighted particles reach the gun exit.")
    xy, w = xy[live], w[live] / w[live].sum()
    crossings = axis_crossings(xy - np.einsum("i,ijk->jk", w, xy)[None])
    counts = np.array([len(c) for c in crossings])
    order = np.argsort(counts, kind="stable")
    median = int(counts[order][np.searchsorted(np.cumsum(w[order]), 0.5)])
    shares = {str(int(n)): float(w[counts == n].sum()) for n in np.unique(counts)}
    positions = []
    for k in range(int(counts.max())):
        rows = np.flatnonzero(counts > k)
        at = np.array([0.5 * (z[crossings[i][k] - 1] + z[crossings[i][k]]) for i in rows])
        rank = np.argsort(at)
        cum = np.cumsum(w[rows][rank]) / w[rows].sum()
        positions.append(dict(current_share=float(w[rows].sum()),
                              z_mm_p10_p50_p90=[float(at[rank][np.searchsorted(cum, q)]) for q in (0.1, 0.5, 0.9)]))
    status = "PASS" if median == expected else "FAIL"
    row = dict(between=["tip", "gun_exit"], bounds_mm=[0.0, float(gun_exit_mm)], expected_count=expected,
               median_crossings=median, current_share_by_crossings=shares, crossings=positions,
               particles=int(live.sum()), maximum_sample_spacing_mm=float(np.diff(z).max()), status=status)
    return dict(schema="gun-axis-crossings-v1", status=status, intervals={key: row},
                message=f"{status}: the current-weighted median electron crosses the axis {median} time(s) "
                        f"between the tip and the gun exit.",
                method="Per gun-exit survivor, sign changes of its centroid-relative position projected on its "
                       "own exit direction, with 2 % hysteresis; current-weighted median over the beam.")


def fem_relative_crossover_report(z_mm, xy_m, weights, *, geometry, gun_exit_mm, surface_mm,
                                  c2_aperture_mm=None, large_angle=False, cache=None):
    try:
        regions = fem_regions(geometry, gun_exit_mm, surface_mm, c2_aperture_mm, large_angle=large_angle)
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        return _unresolved(f"Could not resolve the optical boundaries from the solved instrument: {exc}")
    report = sampled_relative_crossover_report(z_mm, xy_m, weights, regions=regions, cache=cache)
    if report["intervals"]:
        report["relay_diagnostics"] = fem_relay_diagnostics(report["intervals"], gun_exit_mm)
    return report


def fem_relay_diagnostics(intervals, gun_exit_mm):
    """Compare beam minima with design references without inventing distance tolerances."""
    from temsim.module_manifest import part_data

    def plane(key):
        part = part_data("column/C3_ProbeCorrector.toml", key)
        return gun_exit_mm + float(part["optical_reference_local_z_mm"])

    refs = {
        "corrector_internal": ("TL22/TL21 midpoint", .5*(plane("probe_tl22_lens") + plane("probe_tl21_lens"))),
        "downstream_output": ("virtual DP12", plane("probe_dp12_scan_deflector")),
    }
    positions = {}
    for key, (label, reference) in refs.items():
        row = intervals[key]
        waists = row["waist_z_mm"]
        positions[key] = dict(reference=label, reference_mm=reference,
                              waist_offset_mm=[z-reference for z in waists],
                              brackets_mm=row["waist_brackets_mm"])
    return dict(positions=positions, qualification="Diagnostic only. A sampled envelope minimum "
                "does not establish a conjugate source image, zoom calibration or specimen focus.")
