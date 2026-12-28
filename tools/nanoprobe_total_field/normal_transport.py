"""Fixed-current Normal FEM transport with optional azimuthal quadrature.

Use the round, shielded upstream region only to generate new entrance
azimuths. Each direction is separately propagated through the full C3,
relay, multipoles and series objective to the mechanical specimen surface.
Angular copies share their original source parent, energy and weight budget.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from numba import njit, prange

from temsim.fem.illumination import compose_field, read_lenses, restrict_aperture
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.ray_paths import representative_indices
from temsim.fem.relay import reference, trial_currents
from temsim.fem.resources import limit_worker
from temsim.fem.window_study import WindowStudy
from temsim.optics.relative_crossovers import (
    CrossoverMoments, fem_regions, fem_relay_diagnostics, sampled_relative_crossover_report,
)
from temsim.physics.beam_statistics import _weighted_quantile
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fei_tip_transport import transport
from temsim.physics.fem_column_geometry import column_landmarks, foil_intervals
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import POLAR_INTERPOLATION, column_inputs

if __package__:
    from .gun_exit_cache import _digest, cached_gun
    from .population_trace import _gun, GUN_STEP_SCALE
    from .sampling_study import prepare_launches
else:
    from gun_exit_cache import _digest, cached_gun
    from population_trace import _gun, GUN_STEP_SCALE
    from sampling_study import prepare_launches


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def _rotate(states, angle):
    """Rotate transverse position and direction, with no longitudinal change."""
    co, si = np.cos(angle), np.sin(angle)
    out = states.copy()
    if states.ndim != 2 or states.shape[1] not in (4, 6):
        raise ValueError("Need transverse states or full emission coordinates")
    for i in (0, states.shape[1] // 2):
        out[:, i] = co*states[:, i] - si*states[:, i+1]
        out[:, i+1] = si*states[:, i] + co*states[:, i+1]
    return out


def _expand(entrance, ids, energy, weights, parents, n):
    """ID = original launch ID + k * base count; keep original parent IDs."""
    if (type(n) is not int or n < 1 or n > 16 or len(ids) != len(entrance)
            or len(ids) != len(energy) or len(ids) % 2 or not len(ids)
            or np.any(ids[::2] ^ 1 != ids[1::2]) or np.any(np.diff(ids) <= 0)
            or not np.array_equal(weights[ids[::2]], weights[ids[1::2]])
            or not np.array_equal(parents[ids[::2]], parents[ids[1::2]])):
        raise ValueError("Require antipodal entrance pairs and positive azimuth count")
    rays = np.concatenate([_rotate(entrance, k*np.pi/n) for k in range(n)])
    source_ids = np.concatenate([ids + k*len(weights) for k in range(n)])
    return dict(entrance=rays, entrance_z_m=.860, ray_ids=source_ids, energy_eV=np.tile(energy, n),
                current_uA=np.tile(weights[ids]/n, n), parent_ids=np.tile(parents[ids], n))


def _symmetry(field, n):
    """Check every pre-C3 magnetic sample in cylindrical components."""
    angles = field.shape[2]
    if type(n) is not int or n <= 0 or angles % (2*n):
        raise ValueError("Azimuth spacing must match complete angular cells")
    theta = np.arange(angles) * (2*np.pi/angles)
    cs, sn = np.cos(theta), np.sin(theta)
    spread = np.zeros(3)
    for i in range(0, len(field), 400):
        x, y, z = np.moveaxis(field[i:i+400], -1, 0)
        err = np.array([np.max(np.ptp(v, axis=2)) for v in (x*cs+y*sn, y*cs-x*sn, z)])
        spread = np.maximum(spread, err)
    if not np.isfinite(spread).all() or spread.max() > 1.e-13:
        raise ValueError("Non-round C1/C2 field invalidates azimuth expansion")
    return dict(angular_nodes=angles, component_spread_T=spread.tolist(), azimuths=n)


class _Grid:
    def __init__(self, mesh, table, exits):
        self.z = mesh["z"]
        self.aperture = mesh["radius"]
        (self.initial, self.energy, self.field, self.radii, self.ep, self.r2, self.factor,
         polar) = column_inputs(mesh, table, exits)
        if (not polar or np.any(self.ep) or not np.all(self.aperture > 0.)
                or not np.all(np.diff(self.z) > 0.)):
            raise ValueError("Require polar magnetic transport and a field-free column electric grid")
        self.inner = inner_coefficients(self.field)
        self.split = int(np.searchsorted(self.z, .860))
        if self.z[self.split] != .860:
            raise ValueError("The actual 860 mm RK plane is required")

    def trace(self, initial, energy, obs):
        start, stop = int(obs[0]), int(obs[-1])
        section = slice(2*start, 2*stop+1)
        end, loss, paths = trace_batch(
            initial, energy, self.z[start:stop+1], self.aperture[start:stop], obs-start,
            self.field[section], self.radii, self.ep[section], self.r2, self.factor, True, None,
            self.inner[section], vector=True)
        if np.any(loss < -1):
            raise ValueError("A trajectory left the validated volume")
        loss[loss >= 0] += start
        return end, loss, paths


def _prefix(grid, obs, directory):
    """Cache through 700 mm only. Verify all RK nodes before reuse.

    Cutting well upstream of the C3 window prevents the interpolation
    tail of a changed winding from invalidating the shared cache. Resume
    with the actual profile-specific field through both C2 faces.
    """
    i = int(np.searchsorted(grid.z[obs], .700))
    stop = int(obs[i])
    if directory is not None:
        directory = Path(directory)
        key = _digest(grid.initial, grid.energy, grid.z[:stop+1], grid.aperture[:stop], obs[:i+1],
                      grid.field[:2*stop+1], grid.inner[:2*stop+1], grid.radii, grid.r2, grid.factor,
                      POLAR_INTERPOLATION)
    if directory is not None and directory.exists():
        meta = load_profile(directory / "prefix.json")
        if meta["key"] != key:
            raise ValueError("The prefix does not match the physical launch, field or aperture data")
        arrays = []
        for name in ("at", "history"):
            path = directory / (name+".npy")
            if _sha(path) != meta[name]:
                raise ValueError("Corrupt shared C1 cache")
            arrays.append(np.load(path, allow_pickle=False))
        at, history = arrays
        print("Reusing the verified pre-foil trajectory prefix", flush=True)
    else:
        at, loss, history = grid.trace(grid.initial, grid.energy, obs[:i+1])
        if np.any(loss != -1):
            raise ValueError("A gun survivor stopped before the C2 section")
        if directory is not None:
            directory.mkdir(parents=True)
            meta = dict(key=key, stop_mm=grid.z[stop]*1000.)
            for name, arr in (("at", at), ("history", history)):
                path = directory / (name+".npy")
                np.save(path, arr, allow_pickle=False)
                meta[name] = _sha(path)
            _write(directory / "prefix.json", meta)
    end, loss, last = grid.trace(at, grid.energy, obs[i:])
    return end, loss, np.concatenate((history[:, :-1], last), axis=1)


def _audit(grid, source, entering, loss, entrance, n):
    """Retrace representative rotated tip states including rejected C2 rays."""
    phase, ef, bf, stops, exit_m = source
    if np.any(bf[0] if isinstance(bf, tuple) else bf):
        raise ValueError("Nonzero gun B field invalidates the upstream symmetry check")
    if (stops.ndim != 2 or stops.shape[1] != 4 or not np.isfinite(stops).all()
            or np.any(stops[:, 2] < 0.) or np.any(stops[:, 3] <= stops[:, 2])):
        raise ValueError("Require coaxial gun stops")
    ids = np.r_[representative_indices(np.flatnonzero(loss == -1), 32),
                representative_indices(np.flatnonzero(loss >= 0), 16)]
    checks = []
    for k in sorted({1, n//2, n-1} if n > 1 else {0}):
        angle = k*np.pi/n
        original = entering[ids]
        events, exits, _ = transport(_rotate(phase[original], angle), ef, bf, stops, np.empty(0), 0,
                                     GUN_STEP_SCALE, gun_exit_m=exit_m)
        if np.any(events != -1):
            raise ValueError("Gun transmission changed under a launch rotation")
        u = exits[:, 3:6]
        initial = np.column_stack((exits[:, :2], u[:, :2]/u[:, 2, None]))
        from temsim.physics.fei_tip_transport import REST_EV
        p2 = np.sum(u*u, axis=1)
        energy = REST_EV*p2/(np.sqrt(1.+p2)+1.)
        direct, losses, _ = grid.trace(initial, energy, np.array([0, grid.split]))
        if not np.array_equal(losses, loss[ids]):
            raise ValueError("The C2 intercept changed under a launch rotation")
        live = losses == -1
        delta = direct[live] - _rotate(entrance[ids[live]], angle)
        check = dict(k=k, count=len(ids), arrivals=int(live.sum()),
                     max_entrance_m=float(np.max(np.linalg.norm(delta[:, :2], axis=1))),
                     max_slope=float(np.max(np.linalg.norm(delta[:, 2:], axis=1))),
                     max_energy_eV=float(np.max(abs(energy-grid.energy[ids]))))
        print("Rotation audit", check, flush=True)
        if check["max_entrance_m"] > 1.e-10 or check["max_slope"] > 1.e-9 or check["max_energy_eV"] > 1.e-5:
            raise ValueError("The direct tip trace disagrees with rotated C2 states")
        checks.append(check)
    return checks


@njit(cache=True, parallel=True, nogil=True)
def _covariances(paths, weights, turns, outer):
    """Per-plane centered moments, optionally masked at either of the next planes.

    A common positive-current support is required for each three-plane
    waist test. Upstream, losses can only remove rays. Downstream, all
    launched C3 rays must arrive for the fixed-current test to proceed.
    """
    nz = paths.shape[0]
    values = np.zeros((outer+1, nz, 2, 2))
    if turns > 1:
        c = np.sum(np.cos(np.pi*np.arange(turns)/turns))/turns
        s = np.sum(np.sin(np.pi*np.arange(turns)/turns))/turns
    else:
        c, s = 1., 0.
    for j in prange(nz):
        for d in range(outer+1):
            mass = mx = my = x2 = xy = y2 = 0.
            for i in range(len(weights)):
                if not np.isfinite(paths[min(j+d, nz-1), i, 0]):
                    continue
                x = np.float64(paths[j, i, 0])
                y = np.float64(paths[j, i, 1])
                w = weights[i]
                mass += w
                mx += w*x
                my += w*y
                x2 += w*x*x
                xy += w*x*y
                y2 += w*y*y
            # Average R M R.T over directions k*pi/turns. The second
            # harmonic cancels for turns > 1. Rotate the mean separately.
            if turns > 1:
                mx, my = mx*c-my*s, mx*s+my*c
                x2 = y2 = (x2+y2)*.5
                xy = 0.
            values[d,j,0,0] = (x2-mx*(mx/mass))/mass
            values[d,j,0,1] = values[d,j,1,0] = (xy-mx*(my/mass))/mass
            values[d,j,1,1] = (y2-my*(my/mass))/mass
    return values


def _waists(z_mm, paths, weights, regions, *, upstream=False, turns=1):
    """Reuse the production direction and bracket rules on physical covariances."""
    if np.any(weights <= 0.) or not np.isfinite(weights).all():
        raise ValueError("Only positive current weights are supported")
    moments = _covariances(paths, weights, turns, 2 if upstream else 0)
    xy = paths.swapaxes(0, 1)
    cache = CrossoverMoments(xy, weights)
    cache.triples = [None]+[(moments[2 if upstream else 0,i-1], moments[1 if upstream else 0,i],
                              moments[0,i+1]) for i in range(1, len(z_mm)-1)]
    result = sampled_relative_crossover_report(z_mm, xy, weights, regions=regions, cache=cache)
    return result


def _spot(end, weights, parents):
    """Fixed-surface metrics only. Do not search for another tangent focus."""
    w = weights/weights.sum()
    q = end-w @ end
    r = np.linalg.norm(q[:, :2], axis=1)*1.e9
    angle = np.arctan(np.linalg.norm(q[:, 2:], axis=1))*1.e3
    pairs = np.bincount(parents, weights=w)
    return dict(sample=len(w), sample_pA=float(weights.sum()*1.e6), effective_rays=float(1./(w @ w)),
                effective_source_pairs=float(1./(pairs @ pairs)), rms_radius_nm=float(np.sqrt(w @ (r*r))),
                d50_nm=2.*_weighted_quantile(r, w, .50), d95_nm=2.*_weighted_quantile(r, w, .95),
                alpha95_mrad=_weighted_quantile(angle, w, .95))


def _observe(grid, foil):
    z = grid.z
    dense = z[(abs(z-1.5225) < .004) | (z > z[-1]-.012)]
    desired = np.r_[np.arange(z[0], z[-1], .001), column_landmarks(z[0]), dense]
    obs = np.unique(np.r_[0, np.searchsorted(z, desired), foil[0], foil[-1]+1, grid.split, len(z)-1])
    return obs[obs <= grid.split], obs[(obs >= grid.split) & (obs < len(z))]


def _objective_delta(base, shifted):
    """Require an actual change to both series packs and nothing else."""
    keys = {key for key in base if key.partition("/")[0] == "objective_lens"}
    if (len(keys) != 2 or base.keys() != shifted.keys()
            or {k for k in base if base[k] != shifted[k]} != keys
            or any(len({v[k] for k in keys}) != 1 for v in (base, shifted))):
        raise ValueError("Shift only the two series objective windings together")
    key = next(iter(keys))
    return shifted[key]-base[key]


def _first_change(a, b):
    """Find the first changed RK node, including half steps and tiny spline tails."""
    if a.shape != b.shape:
        raise ValueError("Mismatched RK grids")
    for i in range(0, len(a), 256):
        block = a[i:i+256] != b[i:i+256]
        if block.any():
            return i+int(np.argmax(block.reshape(len(block), -1).any(axis=1)))
    return len(a)


def _common_section(grid, shifted, after):
    """Share only whole RK steps with identical fields, including CPU fallback."""
    if (grid.factor != shifted.factor or grid.split != shifted.split
            or any(not np.array_equal(getattr(grid, k), getattr(shifted, k))
                   for k in ("z", "aperture", "radii", "r2", "ep", "initial", "energy"))):
        raise ValueError("An objective current change cannot move the grid or change the source")
    field = _first_change(grid.field, shifted.field)
    inner = _first_change(grid.inner, shifted.inner)
    first = min(field, inner)
    # If a changed node is an endpoint, recompute the step ending there.
    fork = (first-1)//2
    if (fork <= grid.split or inner == len(grid.inner)
            or after[0] != grid.split or after[-1] != len(grid.z)-1):
        raise ValueError("Require a shared C3 entrance and distinct objective fields")
    k = int(np.searchsorted(after, fork, side="right"))
    common = np.union1d(after[:k], [fork])
    separate = np.r_[fork, after[k:]]
    info = dict(first_changed_field_node=field, first_changed_inner_node=inner,
                first_changed_z_mm=float((grid.z[first//2]+grid.z[(first+1)//2])*500.),
                last_shared_index=fork, last_shared_z_mm=float(grid.z[fork]*1000.))
    return common, separate, k, info


class _Section:
    """One relay slice with an independent physical stop and device audit."""
    def __init__(self, grid, obs, cuda):
        self.grid, self.obs = grid, obs
        self.method = dict(backend="CPU", checked=0, replayed=0)
        self.device = None
        if cuda:
            if __package__:
                from .normal_vector import VectorRelay
            else:
                from normal_vector import VectorRelay
            j, k = obs[0], obs[-1]
            self.device = VectorRelay(grid.z[j:k+1], grid.aperture[j:k], grid.inner[2*j:2*k+1],
                                      grid.radii[1], grid.factor, obs-j)
            self.method.update(backend="CUDA FP64", max_state_error=[0.]*4, max_path_error_m=0.)

    def trace(self, xy, energies):
        if self.device is None:
            e, stops, paths = self.grid.trace(xy, energies, self.obs)
            if np.any(stops != -1):
                raise ValueError("Fixed-current validation failed at a relay stop")
            return e, paths
        e, flags, paths = self.device.trace(xy, energies)
        retry = np.flatnonzero(flags)
        method = self.method
        method["replayed"] += len(retry)
        # Check a uniform subset and replay every out-of-domain device path.
        indices = np.unique(np.r_[np.linspace(0, len(xy)-1, 64, dtype=int), retry])
        expected, stops, history_cpu = self.grid.trace(xy[indices], energies[indices], self.obs)
        if np.any(stops != -1):
            raise ValueError("A sampled trajectory hit a physical relay stop")
        flagged = np.searchsorted(indices, retry)
        e[retry], paths[retry] = expected[flagged], history_cpu[flagged]
        error = np.max(abs(e[indices]-expected), axis=0)
        dh = float(np.max(abs(paths[indices]-history_cpu)))
        if not np.all(error <= [1.e-16, 1.e-16, 1.e-12, 1.e-12]) or not dh <= 2.e-11:
            raise ArithmeticError("Device and CPU relay paths disagree")
        method["checked"] += len(indices)
        method["max_path_error_m"] = max(dh, method["max_path_error_m"])
        method["max_state_error"] = np.maximum(error, method["max_state_error"]).tolist()
        return e, paths


def _topology(grid, after, paths, weights, late, first):
    last = _waists(grid.z[after]*1000., paths, weights, late)
    combined = first["intervals"] | last["intervals"]
    waists = [z for row in combined.values() for z in row["waist_z_mm"]]
    normal = dict(last, intervals=combined, relay_diagnostics=fem_relay_diagnostics(combined, grid.z[0]*1000.))
    print("Normal", last["status"], "waists", waists, flush=True)
    if last["status"] != "PASS" or len(waists) != 4:
        raise ValueError(f"Normal waist check failed: {normal}")
    return normal, waists


def validate(relay, output, gun_cache, count, seed, *, azimuths=1, prefix=None, cuda=False, shifted_relay=None,
             dual_gap=False):
    """Trace a single scramble from the tip to the specimen plane."""
    relay, output, gun_cache = Path(relay), Path(output), Path(gun_cache)
    if output.exists():
        raise FileExistsError(output)
    p = load_profile(default_fem_profile())
    if (p["c1_aperture_um"], p["c2_aperture_um"], p["c3_aperture_um"]) != (1000., 100., 4000.):
        raise ValueError("Use the installed Normal aperture stack")
    if dual_gap:
        from temsim.fem.normal_default import DUAL_PITCH_MM, dual_gap_drives
        from temsim.fem.split_condenser import SplitCondenser
        if shifted_relay is not None:
            raise ValueError("The paired objective adjustment requires the installed pole piece")
        updates = dual_gap_drives(p, relay)
    else:
        updates = trial_currents(p, load_profile(relay))
    source = []

    def gun(phase, weights, ef, bf, stops, exit_m):
        source.extend((phase, ef, bf, stops, exit_m))
        return cached_gun(gun_cache, p, _gun, phase, weights, ef, bf, stops, exit_m,
                          step=GUN_STEP_SCALE, record=True, seed=seed)

    from temsim.physics.fem_source_sampling import angular_budgets
    sizes = angular_budgets(count)
    mesh, table, exits, entering, _, weights, parents, _ = prepare_launches(
        p, sizes, 1, seed, gun_trace=gun)
    offset = 0
    for size in sizes:
        weights[offset:offset+size] *= size/count
        offset += size
    if (mesh["gun_crossovers"]["status"] != "PASS"
            or mesh["gun_crossovers"]["intervals"]["tip_to_gun_exit"]["median_crossings"] != 1):
        raise ValueError("Gun crossing failed")
    rings = load_profile(input_file(p, "electrodes"))["request"]["rings"]
    c2, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    c1, = [r for r in rings if r["key"] == "C1_aperture"]
    if c1["inner_m"]*2.e6 != 1000. or not np.isclose(restrict_aperture(mesh, c2, None), 100.):
        raise ValueError("The gun stop or the C2 foil differs from the original opening")
    study = WindowStudy(p, table)
    settings = study.currents | updates
    split = SplitCondenser(p, table, pitch_mm=DUAL_PITCH_MM, return_plate=True) if dual_gap else None
    trial = compose_field(study, settings, split, round_only=False)
    lens = read_lenses(settings)
    if not dual_gap and (lens["C1"] != -10. or lens["C2"] != 0.):
        raise ValueError("Both condenser drives must be fixed")
    grid = _Grid(mesh, trial, exits)
    foil = foil_intervals(grid.z, c2)
    before, after = _observe(grid, foil)
    symmetry = _symmetry(grid.field[:2*grid.split+1], azimuths)
    print("Verified round upstream field", symmetry, flush=True)
    at, loss, history = _prefix(grid, before, prefix)
    if np.any((loss != -1) & ((loss < foil[0]) | (loss > foil[-1]))):
        raise ValueError("Unexpected loss before C3")
    live = loss == -1
    print("Before rotation", int(live.sum()), "through C2", flush=True)
    symmetry["direct_checks"] = _audit(grid, source, entering, loss, at, azimuths)
    spec = _expand(at[live], entering[live], grid.energy[live], weights, parents, azimuths)
    spec["axial_field_T"] = float(grid.field[-1, 0, 0, 2])
    w = spec["current_uA"]
    if (not np.isclose(w.sum(), weights[entering[live]].sum(), rtol=1.e-12, atol=0.)
            or not np.isclose(weights.sum(), p["source_current_uA"], rtol=1.e-12, atol=0.)):
        raise ValueError("Azimuthal weights changed the source current")
    regions = fem_regions(load_profile(input_file(p, "geometry_recipe")), grid.z[0]*1.e3,
                          grid.z[-1]*1.e3, c2_aperture_mm=500.*(c2["start_m"]+c2["stop_m"]))
    early = {k:v for k,v in regions.items() if v["bounds_mm"][1] < 860.}
    late = {k:v for k,v in regions.items() if v["bounds_mm"][0] > 860.}
    if len(early) != 2 or early.keys() | late.keys() != regions.keys():
        raise ValueError("The survey regions do not bracket the pre-C3 drift")
    first = _waists(grid.z[before]*1000., np.ascontiguousarray(history.swapaxes(0, 1)),
                    weights[entering], early, upstream=True, turns=azimuths)
    if first["status"] != "PASS":
        raise ValueError(f"Upstream crossover failed: {first}")
    # Keep paths for the display from the unrotated k=0 group only.
    failed = representative_indices(np.flatnonzero(~live), 64)
    saved = representative_indices(np.arange(int(live.sum())), 64)
    selected = np.r_[failed, np.flatnonzero(live)[saved]]
    display = np.full((len(selected), len(before)+len(after)-1, 2), np.nan, dtype=np.float32)
    display[:, :len(before)] = history[selected]
    del history
    states = spec["entrance"]
    end = np.empty_like(states)
    downstream = np.empty((len(after), len(w), 2), np.float32)
    shifted = None
    if shifted_relay is not None:
        shifted_relay = Path(shifted_relay)
        second_settings = study.currents | trial_currents(p, load_profile(shifted_relay))
        delta = _objective_delta(settings, second_settings)
        other_table = compose_field(study, second_settings, None, round_only=False)
        other = _Grid(mesh, other_table, exits)
        common, separate, k, audit = _common_section(grid, other, after)
        print("Shared RK section", audit, flush=True)
        head = _Section(grid, common, cuda)
        primary = _Section(grid, separate, cuda)
        secondary = _Section(other, separate, cuda)
        shifted_paths = np.empty((len(after)-k, len(w), 2), np.float32)
        shifted_end = np.empty_like(states)
        spec["shifted_axial_field_T"] = float(other.field[-1, 0, 0, 2])
        shifted = dict(relay_sha256=_sha(shifted_relay), field_sha256=str(other_table["field_sha"]),
                       current_A=second_settings, objective_delta_A=delta, shared=audit,
                       axial_field_T=spec["shifted_axial_field_T"], transport=secondary.method,
                       sample=len(w), sample_nA=float(w.sum()*1.e3))
        audit["transport"] = head.method
    else:
        primary = _Section(grid, after, cuda)
    method = primary.method
    batch = 49152 if cuda else 12288
    for i in range(0, len(w), batch):
        block = slice(i, i+batch)
        xy, energies = states[block], spec["energy_eV"][block]
        if shifted is not None:
            xy, paths = head.trace(xy, energies)
            downstream[:k, block] = paths[:, :k].swapaxes(0, 1)
            other_end, paths = secondary.trace(xy, energies)
            shifted_paths[:, block] = paths[:, 1:].swapaxes(0, 1)
            shifted_end[block] = other_end
        e, paths = primary.trace(xy, energies)
        if shifted is not None:
            downstream[k:, block] = paths[:, 1:].swapaxes(0, 1)
        else:
            downstream[:, block] = paths.swapaxes(0, 1)
        end[block] = e
        print(f"Relay {i+len(e)}/{len(w)}", flush=True)
    spec["end"] = end
    normal, _ = _topology(grid, after, downstream, w, late, first)
    display[len(failed):, len(before):] = downstream[1:, saved].swapaxes(0, 1)
    if shifted is not None:
        spec["shifted_end"] = shifted_end
        downstream[k:] = shifted_paths
        del shifted_paths
        second_topology, waists = _topology(other, after, downstream, w, late, first)
        shifted.update(relative_crossovers=second_topology, waists_mm=waists,
                       geometric_probe=_spot(shifted_end, w, spec["parent_ids"]))
    del downstream
    output.mkdir(parents=True)
    obs = np.r_[before, after[1:]]
    np.savez_compressed(output/"paths.npz", z_mm=grid.z[obs]*1000., xy_mm=display*1000.,
                        groups=np.where(live[selected], 3, 1), source_ids=entering[selected],
                        field_sha=trial["field_sha"])
    np.savez_compressed(output/"landings.npz", **spec)
    plan = dict(schema="fem-illumination-v1", mode="nano_probe", reference=reference(p), seed=seed,
                count=count*azimuths, current_A=settings, lenses_A=lens,
                geometry="split_return" if dual_gap else "installed",
                focus_calibration=None, round_only=False, field_sha256=str(trial["field_sha"]),
                foil_diameter_um=100., c1_diameter_um=1000., split=split.summary() if dual_gap else None)
    sampling = dict(method="normal-rotated-angular-quadrature-v1", seed=seed, base_count=count, count=count*azimuths,
                    azimuths=azimuths, base_gun_exit=len(entering), base_c2_survivors=int(live.sum()),
                    ray_id="base ID + k * base_count, rotation k * pi / azimuths, weight / azimuths",
                    gun_cache_sha256=_sha(gun_cache), symmetry=symmetry)
    report = dict(schema="temsim-normal-transport-v1", source_sampling=sampling, transport=method,
                  source_sha256=p["source_phase_current_sha256"], solution_sha256=p["solution_sha256"],
                  electrode_request_sha256=p["electrode_request_sha256"], column_interpolation=POLAR_INTERPOLATION,
                  gun_exit_z_mm=grid.z[0]*1.e3, sample_z_mm=grid.z[-1]*1.e3,
                  observation_planes=len(obs), column_grid_nodes=len(grid.z),
                  maximum_observation_step_mm=float(np.diff(grid.z[obs]).max()*1.e3),
                  illumination=plan, relay_sha256=_sha(relay), field_sha256=str(trial["field_sha"]),
                  emitted=count*azimuths, emitted_nA=float(weights.sum()*1.e3),
                  gun_exit=len(entering)*azimuths, gun_exit_nA=float(weights[entering].sum()*1.e3),
                  C2_transmitted=len(w), C2_transmitted_nA=float(w.sum()*1.e3),
                  sample=len(w), sample_nA=float(w.sum()*1.e3), geometric_probe=_spot(end, w, spec["parent_ids"]),
                  gun_crossovers=mesh["gun_crossovers"], relative_crossovers=normal,
                  landings_sha256=_sha(output/"landings.npz"), paths_sha256=_sha(output/"paths.npz"),
                  interpretation="Gun histories use base launches. C1/C2 moments average the angular orbit of "
                                 "each surviving base ray. Every rotated C3 entrance undergoes a distinct physical "
                                 "Lorentz trace to the specimen. Azimuth nodes are correlated quadrature samples.")
    if shifted is not None:
        report["shifted"] = shifted
    _write(output/"proposal.json", plan)
    _write(output/"result.json", report)
    print("Specimen", report["geometric_probe"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("relay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True, help="Base launch count before azimuth refinement")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--azimuths", type=int, default=1)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--dual-gap", action="store_true", help="Use a B drive JSON and the matched split-return FEM basis")
    parser.add_argument("--shifted-relay", type=Path, help="Also trace a series-objective-only adjustment")
    parser.add_argument("--cuda", action="store_true", help="Optional FP64 CuPy relay with CPU verification")
    args = parser.parse_args()
    if args.cuda:
        from temsim.cpu_resources import numerical_job
        from temsim.fem.resources import capacity
        import psutil
        vm = psutil.virtual_memory()
        budget, _ = capacity(psutil.cpu_count(), psutil.cpu_percent(interval=.35), vm.total, vm.available, 6)
        with numerical_job(budget):
            validate(**vars(args))
    else:
        limit_worker()
        validate(**vars(args))


if __name__ == "__main__":
    main()
