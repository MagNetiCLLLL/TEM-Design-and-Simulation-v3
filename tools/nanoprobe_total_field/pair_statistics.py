"""Diametric symmetry of the individual states recorded in one fresh FEM job."""

import csv
from pathlib import Path

import numpy as np

from temsim.fem.live_trace import _check_run, _energy, _member
from temsim.fem.profiles import TIP_PAIR_SCHEMA, paired_tip_population


def _csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _gate(mask, current):
    n = mask.reshape(-1, 2).sum(axis=1)
    return dict(rays=int(mask.sum()), current_pA=float(current[mask].sum()),
                both_pairs=int((n == 2).sum()), one_pairs=int((n == 1).sum()),
                neither_pairs=int((n == 0).sum()),
                paired_current_pA=float(current.reshape(-1, 2)[n == 2].sum()))


def _stops(gun, column, events, ids, loss, current):
    """Count different physical destinations, independent of pair ordering."""
    stops = np.full(len(events), "specimen", dtype=object)
    stops[events == -2] = "cathode_return"
    hit = events >= 0
    stops[hit] = gun["stop_keys"][events[hit]]
    hit = loss >= 0
    stops[ids[hit]] = column["keys"][column["owner"][loss[hit]]]
    mismatch = np.flatnonzero(stops[::2] != stops[1::2])
    counts = {}
    for i in mismatch:
        pair = tuple(sorted(stops[2*i:2*i+2]))
        row = counts.setdefault(pair, dict(stop_a=pair[0], stop_b=pair[1], pairs=0,
                                           current_pA=0., example_id=int(2*i)))
        row["pairs"] += 1
        row["current_pA"] += float(current[2*i]+current[2*i+1])
    return list(counts.values())


def _quantile_ids(values, weights, fractions):
    order = np.argsort(values, kind="stable")
    mass = np.cumsum(weights[order])
    return order[np.searchsorted(mass, mass[-1]*np.asarray(fractions))]


def _rms(v, w):
    return float(np.sqrt(np.average(np.sum(v*v, axis=1), weights=w)))


def _station(plane, z_mm, states, w, cohort):
    """Even and odd components under a pi rotation of position AND momentum."""
    a, b = states[:, 0, :4], states[:, 1, :4]
    mid = (a[:, :2] + b[:, :2]) * 5e8
    half = (a[:, :2] - b[:, :2]) * 5e8
    centre = np.average(mid, weights=w, axis=0)
    r = np.linalg.norm(mid, axis=1)
    med, p95 = r[_quantile_ids(r, w, [.50, .95])]
    mid_rms = _rms(mid, w)
    spread = _rms(mid-centre, w)
    odd = _rms(half, w)
    return dict(cohort=cohort, plane=str(plane), z_mm=float(z_mm), pairs=len(w),
                current_pA=float(w.sum()), mid_x_nm=float(centre[0]), mid_y_nm=float(centre[1]),
                mid_rms_nm=mid_rms, mid_centered_rms_nm=spread, half_rms_nm=odd,
                axis_rms_nm=float(np.hypot(mid_rms, odd)), centered_rms_nm=float(np.hypot(spread, odd)),
                mid_p50_nm=float(med), mid_p95_nm=float(p95), mid_max_nm=float(r.max()),
                slope_sum_rms_mrad=1e3*_rms(a[:, 2:4]+b[:, 2:4], w))


def _gun_rows(gun, sources, w):
    """Interior gun stations are adaptive step ends. Only compare equal-z states."""
    offset, shape, dtype = _member(gun, "gun_station_states")
    data = np.memmap(gun.zip.filename, mode="r", offset=offset, shape=shape, dtype=dtype)
    rows = []
    for i, z in enumerate(gun["gun_station_z_m"]):
        pair = data[sources, i, :6]
        if not np.isfinite(pair).all():
            raise ValueError("Incomplete gun states on a specimen pair")
        dz = np.abs(pair[:, 0, 2]-pair[:, 1, 2])*1e9
        same = dz == 0.
        rows.append(dict(target_z_mm=float(z*1e3), pairs=len(w),
                         max_pair_dz_nm=float(dz.max()), equal_z_pairs=int(same.sum()),
                         equal_z_current_pA=float(w[same].sum()),
                         equal_z_mid_rms_nm=_rms(pair[same, :, :2].sum(axis=1)*5e8, w[same])
                         if same.any() else None))
    return rows


def _examples(sources, states, launch, current, w):
    """Sample across the transmitted slope range and include the worst midpoint."""
    a, b = states[:, 0, :4], states[:, 1, :4]
    alpha = np.arctan(np.linalg.norm((a[:, 2:4]-b[:, 2:4])*.5, axis=1))*1e3
    mid = np.linalg.norm(a[:, :2]+b[:, :2], axis=1)*5e8
    fractions = [.05, .25, .50, .75, .95]
    selected = {int(i): f"alpha_p{round(100*q)}" for i, q in
                zip(_quantile_ids(alpha, w, fractions), fractions)}
    selected[int(np.argmax(mid))] = "max_midpoint"
    rows = []
    for i, reason in selected.items():
        for source, end in zip(sources[i], states[i]):
            x, y, z, ux, uy, uz = launch[source]
            rows.append(dict(selection=reason, pair_id=int(source//2), source_id=int(source),
                             current_pA=float(current[source]), launch_x_nm=float(x*1e9),
                             launch_y_nm=float(y*1e9), launch_z_nm=float(z*1e9),
                             ux_mc=float(ux), uy_mc=float(uy), uz_mc=float(uz),
                             launch_energy_eV=_energy(launch[source, 3:]),
                             launch_polar_deg=float(np.degrees(np.arctan2(np.hypot(ux, uy), uz))),
                             launch_azimuth_deg=float(np.degrees(np.arctan2(uy, ux))),
                             specimen_x_nm=float(end[0]*1e9), specimen_y_nm=float(end[1]*1e9),
                             specimen_tx=float(end[2]), specimen_ty=float(end[3]),
                             pair_alpha_mrad=float(alpha[i]), mid_nm=float(mid[i])))
    return rows


def analyze_pairs(directory, case, result, output):
    """Call immediately after fresh.trace. All positions use the mechanical axis.

    The fixed cohort contains only pairs landing together. The local cohort
    contains every complete pair at each native column plane. Slope sums are
    1000 times the sum of the two transverse dx/dz, dy/dz vectors.
    """
    directory, output = Path(directory), Path(output)
    if result.get("source_generation") != "installed-curved-tip-v1" or result["solution"] != case:
        raise ValueError("Expected the current freshly emitted FEM calculation")
    with np.load(directory / f"{case}-tip.npz", allow_pickle=False) as gun, \
            np.load(directory / f"{case}-trace.npz", allow_pickle=False) as col:
        _check_run(result, gun, col)
        launch, weights, digest = paired_tip_population(gun["launch_phase"], col["weights"],
                                                        sampling=TIP_PAIR_SCHEMA)
        if digest != result["source_phase_current_sha256"]:
            raise ValueError("The recorded launch states or currents changed")
        current = weights * 1e6
        events, ids, loss = gun["events"], col["ids"], col["loss"]
        if (not np.array_equal(ids, np.flatnonzero(events == -1))
                or np.any(events < -2) or np.any(loss < -1)):
            raise ValueError("Inconsistent gun or column outcomes")
        arrived = np.zeros(len(current), bool)
        arrived[ids[loss == -1]] = True
        passed = arrived.copy()
        passed[ids[loss > int(col["last_foil"])]] = True
        gates = {}
        for key, mask in (("emitted", np.ones_like(arrived)), ("gun_exit", events == -1),
                          ("C2_transmitted", passed), ("sample", arrived)):
            gate = gates[key] = _gate(mask, current)
            if gate["rays"] != result[key] or not np.isclose(
                    gate["current_pA"], 1000.*result[key+"_nA"], rtol=1e-10, atol=1e-12):
                raise ValueError(f"Inconsistent counts or currents at {key}")
        mismatches = _stops(gun, col, events, ids, loss, current)

        # A parent emitter can supply many pairs. Only adjacent launch IDs
        # are the exact pi-rotated partners verified above.
        first = 2*np.flatnonzero(arrived[::2] & arrived[1::2])
        if not len(first):
            raise ValueError("No complete specimen pair for symmetry measurements")
        sources = np.column_stack((first, first+1))
        fixed = np.searchsorted(ids, sources)
        w = current[sources].sum(axis=1)
        gun_stations = _gun_rows(gun, sources, w)
        states, names, z = col["plane_states"], col["plane_names"], col["plane_z"]
        ends = gun["ends"][ids]
        if (names[0] != "gun_exit" or names[-1] != "specimen"
                or not np.allclose(ends[:, 2], z[0], rtol=0., atol=1e-14)
                or not np.allclose(states[:, 0, :2], ends[:, :2], rtol=1e-12, atol=1e-14)
                or not np.allclose(states[:, 0, 2:4], ends[:, 3:5]/ends[:, 5:6], rtol=1e-12, atol=1e-14)
                or not np.array_equal(states[loss == -1, -1, :4], col["end"][loss == -1])):
            raise ValueError("Inconsistent handoff or specimen state")
        both = np.flatnonzero((ids[:-1] % 2 == 0) & (ids[1:] == ids[:-1]+1))
        complete = np.column_stack((both, both+1))
        stations, local = [], []
        for j, label in enumerate(names):
            state = states[:, j, :4]
            if not np.isfinite(state[fixed]).all():
                raise ValueError(f"Missing specimen-pair records at {label}")
            use = complete[np.isfinite(state).all(axis=1)[complete].all(axis=1)]
            stations.append(_station(label, z[j]*1e3, state[fixed], w, "both_at_specimen"))
            local.append(_station(label, z[j]*1e3, state[use], current[ids[use]].sum(axis=1),
                                  "both_at_plane"))
        examples = _examples(sources, states[fixed, -1], launch, current, w)

    output.mkdir(parents=True, exist_ok=True)
    _csv(output / "pair-stations.csv", stations + local)
    _csv(output / "pair-gun.csv", gun_stations)
    _csv(output / "pair-examples.csv", examples)
    return dict(run_id=directory.name, source_sha256=digest, gates=gates, stop_mismatches=mismatches,
                stations=stations, all_stations=local, gun_stations=gun_stations,
                specimen=stations[-1], examples=examples)
