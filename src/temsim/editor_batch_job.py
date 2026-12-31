"""Bounded high-accuracy vacuum census for the two editor column methods.

Retain per-ID entrance, specimen and terminal coordinates, with selected complete
display histories. This diagnostic does not publish a dense Simulation object.
"""
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from temsim.editor_batch_gun import digest, restore_job, trace_population


def _plan(state, start, stop, events, count):
    from temsim.physics.instrument_magnetic import events_overlapping_interval
    from temsim.physics.core import build_propagation_plan
    from temsim.physics.simulation import _column_checkpoint_planes
    planes = tuple(sorted({start, stop, *_column_checkpoint_planes(start, stop, count)}))
    return build_propagation_plan(state, start, stop, events_overlapping_interval(state, events, start, stop),
                                  save_z_mm=planes, checkpoint_z_mm=planes)


def _transport(state, plan, phase, incident):
    """Execute the unchanged high accuracy plan. Keep full-precision boundary data."""
    from temsim.physics.core import execute_propagation_plan
    from temsim.physics.aperture_clipping import clip_segment
    from temsim.physics.column_wall import clip_column_wall
    from temsim.physics.recording_clipping import clip_recording_planes
    from temsim.physics.unified_field_particle import execute_unified_plan, merge_unified_stops

    x, tx, y, ty, time, kinetic = phase.T
    energies = []
    unified = plan.unified_runtime is not None
    solve = execute_unified_plan if unified else execute_propagation_plan
    extra = {"history_policy":"sampled"} if unified else {}
    z, x, tx, y, ty, times, cp = solve(
        state, plan, x, tx, y, ty, kinetic-state.beam_voltage_kv*1000.,
        include_initial_plane_kicks=incident, defer_nonfinite_until_clipping=True,
        initial_time_s=time, return_flight_times=True, initial_kinetic_energy_ev=kinetic,
        energy_output=energies, **extra)
    rows = np.searchsorted(z, cp.z_mm)
    if not np.array_equal(z[rows], cp.z_mm):
        raise ValueError("Missing physical checkpoint")
    x, tx, y, ty = (np.asarray(v, dtype=float).copy() for v in (x,tx,y,ty))
    for values, exact in zip((x,tx,y,ty),(cp.x_m,cp.tx_rad,cp.y_m,cp.ty_rad)):
        values[rows] = exact
    n = len(phase)
    survival = np.ones(n, dtype=bool), np.full(n,np.nan), [""]*n
    if unified:
        survival = merge_unified_stops(z, *survival)
    else:
        survival = clip_segment(state,z,x,y,*survival)
    survival = clip_recording_planes(state,z,x,y,*survival)
    if not unified:
        survival = clip_column_wall(state,z,x,y,*survival)
    alive, blocked, labels = survival
    final = np.column_stack((x[-1],tx[-1],y[-1],ty[-1],times[-1],energies[0][-1]))
    if (not np.isfinite(final[alive]).all() or not np.isfinite(blocked[~alive]).all()
            or np.any(np.isfinite(blocked[alive]))):
        raise ValueError("Invalid particle terminal state")
    return final, alive, blocked, np.asarray(labels,dtype=str), z, x, y


def _positions(z, x, y, ends):
    """Use exactly the adjacent saved rows at a receiver, as in recording clipping."""
    j = np.clip(np.searchsorted(z,ends),1,len(z)-1)
    k = np.arange(len(j))
    u = (ends-z[j-1])/(z[j]-z[j-1])
    def at(v):
        a, b = v[j-1,k],v[j,k]
        return np.where(ends==z[j],b,a+(b-a)*u)
    return np.column_stack((at(x)*1000.,at(y)*1000.,ends))


def _cross(state, plan, which, indices, phase, terminals, components, paths):
    from temsim.editor_single_ray import _path
    final, alive, blocked, labels, z, x, y = _transport(state,plan,phase,which)
    ends = np.where(alive, z[-1], blocked)
    terminals[indices] = _positions(z,x,y,ends)
    components[indices] = np.where(alive, "exit", labels)
    if not np.isfinite(terminals[indices]).all():
        raise ValueError("Invalid physical stop coordinates")
    for j, key in enumerate(indices):
        if key in paths:
            p = _path(x[:,j:j+1],y[:,j:j+1],z,blocked[j])
            if abs(p[0,2]-paths[key][-1,2])>1.e-7:
                raise ValueError("Gap in recorded trajectory")
            paths[key] = np.vstack((paths[key],p[1:]))
    return indices[alive], final[alive]


def _verify_gun(request, state, gun):
    from temsim.physics.particle_sections import gun_dependency_signature
    from temsim.physics.emission_timing import resolve_emission_time_s
    identity = gun_dependency_signature(state)
    if (type(gun["width"]) is not int or not 1 <= gun["width"] <= 1024
            or type(gun["count"]) is not int or not 0 < gun["count"] <= 1_000_000
            or gun["method"]!=request["context"]["method"] or gun["count"]!=request["count"]
            or not identity or identity!=gun["dependency"]
            or gun["epoch"]!=resolve_emission_time_s(state)
            or gun["emitted_current_a"]!=state.electron_gun.emitted_current_a):
        raise ValueError("Gun dependency or sampling changed")


def _join(slices):
    """Combine only the column entrance rows, preserving separate adaptive gun clocks."""
    if not slices:
        raise ValueError("Missing gun data")
    keys = ("x_m","tx_rad","y_m","ty_rad","energy_offset_ev","weight","ray_id",
            "alive","flight_time_s","component","stop_z")
    output = {k:np.concatenate([row[k] for row in slices]) for k in keys}
    histories = {}
    offset = 0
    for row in slices:
        for j,k in enumerate(row["display"]):
            histories[offset+int(k)] = row["history"][:,j]
        offset += len(row["ray_id"])
    output["histories"] = histories
    return output


def _chunk(state, chunk, plans):
    from temsim.editor_single_ray import _path
    at_gun = np.flatnonzero(chunk["alive"])
    n = len(chunk["ray_id"])
    terminals = np.full((n,3),np.nan)
    terminals[:,2] = chunk["stop_z"]
    components = chunk["component"].astype(object)
    paths = {}
    for index,h in chunk["histories"].items():
        paths[index] = _path(h[:,0:1]*.001,h[:,1:2]*.001,h[:,2],chunk["stop_z"][index])
    sample = np.full((n,6),np.nan)
    if len(at_gun):
        phase = np.column_stack([chunk[k][at_gun] for k in (
            "x_m","tx_rad","y_m","ty_rad","flight_time_s","energy_offset_ev")])
        phase[:,5] += state.electron_gun.nominal_exit_energy_ev
        passed, front = _cross(state,plans[0],True,at_gun,phase,terminals,components,paths)
        sample[passed] = front
        if len(passed):
            _cross(state,plans[1],False,passed,front,terminals,components,paths)
    if any(not key for key in components) or not np.isfinite(terminals[:,2]).all():
        raise ValueError("Incomplete loss census")
    return dict(source_id=chunk["ray_id"],weight=chunk["weight"],gun_exit=chunk["alive"],
                sample=sample,terminal_mm=terminals,component=np.asarray(components,dtype=str)), paths


def project(request, gun, gun_folder, folder, request_hash):
    from temsim import input_io
    from temsim.physics.instrument_magnetic import active_column_events
    from temsim.physics.particle_sections import section_limits
    from temsim.calculation_manifest import solver_source_snapshot
    started = perf_counter()
    state = restore_job(request)
    receivers = {p.key:float(p.z_mm) for p in state.recording_planes if p.inserted}
    with input_io.input_scope(state,inherit=False), solver_source_snapshot():
        _verify_gun(request,state,gun)
        count = gun["count"]
        source = state.electron_gun.emit(count)
        start, end = section_limits(state)
        mid = float(state.sample.z_mm)
        events = tuple(active_column_events(state))
        plans = [_plan(state,a,b,events,count) for a,b in ((start,mid),(mid,end))]
        samples, kept, pending = [], [], []
        done = 0
        group = 1
        if plans[0].unified_runtime is not None:
            from temsim.physics.unified_field_particle import (
                MAX_UNIFIED_HISTORY_BYTES, unified_history_memory_bytes,
            )
            # Leave the solver's own 2 GiB per-stage budget in force. No
            # integration step is dropped when thinning the display history.
            for n in (24,20,16,12,8,4,2,1):
                size = n*gun["width"]
                if size<=12288 and all(unified_history_memory_bytes(
                        state,plan,size,history_policy="sampled")<=MAX_UNIFIED_HISTORY_BYTES
                        for plan in plans):
                    group = n
                    break
            else:
                raise ValueError("Requested grid exceeds the batch history budget")
        for file, checksum, exits, size in gun["parts"]:
            path = gun_folder/file
            if (file!=f"gun-{done:07}.npz" or type(size) is not int or not 0<size<=gun["width"]
                    or done+size>count or digest(path)!=checksum):
                raise ValueError("Invalid gun slice or digest")
            with np.load(path,allow_pickle=False) as data:
                chunk = dict(data)
            if (not np.array_equal(chunk["ray_id"],source.ray_id[done:done+size]) or
                    not np.array_equal(chunk["weight"],source.weight[done:done+size]) or
                    np.count_nonzero(chunk["alive"])!=exits):
                raise ValueError("Source IDs, weights or aperture status changed")
            pending.append(chunk)
            done += size
            if len(pending)<group and done<count:
                continue
            result, paths = _chunk(state,_join(pending),plans)
            pending.clear()
            samples.append(result)
            for index, xyz in paths.items():
                kept.append((int(result["source_id"][index]),result["component"][index],xyz))
            print(f"Column {done:,}/{count:,} | {np.isfinite(result['sample'][:,0]).sum()} at sample "
                  f"in this batch | {perf_counter()-started:.2f} s",flush=True)
    if done!=count:
        raise ValueError("Missing gun slices")
    return _publish(state, request, gun, folder, samples, kept, receivers, request_hash, started)


def _publish(state, request, gun, folder, samples, kept, receivers, request_hash, started):
    from temsim.editor_single_ray import _landmarks
    joined = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
    ids, labels, points = joined["source_id"], joined["component"], joined["terminal_mm"]
    arrived = np.isfinite(joined["sample"][:,0])
    weights = joined["weight"]
    if len(np.unique(ids))!=gun["count"] or joined["gun_exit"].sum()!=gun["exits"]:
        raise ValueError("Incomplete batch coverage")
    counts = Counter(labels.tolist())
    current = state.electron_gun.emitted_current_a*1.e12
    detectors = {}
    currents = {}
    for name,z in receivers.items():
        hit = labels==name
        if np.any(hit & (~arrived | (abs(points[:,2]-z)>1.e-7))):
            raise ValueError("Inconsistent receiver identity")
        detectors[name] = counts.pop(name,0)
        currents[name] = float(weights[hit].sum()*current)
    # Downsample only the display set. Census, energies and detector flags cover every ID.
    chosen = list(dict.fromkeys([next(j for j, (_,k,_) in enumerate(kept) if k==key)
                                 for key in sorted(set(s[1] for s in kept))]
               + list(np.linspace(0,len(kept)-1,min(len(kept),96),dtype=int))))
    sid, components, curves = zip(*(kept[i] for i in chosen))
    np.savez(folder/"electrons.npz",**joined)
    np.savez(folder/"paths.npz",points=np.vstack(curves),offsets=np.cumsum([0]+list(map(len,curves))),
             source_id=np.asarray(sid),component=np.asarray(components,dtype=str))
    seconds = perf_counter()-started
    report = dict(method=request["context"]["method"],illumination=request["context"]["illumination"],
                  mode=request["context"]["mode"],request_sha256=request_hash,
                  count=gun["count"],gun_exits=gun["exits"], specimen=int(arrived.sum()),
                  detectors=detectors, stops=dict(counts), detector_current_pa=currents,
                  specimen_current_pa=float(weights[arrived].sum()*current),
                  gun_seconds=gun["seconds"],column_seconds=seconds,seconds=seconds+gun["seconds"],
                  batch_count=len(gun["parts"]), batch_size=gun["width"],step_mm=state.step_mm,
                  paths_sha256=digest(folder/"paths.npz"),electrons_sha256=digest(folder/"electrons.npz"),
                  landmarks=_landmarks(state))
    (folder/"result.json").write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf8")
    print("Complete", report["detectors"], flush=True)
    return report


def main(request_path, output, *, verified_gun=None):
    raw = Path(request_path).read_bytes()
    request = json.loads(raw)
    dest = Path(output)
    dest.mkdir(exist_ok=True)
    if any((dest/name).exists() for name in ("result.json","paths.npz","electrons.npz","gun.json")):
        raise ValueError("Use an empty batch destination")
    gun_folder = dest if verified_gun is None else Path(verified_gun)
    if verified_gun is None:
        gun = trace_population(request,dest,workers=min(5,os.cpu_count() or 1))
    else:
        gun = json.loads((gun_folder/"gun.json").read_bytes())
    project(request,gun,gun_folder,dest,sha256(raw).hexdigest())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("output")
    parser.add_argument("--verified-gun")
    args = parser.parse_args()
    main(args.request,args.output,verified_gun=args.verified_gun)
