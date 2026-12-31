"""Independent execution slices of a single emitted editor population."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

_STATE = None
_SOURCE = None
_FOLDER = None


def restore_job(request):
    from temsim.instrument_snapshot import InstrumentSnapshot
    from temsim.gui.calculation_request import apply_request_numerics
    from temsim.column.state_layout import apply_physical_layout_to_state
    from temsim.specimen.source import specimen_is_vacuum
    from temsim.simulation_modes import is_thin, is_unified
    from temsim.physics.backend_execution import classical_backend_preflight
    from temsim.operating_modes import condenser_mode_key
    if type(request["count"]) is not int or not 0 < request["count"] <= 1_000_000:
        raise ValueError("Invalid batch population")
    state = InstrumentSnapshot.from_dict(request["context"]["state"]).restore()
    method = request["context"]["method"]
    if not ((method == "thin" and is_thin(state)) or
            (method == "coil" and is_unified(state) and state.round_lens_field_model == "copper_coil")):
        raise ValueError("Invalid batch column")
    mode = "imaging" if str(state.projector_mode).lower() == "image" else "diffraction"
    if (request["context"]["illumination"] != condenser_mode_key(state)
            or request["context"]["mode"] != mode):
        raise ValueError("The indicated operating mode differs from the captured instrument")
    if not specimen_is_vacuum(state.sample) or state.energy_filter.enabled or state.vacuum_map.enabled:
        raise ValueError("Batched ray census requires vacuum and the straight column")
    if state.electron_gun.type_key != "cold_feg" or state.electron_gun.monochromator_installed:
        raise ValueError("Batch transport requires a Cold FEG without a monochromator")
    apply_request_numerics(state, "High accuracy", request["count"], request["step_mm"])
    apply_physical_layout_to_state(state)
    classical_backend_preflight(state)
    return state


def digest(path):
    with Path(path).open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def _init(request, folder, source):
    global _STATE, _SOURCE, _FOLDER
    _STATE = restore_job(request)
    _SOURCE = source
    _FOLDER = Path(folder)


def _part(interval):
    from temsim.optics.electron_gun.source import trace_emitted_to_exit, slice_emission
    from temsim.physics.ray_identity import emitted_source_identity
    start, stop = interval
    source = slice_emission(_SOURCE, start, stop)
    trace = trace_emitted_to_exit(_STATE, source)
    b = trace.exit_bundle
    if not np.array_equal(b.ray_id, source.ray_id) or not np.array_equal(b.weight, source.weight):
        raise ValueError("Gun lost source identity or changed weights")
    ids, angles = emitted_source_identity(trace)
    if not np.array_equal(ids, source.ray_id):
        raise ValueError("Invalid emitted reference")
    name = f"gun-{start:07}.npz"
    dest = _FOLDER/name
    # Only compact physical end states are retained for the whole population.
    # Store synchronous gun histories of a bounded set for the column plot.
    show = np.arange(min(8,len(ids)))
    h = trace.equal_time_history
    np.savez(dest, **vars(b), azimuth=angles, stop_z=trace.blocked_z_mm,
             component=np.asarray(trace.blocked_key,dtype=str), display=show,
             history=np.stack((h.x_m[:,show]*1.e3,h.y_m[:,show]*1.e3,h.z_mm[:,show]),axis=2))
    return name, digest(dest), int(b.alive.sum()), len(ids)


def trace_population(request, folder, *, workers=5, width=512):
    from temsim.physics.particle_sections import gun_dependency_signature
    from temsim.physics.emission_timing import resolve_emission_time_s
    from temsim import input_io
    started = perf_counter()
    state = restore_job(request)
    count = request['count']
    if not 0<count<=1_000_000 or not 1<=width<=1024 or not 1<=workers<=6:
        raise ValueError("Invalid execution budget")
    with input_io.input_scope(state, inherit=False):
        source = state.electron_gun.emit(count)
        dependency = gun_dependency_signature(state)
    if (len(source.ray_id)!=count or len(np.unique(source.ray_id))!=count
            or not np.isclose(source.weight.sum(),1.,rtol=1.e-12,atol=0.)):
        raise ValueError("A complete original source population is required")
    intervals = [(i,min(i+width,count)) for i in range(0,count,width)]
    records = []
    done = exited = 0
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(min(workers,len(intervals)), initializer=_init,
                             initargs=(request,folder,source)) as pool:
        for record in pool.map(_part,intervals):
            records.append(record)
            exited += record[2]
            done += record[3]
            print(f"Gun {done:,}/{count:,} | {exited:,} exits | {perf_counter()-started:.2f} s",flush=True)
    data = dict(method=request["context"]["method"], count=count, width=width, workers=workers,
                exits=exited, emitted_current_a=state.electron_gun.emitted_current_a,
                parts=records, seconds=perf_counter()-started, dependency=dependency,
                request_sha256=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest(),
                epoch=resolve_emission_time_s(state))
    (folder/"gun.json").write_text(json.dumps(data,allow_nan=False),encoding="utf8")
    return data


if __name__ == "__main__":
    import sys
    settings = json.loads(Path(sys.argv[1]).read_bytes())
    trace_population(settings,sys.argv[2],workers=min(5,os.cpu_count() or 1))
