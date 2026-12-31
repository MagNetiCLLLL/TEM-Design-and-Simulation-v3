"""Private FEM display worker. Retrace identified particles, never score a population."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from copy import copy
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__" and sys.platform == "win32":
    # The Windows OpenMP runtime can spin between short RK batches, even
    # while this process waits for input. Only this serial command loop
    # enters parallel kernels. The field helper runs serial numerical code,
    # so the sleeping workqueue never sees nested or concurrent dispatch.
    # Choose before importing Numba and preserve explicit user settings.
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
    from temsim.cpu_resources import numerical_thread_budget
    os.environ["NUMBA_NUM_THREADS"] = str(numerical_thread_budget(4))

import psutil

_sample_started = None
if __name__ == "__main__":
    psutil.cpu_percent(interval=None)
    _sample_started = time.monotonic()

import numpy as np

from temsim.fem.illumination_mesh import check_transport, verify_inputs
from temsim.fem.profiles import input_file, load_profile


def _verified_profile(manifest):
    profile = load_profile(manifest)
    return profile, verify_inputs(profile)


# File checks can proceed while the command thread loads SciPy and the RK
# dispatchers. Neither side may assemble fields until the checks have passed.
if __name__ == "__main__":
    _request = json.loads(sys.stdin.readline())
    _loader = ThreadPoolExecutor(1)
    _profile = _loader.submit(_verified_profile, Path(_request["paths"][0]))
    _loader.shutdown(wait=False)

from temsim.fem import normal_default as normal
from temsim.fem.illumination import packs, restrict_aperture
from temsim.fem.live_buffer import LiveBuffer
from temsim.fem.projection_state import freeze_projection, live_drives
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_session import local_basis
from temsim.fem.live_relay import LiveRelay
from temsim.fem.ray_paths import load_illumination_paths
from temsim.fem.resources import _spread, capacity, limit_worker
from temsim.fem.split_condenser import SplitCondenser

# Numba records the importing module in the cached dispatcher. Use the
# same qualified names in the GUI subprocess and the test runner.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.nanoprobe_total_field.gun_exit_cache import GunSession
from tools.nanoprobe_total_field.population_trace import GUN_STEP_SCALE, prepare_population
from tools.nanoprobe_total_field.live_column import LiveColumn
from tools.nanoprobe_total_field.live_response import LiveResponse


class LivePaths:
    """One immutable source/geometry. All paths are full-grid numerical trajectories."""

    def __init__(self, manifest, incident, projection, gun, basis, sa, *, stage=None, verification=None):
        profile, mesh_lock = _verified_profile(manifest) if verification is None else verification.result()
        report, arrivals = trial_trace(incident, profile)
        plan = report["illumination"]
        if mesh_lock != plan["mesh_lock"]:
            raise ValueError("Changed illumination mesh")
        receipt = load_profile(projection / "projection.json")
        if (receipt.get("incident_landings_sha256") != report["landings_sha256"]
                or receipt["incident_sha256"] != report["field_sha256"]):
            raise ValueError("Mismatched launch")
        frozen = freeze_projection(receipt)
        self.amps = live_drives(frozen)
        beam = load_illumination_paths(incident, report)
        self.ids = beam.source_ids[beam.groups == 3]
        ii = np.searchsorted(arrivals["ray_ids"], self.ids)
        if not len(ii) or not np.array_equal(arrivals["ray_ids"][ii], self.ids):
            raise ValueError("Lost display IDs")
        self.original = (arrivals["end"][ii], arrivals["energy_eV"][ii], beam.xy_mm[beam.groups == 3])
        self.plan = plan
        self.fixed = profile, gun
        self.bundle = None
        self.last = (plan["current_A"], self.original)
        with np.load(incident / "paths.npz", allow_pickle=False) as saved:
            self.column_z = saved["z_mm"]
        # Stage source data and the two condenser maps during the projector
        # solve. Only this thread dispatches parallel Numba transport kernels.
        self._staged = stage.submit(copy_context().run, self._stage_column) if stage is not None else None
        with local_basis(basis):
            self.base, _ = solve_projector(
                profile, report, frozen["mode"], frozen["detector"], selected_area_um=sa,
                held_projection=frozen, retain_linear_basis=True)
        self.relay = LiveRelay(self.base, self.amps)
        check = self.trace(plan["current_A"], self.amps)
        with np.load(projection / "paths.npz", allow_pickle=False) as saved:
            if not all(np.array_equal(check[k], saved[k], equal_nan=True)
                       for k in ("source_ids", "z_mm", "xy_mm", "hit")):
                raise ValueError("Display worker and full projected paths disagree")
        self.reference = check

    def _column_inputs(self):
        plan = self.plan
        profile, gun = self.fixed
        regulated = normal.MG_RELAY in (plan.get("relay_id"), plan.get("trimmed_from"))
        mesh, table, exits, entering, *_ = prepare_population(
            profile, angular=True, count=plan["count"], seed=plan["seed"], record_gun=True,
            gun_cache=GunSession(gun, read_only=True), mg_feg=regulated)
        check_transport(mesh["z"], GUN_STEP_SCALE)
        ii = np.searchsorted(entering, self.ids)
        if not np.array_equal(entering[ii], self.ids):
            raise ValueError("Unmatched gun exits")
        request = load_profile(input_file(profile, "electrodes"))["request"]
        foil, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
        restrict_aperture(mesh, foil, plan["foil_diameter_um"])
        split = SplitCondenser(profile, table, pitch_mm=normal.DUAL_PITCH_MM, session=gun, keep_study=True)
        study = split.study
        observations = np.searchsorted(mesh["z"]*1000, self.column_z)
        if not np.array_equal(mesh["z"][observations]*1000, self.column_z):
            raise ValueError("Observation planes changed")
        return mesh, exits[ii], observations, study, split, plan["round_only"]

    def _stage_column(self):
        # Build the full reference field concurrently with the independent
        # projector. Keep parallel Numba ray dispatch on the command thread.
        column = LiveColumn(*self._column_inputs())
        column.prepare_field(self.plan["current_A"])
        return column

    def prepare_column(self):
        staged, self._staged = self._staged, None
        self.bundle = LiveColumn(*self._column_inputs()) if staged is None else staged.result()
        check = self.column(self.plan["current_A"])
        if not all(np.array_equal(x, y, equal_nan=True) for x, y in zip(check, self.original, strict=True)):
            raise ValueError("Display worker and full column paths disagree")

    def select_display(self, rows):
        """Restrict only the live worker after checking the entire captured set."""
        take = np.asarray(rows)
        if (take.ndim != 1 or take.dtype.kind not in "iu" or not len(take)
                or np.any(take < 0) or np.any(take >= len(self.ids))
                or not np.all(take[1:] > take[:-1])):
            raise ValueError("Invalid display selection")
        self.ids = self.ids[take]
        self.original = tuple(a[take] for a in self.original)
        self.reference = {k: v if k == "z_mm" else v[take] for k, v in self.reference.items()}
        self.last = (self.plan["current_A"], self.original)
        if self.bundle is not None:
            c = self.bundle
            c.initial, c.energies, c.prefix = c.initial[take], c.energies[take], None
        self.relay.parts.clear()
        self.relay.states = None

    def column(self, currents, superseded=None):
        end, energy, paths = self.bundle.trace(currents, superseded=superseded)
        prefix = self.original[2][:, :-len(self.column_z)]
        return end, energy, np.concatenate((prefix, paths*1000.), axis=1)

    def trace(self, currents, amps, superseded=None):
        if superseded is not None and superseded():
            raise InterruptedError("Superseded display request")
        if "OL" in amps:
            pair = packs(currents, "OL")
            if len(pair) != 2 or currents[pair[0]] != amps["OL"]:
                raise ValueError("Mismatched pre- and post-specimen objective current")
        if currents == self.plan["current_A"]:
            beam = self.original
        elif currents == self.last[0]:
            beam = self.last[1]
        else:
            if self.bundle is None:
                raise ValueError("Display IDs require full column transport")
            # Both fields depend on the same OL current. Rebuild the downstream
            # field while transporting the incident beam. Only the main loop
            # may dispatch parallel RK kernels. The helper uses serial field
            # arithmetic and shares the existing bounded column pool.
            preparation = None
            if ("OL" in amps and amps["OL"] != self.relay.currents["OL"]
                    and self.bundle.pool is not None):
                # Also invalidate the previous handoffs on a cancelled edit.
                self.relay.parts.clear()
                preparation = self.bundle.pool.submit(self.relay.update, amps, superseded)
            try:
                beam = self.column(currents, superseded)
            finally:
                if preparation is not None:
                    preparation.result()
            self.last = currents, beam
            if superseded is not None and superseded():
                raise InterruptedError("Superseded display request")
        return self.project(beam, amps, superseded)

    def project(self, beam, amps, superseded):
        """Trace the requested projector for one matched specimen handoff."""
        end, energies, upstream = beam
        states = end.copy()
        states[:, :2] *= 1.e3
        if beam is not self.original and amps == self.relay.currents:
            # A new beam changes specimen states. There is no reusable projector
            # prefix. Run a single full RK dispatch without checkpoint barriers.
            result = self.base.trace(states, energies, keep=len(states), check_turns=True)
            z, xy, hit = result.z_mm, result.xy_mm, result.hit
        else:
            z, xy, hit = self.relay.trace(states, energies, amps, superseded)
        if superseded is not None and superseded():
            raise InterruptedError("Superseded display request")
        return dict(upstream=upstream, z_mm=z, xy_mm=xy, hit=hit, source_ids=self.ids, exit_state=end)


def _interactive_pool():
    """Preserve the parent limits before concurrent calibration narrows them."""
    if sys.platform != "win32":
        return ()
    allowed = sorted(psutil.Process().cpu_affinity())
    limit = min(int(os.environ["OMP_THREAD_LIMIT"]),
                max(1, (os.cpu_count() or len(allowed)) // 2))
    return _spread(allowed)[:limit]


def _display_threads(admitted):
    # The 64 matched paths use four independent packets in both RK kernels.
    # More workers consume scheduling time at every barrier without work.
    import numba

    numba.set_num_threads(min(4, admitted))


def _resume(pool, session, busy):
    """Recheck headroom once the initial projection has released its CPUs."""
    import numba

    vm = psutil.virtual_memory()
    try:
        count, _ = capacity(os.cpu_count() or len(pool), busy, vm.total, vm.available, len(pool))
        if min(count, 4) <= numba.get_num_threads():
            return
        psutil.Process().cpu_affinity(pool[-min(count, 4):])
    except (RuntimeError, OSError, psutil.Error):
        return  # The initial admission remains valid.
    _display_threads(count)
    if session.bundle is not None:
        session.bundle.enable_parallel_updates()


class _Headroom:
    """Recheck after startup using the load *outside* this admitted worker."""

    def __init__(self, admitted):
        self.admitted = admitted
        self.process = psutil.Process()
        self.sample()

    def sample(self):
        busy = psutil.cpu_percent(interval=None)
        # psutil reports a process's usage as a sum across logical CPUs,
        # while the host sample is already divided by that CPU count.
        try:
            own = self.process.cpu_percent(interval=None)
        except (OSError, psutil.Error):
            return busy
        return max(0., busy - min(100.*self.admitted, own)/(os.cpu_count() or 1))


def _interactive_affinity(pool):
    """Allow the small workqueue team to migrate inside the original CPU pool.

    The worker mask still limits concurrent RK packets. Pinning a larger
    sleeping queue to one or two busy logical CPUs can stall dispatch even
    when the other cores of this GUI job are available.
    """
    import numba

    if pool and numba.get_num_threads() < min(4, len(pool)):
        try:
            psutil.Process().cpu_affinity(pool[-4:])
        except (OSError, psutil.Error):
            pass


def _superseded(marker, serial):
    # A partial read or a missing file is harmless. The GUI independently
    # verifies each returned serial, path digest and set of electron IDs.
    try:
        return int(marker.read_text(encoding="ascii")) > serial
    except (ValueError, OSError):
        return False


def _early_projection(session, rows, marker):
    """Check projector-only drives while the independent column field is assembling."""
    if rows is None or session._staged is None or session._staged.done():
        return None
    # The staging thread still needs the full set of gun IDs. Only this
    # command thread touches the relay, reference and parallel RK kernels.
    compact = copy(session)
    compact.select_display(rows)
    response = LiveResponse(compact, compact.reference)
    response.enable_fields()
    if response.fields is None:
        return None
    for name in response.down:
        if name in response.lenses:
            continue  # The two halves of the OL must always move together.
        if session._staged.done() or marker.exists():
            break
        response.prepare((name,), marker.exists)
    if response.checked:
        print("PROJECTOR_CHECKED", len(response.checked), flush=True)
    return response


def main(request, verification):
    folder = Path(sys.argv[1])
    pool = _interactive_pool()
    selected, _ = limit_worker(wait_for_capacity=True, preview=True, sample_started=_sample_started)
    if pool and len(selected) > 4:
        selected = selected[-4:]
        psutil.Process().cpu_affinity(selected)
    _display_threads(len(selected))
    # Capture may overlap an unrelated calculation. If that job leaves
    # before prewarm finishes, reassess headroom within the original cap.
    narrow = len(selected) < min(4, len(pool))
    headroom = _Headroom(len(selected)) if narrow else None
    if sys.platform == "win32":
        # Keep the admitted display team responsive during field assembly
        # as well as edits when a competing census uses the same cores.
        try:
            psutil.Process().nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
        except (psutil.Error, OSError):
            pass
    rows = request.get("display_rows")
    marker = folder / "released"
    from temsim.calculation_manifest import solver_source_snapshot
    with solver_source_snapshot(), (ThreadPoolExecutor(1) if len(selected) > 1 else nullcontext()) as stage:
        session = LivePaths(*(Path(p) for p in request["paths"]), request["sa"], stage=stage,
                            verification=verification)
        print("RELAY_READY", flush=True)
        response = _early_projection(session, rows, marker) if request.get("prime") else None
    try:
        session.prepare_column()
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        session.bundle = None
        print(f"Column display unavailable: {exc}", flush=True)
    if rows is not None:
        session.select_display(rows)
    if response is not None:
        # Never promote the speculative projection until all column
        # handoffs have matched the accepted specimen population.
        if session.bundle is None:
            response = None
        else:
            response.attach_verified_column(session)
    shared = None
    if request.get("mapped"):
        try:
            shared = LiveBuffer(folder, len(session.ids), session.original[2].shape[1], len(session.base.obs))
        except (OSError, ValueError):
            pass
    if narrow:
        _resume(pool, session, headroom.sample())
    print("PATHS_READY", int(session.bundle is not None), flush=True)
    session.allow_partial_preview = True
    if response is None and session.bundle is not None:
        response = LiveResponse(session, session.reference)
        if rows is not None:
            response.enable_fields()
    released = time.monotonic() if narrow else None
    from tools.nanoprobe_total_field.live_schedule import drag_clock
    clock = drag_clock() if pool else None
    activity = session.fixed[1] / "preview-active"
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd.get("projection_finished"):
            if narrow:
                headroom.sample()
                released = time.monotonic()
            continue
        if released is not None and time.monotonic()-released >= .35:
            _resume(pool, session, headroom.sample())
            released = None
        if cmd.get("recheck_capacity"):
            continue

        def superseded():
            return _superseded(marker, cmd["serial"])

        if "prepare" in cmd:
            checked_at = time.monotonic()
            complete = response is None or response.prepare(cmd["prepare"], superseded)
            if narrow and complete and time.monotonic()-checked_at >= .35:
                _resume(pool, session, headroom.sample())
                _interactive_affinity(pool)
                released = None
            fitted = sorted(response.prepared) if response else []
            print("RESPONSE", int(complete), json.dumps(fitted), flush=True)
            continue

        start = time.perf_counter()
        if clock is not None:
            clock[0] = time.monotonic_ns()
        elif pool:
            try:
                activity.touch()
            except OSError:
                pass
        try:
            data = response.lookup(cmd["currents"], cmd["amps"], superseded) if response else None
            kind = "exact"
            if data is None:
                data = session.trace(cmd["currents"], cmd["amps"], superseded)
            elif data is not session.reference:
                kind = "fields" if response.field_trace else "estimate"
            # Rare off-axis prefixes carry an extra per-ID validity mask.
            # Keep that mask under the same digest as the path coordinates.
            if shared is not None and "pending" not in data:
                try:
                    digest = shared.publish(data)
                except ValueError:
                    shared.close()
                    shared = None
                else:
                    print("PATHS", cmd["serial"], digest, "mapped", time.perf_counter()-start, kind, flush=True)
                    continue
            path = folder / "rays.npz"
            buffer = BytesIO()
            np.savez(buffer, **{k: v for k, v in data.items() if k != "exit_state"})
            payload = buffer.getbuffer()
            digest = hashlib.sha256(payload).hexdigest()
            path.write_bytes(payload)
            print("PATHS", cmd["serial"], digest, "npz", time.perf_counter()-start, kind, flush=True)
        except (ValueError, ArithmeticError, OSError, KeyError) as exc:
            print("NO_PATHS", cmd["serial"], str(exc), flush=True)
    if shared is not None:
        shared.close()


if __name__ == "__main__":
    main(_request, _profile)
