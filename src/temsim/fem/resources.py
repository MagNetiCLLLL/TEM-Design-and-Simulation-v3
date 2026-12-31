"""Admission and process limits for standalone FEM workers."""
import os
import sys
import time

import psutil


def capacity(total_cpus, busy_percent, total_bytes, available_bytes, requested):
    """Keep 25% host headroom at launch, including a 5% margin below 80%."""
    cores = min(requested, max(1, total_cpus // 2),
                int(max(0., 75. - busy_percent) * total_cpus / 100))
    memory = min(total_bytes // 2, available_bytes - total_bytes // 4)
    if cores < 1 or memory <= 0:
        raise RuntimeError("Insufficient CPU or memory headroom for FEM. Retry after other work finishes.")
    return cores, memory


def _physical_cores(available):
    """Group allowed logical CPUs by core. Unknown topologies keep OS order."""
    try:
        if sys.platform == "win32":
            import ctypes as ct

            # SYSTEM_LOGICAL_PROCESSOR_INFORMATION ends with a 16-byte union.
            class Info(ct.Structure):
                _fields_ = [("mask", ct.c_size_t), ("relationship", ct.c_int),
                            ("data", ct.c_uint64 * 2)]

            query = ct.windll.kernel32.GetLogicalProcessorInformation
            size = ct.c_ulong()
            query(None, ct.byref(size))
            if not size.value or size.value % ct.sizeof(Info):
                return []
            rows = (Info * (size.value // ct.sizeof(Info)))()
            if not query(rows, ct.byref(size)):
                return []
            return [[i for i in available if row.mask & (1 << i)]
                    for row in rows if row.relationship == 0]
        if sys.platform.startswith("linux"):
            from pathlib import Path

            groups = {}
            for i in available:
                topology = Path(f"/sys/devices/system/cpu/cpu{i}/topology")
                key = (topology / "thread_siblings_list").read_text(encoding="ascii")
                groups.setdefault(key, []).append(i)
            return list(groups.values())
    except (OSError, AttributeError, ValueError):
        pass
    return []


def _spread(available):
    """Use one hardware thread from each physical core before SMT siblings."""
    groups = [g for g in _physical_cores(available) if g]
    if not groups or sorted(i for group in groups for i in group) != available:
        return available
    return [group[lane] for lane in range(max(map(len, groups)))
            for group in groups if lane < len(group)]


def limit_worker(*, wait_for_capacity=False, preview=False, sample_started=None):
    """Apply the same CPU subset to concurrent FEM workers and respect lower user limits."""
    proc = psutil.Process()
    available = sorted(proc.cpu_affinity())
    # Importing temsim already exported the host budget (including user caps).
    # Some solvers narrow affinity before importing common. Dividing that
    # subset by two a second time would silently shrink the solver team.
    requested = min(len(available), int(os.environ["OMP_THREAD_LIMIT"]))
    # Re-sample a saturated host only for private GUI sessions. Waiting
    # happens inside the cancellable worker, never in the Qt event loop.
    deadline = time.monotonic() + (90. if wait_for_capacity else 0.)
    while True:
        # The private preview may already have sampled this thread immediately
        # before importing the numerical libraries. Include that work in the
        # first interval. A short sample or a retry still waits the full 350 ms.
        measured = sample_started is not None and time.monotonic()-sample_started >= .35
        sample_started = None
        busy = psutil.cpu_percent(interval=None if measured else .35)
        vm = psutil.virtual_memory()
        try:
            cores, memory = capacity(os.cpu_count() or len(available), busy,
                                     vm.total, vm.available, requested)
            break
        except RuntimeError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            print(f"Waiting for available FEM capacity ({remaining:.0f} s remaining)", flush=True)
            time.sleep(min(2., remaining))
    if wait_for_capacity:
        # Share one bounded set across GUI workers. A short preview starts at
        # the opposite end so two narrow teams need not contend for CPU 0.
        pool = _spread(available)[:min(requested, max(1, (os.cpu_count() or len(available)) // 2))]
        selected = pool[-cores:] if preview else pool[:cores]
    else:
        selected = available[:cores]
    proc.cpu_affinity(selected)
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
        os.environ[key] = str(cores)
    if "numba" in sys.modules:
        import numba
        numba.set_num_threads(min(cores, numba.get_num_threads()))
    else:
        os.environ["NUMBA_NUM_THREADS"] = str(cores)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    return selected, memory
