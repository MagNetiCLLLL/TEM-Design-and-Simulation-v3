"""Admission and process limits for standalone FEM workers."""
import os
import sys

import psutil


def capacity(total_cpus, busy_percent, total_bytes, available_bytes, requested):
    """Keep 25% host headroom at launch, including a 5% margin below 80%."""
    cores = min(requested, max(1, total_cpus // 2),
                int(max(0., 75. - busy_percent) * total_cpus / 100))
    memory = min(total_bytes // 2, available_bytes - total_bytes // 4)
    if cores < 1 or memory <= 0:
        raise RuntimeError("Insufficient CPU or memory headroom for FEM. Retry after other work finishes.")
    return cores, memory


def limit_worker():
    """Apply the same CPU subset to concurrent FEM workers and respect lower user limits."""
    proc = psutil.Process()
    available = sorted(proc.cpu_affinity())
    vm = psutil.virtual_memory()
    # Importing temsim already exported the host budget (including user caps).
    # Some solvers narrow affinity before importing common. Dividing that
    # subset by two a second time would silently shrink the solver team.
    requested = min(len(available), int(os.environ["OMP_THREAD_LIMIT"]))
    cores, memory = capacity(os.cpu_count() or len(available), psutil.cpu_percent(interval=.35),
                             vm.total, vm.available, requested)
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
