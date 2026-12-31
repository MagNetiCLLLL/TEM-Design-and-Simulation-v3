"""Scheduling for the process that confirms a GUI winding change."""

from contextlib import contextmanager
import sys
import time

import psutil


def background_census():
    """Let the GUI and preview run first under contention. Keep all cores and rays."""
    if sys.platform != "win32":
        return
    try:
        worker = psutil.Process()
        if worker.nice() == psutil.NORMAL_PRIORITY_CLASS:
            worker.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except (OSError, psutil.Error):
        pass  # Priority changes are optional. Transport always runs to completion.


def drag_clock():
    """One anonymous timestamp per Windows login session, gone at last close."""
    if sys.platform == "win32":
        import mmap

        try:
            return memoryview(mmap.mmap(-1, 8, tagname=r"Local\TEMSim3-LiveActivity-v1")).cast("Q")
        except (OSError, ValueError):
            pass  # Retain the existing per-job marker on restricted desktops.
    return None


def _recent(clock):
    # A crashed or superseded preview cannot hold the reservation indefinitely.
    tick = clock[0]
    return bool(tick and 0 <= time.monotonic_ns()-tick < 450_000_000)


def _monitor(clock, cpus, stop):
    """Change only this process's mask, even during long nogil RK batches."""
    worker = psutil.Process()
    reduced = cpus[:max(1, len(cpus)-4)]
    limited = False
    while True:
        done = stop.is_set()
        active = not done and _recent(clock)
        if active != limited:
            try:
                worker.cpu_affinity(reduced if active else cpus)
                limited = active
            except (OSError, psutil.Error):
                pass
        if done:
            return
        stop.wait(.02)


@contextmanager
def share_display_cores(admitted):
    """Yield the same display cores across independent illumination and projection jobs."""
    clock = drag_clock() if len(admitted) > 1 else None
    if clock is None:
        yield None
        return
    from threading import Event, Thread

    stop = Event()
    monitor = Thread(target=_monitor, args=(clock, admitted, stop), daemon=True)
    try:
        monitor.start()
    except RuntimeError:
        yield None
        return
    try:
        yield clock
    finally:
        stop.set()
        monitor.join()


class ColumnShare:
    """Give the last four cores to the display only during a drag."""

    def __init__(self, admitted, gun, clock=None):
        self.clock = clock
        self.cpus = admitted
        self.marker = gun / "preview-active"
        self.sharing = False

    def __call__(self, *, done=False):
        import numba

        if self.clock is not None:
            active = not done and _recent(self.clock)
        else:
            try:
                active = not done and 0 <= time.time()-self.marker.stat().st_mtime < .45
            except OSError:
                active = False
        if active == self.sharing:
            return
        chosen = self.cpus[:max(1, len(self.cpus)-4)] if active else self.cpus
        # Numba thread masks are local to the numerical caller. Only the
        # monitor owns process affinity when a shared clock is available.
        if self.clock is None:
            try:
                psutil.Process().cpu_affinity(chosen)
            except (psutil.Error, OSError):
                return
        numba.set_num_threads(len(chosen))
        self.sharing = active
