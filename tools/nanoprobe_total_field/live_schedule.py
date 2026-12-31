"""Scheduling for the process that confirms a GUI winding change."""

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


class ColumnShare:
    """Give the last four cores to the display only during a drag."""

    def __init__(self, admitted, gun):
        self.cpus = admitted
        self.marker = gun / "preview-active"
        self.sharing = False

    def __call__(self, *, done=False):
        import numba

        try:
            active = not done and 0 <= time.time()-self.marker.stat().st_mtime < .45
        except OSError:
            active = False
        if active == self.sharing:
            return
        chosen = self.cpus[:max(1, len(self.cpus)-4)] if active else self.cpus
        try:
            psutil.Process().cpu_affinity(chosen)
        except (psutil.Error, OSError):
            return
        numba.set_num_threads(len(chosen))
        self.sharing = active
