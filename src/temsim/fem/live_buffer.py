"""One private, fixed-size display buffer shared by Qt and the live FEM worker."""
from __future__ import annotations

from hashlib import sha256
import mmap

import numpy as np


class LiveBuffer:
    """Single writer with at most one outstanding request.

    The sender publishes a digest after writing. The receiver takes an immutable
    snapshot before issuing a new request, so later writes cannot change a plot.
    The live and archived trajectory formats keep the same array precisions.
    """

    def __init__(self, folder, n, before, after, *, create=False):
        self.layout = np.dtype([
            ("upstream", np.float32, (n, before, 2)),
            ("xy_mm", np.float64, (n, after, 2)),
            ("z_mm", np.float64, (after,)),
            ("source_ids", np.int64, (n,)),
            ("hit", np.bool_, (n,)),
        ])
        if not 0 < self.layout.itemsize <= 64 << 20:
            raise ValueError("Invalid live path buffer size")
        with (folder / "paths.bin").open("x+b" if create else "r+b") as file:
            if create:
                file.truncate(self.layout.itemsize)
            elif file.seek(0, 2) != self.layout.itemsize:
                raise ValueError("Inconsistent live path buffer size")
            access = mmap.ACCESS_READ if create else mmap.ACCESS_WRITE
            self._map = mmap.mmap(file.fileno(), self.layout.itemsize, access=access)

    def publish(self, data):
        out = np.ndarray((), dtype=self.layout, buffer=self._map)
        for key in self.layout.names:
            value = data[key]
            target = out[key]
            if value.dtype != target.dtype or value.shape != target.shape:
                raise ValueError("Display trajectory layout changed")
            target[:] = value
        return sha256(self._map).hexdigest()

    def read(self, digest):
        raw = self._map[:]
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Corrupt display packet")
        packet = np.frombuffer(raw, dtype=self.layout, count=1)[0]
        return tuple(packet[key] for key in ("upstream", "source_ids", "z_mm", "xy_mm", "hit"))

    def close(self):
        self._map.close()
