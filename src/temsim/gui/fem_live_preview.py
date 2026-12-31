"""Keep provisional matched paths separate from accepted particle results."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import QObject, QProcess, QTemporaryDir, QTimer, Signal

from temsim.fem.illumination import LENSES, set_lenses
from temsim.fem.normal_default import PROBE_TRIMS
from temsim.fem.ray_paths import FEMRayPaths
from temsim.paths import bundled_root


def unpack(payload, digest, incident, projection):
    """A display packet has no specimen census, calibration or detector signal."""
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Corrupt display packet")
    with np.load(BytesIO(payload), allow_pickle=False) as file:
        up, ids, z, xy, hit = (file[k] for k in ("upstream", "source_ids", "z_mm", "xy_mm", "hit"))
    chosen = incident.groups == 3
    if (not np.array_equal(ids, incident.source_ids[chosen]) or not len(ids)
            or not np.array_equal(z, projection.z_mm) or hit.dtype.kind != "b" or hit.shape != ids.shape
            or up.shape != (len(ids), len(incident.z_mm), 2) or not np.isfinite(up).all()
            or xy.shape != (len(ids), len(z), 2) or np.isinf(xy).any() or not np.isfinite(xy[hit]).all()
            or not np.allclose(up[:, -1], xy[:, 0], rtol=1e-6, atol=1e-8)):
        raise ValueError("Unmatched display paths")
    return (FEMRayPaths(incident.z_mm, up, ids, incident.groups[chosen]),
            FEMRayPaths(z, xy, ids, np.where(hit, 4, 5)))


class PathPreview(QObject):
    """Hold one source and relay basis for a live capture. Send only the latest edit."""
    ready = Signal(object)
    warmed = Signal()
    unavailable = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.worker = None
        self.serial = 0
        self.throttle = QTimer(self, singleShot=True, interval=35)
        self.throttle.timeout.connect(self._send)
        self.close()

    def close(self):
        self.throttle.stop()
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.kill()
            worker.waitForFinished(1000)
            worker.deleteLater()
        self.folder = self.incident = self.projection = self.data = self.request = None
        self.busy = self.active = False
        self.values = {}

    def prepare(self, page, captured):
        bar = page.projector
        gun = getattr(page, "_gun_session", None)
        if (not gun or not gun.isValid() or not bar._basis_session or not bar._basis_session.isValid()
                or not bar.output or not page.projection or ("Projection", "P2") not in captured):
            return
        self.folder = QTemporaryDir()
        if not self.folder.isValid():
            return
        self.incident = page.ray_paths
        self.data, self.projection = page.projection
        self.values = captured.copy()
        self.winding = page.result["illumination"]["current_A"]
        setup = dict(paths=[str(page.total_field_manifest), str(page.trial_directory), str(bar.output),
                            gun.path(), bar._basis_session.path()], sa=bar.sa.currentData())
        self.worker = proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(lambda: self._receive(proc))
        proc.finished.connect(lambda *_: self._finished(proc))
        script = bundled_root() / "tools/nanoprobe_total_field/live_paths.py"
        proc.start(sys.executable, ["-u", str(script), self.folder.path()])
        proc.write((json.dumps(setup)+"\n").encode())

    def _finished(self, proc):
        if proc is self.worker:
            self.active = False
            self.unavailable.emit("Fast display unavailable. Waiting for the full worker.")

    def edit(self, key, value):
        if not self.worker:
            return
        self.values[key] = value
        self.serial += 1
        self.request = self.serial
        if not self.throttle.isActive():
            self.throttle.start()

    def _send(self):
        if not self.active or self.busy or self.request is None:
            return
        up = {k: v for (side, k), v in self.values.items() if side == "Illumination"}
        currents = set_lenses(self.winding, {k: v for k, v in up.items() if k in LENSES})
        currents.update({key: up[label] for key, label in PROBE_TRIMS.items() if label in up})
        amps = dict(self.data["calibration"]["currents_a"])
        amps.update({k: v for (side, k), v in self.values.items() if side == "Projection"})
        message = dict(serial=self.request, currents=currents, amps=amps)
        self.busy = True
        self.request = None
        self.worker.write((json.dumps(message, allow_nan=False)+"\n").encode())

    def _receive(self, proc):
        while self.worker is proc and proc.canReadLine():
            line = bytes(proc.readLine()).decode(errors="replace").strip()
            if line.startswith("PATHS_READY "):
                self.active = True
                self.warmed.emit()
                if line == "PATHS_READY 0":
                    self.unavailable.emit("Projection preview ready. Illumination needs full transport.")
                self._send()
            elif line.startswith(("PATHS ", "NO_PATHS ")):
                self.busy = False
                fields = line.split()
                if fields[:2] == ["NO_PATHS", str(self.serial)]:
                    self.unavailable.emit("Waiting for new matched rays from the full calculation.")
                if fields[:2] == ["PATHS", str(self.serial)]:
                    try:
                        raw = (Path(self.folder.path()) / "rays.npz").read_bytes()
                        up, down = unpack(raw, fields[2], self.incident, self.projection)
                        metadata = dict(geometry=self.data["geometry"], field=self.data["field"],
                                        calibration={k: v for k, v in self.data["calibration"].items()
                                                     if k in ("image_corrector", "physical_objective")},
                                        preview_only=True)
                        self.ready.emit((up, (metadata, down)))
                    except (OSError, IndexError, KeyError, ValueError, EOFError, BadZipFile):
                        self.unavailable.emit("Invalid preview. Waiting for the full worker.")
                self._send()
