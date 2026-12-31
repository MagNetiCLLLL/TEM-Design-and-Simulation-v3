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
from temsim.fem.live_buffer import LiveBuffer
from temsim.fem.normal_default import PROBE_TRIMS
from temsim.fem.ray_paths import FEMRayPaths
from temsim.paths import bundled_root


def unpack(payload, digest, incident, projection):
    """A display packet has no specimen census, calibration or detector signal."""
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Corrupt display packet")
    with np.load(BytesIO(payload), allow_pickle=False) as file:
        up, ids, z, xy, hit = (file[k] for k in ("upstream", "source_ids", "z_mm", "xy_mm", "hit"))
        pending = file["pending"] if "pending" in file else None
    return _checked(incident, projection, up, ids, z, xy, hit, pending)


def _checked(incident, projection, up, ids, z, xy, hit, pending=None):
    chosen = incident.groups == 3
    if (not np.array_equal(ids, incident.source_ids[chosen]) or not len(ids)
            or not np.array_equal(z, projection.z_mm) or hit.dtype.kind != "b" or hit.shape != ids.shape
            or up.shape != (len(ids), len(incident.z_mm), 2) or xy.shape != (len(ids), len(z), 2)
            or np.isinf(xy).any() or not np.isfinite(xy[hit]).all()):
        raise ValueError("Unmatched display paths")
    before, after = incident.groups[chosen], np.where(hit, 4, 5)
    survived = np.isfinite(up[:, -1, 0])
    if not np.isfinite(up).all():
        # An intercepted electron ends before the specimen. Accept only a
        # contiguous measured prefix with paired NaNs and no downstream ray.
        lost = ~survived
        missing = np.isnan(up[..., 0])
        if (np.isinf(up).any() or missing[:, 0].any() or not np.array_equal(missing, np.isnan(up[..., 1]))
                or np.any(missing[:, :-1] & ~missing[:, 1:]) or hit[lost].any()
                or not np.isnan(xy[lost]).all()):
            raise ValueError("Unmatched display paths")
        before[lost] = after[lost] = 6
    if pending is not None:
        if pending.dtype.kind != "b" or pending.shape != ids.shape or np.any(pending & survived):
            raise ValueError("Invalid off-axis preview mask")
        before[pending] = after[pending] = 7
    if not np.allclose(up[survived, -1], xy[survived, 0], rtol=1e-6, atol=1e-8):
        raise ValueError("Unmatched display paths")
    return FEMRayPaths(incident.z_mm, up, ids, before), FEMRayPaths(z, xy, ids, after)


def _paint_priority(raise_priority):
    """Briefly favor Qt on a saturated Windows desktop. Never alter other processes."""
    if sys.platform != "win32":
        return False
    import ctypes

    try:
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        thread = ctypes.c_void_p(kernel.GetCurrentThread())
        # Change only a normal thread, and restore only our own setting.
        expected, target = (0, 1) if raise_priority else (1, 0)
        if kernel.GetThreadPriority(thread) == expected:
            return bool(kernel.SetThreadPriority(thread, target))
    except (AttributeError, OSError):
        pass
    return False


class PathPreview(QObject):
    """Hold one source and relay basis for a live capture. Send only the latest edit."""
    ready = Signal(object)
    tracking = Signal(object, object)
    warmed = Signal()
    fitted = Signal(int)
    unavailable = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.worker = None
        self.serial = 0
        self.buffer = None
        self.dispatch = QTimer(self, singleShot=True, interval=0)
        self.dispatch.timeout.connect(self._send)
        self.resume = QTimer(self, singleShot=True, interval=750)
        self.resume.timeout.connect(self._prepare_responses)
        self.paint_window = QTimer(self, singleShot=True, interval=400)
        self.paint_window.timeout.connect(self._restore_priority)
        self._raised = False
        self.close()

    def _restore_priority(self):
        self.paint_window.stop()
        if self._raised:
            _paint_priority(False)
            self._raised = False

    def close(self):
        self._restore_priority()
        self.resume.stop()
        self.dispatch.stop()
        self.display = None
        self.field_trace = False
        self.warming = False
        self.warm_drives = ()
        self.prepared_count = 0
        self.checked = set()
        self.fits = set()
        self.estimated = False
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.kill()
            worker.waitForFinished(1000)
            worker.deleteLater()
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None
        self.folder = self.incident = self.projection = self.data = self.request = None
        self.busy = self.active = self.priming = False
        self.values = {}
        self.sent = None

    def adopt(self, page, captured):
        """Check the speculative preparation against the final accepted population."""
        if (not self.priming or not self.worker or self.worker.state() == QProcess.NotRunning
                or self.incident is not page.ray_paths or not page.projection
                or ("Projection", "P2") not in captured):
            return False
        from temsim.fem.projection_state import freeze_projection
        data, paths = page.projection
        if (self.context != (page.total_field_manifest, page.trial_directory, page.projector._controls())
                or freeze_projection(data) != freeze_projection(self.data)
                or self.data["incident_landings_sha256"] != data.get("incident_landings_sha256")
                or any(not np.array_equal(getattr(paths, key), getattr(self.projection, key), equal_nan=True)
                       for key in ("z_mm", "xy_mm", "source_ids", "groups"))):
            return False
        self.data, self.projection = data, paths
        self.values = captured.copy()
        self.priming = False
        return True

    def prepare(self, page, captured, *, initial=None):
        bar = page.projector
        gun = getattr(page, "_gun_session", None)
        if (not gun or not gun.isValid() or not bar._basis_session or not bar._basis_session.isValid()
                or not page.trial_directory or not page.ray_paths
                or (initial is None and (not bar.output or not page.projection or ("Projection", "P2") not in captured))):
            return
        self.folder = QTemporaryDir()
        if not self.folder.isValid():
            return
        self.incident = page.ray_paths
        self.data, self.projection = initial or page.projection
        self.values = captured.copy()
        self.winding = page.result["illumination"]["current_A"]
        output = bar.output
        if initial is not None:
            # No detector census exists yet. Store only the matched reference
            # paths in a private worker folder, never in the result library.
            self.context = page.total_field_manifest, page.trial_directory, bar._controls()
            output = Path(self.folder.path())
            (output / "projection.json").write_text(json.dumps(self.data, allow_nan=False), encoding="utf8")
            paths = self.projection
            np.savez(output / "paths.npz", z_mm=paths.z_mm, xy_mm=paths.xy_mm,
                     source_ids=paths.source_ids, hit=paths.groups == 4)
            self.priming = True
        setup = dict(paths=[str(page.total_field_manifest), str(page.trial_directory), str(output),
                            gun.path(), bar._basis_session.path()], sa=bar.sa.currentData(),
                     prime=initial is not None)
        # Keep the full reference for adoption and verification. Only the
        # same sixteen rays that would be drawn are needed on every edit.
        count = len(self.projection.source_ids)
        if count > 16 and np.all(self.projection.groups == 4):
            rows = np.linspace(0, count-1, 16, dtype=int)
            indices = np.flatnonzero(self.incident.groups == 3)
            if np.array_equal(self.incident.source_ids[indices], self.projection.source_ids):
                ii = indices[rows]
                self.display = FEMRayPaths(self.incident.z_mm, self.incident.xy_mm[ii],
                                           self.incident.source_ids[ii], self.incident.groups[ii])
                setup["display_rows"] = rows.tolist()
                count = len(rows)
        if self.incident.xy_mm.dtype == np.float32 and self.projection.xy_mm.dtype == np.float64:
            try:
                self.buffer = LiveBuffer(Path(self.folder.path()), count,
                                         len(self.incident.z_mm), len(self.projection.z_mm), create=True)
                setup["mapped"] = True
            except (OSError, ValueError):
                pass  # The checked NPZ exchange also supports other display layouts.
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

    def prepare_drives(self, rows):
        """A capture can use a subset of the preflight ranges. Never refit a checked drive."""
        priority = ("C1", "C2", "ADL", "HPOL Y")
        self.warm_drives = tuple(sorted((key[1] for key in rows),
                                        key=lambda k: priority.index(k) if k in priority else len(priority)))
        self.prepared_count = len(self.fits.intersection(self.warm_drives))
        self._prepare_responses()

    def _prepare_responses(self):
        if not self.active or self.warming or not self.warm_drives or not self.worker:
            return
        if self.checked.issuperset(self.warm_drives):
            self.warm_drives = ()
            self.fitted.emit(self.prepared_count)
            return
        if self.busy or self.request is not None:
            self.resume.start()
            return
        self.warming = True
        self.requested_drives = self.warm_drives
        message = dict(prepare=self.requested_drives, serial=self.serial)
        self.worker.write((json.dumps(message)+"\n").encode())

    def _interrupt(self):
        try:
            (Path(self.folder.path()) / "released").write_text(str(self.serial), encoding="ascii")
        except OSError:
            pass

    def edit(self, key, value, *, dragging=False):
        if not self.worker:
            return
        if dragging and self.active and sys.platform == "win32":
            if not self.paint_window.isActive():
                self._raised = _paint_priority(True)
            if self.paint_window.remainingTime() < 250:
                self.paint_window.start()
        self.values[key] = value
        self.serial += 1
        self.request = self.serial
        if self.warming and not self.busy:
            self._interrupt()
        if self.resume.isActive():
            self.resume.start()
        # Several sliders can change in one event. Send one consistent
        # snapshot before starting the next frame, never a partial vector.
        if dragging:
            self.dispatch.start()
        else:
            self._send()

    def release(self):
        """Submit the final slider position even when a drag packet is in flight."""
        self.dispatch.stop()
        if not self.active or self.request is None:
            return
        if not self.busy:
            self._send()
            return
        # The worker is serial. Once this command is sent, _receive ignores
        # every older serial before reading either shared buffer or file.
        # The marker only saves work. A failed write still gives the right frame.
        self._interrupt()
        self.busy = False
        self._send()

    def _send(self):
        if not self.active or self.busy or self.request is None:
            return
        up = {k: v for (side, k), v in self.values.items() if side == "Illumination"}
        currents = set_lenses(self.winding, {k: v for k, v in up.items() if k in LENSES})
        currents.update({key: up[label] for key, label in PROBE_TRIMS.items() if label in up})
        amps = dict(self.data["calibration"]["currents_a"])
        amps.update({k: v for (side, k), v in self.values.items() if side == "Projection"})
        if "OL" in up:
            amps["OL"] = up["OL"]
        message = dict(serial=self.request, currents=currents, amps=amps)
        self.busy = True
        self.sent = (self.request, self.values.copy())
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
                self._prepare_responses()
            elif line.startswith("RESPONSE "):
                self.warming = False
                _, complete, names = line.split(" ", 2)
                self.fits = set(json.loads(names))
                self.prepared_count = len(self.fits.intersection(self.warm_drives))
                if complete == "1":
                    self.checked.update(self.requested_drives)
                    self._prepare_responses()
                elif self.warm_drives:
                    self.resume.start()
            elif line.startswith(("PATHS ", "NO_PATHS ")):
                fields = line.split()
                if not self.sent or fields[1:2] != [str(self.sent[0])]:
                    continue
                serial, values = self.sent
                self.sent = None
                self.busy = False
                if fields[:2] == ["NO_PATHS", str(self.serial)]:
                    self.unavailable.emit("Waiting for new matched rays from the full calculation.")
                if fields[0] == "PATHS":
                    try:
                        reference = self.display if self.display is not None else self.incident
                        if self.buffer is not None and fields[3:4] == ["mapped"]:
                            up, down = _checked(reference, self.projection, *self.buffer.read(fields[2]))
                        else:
                            raw = (Path(self.folder.path()) / "rays.npz").read_bytes()
                            up, down = unpack(raw, fields[2], reference, self.projection)
                        self.estimated = fields[-1] == "estimate"
                        self.field_trace = fields[-1] == "fields"
                        metadata = dict(geometry=self.data["geometry"], field=self.data["field"],
                                        calibration={k: v for k, v in self.data["calibration"].items()
                                                     if k in ("image_corrector", "physical_objective")},
                                        preview_only=True, compact=self.display is not None)
                        packet = up, (metadata, down)
                        if serial == self.serial:
                            self.ready.emit(packet)
                        elif self.request is not None:
                            # The packet is immutable. Start the latest trace
                            # before Qt paints the intermediate frame.
                            self._send()
                            self.tracking.emit(packet, values)
                            continue
                    except (OSError, IndexError, KeyError, ValueError, EOFError, BadZipFile):
                        self.unavailable.emit("Invalid preview. Waiting for the full worker.")
                self._send()
