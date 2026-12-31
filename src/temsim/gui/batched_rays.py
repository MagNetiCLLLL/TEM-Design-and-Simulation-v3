"""Modeless, high-accuracy editor batch trace with a verified display subset."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QProcess, QProcessEnvironment, QTemporaryDir, QTimer, Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from temsim.gui.calculation_request import resolve_request_step_mm
from temsim.gui.projection_angle_controls import ProjectionAngleControls
from temsim.gui.ray_plane_labels import position_plane_labels
from temsim.gui.single_electron_rays import _plane_name, _ray_plot, add_column_planes
from temsim.gui.transverse_projection import project_transverse_values, projection_axis_name


def batch_request(window, *, commit_pending=True):
    """Commit both toolbar edits before capturing the complete instrument."""
    count = window._particle_ray_count(commit_pending=commit_pending)
    step = window._particle_step_mm(commit_pending=commit_pending)
    context = window._single_electron_context()
    if context["method"] not in ("thin", "coil"):
        raise ValueError("Choose Thin Lens or Ideal Coil for a high-accuracy batch trace.")
    return json.dumps(dict(context=context, count=count, step_mm=step),
                      sort_keys=True, allow_nan=False).encode("utf8")


def read_batch(folder, request):
    """Bind the census to these settings and the plotted coordinates to this census."""
    folder = Path(folder)
    summary = json.loads((folder/"result.json").read_bytes())
    expected = json.loads(request)
    if (summary["request_sha256"] != sha256(request).hexdigest()
            or any(summary[k] != expected["context"][k] for k in ("method", "mode", "illumination"))
            or summary["count"] != expected["count"]):
        raise ValueError("The completed batch belongs to different column settings.")
    counts = [summary[k] for k in ("count", "gun_exits", "specimen")]
    detectors, stops = summary["detectors"], summary["stops"]
    values = [*counts, *detectors.values(), *stops.values()]
    if (any(type(n) is not int or not 0 <= n <= expected["count"] for n in values)
            or not counts[0] >= counts[1] >= counts[2] >= sum(detectors.values())
            or not np.isfinite([summary[k] for k in ("seconds", "step_mm", "specimen_current_pa")]).all()
            or sum(detectors.values())+sum(stops.values()) != counts[0]
            or summary["step_mm"] != resolve_request_step_mm("High accuracy", expected["step_mm"])):
        raise ValueError("Invalid high-accuracy census or integration step.")
    if not all(isinstance(k, str) and np.isfinite(z) for k, z in summary["landmarks"]):
        raise ValueError("Invalid column plane markers.")
    packet = (folder/"paths.npz").read_bytes()
    if sha256(packet).hexdigest() != summary["paths_sha256"]:
        raise ValueError("The recorded trajectories do not match the census.")
    with np.load(BytesIO(packet), allow_pickle=False) as f:
        points, offsets, ids, labels = (f[k] for k in ("points", "offsets", "source_id", "component"))
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or len(ids) > counts[0] or len(np.unique(ids)) != len(ids)
            or labels.shape != ids.shape or labels.dtype.kind != "U"
            or points.shape != (len(points), 3) or not np.isfinite(points).all()
            or offsets.shape != (len(ids)+1,) or offsets.dtype.kind not in "iu"
            or offsets[0] != 0 or offsets[-1] != len(points) or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("Invalid single-source display trajectories.")
    # Every displayed source and stop must occur in the independent full census.
    # The gun can turn electrons back before the first accelerator electrode.
    with (folder/"electrons.npz").open("rb") as stream:
        from hashlib import file_digest
        if file_digest(stream, "sha256").hexdigest() != summary["electrons_sha256"]:
            raise ValueError("The retained electron states do not match the census.")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as rows:
            source, terminals = rows["source_id"], rows["component"]
            if (source.shape != (counts[0],) or terminals.shape != source.shape
                    or len(np.unique(source)) != len(source)
                    or np.count_nonzero(rows["gun_exit"]) != counts[1]
                    or np.isfinite(rows["sample"][:, 0]).sum() != counts[2]):
                raise ValueError("Missing electrons or inconsistent gun or sample arrivals.")
            names, observed = np.unique(terminals, return_counts=True)
            if dict(zip(names, observed)) != {k: v for k, v in {**stops, **detectors}.items() if v}:
                raise ValueError("Terminal counts disagree with the recorded electrons.")
            order = np.argsort(source)
            selected = np.searchsorted(source[order], ids)
            if (np.any(selected >= len(order)) or not np.array_equal(source[order[selected]], ids)
                    or not np.array_equal(terminals[order[selected]], labels)):
                raise ValueError("Displayed sources disagree with their recorded stops.")
    return summary, points, offsets, ids, labels


def _totals(counts):
    return "   ·   ".join(f"{_plane_name(k)} {n:,}" for k, n in sorted(counts.items())) or "None"


class BatchedRaysDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("High-accuracy column rays")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1550, 840)
        self.owner = window
        self.scratch = None
        self.result = None
        self._planes = []
        self._groups = []
        self._request = None
        self._last_line = ""
        self._worker = QProcess(self)
        self._worker.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        if os.name == "posix":
            self._worker.setUnixProcessParameters(QProcess.UnixProcessFlag.CreateNewSession)
        self._worker.started.connect(self._started)
        self._worker.readyReadStandardOutput.connect(self._read_progress)
        self._worker.finished.connect(self._finished)
        self._worker.errorOccurred.connect(self._process_error)
        self._guard = QTimer(self)
        self._guard.setInterval(1000)
        self._guard.timeout.connect(self.check_current)

        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.census = QLabel()
        self.census.setTextFormat(Qt.TextFormat.PlainText)
        self.census.setWordWrap(True)
        self.projection_controls = ProjectionAngleControls()
        self.fit = QPushButton("Fit column")
        self.cancel_button = QPushButton("Cancel trace")
        close = QPushButton("Close")
        controls = QHBoxLayout()
        controls.addWidget(self.projection_controls)
        controls.addWidget(self.fit)
        controls.addStretch()
        controls.addWidget(self.cancel_button)
        controls.addWidget(close)
        self.plot = _ray_plot("batchedColumnRays")
        self.plot.getViewBox().disableAutoRange()
        self.plot.getViewBox().sigResized.connect(self._position_labels)
        self.plot.getViewBox().sigXRangeChanged.connect(self._position_labels)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.census)
        layout.addLayout(controls)
        layout.addWidget(self.plot, 1)
        self.projection_controls.angle_changed.connect(self._project)
        self.fit.clicked.connect(self._fit)
        self.cancel_button.clicked.connect(self.cancel)
        close.clicked.connect(self.close)
        self.fit.setEnabled(False)
        self.projection_controls.setEnabled(False)
        self.cancel_button.setEnabled(False)

    def _identity(self):
        return (self.owner._particle_ray_count(commit_pending=False),
                self.owner._particle_step_mm(commit_pending=False),
                self.owner._single_electron_preview_identity())

    def start(self, folder=None):
        self._request = batch_request(self.owner)
        self._key = self._identity()
        self._guard.start()
        if folder is not None:
            # The GUI verification harness may collect a completed private job.
            self._publish(folder)
            return
        self.scratch = QTemporaryDir()
        if not self.scratch.isValid():
            raise OSError("Could not create the batch working directory.")
        target = Path(self.scratch.path())
        request = target/"request.json"
        request.write_bytes(self._request)
        self.status.setText(f"Tracing {self._key[0]:,} electrons in high-accuracy batches…")
        self.cancel_button.setEnabled(True)
        # Scope device selection to the private batch worker. Explicit CPU
        # settings still take precedence inside the unified transport.
        environment = QProcessEnvironment.systemEnvironment()
        if not environment.contains("TEMSIM_COIL_BATCH_CUDA"):
            environment.insert("TEMSIM_COIL_BATCH_CUDA", "1")
        self._worker.setProcessEnvironment(environment)
        self._worker.start(sys.executable, ["-u", "-m", "temsim.editor_batch_job",
                                            str(request), str(target/"output")])

    def _started(self):
        if self._request is None:
            self._stop_tree()

    def _stop_tree(self):
        # The interpreter launcher and ProcessPoolExecutor both have children.
        # Resolve this live QProcess PID at cancellation, never from a saved job.
        pid = self._worker.processId()
        if not pid or self._worker.state() == QProcess.ProcessState.NotRunning:
            return
        if os.name == "nt":
            taskkill = Path(os.environ["SystemRoot"])/"System32"/"taskkill.exe"
            try:
                subprocess.run([str(taskkill), "/PID", str(pid), "/T", "/F"],
                               creationflags=subprocess.CREATE_NO_WINDOW,
                               capture_output=True, timeout=5, check=True)
                return
            except (OSError, subprocess.SubprocessError):
                if self._worker.waitForFinished(250):
                    return
                self.status.setText("Could not stop all batch processes. Retry cancellation before closing.")
                self.cancel_button.setEnabled(True)
                return
        if os.name == "posix":
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._worker.kill()

    def _read_progress(self):
        text = bytes(self._worker.readAllStandardOutput()).decode("utf8", errors="replace")
        if self._request is not None and text.strip():
            self._last_line = text.strip().splitlines()[-1][-360:]
            self.status.setText(self._last_line)

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.invalidate(self._worker.errorString())

    def _finished(self, code, status):
        self._read_progress()
        self.cancel_button.setEnabled(False)
        if self._request is None:
            return
        if code or status != QProcess.ExitStatus.NormalExit:
            self.invalidate("Batch trace failed. " + (self._last_line or self._worker.errorString()))
            return
        try:
            self._publish(Path(self.scratch.path())/"output")
        except (OSError, BadZipFile, ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError) as exc:
            self.invalidate(f"Unable to verify this batch. {exc}")

    def _publish(self, folder):
        if (self._key != self._identity()
                or self._request != batch_request(self.owner, commit_pending=False)):
            raise ValueError("The column changed during tracing. Run a new batch.")
        data, points, offsets, ids, labels = read_batch(folder, self._request)
        method = "Thin Lens" if data["method"] == "thin" else "Ideal Coil"
        probe = {"nano_probe": "Nanoprobe", "nano_probe_large_angle": "Nanoprobe Large Angle",
                 "micro_probe": "Microprobe"}[data["illumination"]]
        self.status.setText(f"{method}   ·   {probe}   ·   {data['mode'].capitalize()}   ·   "
                            f"High accuracy   ·   {data['step_mm']:g} mm step   ·   "
                            f"{data['batch_count']:,} batches   ·   {data['seconds']:.2f} s")
        self.census.setText(
            f"Emitted {data['count']:,}   ·   Gun exits {data['gun_exits']:,}   ·   "
            f"Specimen {data['specimen']:,} ({data['specimen_current_pa']:.6g} pA)   ·   "
            f"Displayed paths {len(ids):,}   ·   Cyan arrivals   ·   Amber stops\n"
            f"Detector arrivals    {_totals(data['detectors'])}\n"
            f"Other stops    {_totals(data['stops'])}")
        self._planes = add_column_planes(self.plot, data["landmarks"])
        # Keep each physical endpoint. A NaN separator prevents a false
        # connection from a detector or aperture back to the next tip.
        hits = np.isin(labels, list(data["detectors"]))
        for mask, colour in ((~hits, "#d9a55e"), (hits, "#5eead4")):
            rows = np.flatnonzero(mask)
            if len(rows):
                xyz = np.vstack([np.vstack((points[offsets[i]:offsets[i+1]], [np.nan]*3)) for i in rows])
                self._groups.append((self.plot.plot(pen=pg.mkPen(colour, width=1)), xyz))
        self.result = data
        self._end = max([1., *(float(z) for _, z in data["landmarks"]),
                         float(np.max(points[:, 2], initial=0.))])
        self._radius = max(1.e-9, float(np.abs(points[:, :2]).max(initial=0.)))
        self.projection_controls.setEnabled(True)
        self.fit.setEnabled(True)
        self._project(self.projection_controls.angle_deg)
        self._fit()

    def _project(self, angle):
        self.plot.setLabel("left", projection_axis_name(angle), units="mm")
        for curve, xyz in self._groups:
            curve.setData(xyz[:, 2], project_transverse_values(xyz[:, 0], xyz[:, 1], angle), connect="finite")

    def _fit(self):
        self.plot.setRange(xRange=(0., self._end), yRange=(-self._radius, self._radius), padding=.06)

    def _position_labels(self):
        entries = ((line.label, line.value(), line.priority) for line in self._planes)
        position_plane_labels(self.plot.getViewBox(), entries)

    def check_current(self):
        if self._request is None:
            return
        try:
            if self._key == self._identity():
                return
        except (KeyError, ValueError, TypeError, RuntimeError, OSError):
            pass
        self.invalidate("The column changed. Run a new batch.")

    def invalidate(self, message):
        self._guard.stop()
        self._request = self.result = None
        self._groups.clear()
        self._planes.clear()
        self.plot.clear()
        self.cancel_button.setEnabled(False)
        self.projection_controls.setEnabled(False)
        self.fit.setEnabled(False)
        self.status.setText(message)
        self.census.clear()
        self._stop_tree()

    def cancel(self):
        if self._worker.state() != QProcess.ProcessState.NotRunning:
            self.invalidate("Batch trace cancelled.")

    def shutdown(self):
        self._guard.stop()
        self.cancel()
        if self._worker.state() != QProcess.ProcessState.NotRunning:
            if not self._worker.waitForFinished(2500):
                return False
        self.scratch = None
        return True

    def reject(self):
        if self.shutdown():
            super().reject()

    def closeEvent(self, event):
        if self.shutdown():
            super().closeEvent(event)
        else:
            event.ignore()
