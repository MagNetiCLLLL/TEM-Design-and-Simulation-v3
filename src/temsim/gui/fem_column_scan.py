"""AC scan controls belonging only to the live FEM column."""
from __future__ import annotations

from pathlib import Path
import sys
from uuid import uuid4
from zipfile import BadZipFile

from PySide6.QtCore import QProcess, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from temsim.branding import application_cache_root
from temsim.fem.column_scan import raster, read_scan
from temsim.gui.fem_column_observation import READOUT_NAMES
from temsim.gui.input_policy import WheelSafeDoubleSpinBox, WheelSafeSpinBox
from temsim.paths import bundled_root


def _spin(low, high, value, step, decimals=None):
    if decimals is None:
        control = WheelSafeSpinBox()
    else:
        control = WheelSafeDoubleSpinBox()
        control.setDecimals(decimals)
    control.setRange(low, high)
    control.setValue(value)
    control.setSingleStep(step)
    control.setKeyboardTracking(False)
    return control


class ColumnScanPanel(QWidget):
    """A raster changes only AC commands. The receiver and film are read-only here."""

    def __init__(self, observation, parent=None):
        super().__init__(parent)
        self.observation = observation
        self.worker = self.output = self.record = self._bound = None
        box = QVBoxLayout(self)
        box.setContentsMargins(5, 5, 5, 5)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setToolTip("The two AC saddle pairs steer the probe at fixed lens settings. "
                              "Small-field model with vacuum coil fields and first-order transport through "
                              "the active axial FEM field. The specimen stays fixed.")
        box.addWidget(self.title)
        form = QGridLayout()
        box.addLayout(form)
        self.x = _spin(-1., 1., 0., .05, 4)
        self.y = _spin(-1., 1., 0., .05, 4)
        self.nx = _spin(1, 8, 3, 1)
        self.ny = _spin(1, 8, 1, 1)
        self.step = _spin(.0001, 1., .05, .01, 4)
        self.dwell = _spin(.01, 1.e6, 100., 10., 2)
        self.inputs = (self.x, self.y, self.nx, self.ny, self.step, self.dwell)
        labels = ("X (nm)", "Y (nm)", "Columns", "Rows", "Pitch (nm)", "Dwell (µs)")
        for i, (control, label) in enumerate(zip(self.inputs, labels, strict=True)):
            form.addWidget(QLabel(label), i//2, (i % 2)*2)
            form.addWidget(control, i//2, (i % 2)*2+1)
            control.setAccessibleName(label)
            control.valueChanged.connect(self._sync)
        row = QHBoxLayout()
        box.addLayout(row)
        self.run = QPushButton("Scan")
        self.run.setToolTip("Acquire one full frame per point. Use 1 × 1 to sample only the specified centre.")
        self.run.clicked.connect(self._start)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self.cancel)
        self.frame = QPushButton("Frame")
        self.frame.setToolTip("Inspect the selected position's recorded receiver signal.")
        self.frame.clicked.connect(self._frame)
        self.files = QPushButton("Files")
        self.files.clicked.connect(self._open)
        for button in (self.run, self.stop, self.frame, self.files):
            row.addWidget(button)
        self.status = QLabel()
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setToolTip("Detected electrons per dwell. Headers give X and Y in nm. "
                              "Select a point to inspect its measured current and AC drive.")
        self.table.currentCellChanged.connect(self._selected)
        self.table.cellDoubleClicked.connect(self._frame)
        box.addWidget(self.table, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.info)
        observation.changed.connect(self._sync)
        observation.holder_changed.connect(self._sync)
        self._sync()

    def _request(self):
        beam = self.observation.beam
        if not beam:
            return None
        manifest, illumination, projection, receipt = beam
        grid = raster(nx=self.nx.value(), ny=self.ny.value(), step_nm=self.step.value(),
                      x_nm=self.x.value(), y_nm=self.y.value(), dwell_us=self.dwell.value())
        receiver = self.observation.receiver
        if not receipt.get("path_sha256"):
            raise ValueError("The projection has no verified ray data.")
        if receiver in receipt.get("readout_errors", {}):
            raise ValueError(receipt["readout_errors"][receiver])
        return dict(manifest=manifest, illumination=illumination, projection=projection,
                    projection_sha256=receipt["path_sha256"], mode=receipt["calibration"]["mode"],
                    receiver=receiver, specimen=self.observation.specimen, grid=grid)

    def _sync(self):
        message = "Waiting for a calibrated Nanoprobe projection."
        try:
            request = self._request()
        except ValueError as exc:
            request, message = None, str(exc)
        if request != self._bound:
            self.cancel()
            self.output = self.record = None
            self._bound = request
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.info.clear()
            if request:
                size = request["grid"]["nx"] * request["grid"]["ny"]
                self.status.setText(f"{size} exposure(s) · Small-field AC model · One frame per point")
        if request:
            self.title.setText(f"AC scan   ·   {request['mode']}   ·   {READOUT_NAMES[request['receiver']]}")
        else:
            self.title.setText("AC scan")
            self.status.setText(message)
        self._enable()

    def _enable(self):
        idle = self.worker is None
        for widget in self.inputs:
            widget.setEnabled(idle)
        self.run.setEnabled(idle and self._bound is not None)
        self.stop.setEnabled(not idle)
        self.files.setEnabled(self.output is not None)
        self.frame.setEnabled(self.record is not None)

    def cancel(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.kill()
            worker.waitForFinished(3000)
            worker.deleteLater()
            self.status.setText("Scan cancelled.")
            self._enable()

    def _start(self):
        self._sync()
        if self.worker is not None or not self._bound:
            return
        request = self._bound
        grid, specimen = request["grid"], request["specimen"]
        output = application_cache_root("fem_scans")/uuid4().hex
        script = bundled_root()/"tools/nanoprobe_total_field/column_scan.py"
        args = ["-u", str(script), str(output), "--profile", str(request["manifest"]),
                "--specimen", specimen["specimen"]]
        if specimen["seed"] is not None:
            args += ["--thickness-nm", str(specimen["thickness_nm"]), "--seed", str(specimen["seed"])]
        for key in ("projection", "projection_sha256", "illumination", "receiver"):
            args += ["--"+key.replace("_", "-"), str(request[key])]
        for key in ("nx", "ny", "x_nm", "y_nm", "step_nm", "dwell_us"):
            args += ["--"+key.replace("_", "-"), str(grid[key])]
        self.output = self.record = None
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.info.clear()
        self.worker = worker = QProcess(self)
        self._enable()
        self.status.setText("Preparing AC scan…")
        worker.setProcessChannelMode(QProcess.MergedChannels)

        def progress():
            if self.worker is worker:
                for line in bytes(worker.readAllStandardOutput()).decode(errors="replace").splitlines():
                    if line.startswith(("Recording scan point", "Computing the two AC")) or "Error:" in line:
                        self.status.setText(line[-300:])

        def finished(code, status):
            if self.worker is not worker:
                return
            progress()
            self.worker = None
            worker.deleteLater()
            try:
                if code or status != QProcess.NormalExit:
                    raise ValueError(worker.errorString() if status == QProcess.CrashExit else self.status.text())
                if request != self._request():
                    raise ValueError("Projection, receiver or specimen changed")
                self.record = read_scan(output, self.observation.beam[3], specimen, request["receiver"], grid)
                self.output = output
                self._display()
            except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
                self.status.setText(f"Scan unavailable. {exc}")
            self._enable()

        worker.readyReadStandardOutput.connect(progress)
        worker.finished.connect(finished)
        worker.errorOccurred.connect(lambda e: finished(1, QProcess.CrashExit) if e == QProcess.FailedToStart else None)
        worker.start(sys.executable, args)

    def _display(self):
        grid = self.record["grid"]
        self.table.setRowCount(grid["ny"])
        self.table.setColumnCount(grid["nx"])
        self.table.setHorizontalHeaderLabels([f"{v:g}" for v in grid["x"]])
        self.table.setVerticalHeaderLabels([f"{v:g}" for v in grid["y"]])
        for point in self.record["points"]:
            row, column = divmod(point["index"], grid["nx"])
            item = QTableWidgetItem(f"{point['counts']['detected']:,}")
            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(row, column, item)
        self.status.setText("Detected electrons per dwell · X, Y in nm")
        self.table.resizeColumnsToContents()
        self.table.setCurrentCell(0, 0)

    def _selected(self, row, column, *_):
        if self.record is None or row < 0 or column < 0:
            return
        point = self.record["points"][row*self.record["grid"]["nx"]+column]
        x, y = point["shift_nm"]
        amps = ", ".join(f"{a*1.e6:+.4g}" for a in point["current_A"])
        self.info.setText(f"Point {point['index']+1}   ·   ({x:.4f}, {y:.4f}) nm   ·   "
                          f"{point['detected_pA']:.5g} pA<br>AC 1 X/Y, 2 X/Y (µA)   ·   {amps}")

    def _frame(self):
        from temsim.fem.column_receiver import read
        from temsim.fem.ronchigram import digest
        from temsim.gui.fem_column_observation import ColumnObservation

        row, column = self.table.currentRow(), self.table.currentColumn()
        if self.record is None or min(row, column) < 0:
            return
        point = self.record["points"][row*self.record["grid"]["nx"]+column]
        folder = self.output/point["folder"]
        try:
            if digest(folder/"observation.json") != point["observation_sha256"]:
                raise ValueError("The scan exposure changed")
            frame, image = read(folder, self.observation.beam[3], self.record["specimen"],
                                receiver=self.record["detector"], scan_nm=point["shift_nm"])
        except (OSError, TypeError, ValueError, IndexError, KeyError, BadZipFile, EOFError) as exc:
            self.status.setText(f"Frame unavailable. {exc}")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Recorded scan point {point['index']+1}")
        dialog.resize(860, 710)
        # Supply a detached record to the standard viewer. Never replace or
        # rebind the central live exposure when inspecting a raster position.
        snapshot = ColumnObservation(dialog)
        snapshot.record, snapshot.image, snapshot.output = frame, image, folder
        snapshot.beam = self.observation.beam
        snapshot.receiver = self.record["detector"]
        QVBoxLayout(dialog).addWidget(snapshot.make_view(dialog))
        dialog.exec()
        dialog.deleteLater()

    def _open(self):
        if self.output:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.output))))
