"""Run and review one independent gun-to-EELS Si [110] FEM experiment."""

from __future__ import annotations

from pathlib import Path
import sys
from uuid import uuid4
from zipfile import BadZipFile

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from temsim.branding import application_cache_root
from temsim.fem.eels_mesh import FIXED_METADATA, fixed_column, is_fixed
from temsim.gui.eels_column_views import ColumnRays, ColumnSpectrum, SpectrometerField
from temsim.gui.fem_eels import _text
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox
from temsim.paths import bundled_root


# Survey limits approximate the detector half-width in eV. Guard gaps are in µm.
_ZERO_LOSS_SURVEYS = {1600.0: (9.0, 160), 4800.0: (3.05, 50), 12000.0: (1.1, 22)}


def column_button(parent):
    button = QPushButton("Si [110] EELS…", parent)
    button.setObjectName("eelsFEMColumn")
    button.setToolTip(
        "Trace an independent FEM exposure from the gun through Si [110] "
        "and the projector to the 3D EELS spectrometer."
    )

    def open_dialog():
        dialog = EELSColumnDialog(parent)
        dialog.exec()
        dialog.deleteLater()

    button.clicked.connect(open_dialog)
    return button


def _load(folder):
    from temsim.fem.eels_joint import load_result

    return load_result(folder)


def _mesh_summary(field):
    keys = ("transverse_nodes", "observation_planes", "subdivisions")
    if all(field.get(key) is not None for key in keys):
        return f"{field['transverse_nodes']} × {field['observation_planes']}  ·  {field['subdivisions']}/span"
    return f"{field['elements']:,} elements"


def _energy(label, lo, value):
    box = WheelSafeDoubleSpinBox()
    box.setAccessibleName(label)
    box.setDecimals(3)
    box.setSuffix(" eV")
    box.setRange(lo, 200.0)
    box.setValue(value)
    box.setSingleStep(0.25)
    box.setKeyboardTracking(False)
    return box


def _blade_trim(side):
    box = WheelSafeDoubleSpinBox()
    box.setAccessibleName(f"{side} blade trim")
    box.setToolTip(f"{side} blade displacement along the physical x axis from its nominal position.")
    box.setDecimals(2)
    box.setSuffix(" µm")
    box.setRange(-1.0, 1.0)
    box.setSingleStep(0.01)
    box.setKeyboardTracking(False)
    return box


class _Flow(QWidget):
    """Integer transport populations. Read noise is deliberately excluded."""

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(4)
        self.values = []
        for name in (
            "Gun emission",
            "Gun exit",
            "Through C2",
            "Si [110]",
            "Projector exit",
            "Through EA",
            "Through slit",
            "EELS hits",
        ):
            if self.values:
                arrow = QLabel("→")
                arrow.setStyleSheet("color: #7890af; font-size: 16px;")
                row.addWidget(arrow)
            block = QVBoxLayout()
            block.setSpacing(1)
            label, value = QLabel(name), QLabel()
            label.setAlignment(Qt.AlignCenter)
            value.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("color: #acc2dc;")
            colour = "#67e8f9" if name == "EELS hits" else "#e1ecff"
            value.setStyleSheet(f"font-size: 18px; font-weight: 600; color: {colour};")
            block.addWidget(label)
            block.addWidget(value)
            row.addLayout(block, 1)
            self.values.append(value)

    def display(self, report, arrays):
        column = report["column"]
        counts = [
            column[key] for key in ("emitted", "gun_exit", "C2_transmitted", "sample", "passed_projector")
        ]
        counts += [report["entered"], report["passed_slit"], report["detected"]]
        if (
            counts[4] != report["emitted"]
            or not counts[0]
            or any(n < 0 or int(n) != n for n in counts)
            or any(a < b for a, b in zip(counts, counts[1:]))
        ):
            raise ValueError("Population counts are inconsistent from gun to detector")
        currents = [
            column.get(key + "_pA")
            for key in ("emitted", "gun_exit", "C2_transmitted", "sample", "passed_projector")
        ]
        currents.extend([None, None, None])
        if "current_uA" in arrays:
            currents[-1] = 1.0e6 * arrays["current_uA"][arrays["pixel"] >= 0].sum()
        for value, n, current in zip(self.values, counts, currents):
            value.setText(f"{n:,}")
            tip = f"{n / counts[0]:.4%} of the simulated launches, unweighted"
            if current is not None:
                tip += f"\nWeighted current {current:,.6g} pA"
            value.setToolTip(tip)
        return currents[-1]


class EELSColumnDialog(QDialog):
    """Archived measurements are opened explicitly and never populate a new run."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Si [110] EELS · Full column and 3D spectrometer")
        self.resize(1420, 850)
        self.destination = self.output = self.column = self.field = None
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(bundled_root()))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)

        layout = QVBoxLayout(self)
        layout.setSpacing(7)
        header = QHBoxLayout()
        title = QLabel("Si [110]   /   EELS")
        title.setStyleSheet("font-size: 19px; font-weight: 600;")
        header.addWidget(title)
        subtitle = _text("    Gun to detector     ·     3D magnetic FEM")
        subtitle.setStyleSheet("color: #b1cae6; font-size: 13px;")
        header.addWidget(subtitle, 1)
        self.mesh = _text()
        self.mesh.setAccessibleName("3D mesh and axial subdivisions")
        self.mesh.setAlignment(Qt.AlignCenter)
        self.mesh.setStyleSheet("color: #b1cae6;")
        header.addWidget(self.mesh, 1)

        def action(text, slot, row=header):
            button = QPushButton(text)
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            row.addWidget(button)
            return button

        self.emitted = WheelSafeComboBox()
        self.emitted.setAccessibleName("Gun emission")
        self.emitted.setToolTip(
            "Number of electrons launched from the gun. Larger samples take longer to trace.\n"
            "Only electrons reaching the active detector strip contribute to the spectrum."
        )
        for count in (100_000, 200_000, 400_000, 524_288):
            self.emitted.addItem(f"{count:,} electrons", count)
        self.emitted.currentIndexChanged.connect(self._clear)
        header.addWidget(self.emitted)
        self.run = action("Run from gun", self.start)
        self.run.setProperty("calculationAction", True)
        self.cancel = action("Cancel", self.cancel_run)
        self.browse = action("Open run…", self._browse)
        self.folder = action(
            "Open folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))
        )
        action("Close", self.reject)
        layout.addLayout(header)
        self.controls = QWidget()
        layout.addWidget(self.controls)
        settings = QVBoxLayout(self.controls)
        settings.setContentsMargins(0, 0, 0, 0)
        inputs = QHBoxLayout()
        settings.addLayout(inputs)
        self.slit = QCheckBox("Select band")
        self.slit.setToolTip(
            "Set an energy window and adjust the two blades independently.\n"
            "The detector energy range still depends on the chosen dispersion."
        )
        self.centre = _energy("Slit centre", 0.0, 0.0)
        self.width = _energy("Slit width", 0.05, 1.0)
        for widget in (self.slit, QLabel("Centre"), self.centre, QLabel("Width"), self.width):
            inputs.addWidget(widget)
        self.dispersion = WheelSafeComboBox()
        self.dispersion.setAccessibleName("Target detector dispersion")
        for value in (240.0, 65.0, 480.0, *_ZERO_LOSS_SURVEYS):
            self.dispersion.addItem(f"{value:g} µm/eV", value)
        self.paired_indices = {}
        for value in (480.0, 1600.0):
            self.paired_indices[value] = self.dispersion.count()
            self.dispersion.addItem(f"{value:g} µm/eV · fixed", value)
        zero_loss_hint = "".join(
            f"{value:g} µm/eV for zero loss, about ±{limit:g} eV ({gap} µm guard).\n"
            for value, (limit, gap) in _ZERO_LOSS_SURVEYS.items()
        )
        self.dispersion.setToolTip(
            "65 µm/eV for a wide spectrum, 240 for the overview.\n"
            "480 µm/eV for the Si low-loss survey (400 µm guard).\n"
            f"{zero_loss_hint}"
            "Fixed profiles use currents fitted on two meshes. All new traces use the same locked mesh."
        )
        inputs.addWidget(QLabel("Target dispersion"))
        inputs.addWidget(self.dispersion)
        self.dispersion.currentIndexChanged.connect(self._clear)
        self.slit.toggled.connect(self._clear)
        self.centre.valueChanged.connect(self._clear)
        self.width.valueChanged.connect(self._clear)
        inputs.addStretch()
        self.column_button = action("Reuse column…", self._column, inputs)
        self.field_button = action("Reuse 3D field…", self._field, inputs)
        self.reset = action("Clear reuse", lambda: self.set_inputs(), inputs)
        self.blades = QWidget()
        settings.addWidget(self.blades)
        trims = QHBoxLayout(self.blades)
        trims.setContentsMargins(0, 0, 0, 0)
        self.left_trim = _blade_trim("Left")
        self.right_trim = _blade_trim("Right")
        for side, box in (("Left", self.left_trim), ("Right", self.right_trim)):
            trims.addWidget(QLabel(f"{side} blade trim"))
            trims.addWidget(box)
            box.valueChanged.connect(self._clear)
        self.trim_reset = action("Reset trims", self._reset_trims, trims)
        hint = _text("Positive trim moves a blade toward +x. Higher losses disperse toward −x.")
        hint.setStyleSheet("color: #b1cae6;")
        trims.addWidget(hint, 1)
        self.status = _text()
        layout.addWidget(self.status)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.intro = _text()
        self.intro.setAlignment(Qt.AlignCenter)
        self.intro.setStyleSheet("background: #080e1b; color: #b1c7e3; font-size: 15px;")
        self.pages.addWidget(self.intro)
        self.data = QWidget()
        self.pages.addWidget(self.data)
        body = QVBoxLayout(self.data)
        body.setContentsMargins(0, 0, 0, 0)
        self.flow = _Flow()
        body.addWidget(self.flow)
        self.tabs = QTabWidget()
        body.addWidget(self.tabs, 1)
        self.rays = ColumnRays()
        self.spectrum = ColumnSpectrum()
        self.field_view = SpectrometerField()
        self.tabs.addTab(self.rays, "Full ray diagram")
        self.tabs.addTab(self.spectrum, "EELS spectrum")
        self.tabs.addTab(self.field_view, "3D FEM field")
        self.metrics = _text()
        self.metrics.setStyleSheet("color: #b1cae6;")
        body.addWidget(self.metrics)
        self._busy(False)
        self.set_inputs()

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Open a completed Si [110] EELS run", str(application_cache_root("fem_eels_joint"))
        )
        if folder:
            self.open_result(folder)

    def _column(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a completed column directory")
        if folder:
            self.set_inputs(folder, self.field)

    def _field(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a solved 3D field", "", "NumPy archives (*.npz)")
        if path:
            self.set_inputs(self.column, path)

    def set_inputs(self, column=None, field=None):
        if self.destination is not None:
            raise RuntimeError("A trace is active")
        self.column = Path(column).absolute() if column is not None else None
        self.field = Path(field).absolute() if field is not None else None
        for button, file, name in (
            (self.column_button, self.column, "column"),
            (self.field_button, self.field, "3D field"),
        ):
            button.setText(f"Change {name}…" if file else f"Reuse {name}…")
            button.setToolTip(str(file) if file else f"Use an explicitly selected {name} in the next run")
        self.field_button.setToolTip(
            self.field_button.toolTip() + "\nOnly fields solved on the fixed 3D mesh can be reused."
        )
        self.column_button.setToolTip(
            self.column_button.toolTip() + "\nThe selected column supplies the launch count. "
            "Clear reuse to choose a new count."
        )
        self.reset.setEnabled(bool(self.column or self.field))
        self.emitted.setVisible(self.column is None)
        self.emitted.setEnabled(self.column is None)
        self.run.setText("Trace from entrance" if self.column else "Run from gun")
        self._clear()

    def _paired(self):
        return self.dispersion.currentIndex() in self.paired_indices.values()

    def _reset_trims(self):
        self.left_trim.setValue(0.0)
        self.right_trim.setValue(0.0)

    def _trims(self):
        if not self.slit.isChecked():
            return (0.0, 0.0)
        return self.left_trim.value(), self.right_trim.value()

    def arguments(self):
        args = []
        if self.column is None and self.emitted.currentData() != 100_000:
            args.extend(["--emitted", str(self.emitted.currentData())])
        if self.dispersion.currentData() != 240.0:
            args.extend(["--dispersion", str(self.dispersion.currentData())])
        if self._paired():
            args.append("--paired")
        if self.slit.isChecked():
            args.extend(["--slit-ev", str(self.width.value()), "--centre-ev", str(self.centre.value())])
            left, right = self._trims()
            if left or right:
                args.extend(["--blade-trim-um", str(left), str(right)])
        for flag, source in (("--column", self.column), ("--field", self.field)):
            if source is not None:
                args.extend((flag, str(source)))
        return args

    def _clear(self):
        self.pages.setCurrentWidget(self.intro)
        self.output = None
        self.mesh.setText("Fixed mesh  " + _mesh_summary(FIXED_METADATA))
        self.mesh.setToolTip(
            "EELS transverse nodes × observation planes and axial subdivisions per span.\n"
            "New runs also check the installed gun, condenser, projector and image-corrector meshes."
        )
        self.folder.setEnabled(False)
        self.centre.setEnabled(self.slit.isChecked())
        self.width.setEnabled(self.slit.isChecked())
        self.blades.setVisible(self.slit.isChecked())
        self.blades.setEnabled(self.slit.isChecked())
        self.trim_reset.setEnabled(any(self._trims()))
        self.status.setStyleSheet("color: #acc2dc;")
        self.status.setToolTip("")
        self.status.setText(
            "   ·   ".join(
                (
                    f"Column: {self.column}" if self.column else f"New gun trace · {self.emitted.currentText()}",
                    f"Field: {self.field}" if self.field else "New spectrometer solve",
                )
            )
        )
        guide = ""
        if self.dispersion.currentData() in _ZERO_LOSS_SURVEYS:
            limit, gap = _ZERO_LOSS_SURVEYS[self.dispersion.currentData()]
            guide = f"Zero-loss detail spans about ±{limit:g} eV. Use 480 µm/eV for the Si 12–22 eV region.\n"
            if not self.slit.isChecked():
                guide += f"Survey mode uses a {gap} µm guard gap.\n"
        elif self.dispersion.currentData() == 480.0 and not self.slit.isChecked():
            guide = "The Si low-loss survey uses a 400 µm guard gap.\n"
        if self._paired():
            guide += "The fixed currents were fitted on two meshes. This trace uses the locked 3D mesh.\n"
        self.intro.setText(
            f"Run a Si [110] exposure or open a completed run.\n\n{guide}"
            "The detector spectrum is measured from active-strip arrivals.\n"
            "Point spread and electronic noise are applied to a separate readout."
        )

    def open_result(self, directory, *, fresh=False):
        if self.destination is not None:
            raise RuntimeError("A trace is active")
        self._clear()
        try:
            directory = Path(directory)
            report, arrays = _load(directory)
            slit = report["slit_ev"]
            left, right = report.get("blade_trim_um") or (0.0, 0.0)
            field = report["field"]
            if fresh:
                if not is_fixed(field):
                    raise ValueError("The returned field does not match the fixed 3D mesh and subdivisions.")
                if not fixed_column(report["column"]):
                    raise ValueError(
                        "The returned column does not match the fixed illumination and projector meshes."
                    )
                width = self.width.value() if self.slit.isChecked() else None
                guard = None
                if width is None:
                    target = self.dispersion.currentData()
                    if target in _ZERO_LOSS_SURVEYS:
                        guard = _ZERO_LOSS_SURVEYS[target][1] / 1000
                    elif target == 480:
                        guard = 0.4
                if (
                    slit != width
                    or report.get("guard_gap_mm") != guard
                    or (left, right) != self._trims()
                    or (width is not None and report["centre_ev"] != self.centre.value())
                    or report.get("target_um_ev", 240.0) != self.dispersion.currentData()
                    or report.get("paired", False) != self._paired()
                    or (self.column is None and report["column"]["emitted"] != self.emitted.currentData())
                ):
                    raise ValueError("The result does not match the submitted exposure")
            current = self.flow.display(report, arrays)
            self.rays.display(report, arrays)
            self.spectrum.display(report, arrays)
            self.field_view.display(report, arrays)
            sensor = report["sensor"]
            sensor_note = "Slit retracted"
            if report.get("guard_gap_mm") is not None:
                sensor_note = f"Survey guard {report['slit_gap_um']:.5g} µm"
            if slit is not None:
                sensor_note = (
                    f"Slit {slit:g} eV at {report['centre_ev']:g} eV   ·   Gap {report['slit_gap_um']:.5g} µm"
                )
                if left or right:
                    sensor_note += f"   ·   Blade trims L {left:+.2f} µm / R {right:+.2f} µm"
                selection = sensor.get("selection") or {}
                for key, name in (("purity", "Kinetic-energy purity"), ("transmission", "Transmission")):
                    if selection.get(key) is not None:
                        sensor_note += f"   ·   {name} {selection[key]:.3%}"
            text = f"{field['elements']:,} elements   ·   {report['ev_per_pixel']:.5g} eV / channel"
            if current is not None:
                text += f"   ·   Weighted detector current {current:,.5g} pA"
            measurements = report.get("measurement", {})
            if "inelastic_hits" in measurements:
                text += f"   ·   {measurements['inelastic_hits']:,} inelastic arrivals"
            self.metrics.setText(text + "   ·   " + sensor_note)
            if not fresh:
                self.set_inputs()
                with QSignalBlocker(self.slit), QSignalBlocker(self.width), QSignalBlocker(self.centre):
                    self.slit.setChecked(slit is not None)
                    if slit is not None:
                        self.centre.setValue(report["centre_ev"])
                        self.width.setValue(slit)
                with QSignalBlocker(self.left_trim), QSignalBlocker(self.right_trim):
                    self.left_trim.setValue(left)
                    self.right_trim.setValue(right)
                with QSignalBlocker(self.emitted), QSignalBlocker(self.dispersion):
                    count_index = self.emitted.findData(report["column"]["emitted"])
                    self.emitted.setCurrentIndex(max(count_index, 0))
                    target = report.get("target_um_ev", 240.0)
                    index = (
                        self.paired_indices[target]
                        if report.get("paired")
                        else self.dispersion.findData(target)
                    )
                    self.dispersion.setCurrentIndex(index)
                self._clear()
                if not is_fixed(field):
                    self.mesh.setText("Reference mesh  " + _mesh_summary(field))
                    self.mesh.setToolTip("Historical result. New traces use the fixed 3D mesh.")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            ArithmeticError,
            RuntimeError,
            BadZipFile,
        ) as exc:
            self._failed(str(exc))
            return False
        self.status.setStyleSheet("color: #67e8f9;")
        mode = "Completed trace" if fresh else "Opened reference"
        reused = []
        if fixed_column(report["column"]):
            reused.append("Fixed column mesh")
        elif is_fixed(field):
            reused.append("Historical column")
        if report.get("standard_focus"):
            reused.append("Standard blade focus control")
        if report.get("paired"):
            reused.append("Fixed currents · two-mesh fit")
        if fresh and self.column:
            reused.append("column reused")
        if fresh and self.field:
            reused.append("field reused")
        if sensor.get("uncalibrated_hits"):
            reused.append(f"{sensor['uncalibrated_hits']:,} hits outside the calibration interval")
            self.status.setStyleSheet("color: #ffbd65;")
        if report.get("events", {}).get("field_domain"):
            reused.append(f"{report['events']['field_domain']:,} rays left the field domain")
            self.status.setStyleSheet("color: #ffbd65;")
        self.status.setText("   ·   ".join([mode, directory.name, *reused]))
        self.status.setToolTip(str(directory))
        self.pages.setCurrentWidget(self.data)
        self.output = directory
        self.folder.setEnabled(True)
        return True

    def _busy(self, active):
        self.controls.setEnabled(not active)
        self.emitted.setEnabled(not active and self.column is None)
        self.browse.setEnabled(not active)
        self.run.setEnabled(not active)
        self.cancel.setEnabled(active)

    def start(self):
        if self.destination is not None or self.process.state() != QProcess.NotRunning:
            return
        self._clear()
        self._busy(True)
        self.destination = application_cache_root("fem_eels_joint") / uuid4().hex
        self._log = ""
        source = "reused column" if self.column else f"{self.emitted.currentText()} from gun"
        self.status.setText(f"Starting Si [110] EELS acquisition   ·   {source}")
        self.intro.setText("Preparing the column and spectrometer…")
        self.process.start(
            sys.executable,
            ["-u", "-m", "tools.nanoprobe_total_field.eels_joint", str(self.destination), *self.arguments()],
        )

    def _read(self):
        self._log = (self._log + bytes(self.process.readAllStandardOutput()).decode(errors="replace"))[-8000:]
        if self.destination is not None and self._log.strip():
            self.intro.setText(self._log.strip().splitlines()[-1][-400:])

    def _failed(self, detail):
        self.status.setStyleSheet("color: #ffbd65;")
        self.status.setText("No spectrum displayed.")
        self.intro.setText(detail)

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._finished(1, QProcess.CrashExit)

    def _finished(self, code, status):
        if self.destination is None:
            return
        self._read()
        output, self.destination = self.destination, None
        self._busy(False)
        if code or status != QProcess.NormalExit:
            self._failed(self._log.strip()[-1600:] or self.process.errorString())
            return
        self.open_result(output, fresh=True)

    def cancel_run(self):
        if self.destination is None:
            return
        if self.process.state() != QProcess.NotRunning:
            import psutil

            pid = self.process.processId()
            try:
                children = psutil.Process(pid).children(recursive=True) if pid else []
                for child in reversed(children):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            self.destination = None
            self.process.kill()
            self.process.waitForFinished(3000)
        self.destination = None
        self._busy(False)
        self._clear()
        self.status.setText("Trace cancelled.")

    def done(self, result):
        self.cancel_run()
        if self.process.state() == QProcess.NotRunning:
            super().done(result)
