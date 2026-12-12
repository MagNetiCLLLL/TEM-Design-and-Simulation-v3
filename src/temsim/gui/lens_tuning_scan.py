"""Current sweeps using identical gun emission conditions in each solved FEM field."""

import json
from math import floor
import os
from pathlib import Path
import re
import signal
import sys
from datetime import datetime
from uuid import uuid4
from zipfile import BadZipFile

import pyqtgraph as pg
from PySide6.QtCore import QObject, QProcess, QRunnable, QSignalBlocker, Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QPlainTextEdit, QProgressBar, QPushButton, QTabWidget, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from temsim.branding import application_result_library_root
from temsim.gui.compact_status_label import CompactStatusLabel
from temsim.gui.input_policy import WheelSafeComboBox as QComboBox, WheelSafeDoubleSpinBox as QDoubleSpinBox
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


REFERENCE_SCAN = OPERATING_MODE_CONFIG_ROOT / "nanoprobe_total_field" / "objective-lens-scan.json"
COLORS = ("#56b4e9", "#edb84f", "#d98eca")


def _number(value, precision=6):
    return "—" if value is None else f"{value:.{precision}g}"


def _spin(low, high, decimals, step, value, unit):
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(unit)
    box.setKeyboardTracking(False)
    return box


def _label_control(layout, row, column, label, control):
    caption = QLabel(label)
    caption.setBuddy(control)
    control.setAccessibleName(label)
    layout.addWidget(caption, row, column)
    layout.addWidget(control, row, column + 1)


def _lens_name(key):
    return key.replace("_", " ").capitalize()


def _aperture_transmission(point, planes):
    counts = []
    for key, name in (("condenser_aperture_2", "C2"), ("condenser_aperture_3", "C3")):
        if key in planes:
            passed = sum(ray["component"] != key and ray["endpoint_mm"][2] > planes[key] for ray in point["rays"])
            counts.append(f"{name}  {passed}/{len(point['rays'])}")
    return "Through foil exits  ·  " + "   ·   ".join(counts) if counts else ""


class _RaySignals(QObject):
    ready = Signal(object, object, str)


class _ReadRays(QRunnable):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.signals = _RaySignals()

    def run(self):
        from temsim.fem.lens_scan import load_scan_ray
        path, ray_id, _ = self.key
        try:
            result = [load_scan_ray(path, i, ray_id) for i in range(3)]
            if any(xyz.ndim != 2 or not len(xyz) or xyz.shape[1] != 3 for xyz, _ in result):
                raise ValueError("Invalid trajectory coordinates")
            self.signals.ready.emit(self.key, result, "")
        except (OSError, BadZipFile, EOFError, ValueError, KeyError, TypeError, IndexError) as exc:
            self.signals.ready.emit(self.key, None, str(exc))


class LensTuningScanPage(QWidget):
    request_ray_diagram = Signal(object, object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("lensTuningScanPage")
        self.report = None
        self.report_path = None
        self.output_path = None
        self._currents = {}
        self._profile_path = None
        self._exact_center = None
        self._cancelled = False
        self._closed = False
        self._buffer = b""
        self._last_line = ""
        self._stage_message = ""
        self._reading_ray = False
        self._loaded_ray = None
        self._ray_data = None
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        if os.name == "posix":
            self.process.setUnixProcessParameters(QProcess.UnixProcessFlag.CreateNewSession)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self.process.started.connect(self._started)

        self.lens = QComboBox()
        self.lens.setToolTip("Lenses upstream of the upper specimen surface, where the test rays terminate.")
        self.center = _spin(-1e5, 1e5, 8, .05, 0, " A")
        self.center.setToolTip("Signed winding current at the middle of the three trial settings.")
        self.step = _spin(.000001, 1e4, 6, .01, .05, " A")
        self.step.setToolTip("The same test electrons are traced at the lower, centre and upper currents. Both objective winding packs move together.")
        self.mode = QComboBox()
        self.mode.addItem("Five-ray focus", "focus")
        self.mode.addItem("Focus + aberrations", "aberrations")
        self.mode.setToolTip("Use a central electron and two opposite pairs for focus. Add angular rings and independent check rays for geometric aberrations.")
        self.angle = _spin(.001, 89., 3, .1, .1, "°")
        self.angle.setToolTip("Angular spread at emission about the selected launch direction.")
        self.use_energy = QCheckBox("Energy ±")
        self.use_energy.setToolTip("Trace the same launch plan at lower, nominal and higher initial energies.")
        self.energy_delta = _spin(.00001, 1000, 5, .005, .01, " eV")
        self.energy_delta.setAccessibleName("Emission energy offset")
        self.controls = QWidget()
        grid = QGridLayout(self.controls)
        grid.setContentsMargins(0, 0, 0, 0)
        _label_control(grid, 0, 0, "Lens", self.lens)
        _label_control(grid, 0, 2, "Centre current", self.center)
        _label_control(grid, 1, 0, "Analysis", self.mode)
        _label_control(grid, 1, 2, "Current step ±", self.step)
        _label_control(grid, 2, 0, "Gun ring angle", self.angle)
        grid.addWidget(self.use_energy, 3, 0)
        grid.addWidget(self.energy_delta, 3, 1)
        self.emission_toggle = QToolButton()
        self.emission_toggle.setCheckable(True)
        self.emission_toggle.setText("Gun settings")
        self.emission_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.emission_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.emission_summary = CompactStatusLabel()
        grid.addWidget(self.emission_toggle, 3, 2)
        grid.addWidget(self.emission_summary, 3, 3)
        self.window_mm = _spin(.01, 100., 2, 1, 100., " mm")
        self.window_mm.setToolTip("Distance upstream of the specimen over which to locate the minimum test-ray RMS.")
        _label_control(grid, 2, 2, "Waist search", self.window_mm)
        self.emission_widget = QWidget()
        emission_grid = QGridLayout(self.emission_widget)
        emission_grid.setContentsMargins(0, 0, 0, 0)
        self.inputs = {}
        definitions = [
            ("x_nm", "Tip X", -100, 100, 4, 1, 0, " nm"),
            ("y_nm", "Tip Y", -100, 100, 4, 1, 0, " nm"),
            ("energy_ev", "Kinetic energy", .001, 1000, 4, .1, .3, " eV"),
            ("polar_deg", "Local polar angle", 0, 89.999, 4, 1, 0, "°"),
            ("azimuth_deg", "Local azimuth", 0, 360, 4, 1, 0, "°"),
        ]
        for i, (key, label, low, high, decimals, step, value, unit) in enumerate(definitions):
            control = _spin(low, high, decimals, step, value, unit)
            self.inputs[key] = control
            _label_control(emission_grid, i // 2, 2 * (i % 2), label, control)
            control.valueChanged.connect(self._update_emission_summary)
        self.emission_widget.hide()
        grid.addWidget(self.emission_widget, 4, 0, 1, 4)
        self.emission_toggle.toggled.connect(self._toggle_emission)
        self._update_emission_summary()
        self.mode.currentIndexChanged.connect(self._update_mode)
        self.use_energy.toggled.connect(self._update_mode)
        self._update_mode()
        self.lens.currentIndexChanged.connect(self._lens_changed)
        self.center.valueChanged.connect(self._center_edited)

        self.run_button = QPushButton("Run current scan")
        self.run_button.setProperty("calculationAction", True)
        self.run_button.clicked.connect(self.start_scan)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        self.open_button = QPushButton("Open scan…")
        self.open_button.clicked.connect(self._open_result)
        self.example_button = QPushButton("Reference scan")
        self.example_button.setToolTip("Open the saved Nanoprobe Normal objective-lens scan.")
        self.example_button.clicked.connect(self._open_reference_scan)
        self.use_selected = QPushButton("Centre on selected")
        self.use_selected.setToolTip("Start the next sweep at the selected result's current with its previous gun settings, current step and search window.")
        self.use_selected.setEnabled(False)
        self.use_selected.clicked.connect(self._use_selected_current)
        buttons = QHBoxLayout()
        for button in (self.run_button, self.cancel_button, self.open_button, self.example_button, self.use_selected):
            buttons.addWidget(button)
        buttons.addStretch()
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(170)
        self.progress.setTextVisible(False)
        self.progress.hide()
        buttons.addWidget(self.progress)
        self.status = CompactStatusLabel("Choose a lens and current step, or open a completed scan.")
        self.result_label = CompactStatusLabel()
        self.table = QTableWidget(0, 6)
        self.table.setAccessibleName("Current scan comparison")
        self.table.setHorizontalHeaderLabels(("Current (A)", "At specimen", "Sample RMS (µm)", "Waist Z (mm)", "Waist RMS (µm)", "Waist location"))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setMaximumHeight(114)
        self.table.setToolTip("RMS radius of the five focus test rays about their centroid. The axial search ends at the upper specimen surface.")
        self.table.itemSelectionChanged.connect(self._show_fit)

        self.results = QTabWidget()
        self.caustic = self._plot("Z from emitting tip", "mm", "Test-ray RMS radius", "µm")
        self.caustic.setToolTip("Five rays at nominal energy. All five must reach the specimen for a focus measurement.")
        self.landings = self._plot("Specimen X", "µm", "Specimen Y", "µm")
        self.landings.setToolTip("Transmitted test-ray endpoints at the upper specimen surface, including each selected energy.")
        self.landings.setAspectLocked()
        self.evidence = QPlainTextEdit()
        self.evidence.setReadOnly(True)
        self.results.addTab(self.caustic, "Focus near specimen")
        self.results.addTab(self.landings, "Specimen landings")
        self.ray_page = QWidget()
        self.ray_plot = self._plot("Z from emitting tip", "mm", "X", "mm")
        self.ray_choice = QComboBox()
        self.ray_choice.setAccessibleName("Test electron")
        self.projection = QComboBox()
        self.projection.addItems(("X–Z", "Y–Z"))
        self.projection.setAccessibleName("Trajectory projection")
        self.ray_diagram_button = QPushButton("Ray Diagram")
        self.ray_diagram_button.setToolTip("Show this electron at all three solved currents in the main Ray Diagram.")
        self.ray_diagram_button.setEnabled(False)
        self.ray_diagram_button.clicked.connect(self._open_ray_diagram)
        ray_controls = QHBoxLayout()
        ray_controls.addWidget(QLabel("Test electron"))
        ray_controls.addWidget(self.ray_choice, 1)
        ray_controls.addWidget(self.projection)
        ray_controls.addWidget(self.ray_diagram_button)
        self.ray_note = CompactStatusLabel()
        ray_layout = QVBoxLayout(self.ray_page)
        ray_layout.setContentsMargins(0, 0, 0, 0)
        ray_layout.addLayout(ray_controls)
        ray_layout.addWidget(self.ray_plot, 1)
        ray_layout.addWidget(self.ray_note)
        self.results.addTab(self.ray_page, "Same electron")
        self.results.addTab(self.evidence, "Selected current")
        self.ray_choice.currentIndexChanged.connect(self._request_rays)
        self.results.currentChanged.connect(self._request_rays)
        self.projection.currentIndexChanged.connect(self._draw_rays)
        layout = QVBoxLayout(self)
        layout.addWidget(self.controls)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        layout.addWidget(self.result_label)
        layout.addWidget(self.table)
        layout.addWidget(self.results, 1)

    @staticmethod
    def _plot(x, x_unit, y, y_unit):
        plot = pg.PlotWidget(background="#080e1b")
        for axis, label, unit in (("bottom", x, x_unit), ("left", y, y_unit)):
            plot.setLabel(axis, label, units=unit)
            plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.showGrid(x=True, y=True, alpha=.16)
        plot.addLegend(offset=(8, 6))
        return plot

    def showEvent(self, event):
        super().showEvent(event)
        self._load_lenses()

    def set_fem_profile(self, path):
        if self._profile_path == path:
            return False
        self._profile_path = path
        self.cancel()
        self._currents = {}
        self.lens.clear()
        self.run_button.setEnabled(False)
        # Results and pending ray reads belong to the old magnetic *and*
        # electrode solution. The two installed points share the former.
        self.report = self.report_path = None
        self._loaded_ray = self._ray_data = None
        self.result_label.clear()
        self.table.setRowCount(0)
        self.use_selected.setEnabled(False)
        self.evidence.clear()
        self.ray_choice.clear()
        self.ray_note.clear()
        self.ray_diagram_button.setEnabled(False)
        for plot in (self.caustic, self.landings, self.ray_plot):
            plot.clear()
            plot.setTitle(None)
        self.status.setText("Choose a lens for the selected FEM working point or open a saved scan.")
        if self.isVisible():
            self._load_lenses()
        return True

    def _load_lenses(self):
        if self._currents:
            return
        try:
            from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
            from temsim.fem.lens_scan_fields import lens_currents
            profile = load_profile(self._profile_path or default_fem_profile())
            validate_active_fem_profile(profile)
            column_length = profile["specimen_upper_surface_z_mm"] - profile["gun_exit_z_mm"]
            self.window_mm.setMaximum(floor(column_length * 100) / 100)
            self._currents = lens_currents(profile)
            for key in self._currents:
                if not key.startswith(("projector_", "intermediate_", "diffraction_")):
                    suffix = " (separate +1 A FEM mesh)" if self._currents[key] == 0 else ""
                    self.lens.addItem(_lens_name(key) + suffix, key)
            self.lens.setCurrentIndex(max(0, self.lens.findData("objective_lens")))
            self.run_button.setEnabled(bool(self._currents))
        except (OSError, ValueError, KeyError) as exc:
            self.run_button.setEnabled(False)
            self.status.setText(f"Could not read the reference excitation: {exc}")

    def _lens_changed(self):
        key = self.lens.currentData()
        if key in self._currents:
            self._set_center(self._currents[key])

    def _set_center(self, current):
        with QSignalBlocker(self.center):
            self.center.setValue(current)
        self._exact_center = current

    def _center_edited(self):
        self._exact_center = None

    def _toggle_emission(self, expanded):
        self.emission_widget.setVisible(expanded)
        self.emission_toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def set_emission(self, values):
        if self.output_path is None:
            for key, control in self.inputs.items():
                control.setValue(values[key])

    def _update_emission_summary(self):
        v = {key: control.value() for key, control in self.inputs.items()}
        self.emission_summary.setText(
            f"X {v['x_nm']:g} nm   Y {v['y_nm']:g} nm   ·   {v['energy_ev']:g} eV   ·   "
            f"Polar {v['polar_deg']:g}°   Azimuth {v['azimuth_deg']:g}°"
        )

    def _update_mode(self):
        aberrations = self.mode.currentData() == "aberrations"
        self.use_energy.setEnabled(aberrations)
        self.energy_delta.setEnabled(aberrations and self.use_energy.isChecked())

    def scan_request(self):
        for editor in (self.center, self.step, self.angle, self.window_mm, self.energy_delta, *self.inputs.values()):
            editor.interpretText()
        return dict(lens=self.lens.currentData(), center_a=self.center.value() if self._exact_center is None else self._exact_center,
                    delta_a=self.step.value(), mode=self.mode.currentData(), angle_deg=self.angle.value(),
                    focus_window_mm=self.window_mm.value(),
                    energy_delta_ev=self.energy_delta.value() if self.mode.currentData() == "aberrations" and self.use_energy.isChecked() else 0.,
                    emission={key: control.value() for key, control in self.inputs.items()})

    def _use_selected_current(self):
        if self.report is None or self.table.currentRow() < 0:
            return
        self._load_lenses()
        key = self.report["lens"]
        index = self.lens.findData(key)
        if index < 0:
            self.status.setText(f"The current reference does not supply {_lens_name(key)}.")
            return
        self.lens.setCurrentIndex(index)
        request = self.report["request"]
        self.step.setValue(request["delta_a"])
        self.angle.setValue(request["angle_deg"])
        self.window_mm.setValue(request.get("focus_window_mm", 10.))
        self.mode.setCurrentIndex(self.mode.findData(request["mode"]))
        self.use_energy.setChecked(request["energy_delta_ev"] > 0)
        if self.use_energy.isChecked():
            self.energy_delta.setValue(request["energy_delta_ev"])
        self.set_emission(request["emission"])
        self._set_center(self.report["points"][self.table.currentRow()]["current_a"])
        self.status.setText("Next sweep uses this scan’s gun conditions and the selected centre current.")

    def _open_result(self):
        root = application_result_library_root() / "lens_scans"
        if self.report_path is not None and self.report_path != REFERENCE_SCAN.resolve():
            root = self.report_path.parent
        path, _ = QFileDialog.getOpenFileName(self, "Open completed FEM lens scan", str(root), "Scan report (*.json)")
        if path:
            self.load_result(path)

    def _open_reference_scan(self):
        from temsim.fem.profiles import default_fem_profile

        candidate = (self._profile_path or default_fem_profile()).with_name(REFERENCE_SCAN.name)
        self.load_result(candidate if candidate.is_file() else REFERENCE_SCAN)

    def _set_running(self, running):
        self.controls.setEnabled(not running)
        self.run_button.setEnabled(bool(self._currents) and not running)
        self.cancel_button.setEnabled(running and not self._cancelled)
        self.example_button.setEnabled(not running)
        self.open_button.setEnabled(not running)
        self.use_selected.setEnabled(not running and self.table.currentRow() >= 0)
        self.progress.setVisible(running)

    def start_scan(self):
        if self.output_path is not None or self._closed:
            return
        self._load_lenses()
        if not self._currents:
            return
        request = self.scan_request()
        if request["energy_delta_ev"] >= request["emission"]["energy_ev"]:
            self.status.setText("The energy offset must be smaller than the initial kinetic energy.")
            return
        root = application_result_library_root() / "lens_scans"
        dest = root / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        try:
            dest.mkdir(parents=True)
            request_path = dest / "request.json"
            request_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        except OSError as exc:
            self.status.setText(f"Could not prepare the scan: {exc}")
            return
        self.output_path = dest / "result.json"
        self._cancelled = False
        self._buffer = b""
        self._last_line = ""
        self._stage_message = ""
        self.progress.setRange(0, 0)
        self.status.setText(f"Preparing {_lens_name(request['lens'])} at three currents…")
        self._set_running(True)
        command = ["-u", "-m", "temsim.fem.lens_scan", "--request", str(request_path),
                   "--output", str(self.output_path)]
        if self._profile_path is not None:
            command.extend(("--profile", str(self._profile_path)))
        self.process.start(sys.executable, command)

    def _read_output(self, final=False):
        data = self._buffer + bytes(self.process.readAllStandardOutput())
        lines = data.split(b"\n")
        self._buffer = b"" if final else lines.pop()
        for raw in lines:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            self._last_line = line[-900:]
            if line.startswith("PROGRESS ") and not self._cancelled:
                try:
                    event = json.loads(line[9:])
                    self._stage_message = str(event["message"])
                    self.status.setText(self._stage_message)
                    self.progress.setRange(0, int(event["total"]))
                    self.progress.setValue(int(event["point"]))
                except (TypeError, KeyError, ValueError):
                    continue
            elif not self._cancelled:
                iteration = re.search(r"^\s*(\d+)\s+relative residual\s+([+\-.\deE]+)", line, flags=re.IGNORECASE)
                if iteration:
                    self.status.setText(f"{self._stage_message}  ·  Nonlinear iteration {iteration[1]}, residual {iteration[2]}")

    def _started(self):
        if self._cancelled:
            self._kill()

    def _kill(self):
        # The Windows runner owns a kill-on-close job for all field solvers.
        pid = self.process.processId()
        if os.name == "posix" and pid:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.process.kill()

    def cancel(self):
        if self.output_path is not None:
            self._cancelled = True
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling the scan and its active solver…")
            self._kill()

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.output_path = None
            self._set_running(False)
            self.status.setText(f"Could not start scan: {self.process.errorString()}")

    def _finished(self, code, exit_status):
        self._read_output(final=True)
        path, self.output_path = self.output_path, None
        self._set_running(False)
        if self._closed:
            return
        if self._cancelled:
            self.status.setText("Scan cancelled.")
        elif code or exit_status != QProcess.ExitStatus.NormalExit:
            self.status.setText(f"Scan failed: {self._last_line or self.process.errorString()}")
        elif path is not None:
            self.load_result(path)

    def shutdown(self):
        self._closed = True
        self.cancel()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.waitForFinished(3000)
        return self.process.state() == QProcess.ProcessState.NotRunning

    def load_result(self, path):
        if self.output_path is not None:
            return False
        try:
            path = Path(path).resolve()
            report = json.loads(path.read_bytes())
            if report["schema"] != "temsim-fem-lens-scan-v1" or len(report["points"]) != 3:
                raise ValueError("Expected a three-current FEM lens scan")
            if not re.fullmatch(r"[0-9a-f]{64}", report["trajectory_sha256"]):
                raise ValueError("Invalid trajectory archive checksum")
            archive = path.parent / report["trajectory_file"]
            if archive.parent != path.parent or not archive.is_file():
                raise ValueError(f"The scan needs its companion {archive.name} in the same directory")
            points = report["points"]
            request = report["request"]
            comparison = report["comparison"]
            best = comparison["preferred_index"]
            summary = (f"{_lens_name(report['lens'])}  ·  Centre {_number(report['center_a'], 10)} A"
                       f"  ·  Step ±{_number(report['delta_a'])} A  ·  {len(report['ray_plan'])} test rays per setting")
            if comparison["preferred_current_a"] is not None:
                summary += f"  ·  Smallest sample RMS at {_number(comparison['preferred_current_a'], 10)} A"
            elif len(comparison.get("valid_indices", [])) >= 2:
                summary += "  ·  Equal minimum sample RMS within numerical precision"
            else:
                summary += "  ·  Too few transmitted five-ray sets to rank the currents"
            sensitivity = comparison["sensitivity_um_per_a"]
            if sensitivity is not None:
                summary += f"  ·  RMS slope {_number(sensitivity)} µm/A"
            planes = report.get("aperture_exit_z_mm", {})
            rows, curves, positions = [], [], []
            for point in points:
                info = point["analysis"]
                focus = info["focus"]
                rows.append((_number(point["current_a"], 10), f"{info['reached']} / {info['emitted']}",
                             _number(focus["sample_rms_um"]), _number(focus["waist_z_mm"], 8),
                             _number(focus["waist_rms_um"]), focus["waist_location"] or "Unavailable"))
                zs, widths = focus["curve_z_mm"], focus["curve_rms_um"]
                if len(zs) != len(widths):
                    raise ValueError("The focus curve and its axial grid differ in length")
                curves.append((zs, widths))
                land = [ray["endpoint_mm"] for ray in point["rays"] if ray["outcome"] == "reached_specimen"]
                positions.append(([xyz[0]*1000 for xyz in land], [xyz[1]*1000 for xyz in land]))
                self._fit_text(point, request, planes)
            choices = [(f"{ray['id']}   {ray['emission']['energy_ev']:.5g} eV   "
                        f"θ {ray['emission']['polar_deg']:.5g}°   φ {ray['emission']['azimuth_deg']:.5g}°",
                        ray["id"]) for ray in report["ray_plan"]]
        except (OSError, KeyError, AttributeError, ValueError, IndexError, TypeError) as exc:
            self.status.setText(f"Could not open the scan: {exc}")
            return False

        self.report, self.report_path = report, path
        if report.get("field_qualification"):
            summary = report["field_qualification"] + "  " + summary
        if not report.get("field_model"):
            summary = "Historical field model  ·  " + summary
        else:
            from temsim.fem.profiles import default_fem_profile, load_profile

            try:
                active = load_profile(self._profile_path or default_fem_profile())
                if (active["solution_sha256"] != report.get("reference_solution_sha256")
                        or active["electrode_request_sha256"] != points[0]["electrode_request_sha256"]):
                    summary = "Different FEM working point  ·  " + summary
            except (OSError, ValueError, KeyError):
                pass
        self.result_label.setText(summary)
        with QSignalBlocker(self.table):
            self.table.setRowCount(3)
            for i, row in enumerate(rows):
                for j, label in enumerate(row):
                    self.table.setItem(i, j, QTableWidgetItem(label))
                self.table.item(i, 1).setToolTip(_aperture_transmission(points[i], planes))
            self.table.selectRow(best if best in (0, 1, 2) else 1)
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height()
                                  + self.table.verticalHeader().length() + 2 * self.table.frameWidth())
        self._show_fit()
        self.caustic.clear()
        self.landings.clear()
        self.caustic.setTitle(None if any(zs for zs, _ in curves) else "No five-ray focus estimate. See Selected current for details.")
        self.landings.setTitle(None if any(xs for xs, _ in positions) else "No test electrons reached the upper specimen surface.")
        for index, point in enumerate(points):
            name = f"{point['current_a']:.10g} A"
            if curves[index][0]:
                self.caustic.plot(*curves[index], pen=pg.mkPen(COLORS[index], width=2), name=name)
            if positions[index][0]:
                self.landings.plot(*positions[index], pen=None, symbol=("o", "+", "t")[index], symbolSize=8,
                                   symbolPen=COLORS[index], symbolBrush=None, name=name)
        self.caustic.autoRange()
        self.landings.autoRange()
        with QSignalBlocker(self.ray_choice):
            self.ray_choice.clear()
            for label, ray_id in choices:
                self.ray_choice.addItem(label, ray_id)
        self._loaded_ray = self._ray_data = None
        self.ray_plot.clear()
        self.ray_note.clear()
        self._request_rays()
        self.status.setText(f"Opened {path}")
        return True

    @staticmethod
    def _fit_text(point, request, planes):
        info = point["analysis"]
        focus = info["focus"]
        lines = [f"At {_number(point['current_a'], 11)} A, {info['reached']} of {info['emitted']} test electrons reach the specimen."]
        transmission = _aperture_transmission(point, planes)
        if transmission:
            lines.append(transmission)
        if info["loss_counts"]:
            lines.append("Interceptions  ·  " + ", ".join(f"{key.replace('_', ' ')} ({count})" for key, count in info["loss_counts"].items()))
        if focus["status"] == "ok":
            lines.append(f"Five-ray RMS  ·  {_number(focus['sample_rms_um'])} µm at the upper specimen surface. "
                         f"Waist search covers the last {_number(request.get('focus_window_mm', 10))} mm.")
        else:
            lines.append(f"Five-ray focus unavailable. {focus['reason']}")
        for waist in focus["principal_waists"]:
            lines.append(f"Principal direction {_number(waist['direction_deg'], 5)}°  ·  waist Z {_number(waist['z_mm'], 9)} mm"
                         f"  ·  RMS {_number(waist['rms_um'])} µm  ·  {waist['location']}")
        ab, chrom = info["aberrations"], info["chromatic"]
        lines.extend(("", f"Geometric pupil fit  ·  {ab['status']}"))
        if ab["reason"]:
            lines.append(ab["reason"])
        if ab["holdout_rms_um"] is not None:
            lines.append(f"Measured pupil {_number(ab['pupil_mrad'])} mrad  ·  independent RMS error {_number(ab['holdout_rms_um'])} µm"
                         f"  ·  condition number {_number(ab['condition'])}")
        if ab["defocus_mm"] is not None:
            lines.append(f"Fitted defocus {_number(ab['defocus_mm'])} mm  ·  twofold astigmatism {_number(ab['a1_mm'])} mm")
            if ab["a1_axis_deg"] is not None:
                lines.append(f"Astigmatism axis {_number(ab['a1_axis_deg'])}°")
        if ab["cs_mm"] is not None:
            lines.append(f"Effective Cs {_number(ab['cs_mm'])} mm")
        if "reference" in ab:
            lines.append(ab["reference"])
        lines.extend(("", f"Chromatic fit  ·  {chrom['status']}"))
        if chrom["reason"]:
            lines.append(chrom["reason"])
        if chrom["cc_mm"] is not None:
            lines.append(f"Cc {_number(chrom['cc_mm'])} mm")
        lines.extend(("", f"Magnetic FEM relative residual {_number(point['relative_residual'])}",
                      f"Magnetic field identity  {point['solution_sha256']}"))
        return "\n".join(lines)

    def _show_fit(self):
        i = self.table.currentRow()
        if self.report is not None and i >= 0:
            self.evidence.setPlainText(self._fit_text(self.report["points"][i], self.report["request"],
                                                      self.report.get("aperture_exit_z_mm", {})))
            self.use_selected.setEnabled(self.output_path is None)

    def _ray_key(self):
        if self.report_path is not None and self.results.currentWidget() is self.ray_page:
            return self.report_path, self.ray_choice.currentData(), self.report["trajectory_sha256"]
        return None

    def _request_rays(self):
        self.ray_diagram_button.setEnabled(False)
        key = self._ray_key()
        if not key or self._closed:
            return
        if key == self._loaded_ray:
            self._draw_rays()
            return
        self._loaded_ray = self._ray_data = None
        self.ray_plot.clear()
        self.ray_note.setText("Loading the three trajectories…")
        if not self._reading_ray:
            self._reading_ray = True
            job = _ReadRays(key)
            job.signals.ready.connect(self._rays_ready, Qt.ConnectionType.QueuedConnection)
            QThreadPool.globalInstance().start(job)

    @Slot(object, object, str)
    def _rays_ready(self, key, data, error):
        self._reading_ray = False
        if self._closed:
            return
        if key != self._ray_key():
            self._request_rays()
            return
        if data is not None and any(ray["field_sha256"] != point["solution_sha256"]
                                    for (_, ray), point in zip(data, self.report["points"], strict=True)):
            data, error = None, "The displayed scan and the saved trajectories refer to different fields"
        self._loaded_ray, self._ray_data = key, data
        if error:
            self.ray_note.setText(f"Could not read the trajectory archive: {error}")
            return
        self._draw_rays()

    def _draw_rays(self):
        if self._ray_data is None or self._loaded_ray != self._ray_key():
            return
        self.ray_plot.clear()
        axis = self.projection.currentIndex()
        self.ray_plot.setLabel("left", ("X", "Y")[axis], units="mm")
        stops = []
        for i, (xyz, ray) in enumerate(self._ray_data):
            current = self.report["points"][i]["current_a"]
            name = f"{current:.10g} A"
            self.ray_plot.plot(xyz[:, 2], xyz[:, axis], name=name, pen=pg.mkPen(COLORS[i], width=1.5))
            stops.append(f"{name}  {ray['component'].replace('_', ' ')}")
        self.ray_note.setText("   ·   ".join(stops))
        self.ray_plot.autoRange()
        self.ray_diagram_button.setEnabled(True)

    def _open_ray_diagram(self):
        if self._ray_data is not None and self._loaded_ray == self._ray_key():
            currents = [point["current_a"] for point in self.report["points"]]
            self.request_ray_diagram.emit(self._ray_data, currents, self.ray_choice.currentData())
