"""Interactive signed aberration trials with full-column and specimen views."""
import json
from hashlib import sha256
from pathlib import Path
from threading import Event

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRunnable, Qt, Signal, QSaveFile, QIODevice
from PySide6.QtWidgets import (
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QVBoxLayout, QWidget,
)

from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox
from temsim.gui.job_coordinator import CoordinatedPool, ResourceClaim
from temsim.instrument_snapshot import capture_instrument_snapshot
from temsim.optics.probe_correction import TERMS, PupilTrials, correct_selected_term
from temsim.probe_correction_trials import (
    PHYSICAL_TERMS, WindingTrials, apply_drives, read_fem_frame, saved_hpc_run,
)


class Signals(QObject):
    frame = Signal(int, str, object)
    ready = Signal(int, object, object)
    failed = Signal(int, str)
    finished = Signal(int)


class CorrectionJob(QRunnable):
    def __init__(self, generation, source, target, step, previous, mode):
        super().__init__()
        self.generation, self.source, self.target, self.step = generation, source, target, step
        self.previous, self.mode = previous, mode
        self.cancellation, self.signals = Event(), Signals()
        self.resource_claim = ResourceClaim(2*1024**3 if mode in ("drives", "editable-pupil") else 320*1024**2, 0)

    def run(self):
        try:
            cancel = self.cancellation.is_set
            if self.mode == "drives":
                trials = WindingTrials(self.source, self.target, self.step, cancel)
                meta = dict(model="Editable instrument, retraced active optical controls",
                            instrument_digest=self.source.physical_digest)
            elif self.mode == "editable-pupil":
                source = WindingTrials(self.source, None, 1., cancel)
                frame = source.observe(np.zeros(0))
                meta = dict(model="Geometrical pupil perturbation of editable instrument landings",
                            instrument_digest=self.source.physical_digest,
                            emitted=len(source.seed.simulation.gun_trace.exit_bundle.weight))
                del source
                trials = PupilTrials(frame, self.target, self.step, self.previous)
            else:
                frame, meta = read_fem_frame(self.source)
                trials = PupilTrials(frame, self.target, self.step, self.previous)
            def publish(label, frame):
                if not cancel():
                    self.signals.frame.emit(self.generation, label, frame)
            frame, result = correct_selected_term(trials, self.target, notify=publish, cancelled=cancel)
            if self.mode == "drives":
                candidate = (self.source, trials.specs, list(result["controls"].values()))
                meta["emitted"] = len(trials.seed.simulation.gun_trace.exit_bundle.weight)
            else:
                candidate = None
                result["controls"] = {**self.previous, **result["controls"]}
            if not cancel():
                result.update(meta, schema="selected-probe-correction-v1", perturbation_scale=self.step,
                              objective="Minimize the selected angular component of current-weighted specimen landings",
                              angular_reference="Measured specimen slopes for each trial, laboratory XY, paraxial -grad W")
                result["accepted_ids_current_sha256"] = sha256(
                    frame.ids.astype("<i8").tobytes() + frame.current_na.astype("<f8").tobytes()).hexdigest()
                self.signals.ready.emit(self.generation, result, candidate)
        except Exception as exc:
            if not self.cancellation.is_set():
                self.signals.failed.emit(self.generation, str(exc))
        finally:
            self.signals.finished.emit(self.generation)


class ProbeCorrectionPanel(QWidget):
    applied = Signal()
    service_requested = Signal(str)

    def __init__(self, parent=None, *, current_state=None):
        super().__init__(parent)
        self.current_state = current_state
        self.tableau_dialog = None
        self.pool = CoordinatedPool(self)
        self.pool.setMaxThreadCount(1)
        self.generation = 0
        self.pupil_digest = None
        self.worker = self.report = self.candidate = self.baseline = None
        self.previous = {}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.mode, self.term = WheelSafeComboBox(), WheelSafeComboBox()
        if current_state:
            self.mode.addItem("Editable instrument · retrace active optical controls", "drives")
            self.mode.addItem("Editable instrument · pupil perturbation", "editable-pupil")
        else:
            self.mode.addItem("Selected FEM trace · pupil perturbation", "current")
        if saved_hpc_run().joinpath("trajectories.npz").is_file():
            self.mode.addItem("Saved HPC · 100,000 emitted · pupil perturbation", str(saved_hpc_run()))
        self.current_folder = None
        self.frames = {}
        self.step = WheelSafeDoubleSpinBox()
        self.step.setDecimals(3)
        self.step.setRange(.001, 1000.)
        self.step.setValue(1.)
        form.addRow("Instrument / model", self.mode)
        form.addRow("Aberration", self.term)
        form.addRow("Signed perturbation", self.step)
        layout.addLayout(form)
        self.plan = QLabel()
        self.plan.setWordWrap(True)
        self.plan.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.plan)
        self.tableau_button = QPushButton("STEM probe tableau…")
        self.tableau_button.clicked.connect(self.open_tableau)
        layout.addWidget(self.tableau_button)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.run_button = QPushButton("Measure and optimize")
        self.cancel_button = QPushButton("Cancel")
        self.apply_button = QPushButton("Apply drives")
        self.save_button = QPushButton("Save report…")
        self.reset_button = QPushButton("Reset pupil")
        for button in (self.run_button, self.cancel_button, self.apply_button, self.reset_button, self.save_button):
            actions.addWidget(button)
        self.stage_view = WheelSafeComboBox()
        self.stage_view.setAccessibleName("View measured perturbation")
        self.stage_view.activated.connect(self._view_stage)
        layout.addWidget(self.stage_view)
        self.plots = pg.GraphicsLayoutWidget()
        self.plots.setMinimumHeight(210)
        self.rays = self.plots.addPlot(row=0, col=0)
        self.rays.setLabel("bottom", "Column z (mm)")
        self.rays.setLabel("left", "x (mm)")
        self.xy = self.plots.addPlot(row=1, col=0, title="Transverse XY · specimen upper surface")
        self.xy.setAspectLocked()
        self.xy.setLabel("bottom", "x (nm)")
        self.xy.setLabel("left", "y (nm)")
        self.image = pg.ImageItem(axisOrder="col-major")
        self.image.setColorMap(pg.colormap.get("viridis"))
        self.xy.addItem(self.image)
        layout.addWidget(self.plots, 2)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        layout.addWidget(self.status)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMaximumHeight(110)
        layout.addWidget(self.history)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.term.currentIndexChanged.connect(self._options)
        self.step.valueChanged.connect(self._options)
        self.run_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        self.apply_button.clicked.connect(self.apply)
        self.reset_button.clicked.connect(self.reset)
        self.save_button.clicked.connect(self.save)
        self._mode_changed()

    def open_tableau(self):
        if self.tableau_dialog is None:
            from temsim.gui.probe_tableau import ProbeTableauDialog
            self.tableau_dialog = ProbeTableauDialog(self, self.current_state)
            self.tableau_dialog.service_requested.connect(self.service_requested)
            self.tableau_dialog.perturb_requested.connect(self._select_tableau_term)
        self.tableau_dialog.show()
        self.tableau_dialog.raise_()
        self.tableau_dialog.activateWindow()

    def _select_tableau_term(self, term):
        if self.term.findData(term) < 0 and self.current_state:
            self.mode.setCurrentIndex(self.mode.findData("editable-pupil"))
        self.term.setCurrentIndex(self.term.findData(term))

    def _mode_changed(self):
        self.previous.clear()
        self.pupil_digest = None
        self._clear()
        physical = self.mode.currentData() == "drives"
        self.term.blockSignals(True)
        self.term.clear()
        for term in (PHYSICAL_TERMS if physical else TERMS):
            suffix = " · objective defocus" if term == "C1" else ""
            self.term.addItem(f"{term}{suffix}", term)
        self.term.setCurrentIndex(self.term.findData("A2"))
        self.term.blockSignals(False)
        self.step.setSuffix(" × drive step" if physical else " nm RMS")
        self._options()

    def _clear(self):
        self.candidate = self.report = self.baseline = None
        self.frames.clear()
        self.stage_view.clear()
        self.history.clear()
        self.rays.clear()
        self.image.clear()

    def _options(self):
        self._clear()
        term = self.term.currentData()
        if term:
            self.plan.setText(f"Measure ±{term} and adjust its controls."
                + (" Physical trials retrace the editable instrument."
                   if self.mode.currentData() == "drives" else
                   " Pupil trials predict specimen landings from traced rays. Column paths show the reference field."))
        self.status.setText("Waiting for the selected FEM trace."
            if self.mode.currentData() == "current" and self.current_folder is None
            else "Ready to measure at the specimen upper surface.")
        self._buttons()

    def set_current_trace(self, folder):
        self.current_folder = folder
        if self.mode.currentData() == "current":
            self.invalidate("Selected field changed. Run a new measurement." if folder else "Waiting for the selected FEM trace.")

    def invalidate(self, message):
        self.cancel()
        self.previous.clear()
        self._clear()
        self.status.setText(message)
        self._buttons()

    def _buttons(self):
        busy = self.worker is not None
        mode = self.mode.currentData()
        for editor in (self.mode, self.term, self.step):
            editor.setEnabled(not busy)
        self.run_button.setEnabled(not busy and (mode != "current" or self.current_folder is not None))
        self.cancel_button.setEnabled(busy)
        self.apply_button.setVisible(mode == "drives")
        self.apply_button.setEnabled(not busy and self.candidate is not None)
        self.reset_button.setVisible(mode != "drives")
        self.reset_button.setEnabled(not busy and bool(self.previous))
        self.save_button.setEnabled(not busy and self.report is not None)

    def start(self):
        if self.worker is not None:
            return
        mode = self.mode.currentData()
        self._clear()
        try:
            src = (capture_instrument_snapshot(self.current_state()) if mode in ("drives", "editable-pupil")
                   else self.current_folder if mode == "current" else Path(mode))
            if src is None:
                raise ValueError("The selected FEM trace is still being calculated")
            if mode == "editable-pupil" and self.previous and self.pupil_digest != src.physical_digest:
                self.previous.clear()
                raise ValueError("The instrument changed. Previous pupil corrections were cleared; measure again.")
            self.generation += 1
            job = CorrectionJob(self.generation, src, self.term.currentData(), self.step.value(),
                                self.previous.copy(), mode)
            if mode in ("drives", "editable-pupil"):
                from temsim.gui.calculation_controller import estimate_calculation_memory_bytes
                state = self.current_state()
                one_trace = estimate_calculation_memory_bytes(state, "High accuracy",
                    state.electron_gun.emitter.ray_count, state.step_mm, workflow="rays")
                # Physical response trials retain the verified baseline while tracing a candidate.
                job.resource_claim = ResourceClaim(max(job.resource_claim.working_bytes,
                    int(one_trace) * (2 if mode == "drives" else 1)))
            self.worker = job
            job.signals.frame.connect(self._frame)
            job.signals.ready.connect(self._ready)
            job.signals.failed.connect(self._failed)
            job.signals.finished.connect(self._finished)
            self.status.setText("Preparing the current-weighted baseline at the specimen…")
            self._buttons()
            self.pool.start(job)
        except Exception as exc:
            self.worker = None
            self.status.setText(str(exc))
            self._buttons()

    def _frame(self, generation, label, frame):
        if generation != self.generation:
            return
        # Keep the signed target pair and the accepted specimen frame for comparison.
        if label not in self.frames:
            self.stage_view.addItem(label)
        self.frames[label] = frame
        self.stage_view.setCurrentText(label)
        self._draw(label, frame)
        self.history.appendPlainText(self.status.text().split(". XY peak")[0])

    def _view_stage(self, index):
        label = self.stage_view.itemText(index)
        if label in self.frames:
            self._draw(label, self.frames[label])

    def _draw(self, label, frame):
        if self.baseline is None or label == "Baseline":
            self.baseline = frame
        if self.mode.currentData() == "drives" or label == "Baseline":
            self.rays.clear()
            self.rays.setTitle("Ray Diagram · " + ("physical trial" if self.mode.currentData() == "drives" else "fixed reference trace"))
            for i, path in enumerate(frame.paths_mm):
                self.rays.plot(frame.z_mm, path[:, 0], pen=pg.mkPen(pg.intColor(i, hues=12), width=1))
            self.rays.setXRange(frame.z_mm[0], frame.z_mm[-1], padding=.01)
        low = self.baseline.xy_nm.min(axis=0)
        high = self.baseline.xy_nm.max(axis=0)
        span = max(float(np.max(high-low))*1.02, .001)
        left = (high+low-span)/2
        limits = [(v, v+span) for v in left]
        hist, _, _ = np.histogram2d(*frame.xy_nm.T, bins=96, range=limits, weights=frame.current_na)
        if label == "Baseline":
            self.colour_limit = hist.max()
        self.image.setImage(hist, autoLevels=False, levels=(0, self.colour_limit))
        self.image.setRect(float(left[0]), float(left[1]), span, span)
        self.xy.setRange(xRange=limits[0], yRange=limits[1], padding=.01)
        m = frame.metrics()
        line = (f"{label}   RMS {m['rms_nm']:.4g} nm · D95 {m['d95_nm']:.4g} nm · "
                f"{m['current_nA']:.5g} nA · {m['arrivals']:,} arrivals")
        outside = max(0., m["current_nA"]-hist.sum())
        self.status.setText(f"{line}. XY peak {hist.max():.4g} nA/bin · fixed scale 0–{self.colour_limit:.4g} "
                            f"nA/bin · {span/96:.4g} nm/bin · {outside:.3g} nA outside view.")

    def _ready(self, generation, report, candidate):
        if generation != self.generation:
            return
        self.report, self.candidate = report, candidate
        if candidate is None:
            self.previous = report["controls"].copy()
            self.pupil_digest = report.get("instrument_digest")
        self.history.appendPlainText(report["target"] + " · " + report["status"])
        positions = report["relative_crossovers"]
        if "before" in positions:
            self.history.appendPlainText("Relative crossover positions · "
                + positions["before"]["status"] + " → " + positions["after"]["status"])
        def describe(value):
            components = ", ".join(f"{v:.5g}" for v in value["cartesian_mm"])
            angle = value["azimuth_deg"]
            return components + " mm" + (f" ({angle:.2f}°)" if angle is not None else "")
        self.history.appendPlainText(f"{report['target']} fitted residual, initial → final: "
            + describe(report["initial_target"]) + " → " + describe(report["final_target"]))
        self.history.appendPlainText("Measured settings: " + ", ".join(
            f"{name} = {value:.6g}" for name, value in report["controls"].items()))
        self._buttons()

    def _failed(self, generation, message):
        if generation == self.generation:
            self._discard_trial("Measurement stopped: " + message)

    def _discard_trial(self, message):
        if self.baseline is not None:
            self._frame(self.generation, "Baseline", self.baseline)
        self.status.setText(message)
        self.candidate = self.report = None

    def _finished(self, generation):
        if self.worker is not None and self.worker.generation == generation:
            self.worker = None
            self._buttons()

    def cancel(self):
        if self.worker is not None:
            self.generation += 1
            self.worker.cancellation.set()
            self._discard_trial("Cancelled. Restored the displayed baseline.")

    def reset(self):
        self.invalidate("Pupil corrections cleared. The next measurement starts from the stored landings.")

    def apply(self):
        if self.candidate is None or self.worker is not None:
            return
        try:
            apply_drives(self.current_state(), *self.candidate)
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
        else:
            self.candidate = None
            self.applied.emit()
            self.status.setText("Verified drives applied to the editable instrument.")
        self.candidate = None
        self._buttons()

    def save(self):
        if self.report is None:
            return
        name, _ = QFileDialog.getSaveFileName(self, "Save signed perturbations",
            f"probe-correction-{self.report['target']}.json", "JSON (*.json)")
        if name:
            output = QSaveFile(name)
            payload = (json.dumps(self.report, indent=2, allow_nan=False) + "\n").encode()
            if (not output.open(QIODevice.WriteOnly) or output.write(payload) != len(payload)
                    or not output.commit()):
                self.status.setText("Could not save measurement: " + output.errorString())

    def shutdown(self):
        self.cancel()
        tableau_done = self.tableau_dialog is None or self.tableau_dialog.shutdown()
        return self.pool.waitForDone(3000) and tableau_done
