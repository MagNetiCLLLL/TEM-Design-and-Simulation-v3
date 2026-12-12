"""Acquire, review and replay calibrated STEM probe tableaus."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
import tifffile
from PySide6.QtCore import QObject, QRunnable, Signal, Qt, QSaveFile, QIODevice, QRectF
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QAbstractItemView, QTextBrowser,
)

from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox
from temsim.gui.job_coordinator import CoordinatedPool, ResourceClaim
from temsim.instrument_snapshot import capture_instrument_snapshot
from temsim.optics.probe_tableau import (
    ALIASES, SCHEMA, SERVICE, TERMS, fit_pairs, image_names, load_images, make_plan,
    reference_images, route_text,
)


def _number(value, minimum, maximum, decimals=3):
    s = WheelSafeDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(minimum, maximum)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


def _label(text):
    w = QLabel(text)
    w.setWordWrap(True)
    w.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
    return w


def _save_json(path, data):
    f = QSaveFile(str(path))
    payload = json.dumps(data, indent=2, allow_nan=False).encode()
    if not f.open(QIODevice.WriteOnly) or f.write(payload) != len(payload) or not f.commit():
        raise OSError(f.errorString())


class _Signals(QObject):
    ready = Signal(object)
    failed = Signal(str)
    finished = Signal()


class _Job(QRunnable):
    def __init__(self, operation, claim):
        super().__init__()
        self.operation = operation
        self.signals = _Signals()
        self.cancellation = Event()
        self.resource_claim = ResourceClaim(claim)

    def run(self):
        try:
            result = self.operation(self.cancellation.is_set)
            if not self.cancellation.is_set():
                self.signals.ready.emit(result)
        except Exception as exc:
            if not self.cancellation.is_set():
                self.signals.failed.emit(str(exc))
        finally:
            self.signals.finished.emit()


class ProbeTableauDialog(QDialog):
    service_requested = Signal(str)
    perturb_requested = Signal(str)

    def __init__(self, parent=None, current_state=None):
        super().__init__(parent)
        self.current_state = current_state
        self.setWindowTitle("STEM probe tableau")
        self.resize(840, 650)
        self.pool = CoordinatedPool(self)
        self.job = self.plan = self.frames = self.result = None
        self.baseline_fit = None
        self.offsets = {}
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        capture, review = QWidget(), QWidget()
        self.tabs.addTab(capture, "Acquisition")
        self.tabs.addTab(review, "Images and joint fit")
        overview = QWidget()
        grid = QVBoxLayout(overview)
        self.tabs.addTab(overview, "Tilt tableau")
        self.overview = pg.GraphicsLayoutWidget()
        grid.addWidget(self.overview)
        grid.addWidget(_label("Thumbnails share an intensity scale and are positioned at the measured beam tilt. "
                              "The first pair is shown at each distinct tilt. Inspect individual repeats in Images and joint fit."))
        self.overview_plots = []
        for i, title in enumerate(("Underfocus", "Overfocus")):
            plot = self.overview.addPlot(row=0, col=i, title=title)
            plot.setAspectLocked()
            plot.setLabel("bottom", "Beam tilt X (mrad)")
            plot.setLabel("left", "Beam tilt Y (mrad)")
            self.overview_plots.append(plot)
        guide = QTextBrowser()
        guide.setOpenExternalLinks(True)
        guide.setPlainText("Choose the tilt angles and a matched underfocus/overfocus pair. The fit uses the measured beam tilt and displacement at the specimen. Choose any fitted term for a signed perturbation.")
        self.tabs.addTab(guide, "Method and controls")
        acq = QVBoxLayout(capture)
        form = QFormLayout()
        acq.addLayout(form)
        self.mode = WheelSafeComboBox()
        self.mode.addItem("Ideal Au calibration standard · geometrical pupil", "reference")
        if current_state:
            self.mode.addItem("Editable column · calibrated deflectors and finite source", "column")
        form.addRow("Acquisition", self.mode)
        self.pixel = _number(.16, .001, 1000.)
        self.size = WheelSafeComboBox()
        for n in (96,192,384,768,1024):
            self.size.addItem(f"{n} × {n}", n)
        self.size.setCurrentIndex(1)
        self.period = _number(.8, .002, 2000.)
        self.alpha = _number(16., .1, 100.)
        self.outer = _number(24., .1, 100.)
        self.focus = _number(160., .1, 100000.)
        self.mag = _number(225., 1., 10000., 1)
        self.voltage = _number(300., 1., 1500., 1)
        self._standard_voltage_kv = None
        self.mag.setToolTip("Acquisition metadata. Specimen pixel pitch sets the spatial scale.")
        self.alpha.setToolTip("Sets the ideal disk pupil and checks focus separation. "
                              "Column acquisitions use the measured pupil at each tilt.")
        for name, editor in (("Specimen scan pixel (nm)", self.pixel), ("Image dimensions (pixels)", self.size),
                ("Shortest spatial period required (nm)", self.period),
                ("Probe semi-aperture (mrad)", self.alpha), ("Outermost beam tilt (mrad)", self.outer),
                ("Underfocus / overfocus (±nm)", self.focus), ("Nominal magnification (k×)", self.mag),
                ("Accelerating voltage (kV)", self.voltage)):
            form.addRow(name, editor)
        self.virtual = QWidget()
        edit = QHBoxLayout(self.virtual)
        edit.setContentsMargins(0,0,0,0)
        self.term, self.x, self.y = WheelSafeComboBox(), _number(0., -1e12, 1e12), _number(0., -1e12, 1e12)
        for term in TERMS:
            self.term.addItem(ALIASES.get(term,term), term)
        for widget in (self.term, _label("X / scalar (nm)"), self.x, _label("Y (nm)"), self.y):
            edit.addWidget(widget)
        form.addRow("Standard coefficient", self.virtual)
        self.description = _label("")
        acq.addWidget(self.description)
        actions = QGridLayout()
        acq.addLayout(actions)
        self.capture = QPushButton("Acquire focus pairs")
        self.import_button = QPushButton("Open TIFF series manifest…")
        self.template = QPushButton("Save acquisition plan…")
        for i, button in enumerate((self.capture, self.import_button, self.template)):
            actions.addWidget(button, i//2, i%2)
        acq.addStretch()
        view = QVBoxLayout(review)
        self.dataset = _label("No acquired image series.")
        view.addWidget(self.dataset)
        top = QHBoxLayout()
        view.addLayout(top)
        self.pair, self.order = WheelSafeComboBox(), WheelSafeComboBox()
        for n in range(1,6):
            self.order.addItem(str(n), n)
        self.order.setCurrentIndex(4)
        self.fit_button = QPushButton("Fit images jointly")
        self.keep = QPushButton("Keep as baseline")
        for w in (_label("Tilt pair"), self.pair, _label("Through order"), self.order, self.fit_button, self.keep):
            top.addWidget(w)
        graphics = pg.GraphicsLayoutWidget()
        graphics.setMinimumHeight(130)
        view.addWidget(graphics, 1)
        self.views = []
        for i, title in enumerate(("Underfocus", "Overfocus")):
            plot = graphics.addPlot(row=0, col=i, title=title)
            plot.setAspectLocked()
            plot.invertY(True)
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            im = pg.ImageItem(axisOrder="row-major")
            plot.addItem(im)
            self.views.append(im)
        self.table = QTableWidget(0,5)
        self.table.setHorizontalHeaderLabels(["Term", "Value (nm)", "Azimuth (°)", "X / scalar ± SE (nm)", "Y ± SE (nm)"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        view.addWidget(self.table, 1)
        self.route = _label("")
        view.addWidget(self.route)
        bar = QHBoxLayout()
        view.addLayout(bar)
        self.export = QPushButton("Save raw series…")
        self.save_fit = QPushButton("Save joint fit…")
        self.adjust = QPushButton("Manual controls")
        self.perturb = QPushButton("Perturb selected term")
        for w in (self.export, self.save_fit, self.adjust, self.perturb):
            bar.addWidget(w)
        self.status = _label("Ready to acquire the standard or open calibrated HAADF-STEM focus pairs.")
        root.addWidget(self.status)
        self.cancel = QPushButton("Cancel calculation")
        root.addWidget(self.cancel)
        self.mode.currentIndexChanged.connect(self._mode)
        self.term.currentIndexChanged.connect(self._load_term)
        for w in (self.x, self.y):
            w.valueChanged.connect(self._edit_term)
        self.pixel.valueChanged.connect(self._mode)
        self.size.currentIndexChanged.connect(self._mode)
        self.capture.clicked.connect(self.acquire)
        self.template.clicked.connect(self._template)
        self.import_button.clicked.connect(self._import)
        self.pair.currentIndexChanged.connect(self._draw)
        self.order.currentIndexChanged.connect(self._clear_fit)
        self.table.itemSelectionChanged.connect(self._selection)
        self.fit_button.clicked.connect(self.fit)
        self.keep.clicked.connect(self._keep_baseline)
        self.save_fit.clicked.connect(self._save_fit)
        self.export.clicked.connect(self._export)
        self.adjust.clicked.connect(self._manual)
        self.perturb.clicked.connect(self._perturb)
        self.cancel.clicked.connect(self.stop)
        self._load_term()
        self._mode()
        self._buttons()

    def _mode(self):
        column = self.mode.currentData() == "column"
        self.virtual.setEnabled(not column)
        self.voltage.setEnabled(not column)
        if column:
            if self._standard_voltage_kv is None:
                self._standard_voltage_kv = self.voltage.value()
                self.voltage.setDecimals(6)
            self._column_voltage(self.current_state())
        elif self._standard_voltage_kv is not None:
            self.voltage.setDecimals(1)
            self.voltage.setValue(self._standard_voltage_kv)
            self.voltage.setToolTip("")
            self._standard_voltage_kv = None
        model = ("Beam tilt is calibrated with the entrance deflectors. Images use the transmitted rays at the "
                 "specimen upper surface, their relative currents and local over/underfocus offsets." if column else
                 "The ideal standard starts with zero aberrations. Edit a signed coefficient to practice.")
        self.description.setText(f"{model} Three tilt rings plus the axis; 25 HAADF pairs and one on-axis focus reference. "
                                 f"Field {self.size.currentData()*self.pixel.value():.4g} nm; "
                                 f"Nyquist {0.5/self.pixel.value():.4g} nm⁻¹. Scan rotation is zero; laboratory +Y is up.")

    def _load_term(self):
        term = self.term.currentData()
        vals = self.offsets.get(term, [0.,0.])
        for i, w in enumerate((self.x, self.y)):
            w.blockSignals(True)
            w.setValue(vals[i] if i < len(vals) else 0.)
            w.blockSignals(False)
        self.y.setEnabled(bool(TERMS[term][1]))

    def _edit_term(self):
        term = self.term.currentData()
        self.offsets[term] = [self.x.value(), self.y.value()] if TERMS[term][1] else [self.x.value()]

    def _column_voltage(self, state):
        # The column may have changed while this modeless window was open.
        voltage = float(state.beam_voltage_kv)
        self.voltage.setValue(voltage)
        self.voltage.setToolTip(f"Captured column voltage {voltage} kV")
        return voltage

    def _plan(self, state=None):
        voltage = self.voltage.value()
        if self.mode.currentData() == "column":
            voltage = self._column_voltage(self.current_state() if state is None else state)
        p = make_plan(self.pixel.value(), self.alpha.value(), self.outer.value(), self.focus.value(),
                      voltage, self.mag.value()*1000, self.period.value())
        p["roi_pixels"] = self.size.currentData()
        return p

    def acquire(self):
        try:
            if self.mode.currentData() == "column":
                from temsim.probe_tableau_acquisition import column_images
                from temsim.gui.calculation_controller import estimate_calculation_memory_bytes
                state = self.current_state()
                p = self._plan(state)
                snap = capture_instrument_snapshot(state)
                def operation(cancel):
                    return "series", p, column_images(snap, p, cancel)
                claim = max(2*1024**3, int(2*estimate_calculation_memory_bytes(state, "High accuracy",
                            state.electron_gun.emitter.ray_count, state.step_mm, workflow="rays")))
            else:
                p = self._plan()
                p["origin"] = "ideal geometrical Au calibration standard"
                values = self.offsets.copy()
                p["calibration_standard_inputs_nm"] = values
                def operation(cancel):
                    return "series", p, reference_images(p, values, cancel)
                claim = max(192*1024**2, p["roi_pixels"]**2*420)
            self._run(operation, claim, "Acquiring the tilt series…")
        except Exception as exc:
            self.status.setText(str(exc))

    def _import(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open HAADF-STEM series", "", "Tableau manifest (*.json)")
        if name:
            self._run(lambda cancel: ("series", *load_images(name, cancel)),
                      512*1024**2, "Reading calibrated TIFF pairs…")

    def fit(self):
        if self.frames is not None:
            order = self.order.currentData()
            self._clear_fit()
            self._run(lambda cancel: ("fit", fit_pairs(self.plan, self.frames, order, cancel)),
                      256*1024**2, "Fitting focus-pair moments over all tilts…")

    def _run(self, operation, claim, text):
        if self.job:
            return
        self.job = _Job(operation, claim)
        self.job.signals.ready.connect(self._ready)
        self.job.signals.failed.connect(self.status.setText)
        self.job.signals.finished.connect(self._finished)
        self.status.setText(text)
        self._buttons()
        try:
            self.pool.start(self.job)
        except Exception as exc:
            self._finished()
            self.status.setText(str(exc))

    def _ready(self, data):
        if not self.job or self.job.cancellation.is_set():
            return
        if data[0] == "series":
            _, self.plan, self.frames = data
            self._clear_fit()
            self.pair.clear()
            for i, p in enumerate(self.plan["pairs"]):
                x, y = p["tilt_mrad"]
                self.pair.addItem(f"{i+1} · {x:.2f}, {y:.2f} mrad")
            self._draw_overview()
            self.dataset.setText(f"{self.plan['origin']} · {len(self.frames)} tilt pairs · "
                                 f"{self.plan['voltage_kv']:g} kV · {self.plan['pixel_nm']:g} nm/pixel · "
                                 f"{self.plan['pupil']}")
            self.tabs.setCurrentIndex(1)
            self.status.setText(f"{self.plan['origin']} · {len(self.frames)} pairs · "
                                f"{self.plan['pixel_nm']:.4g} nm/pixel · select an order and fit.")
        else:
            self.result = data[1]
            self.table.setRowCount(len(self.result["coefficients"]))
            for row, (term, r) in enumerate(self.result["coefficients"].items()):
                values = [ALIASES.get(term,term), f"{r['value_nm']:.6g}",
                          "—" if r["azimuth_deg"] is None else f"{r['azimuth_deg']:.2f}"]
                values.extend(f"{v:.5g} ± {e:.2g}" for v,e in zip(r["cartesian_nm"], r["component_se_nm"]))
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setData(Qt.UserRole, term)
                    self.table.setItem(row, col, item)
            self.table.resizeColumnsToContents()
            self.table.selectRow(0)
            r = self.result
            self.status.setText(f"Joint diagnostic · rank {r['rank']} · scaled condition {r['condition']:.3g} · "
                                f"held-out residual {r['heldout_rms_nm']:.3g} nm · {r['model_check']} · "
                                + ("focus reference checked." if r["focus_reference_relative_errors"] else "focus reference unverified."))

    def _draw(self):
        i = self.pair.currentIndex()
        if self.frames is not None and i >= 0:
            pair = self.frames[i][:2]
            levels = (min(f.min() for f in pair), max(f.max() for f in pair))
            for view, frame in zip(self.views, pair):
                view.setImage(frame, levels=levels, autoLevels=False)

    def _draw_overview(self):
        tilts, indices = np.unique(np.round([p["tilt_mrad"] for p in self.plan["pairs"]], 8),
                                   axis=0, return_index=True)
        distances = np.linalg.norm(tilts[:,None]-tilts, axis=2)
        np.fill_diagonal(distances, np.inf)
        width = .82*distances.min() if len(tilts) > 1 else 1.
        levels = (min(f.min() for pair in self.frames for f in pair[:2]),
                  max(f.max() for pair in self.frames for f in pair[:2]))
        for stage, plot in enumerate(self.overview_plots):
            plot.clear()
            for (tx,ty), i in zip(tilts, indices):
                frame = self.frames[i][stage]
                step = max(1, max(frame.shape)//80)
                # Row zero is at the top of the original camera ROI.
                im = pg.ImageItem(frame[::-step, ::step], axisOrder="row-major",
                                  autoLevels=False, levels=levels)
                h = width*frame.shape[0]/frame.shape[1]
                im.setRect(QRectF(tx-width/2,ty-h/2,width,h))
                plot.addItem(im)
            plot.autoRange()

    def _clear_fit(self):
        self.result = None
        self.table.setRowCount(0)
        self.route.clear()
        self._buttons()

    def _selected(self):
        item = self.table.item(self.table.currentRow(), 0)
        return item.data(Qt.UserRole) if item else None

    def _selection(self):
        term = self._selected()
        if term and self.result:
            text = route_text(term)
            if self.baseline_fit:
                if self._recipe() == self.baseline_fit[0]:
                    previous = self.baseline_fit[1]["coefficients"][term]["cartesian_nm"]
                    this = self.result["coefficients"][term]["cartesian_nm"]
                    delta = ", ".join(f"{b-a:+.5g}" for a,b in zip(previous,this))
                    text += f"   Change from baseline: {delta} nm (laboratory components)."
                else:
                    text += "   Baseline acquisition settings differ."
            self.route.setText(text)
        self._buttons()

    def _recipe(self):
        p = self.plan
        return (self.result["order"], *(p[k] for k in ("origin", "specimen", "pixel_nm",
                "semiangle_mrad", "voltage_kv", "row_y_sign", "scan_rotation_deg", "pupil")),
                p.get("roi_pixels"), p.get("resolution_nm"), p.get("nominal_magnification"),
                tuple(tuple(frame.shape for frame in pair) for pair in self.frames),
                [(r.get("requested_tilt_mrad", r["tilt_mrad"]), r["defocus_nm"]) for r in p["pairs"]])

    def _keep_baseline(self):
        if self.result:
            self.baseline_fit = self._recipe(), self.result
            self._selection()
            self.status.setText("Baseline retained. Reacquire after a manual change to see signed differences.")

    def _manual(self):
        term = self._selected()
        if self._is_standard():
            try:
                inputs = self.plan.get("calibration_standard_inputs_nm", {})
                offsets = {}
                for name, value in inputs.items():
                    axis = np.asarray(value, float)
                    if axis.shape != (2 if TERMS[name][1] else 1,) or not np.isfinite(axis).all():
                        raise ValueError("Invalid standard coefficient in acquisition metadata.")
                    offsets[name] = axis.tolist()
            except (AttributeError, KeyError, ValueError, TypeError) as exc:
                self.status.setText(f"Cannot restore calibration-standard inputs: {exc}")
                return
            self.offsets = offsets
            self.mode.setCurrentIndex(self.mode.findData("reference"))
            self.term.setCurrentIndex(self.term.findData(term))
            self._load_term()
            self.tabs.setCurrentIndex(0)
            self.x.setFocus()
            self.status.setText("Edit the standard's signed coefficient and acquire a new tableau."
                if "calibration_standard_inputs_nm" in self.plan else
                "This replay has no stored standard coefficients. The new standard starts at zero.")
            return
        if term == "C1" or term in SERVICE:
            self.service_requested.emit("stem_focus" if term == "C1" else SERVICE[term][0])
            self.hide()

    def _is_standard(self):
        return self.plan is not None and self.plan["origin"] == "ideal geometrical Au calibration standard"

    def _perturb(self):
        term = self._selected()
        if term:
            self.perturb_requested.emit(term)
            self.hide()

    def _buttons(self):
        busy = self.job is not None
        self.tabs.widget(0).setEnabled(not busy)
        self.order.setEnabled(not busy)
        self.fit_button.setEnabled(not busy and self.frames is not None)
        self.save_fit.setEnabled(not busy and self.result is not None)
        self.keep.setEnabled(not busy and self.result is not None)
        self.export.setEnabled(not busy and self.frames is not None)
        supported_drive = self.current_state is not None and (self._selected() in SERVICE or self._selected() == "C1")
        standard = self._is_standard()
        self.adjust.setText("Edit standard" if standard else "Manual controls")
        self.adjust.setEnabled(not busy and self._selected() is not None and (standard or supported_drive))
        self.perturb.setEnabled(not busy and self._selected() is not None)
        self.cancel.setEnabled(busy)

    def _template(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save external acquisition plan", "tableau.json", "JSON (*.json)")
        if path:
            try:
                _save_json(path, self._plan())
                self.status.setText("Plan saved. Place the matching calibrated intensity TIFFs beside it.")
            except Exception as exc:
                self.status.setText(str(exc))

    def _export(self):
        parent = QFileDialog.getExistingDirectory(self, "Save raw TIFF series in a new folder")
        if parent:
            try:
                folder = Path(parent)/f"stem-tableau-{uuid4().hex[:10]}"
                with TemporaryDirectory(dir=parent) as stage:
                    series = Path(stage)/"series"
                    series.mkdir()
                    plan = dict(self.plan, pairs=[])
                    for i, (pair, frames) in enumerate(zip(self.plan["pairs"], self.frames)):
                        row = dict(pair, images=[f"tilt-{i:02d}-under.tif", f"tilt-{i:02d}-over.tif"])
                        if "reference_image" in row:
                            row["reference_image"] = f"tilt-{i:02d}-in-focus.tif"
                        for name, image in zip(image_names(row), frames):
                            tifffile.imwrite(series/name, image, photometric="minisblack")
                        plan["pairs"].append(row)
                    _save_json(series/"tableau.json", plan)
                    series.rename(folder)
                self.status.setText(f"Saved raw series to {folder}")
            except Exception as exc:
                self.status.setText(str(exc))

    def _save_fit(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save joint image fit", "tableau-fit.json", "JSON (*.json)")
        if path:
            try:
                report = dict(schema=SCHEMA, acquisition=self.plan, fit=self.result)
                if self.baseline_fit and self._recipe() == self.baseline_fit[0]:
                    report["baseline_fit"] = self.baseline_fit[1]
                _save_json(path, report)
                self.status.setText(f"Saved image fit to {path}")
            except Exception as exc:
                self.status.setText(str(exc))

    def _finished(self):
        self.job = None
        self._buttons()

    def stop(self):
        if self.job:
            self.job.cancellation.set()
            self.status.setText("Cancelled. The last completed acquisition remains available.")

    def reject(self):
        self.stop()
        super().reject()

    def shutdown(self):
        self.stop()
        return self.pool.waitForDone(3000)
