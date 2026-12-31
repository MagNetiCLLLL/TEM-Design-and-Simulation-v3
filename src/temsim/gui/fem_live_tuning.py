"""Live FEM winding controls for the existing Ray Diagram dock."""
from __future__ import annotations

import math
from time import monotonic

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSlider, QVBoxLayout, QWidget,
)

from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox
from temsim.gui.fem_live_drives import live_illumination_currents, live_illumination_options
from temsim.gui.fem_live_projection import apply_live_projector, live_projector_currents


def _label(text=""):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


def _row(layout, *widgets):
    row = QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    layout.addLayout(row)


class _Drive(QGroupBox):
    """One bounded, signed current. Only an actual edit creates a command."""
    edited = Signal(float)
    released = Signal()

    def __init__(self, key, reference):
        family, name = key
        super().__init__(f"{family} · {name}")
        self.reference = reference
        box = QVBoxLayout(self)
        span = max(abs(reference) * .01, .001)
        self.minimum = QLineEdit(f"{max(-1e6, reference - span):.15g}")
        self.maximum = QLineEdit(f"{min(1e6, reference + span):.15g}")
        self.remove = QPushButton("Remove")
        self.limits = QWidget()
        fields = QVBoxLayout(self.limits)
        fields.setContentsMargins(0, 0, 0, 0)
        _row(fields, QLabel("Min (A)"), self.minimum, self.remove)
        _row(fields, QLabel("Max (A)"), self.maximum)
        box.addWidget(self.limits)
        self.span_label = _label()
        box.addWidget(self.span_label)
        self.accepted = _label(f"Captured {reference:+.12g} A")
        box.addWidget(self.accepted)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 10000)
        self.value = WheelSafeDoubleSpinBox()
        self.value.setDecimals(14)
        self.value.setKeyboardTracking(False)
        self.value.setSuffix(" A")
        self.value.setAccessibleName(f"{family} {name} current in amperes")
        self.slider.setAccessibleName(f"{family} {name} current")
        _row(box, self.slider, self.value)
        self.slider.valueChanged.connect(self._slide)
        self.slider.sliderReleased.connect(self.released)
        self.value.valueChanged.connect(self._edit)
        self.arm(False)

    def bounds(self, current):
        try:
            low, high = float(self.minimum.text()), float(self.maximum.text())
        except ValueError:
            raise ValueError(f"{self.title()} needs numeric limits in amperes.") from None
        if not -1e6 <= low < high <= 1e6 or high-low < 1.e-12 or not low <= current <= high:
            raise ValueError(f"{self.title()} needs distinct limits within ±10⁶ A containing {current:+.15g} A.")
        return low, high

    def arm(self, enabled, current=None):
        self.limits.setVisible(not enabled)
        self.span_label.setVisible(enabled)
        self.slider.setVisible(enabled)
        self.value.setVisible(enabled)
        if enabled:
            self.low, self.high = self.bounds(current)
            self.span_label.setText(f"Range {self.low:+.10g} to {self.high:+.10g} A")
            with QSignalBlocker(self.value):
                self.value.setRange(self.low, self.high)
                self.value.setSingleStep((self.high-self.low)/1000)
                self.value.setValue(current)
            self._position(current)

    def _position(self, value):
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(10000*(value-self.low)/(self.high-self.low)))

    def _slide(self, index):
        self.value.setValue(self.low + index*(self.high-self.low)/10000)

    def _edit(self, value):
        self._position(value)
        self.edited.emit(min(self.high, max(self.low, value)))


class FEMLiveTuning(QWidget):
    """Serialize physical trials and collapse edits to the last value per lens."""

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.setObjectName("femLiveTuning")
        self.rows = {}
        self.captured = {}
        self.pending = {}
        self.running = {}
        self.armed = False
        self._context = None
        self._view = None
        self._last_edit = 0.
        self.timer = QTimer(self, singleShot=True, interval=180)
        self.timer.timeout.connect(self._submit)
        # ProjectorBar emits changed(None) before it installs its new worker.
        # Recheck readiness after all synchronous slots have returned.
        self.settle = QTimer(self, singleShot=True, interval=0)
        self.settle.timeout.connect(self._refresh)
        box = QVBoxLayout(self)
        title = QLabel("Hard-Edge Lens FEM")
        title.setStyleSheet("font-weight: 600")
        box.addWidget(title)
        self.context = _label()
        box.addWidget(self.context)
        self.capture = QPushButton("Capture current settings")
        self.capture.clicked.connect(self._capture)
        self.stop = QPushButton("Cancel live tuning")
        self.stop.clicked.connect(self._cancel)
        _row(box, self.capture, self.stop)
        self.choice = WheelSafeComboBox()
        self.choice.setAccessibleName("FEM winding")
        self.choice.setMinimumContentsLength(16)
        self.choice.setSizeAdjustPolicy(WheelSafeComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.add = QPushButton("Add range")
        self.add.clicked.connect(self._add)
        _row(box, self.choice, self.add)
        self.live_start = QPushButton("Start live tuning")
        self.live_start.clicked.connect(self._start)
        box.addWidget(self.live_start)
        self.status = _label("Waiting for a completed Plan B illumination trace.")
        box.addWidget(self.status)
        self.activity = _label()
        self.activity.hide()
        box.addWidget(self.activity)
        self.clock = QTimer(self, interval=500)
        self.clock.timeout.connect(self._update_activity)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        column = QWidget()
        self.listing = QVBoxLayout(column)
        self.listing.setContentsMargins(2, 2, 2, 2)
        self.listing.addStretch()
        self.area.setWidget(column)
        box.addWidget(self.area, 1)
        box.addWidget(_label("Illumination retraces the beam at the held projection currents. "
                             "Projection uses the current specimen arrivals. The main objective stays fixed."))
        page.live_reset.connect(self.reset)
        page.job_state_changed.connect(self._schedule)
        page.illumination_changed.connect(self._schedule)
        page.projector.changed.connect(self._projection_changed)
        page.projector.job_finished.connect(self._schedule)
        page.status_changed.connect(self._progress)
        page.projector.apply.clicked.connect(self.reset)
        self._buttons()

    def _schedule(self, *_):
        self.settle.start()

    def _projection_changed(self, projection):
        if self.captured and not self.running and projection is None:
            self.reset()
        self._schedule()

    def _progress(self, text):
        if self.running and text.startswith("Tracing illumination") and "{" not in text:
            self.activity.setToolTip(text)

    def _update_activity(self):
        p = self.page
        if not self._busy():
            self.clock.stop()
            self.activity.hide()
            return
        if not self.clock.isActive():
            self._started = monotonic()
            self.clock.start()
        stage = ("Projecting specimen arrivals" if p.projector.worker is not None else
                 "Tracing illumination" if p._trial is not None else "Preparing FEM fields")
        queued = f" · {len(self.pending)} queued" if self.pending else ""
        self.activity.setText(f"{stage} · {monotonic()-self._started:.0f} s{queued}")
        self.activity.show()

    def _busy(self):
        p = self.page
        return (p._load_token is not None or p._trial is not None
                or p.process.state() != QProcess.NotRunning or p.projector.worker is not None)

    def _identity(self):
        p = self.page
        return p.total_field_manifest, p.illumination_mode, p.projector._controls()

    def _currents(self):
        p = self.page
        if not p._active or not p.retrace.isEnabled() or not p.trial_directory:
            return {}
        upstream = live_illumination_currents(p)
        if not upstream:
            return {}
        currents = {("Illumination", k): v for k, v in upstream.items()}
        if p.projection is not None:
            currents.update({("Projection", k): v for k, v in live_projector_currents(p.projector).items()})
        return currents

    def _buttons(self):
        ready = self.page._active and self.page.trial_directory is not None and not self._busy()
        self.capture.setEnabled(ready and not self.running)
        self.stop.setEnabled(self.armed)
        for widget in (self.choice, self.add, self.live_start):
            widget.setVisible(not self.armed)
        self.choice.setEnabled(bool(self.captured) and not self.armed)
        self.add.setEnabled(self.choice.isEnabled())
        self.live_start.setEnabled(bool(self.rows) and not self.armed and ready)

    def reset(self, *_):
        self.timer.stop()
        self.settle.stop()
        self.clock.stop()
        self.activity.hide()
        self.activity.setToolTip("")
        self.pending.clear()
        self.running.clear()
        self.armed = False
        self._view = self._context = None
        self.captured.clear()
        self.choice.clear()
        for widget in self.rows.values():
            self.listing.removeWidget(widget)
            widget.hide()
            widget.deleteLater()
        self.rows.clear()
        self.context.clear()
        self.status.setText("Capture the completed Plan B settings to tune a winding.")
        self._buttons()

    def _cancel(self):
        running = bool(self.running)
        self.reset()
        if running:
            self.page.cancel_run()
        self.status.setText("Live tuning cancelled. Unsubmitted edits were discarded.")

    def _capture(self):
        try:
            if self.running or self._busy():
                return
            self.reset()
            self.captured = self._currents()
            if not self.captured:
                raise ValueError("Select Plan B Nanoprobe Normal or Microprobe and complete the illumination trace.")
            self._context = self._identity()
            for key, value in self.captured.items():
                self.choice.addItem(f"{key[0]} · {key[1]}  ({value:+.8g} A)", key)
            self.status.setText("Add signed current ranges, then start live tuning."
                                + ("" if any(k[0] == "Projection" for k in self.captured) else
                                   " Projection needs a completed linear B relay."))
            self._refresh()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._failed(str(exc))

    def _add(self):
        key = self.choice.currentData()
        if self.armed or key not in self.captured:
            return
        if key in self.rows:
            self.area.ensureWidgetVisible(self.rows[key])
            return
        row = self.rows[key] = _Drive(key, self.captured[key])
        self.listing.insertWidget(self.listing.count()-1, row)
        row.remove.clicked.connect(lambda: self._remove(key))
        row.edited.connect(lambda value: self._queue(key, value))
        row.released.connect(self._submit)
        self._buttons()

    def _remove(self, key):
        row = self.rows.pop(key)
        self.listing.removeWidget(row)
        row.deleteLater()
        self._buttons()

    def _start(self):
        try:
            if self._busy() or self.armed or not self.rows:
                return
            actual = self._currents()
            if self._context != self._identity() or any(actual.get(k) != self.captured[k] for k in self.rows):
                raise ValueError("Instrument settings changed. Capture again.")
            for key, row in self.rows.items():
                row.bounds(actual[key])
            for key, row in self.rows.items():
                row.arm(True, actual[key])
            self.armed = True
            self.status.setText("Live tuning ready. Move a slider or enter a current in A.")
            self._buttons()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.setText(str(exc))

    def _queue(self, key, value):
        if not self.armed or key not in self.rows:
            return
        self.pending[key] = value
        self._last_edit = monotonic()
        self.timer.start()
        self.status.setText("Current changes queued. Waiting for updated paths.")

    def _submit(self):
        self.timer.stop()
        if not self.armed or not self.pending or self.running or self._busy():
            return
        p = self.page
        try:
            current = self._currents()
            if self._context != self._identity() or not self.pending.keys() <= current.keys():
                raise ValueError("The active beam or projection changed. Capture again.")
            self.pending = {k: v for k, v in self.pending.items() if current[k] != v}
            if not self.pending:
                self.status.setText("The displayed frame already uses these currents.")
                return
            # New illumination must arrive before a simultaneous projection edit
            # can use it. The two commands always have separate provenance.
            side = "Illumination" if any(k[0] == "Illumination" for k in self.pending) else "Projection"
            self.running = {k: self.pending.pop(k) for k in tuple(self.pending) if k[0] == side}
            edits = {k[1]: v for k, v in self.running.items()}
            if p._curves:
                self._view = p.plot.viewRange(), p.beam_panel.z_spin.value()
            self._buttons()
            if side == "Illumination":
                p._run_illumination(*live_illumination_options(p, edits))
            else:
                apply_live_projector(p.projector, edits)
            self._schedule()
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            self._failed(str(exc))

    def _failed(self, reason):
        self.reset()
        self.status.setText(f"Live tuning stopped. {reason}")

    def _refresh(self):
        self._buttons()
        self._update_activity()
        p = self.page
        if not p._active:
            return
        if self._busy():
            if p.projector.worker is not None and self.running:
                self.status.setText("Tracing projection at fixed currents…" +
                                    (" New settings queued." if self.pending else ""))
            return
        if p.result and p.trial_directory:
            from temsim.gui.illumination_controls import MODES
            mode = MODES.get(p.illumination_mode, p.illumination_mode)
            context = (f"{mode} · {p.result['emitted']:,} emitted · "
                       f"{p.result['sample']:,} at specimen · {p.result['sample_nA']*1000:.5g} pA")
            if p.projection and "detector_rays" in p.projection[0]:
                data = p.projection[0]
                context += (f"\nOpen beam · {data['detector_rays']:,} hits · {data['detector_pA']:.5g} pA "
                            f"at {data['geometry']['detector'].replace('_', ' ')}")
            self.context.setText(context)
        if not self.captured:
            return
        if self._context != self._identity():
            self.reset()
            return
        try:
            if self.running:
                actual = self._currents()
                if any(key not in actual or not math.isclose(actual[key], value, rel_tol=1e-13)
                       for key, value in self.running.items()):
                    source = p.status if next(iter(self.running))[0] == "Illumination" else p.projector.info
                    raise ValueError(source.text()[-360:] or "Requested currents were not confirmed.")
                if p.projector.mode.currentData() and not p.projection:
                    raise ValueError("Illumination updated. " + p.projector.info.text()[-320:])
                for key, row in self.rows.items():
                    if key in actual:
                        row.accepted.setText(f"Applied {actual[key]:+.12g} A")
                if self._view and p._curves:
                    (x, y), z = self._view
                    p.plot.setRange(xRange=x, yRange=y, padding=0)
                    p.beam_panel.select_z(z)
                self._view = None
                self.running.clear()
                note = (p.projection[0].get("receiver_error") if p.projection else None)
                if self.pending:
                    self.status.setText("Intermediate frame. Newer settings are queued.")
                else:
                    self.status.setText(f"Ray diagram updated in {monotonic()-self._last_edit:.2f} s. "
                                        + (note or "Specimen readout is separate."))
                self._buttons()
            if self.pending and not self.timer.isActive():
                self._submit()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._failed(str(exc))
