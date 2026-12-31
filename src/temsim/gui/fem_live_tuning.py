"""Live FEM winding controls for the existing Ray Diagram dock."""
from __future__ import annotations

import math
from time import monotonic

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSlider, QVBoxLayout, QWidget,
)

from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox
from temsim.gui.fem_live_drives import live_illumination_currents, live_illumination_options
from temsim.gui.fem_live_frames import LiveFrames
from temsim.gui.fem_live_preview import PathPreview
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
        self.shared_objective = name == "OL"
        if self.shared_objective:
            self.setTitle("OL · Shared objective")
            self.setToolTip("One signed series current for both packs, before and after the specimen.")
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
        if self.shared_objective and low <= 0 <= high:
            raise ValueError("The physical OL model requires an energized objective. Exclude zero from its range.")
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
            self._origin_tick = self.slider.value()

    def _position(self, value):
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(10000*(value-self.low)/(self.high-self.low)))

    def _slide(self, index):
        # Preserve the binary64 capture exactly at its original slider tick.
        # Passing it through the decimal editor would create a tiny manual trim.
        if index == self._origin_tick:
            with QSignalBlocker(self.value):
                self.value.setValue(self.reference)
            self.edited.emit(self.reference)
        else:
            self.value.setValue(self.low + index*(self.high-self.low)/10000)

    def _edit(self, value):
        self._position(value)
        self.edited.emit(min(self.high, max(self.low, value)))


class FEMLiveTuning(QWidget):
    """Serialize physical trials and collapse edits to the last value per lens."""

    drive_edited = Signal()

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.frames = LiveFrames(page)
        self.preview = PathPreview(self)
        self.preview.ready.connect(self._preview)
        self.preview.tracking.connect(self._tracking)
        self.preview.unavailable.connect(self._preview_note)
        self.preview.warmed.connect(self._warmed)
        self.preview.fitted.connect(self._fitted)
        self.preview_seconds = None
        self._latest_paths = None
        self._reused = False
        self._checking = None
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
        box.addWidget(_label("OL drives both sides of the specimen. Image edits reuse the beam. "
                             "X/Y are normal and skew. Small single-drive previews may be interpolated. "
                             "Counts always use full transport."))
        page.live_reset.connect(self.reset)
        page.job_state_changed.connect(self._schedule)
        page.illumination_changed.connect(self._schedule)
        page.projector.changed.connect(self._projection_changed)
        page.projector.preview_ready.connect(self._matched)
        page.projector.prepare_live.connect(self._prime)
        page.projector.job_finished.connect(self._prime_finished)
        page.projector.job_finished.connect(self._schedule)
        page.status_changed.connect(self._progress)
        page.projector.apply.clicked.connect(self.reset)
        self._buttons()

    def showEvent(self, event):
        super().showEvent(event)
        self._prime_available()

    def _prime_available(self):
        # A verified, already open projection has no in-flight worker to
        # signal prepare_live. Start while the user chooses the controls.
        if (self.isVisible() and not self.captured and not self.preview.worker
                and self.page.projection and self.page.projector.output
                and self.page._active and live_projector_currents(self.page.projector)):
            self._prime(self.page.projection)

    def _prime(self, packet):
        # Overlap imports, compilation and field preparation with the first
        # population trace. No path is displayed until a real live capture.
        if self.captured or not self.page._active or not live_illumination_currents(self.page):
            return
        self.preview.close()
        try:
            self.preview.prepare(self.page, {}, initial=packet)
            if self.preview.worker:
                # The projection job has matched specimen IDs but has not
                # finished counting the full population yet. Check ranges
                # now. Only adopt() can promote this private preparation.
                from temsim.fem.projection_state import freeze_projection, live_drives
                projected = live_drives(freeze_projection(packet[0]))
                names = dict.fromkeys((*live_illumination_currents(self.page), *projected))
                self.preview.prepare_drives((None, name) for name in names)
        except (OSError, ValueError, KeyError, TypeError):
            self.preview.close()

    def _prime_finished(self, accepted):
        if self.preview.priming and not accepted:
            self.preview.close()
        elif self.preview.priming and self.preview.worker:
            worker = self.preview.worker
            worker.write(b'{"projection_finished":true}\n')
            # Sample the headroom left by projection before the next drag.
            # A slow or replaced worker must never delay or wake a new one.
            def recheck():
                if worker is self.preview.worker:
                    worker.write(b'{"recheck_capacity":true}\n')

            QTimer.singleShot(400, self, recheck)

    def _warmed(self):
        if self.armed and not self.running and not self.pending:
            if not self.preview.warm_drives and not self.preview.warming:
                self._fitted(self.preview.prepared_count)
            else:
                self.status.setText("Live preview ready. Checking local ranges in the background. "
                                    "Move a slider or enter a current in A.")

    def _fitted(self, count):
        if self.armed and not self.running and not self.pending:
            self.status.setText(f"Live preview ready. {count} of {len(self.rows)} local ranges checked "
                                "for interpolation. Other edits use numerical tracing.")

    def _preview_note(self, text):
        self.activity.setToolTip(text)

    def _matched(self, packet):
        if not self.pending and self.running and self.page.ray_paths is not None:
            self._preview((self.page.ray_paths, packet))

    def _tracking(self, packet, currents):
        if any(row.slider.isSliderDown() for row in self.rows.values()):
            self._preview(packet, tracking=currents)

    def _preview(self, packet, *, tracking=None):
        p = self.page
        if (not self.armed or not p._active or self._context != self._identity()
                or not (self.running or self.pending) or p.ray_paths is None):
            return
        if tracking is None:
            self._latest_paths = packet
        first = p._preview is None
        if self._view is None and p._curves:
            self._view = p.plot.viewRange(), p.beam_panel.z_spin.value()
        p._draw_rays(preview=packet)
        if packet[1] and packet[1][0].get("preview_only"):
            drives = tracking if tracking is not None else self.preview.values
            p._set_image_currents({name.removeprefix("Image "): value
                                   for (side, name), value in drives.items()
                                   if side == "Projection" and name.startswith("Image ")}, live=True)
        if self._view and p.plot.viewRange() != self._view[0]:
            (x, y), _ = self._view
            p.plot.setRange(xRange=x, yRange=y, padding=0)
        if first and p.plot.isVisible():
            # Present the first packet before other dock widgets and their
            # summaries reflow. Later frames coalesce through Qt normally.
            p.plot.viewport().repaint()
        if tracking is not None:
            # Limit layout work even when every winding has a slider.
            changed = [k for k, row in self.rows.items() if row.slider.isSliderDown() and k in tracking]
            if len(changed) > 2:
                # The values are already visible on the individual sliders.
                # Do not resize the scroll area to fit a list of all drives.
                values = f"{len(changed)} windings changing together"
            else:
                values = ", ".join(f"{k[1]} {tracking[k]:+.12g} A" for k in changed)
            kind = ("Interpolated paths" if self.preview.estimated else
                    "Field superposition" if self.preview.field_trace else "Intermediate paths")
            self.context.setText(f"{kind} · {values}")
            self.status.setText("Following drag. Newer settings queued. Full counts pending.")
            return
        if self.preview_seconds is None:
            self.preview_seconds = monotonic()-self._last_edit
        # Avoid reflowing the entire dock for each change of the timer digits.
        # Publish the measured time on the normal activity tick after a pause.
        description = ("Interpolated paths" if self.preview.estimated else
                       "Field superposition" if self.preview.field_trace else "Matched paths")
        self.context.setText(f"{description} · Full detector counts pending.")
        self.status.setText("Live preview active. Verifying the full population…")

    def _schedule(self, *_):
        self.settle.start()

    def _projection_changed(self, projection):
        if projection is None and self.preview.priming:
            self.preview.close()
        if projection is not None:
            self._prime_available()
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
        if (self.preview_seconds is not None and p._preview and not self.pending
                and monotonic()-self._last_edit > self.preview_seconds + .5):
            kind = ("Interpolated preview" if self.preview.estimated else
                    "Field preview" if self.preview.field_trace else "Preview")
            self.context.setText(f"{kind} in {self.preview_seconds:.3f} s · Full detector counts pending.")
        stage = ("Checking stored FEM result" if self._checking else
                 "Projecting specimen arrivals" if p.projector.worker is not None else
                 "Tracing illumination" if p._trial is not None else "Preparing FEM fields")
        queued = f" · {len(self.pending)} queued" if self.pending else ""
        self.activity.setText(f"{stage} · {monotonic()-self._started:.0f} s{queued}")
        self.activity.show()

    def _busy(self):
        p = self.page
        return (self._checking is not None or p._load_token is not None or p._trial is not None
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

    def _discard_preview(self):
        self._latest_paths = None
        p = self.page
        if p._preview and p.ray_paths:
            p._draw_rays()
            p._sync_validation()
            if self._view and p._curves:
                (x, y), z = self._view
                p.plot.setRange(xRange=x, yRange=y, padding=0)
                p.beam_panel.select_z(z)
            self._view = None

    def reset(self, *_):
        self._checking = None
        self.preview.close()
        self.frames.clear()
        self._discard_preview()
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
        running = bool(self.running) and self._checking is None
        self.reset()
        if running:
            self.page.cancel_run()
        self.status.setText("Live tuning cancelled. Unsubmitted edits were discarded.")

    def _capture(self):
        try:
            if self.running or self._busy():
                return
            currents = self._currents()
            warm = self.preview.adopt(self.page, currents)
            if not warm:
                self.reset()
            self.captured = currents
            if not self.captured:
                raise ValueError("Select Plan B Nanoprobe Normal or Microprobe and complete the illumination trace.")
            self._context = self._identity()
            if not warm:
                self.preview.prepare(self.page, self.captured)
            self.frames.remember()
            for key, value in self.captured.items():
                label = "Shared objective · OL" if key[1] == "OL" else f"{key[0]} · {key[1]}"
                self.choice.addItem(f"{label}  ({value:+.8g} A)", key)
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
        row.released.connect(self._release)
        self.preview.prepare_drives(self.rows)
        self._buttons()

    def _remove(self, key):
        row = self.rows.pop(key)
        self.listing.removeWidget(row)
        row.deleteLater()
        self.preview.prepare_drives(self.rows)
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
            self.preview.prepare_drives(self.rows)
            if self.preview.active:
                self._warmed()
            elif self.preview.worker:
                self.status.setText("Preparing live paths. Full transport is available.")
            else:
                self.status.setText("Live tuning ready. Move a slider or enter a current in A.")
            self._buttons()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.setText(str(exc))

    def _queue(self, key, value):
        if not self.armed or key not in self.rows:
            return
        if not self.pending:
            self.drive_edited.emit()
        self.pending[key] = value
        self._latest_paths = None
        self.preview_seconds = None
        self.preview.edit(key, value, dragging=self.rows[key].slider.isSliderDown())
        self._last_edit = monotonic()
        self.timer.start()
        if not self.page._preview and len(self.pending) == 1:
            self.status.setText("Current changes queued. Waiting for updated paths.")

    def _release(self):
        if self.armed:
            self.preview.release()
            # Let a pending display packet reach the viewport before a new
            # population starts changing the dock layout. The last input may
            # have been held long enough for the inactivity timer to expire.
            if self.preview.busy and self.pending and not self.running:
                self.timer.start()
                return
        self._submit()

    def _submit(self):
        self.timer.stop()
        if (not self.armed or not self.pending or self.running or self._busy()
                or any(row.slider.isSliderDown() for row in self.rows.values())):
            # release() will submit the final joint setting. A long paint or
            # a pause with the button down must not launch an obsolete job.
            return
        p = self.page
        try:
            current = self._currents()
            if self._context != self._identity() or not self.pending.keys() <= current.keys():
                raise ValueError("The active beam or projection changed. Capture again.")
            self.pending = {k: v for k, v in self.pending.items() if current[k] != v}
            if not self.pending:
                self._discard_preview()
                self._schedule()
                self.status.setText("The displayed frame already uses these currents.")
                return
            # New illumination must arrive before a simultaneous projection edit
            # can use it. The two commands always have separate provenance.
            side = "Illumination" if any(k[0] == "Illumination" for k in self.pending) else "Projection"
            self.running = {k: self.pending.pop(k) for k in tuple(self.pending) if k[0] == side}
            edits = {k[1]: v for k, v in self.running.items()}
            if p._curves and not p._preview:
                self._view = p.plot.viewRange(), p.beam_panel.z_spin.value()
            self._buttons()
            self._reused = False
            check = self.frames.lookup(side, edits)
            if check:
                self._checking = check
                check.signals.finished.connect(self._checked)
                QThreadPool.globalInstance().start(check)
            else:
                self._trace(side, edits)
            self._schedule()
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            self._failed(str(exc))

    def _trace(self, side, edits):
        if side == "Illumination":
            self.page._run_illumination(*live_illumination_options(self.page, edits))
        else:
            self.page._hold_live_axes = self.preview.active and not self.page._preview
            try:
                apply_live_projector(self.page.projector, edits)
            finally:
                self.page._hold_live_axes = False

    @Slot(object, bool)
    def _checked(self, job, valid):
        if job is not self._checking:
            return
        self._checking = None
        try:
            if (not self.armed or not self.page._active or self._busy()
                    or self.page.result is not job.inputs.result or self._context != self._identity()):
                raise ValueError("Beam or projection changed during verification. Capture again.")
            edits = {k[1]: v for k, v in self.running.items()}
            self._reused = valid and self.frames.restore(job.side, edits, checked=job)
            if not self._reused:
                self._trace(job.side, edits)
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
            # An older solve can replace the plot between column and relay.
            # Keep the newest matched paths visible through both stages.
            if (self.running or self.pending) and self._latest_paths and not p._preview:
                self._preview(self._latest_paths)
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
                if not self.pending:
                    self._latest_paths = self._view = None
                if not self._reused:
                    self.frames.remember()
                self.running.clear()
                note = (p.projection[0].get("receiver_error") if p.projection else None)
                if self.pending:
                    self.status.setText("Intermediate frame. Newer settings are queued.")
                else:
                    label = "Exact session result restored" if self._reused else "Ray diagram updated"
                    notice = ("Captured calibration restored." if self._reused and self.frames.restored_calibration
                              else note or "Specimen readout is separate.")
                    self.status.setText(f"{label} in {monotonic()-self._last_edit:.2f} s. " + notice)
                self._buttons()
            if self.pending and not self.timer.isActive():
                self._submit()
            if (self.pending or self._busy()) and self._latest_paths and not p._preview:
                self._preview(self._latest_paths)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._failed(str(exc))
