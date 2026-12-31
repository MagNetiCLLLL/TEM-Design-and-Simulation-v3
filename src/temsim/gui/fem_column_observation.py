"""The FEM column's specimen holder and shared physical receiver display."""
from __future__ import annotations

from pathlib import Path
import sys
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QProcess, QRectF, QSignalBlocker, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from temsim.branding import application_cache_root
from temsim.fem.column_receiver import NANO, RECEIVERS, read, settings
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from temsim.paths import bundled_root


READOUT_NAMES = {"flu_screen": "Flu screen", "camera": "Camera", "haadf": "HAADF", "df": "DF", "bf": "BF"}


_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile, EOFError)


class ColumnObservation(QObject):
    """One holder, one bound projection and one current frame, across all column views."""

    holder_changed = Signal()
    receiver_changed = Signal()
    changed = Signal()
    notice = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.receiver = "flu_screen"
        self.inserted = False
        self.thickness_nm = 4.
        self.seed = 731
        self.beam = self.worker = self.record = self.image = self.output = None
        self.message = "Waiting for the Nanoprobe beam."
        self._cache = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._observe)

    def make_view(self, parent=None):
        return ReceiverView(self, parent)

    @property
    def specimen(self):
        return settings("amorphous_carbon" if self.inserted else "vacuum", self.thickness_nm, self.seed)

    def set_receiver(self, receiver):
        if receiver not in RECEIVERS:
            raise ValueError("Unknown physical readout")
        if receiver != self.receiver:
            self.receiver = receiver
            if self.beam:
                self._refresh()
            else:
                self._clear("Waiting for the active projection.")
            self.receiver_changed.emit()

    def set_holder(self, inserted, thickness_nm, seed):
        was = self.specimen
        self.inserted, self.thickness_nm, self.seed = inserted, thickness_nm, seed
        self.holder_changed.emit()
        if self.specimen != was and self.beam:
            self._refresh()
        elif not self.beam:
            self._clear("Waiting for a calibrated Nanoprobe projection.")

    def _stop(self):
        self._timer.stop()
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.kill()
            worker.waitForFinished(3000)
            worker.deleteLater()

    def _clear(self, text):
        self.record = self.image = self.output = None
        self.message = text
        self.changed.emit()

    def reset(self, text="Select Nanoprobe and calibrate imaging or diffraction at the screen or camera."):
        self._stop()
        self._cache.clear()
        self.beam = None
        self._clear(text)

    def cancel(self):
        if self.worker is not None or self._timer.isActive():
            self._stop()
            self._clear("Receiver update cancelled. Change the holder or recalibrate to resume.")

    def bind(self, manifest, trial, folder, receipt):
        self.reset()
        if (receipt is None or not trial or not folder or receipt.get("illumination_mode") not in NANO
                or receipt["calibration"]["mode"] not in ("diffraction", "imaging")
                or receipt["geometry"]["detector"] not in ("flu_screen", "camera")):
            return
        if receipt.get("receiver_error"):
            self._clear(receipt["receiver_error"])
            return
        self.beam = (manifest, Path(trial), Path(folder), receipt)
        self._refresh()

    def _refresh(self):
        self._stop()
        self._clear("Updating the receiver for the current specimen…")
        # Collapse consecutive changes of thickness or foil realization.
        self._timer.start(180)

    def _progress(self, worker):
        if worker is not self.worker:
            return
        lines = bytes(worker.readAllStandardOutput()).decode(errors="replace").strip().splitlines()
        if lines:
            self.message = lines[-1][-460:]
            self.changed.emit()

    def _show(self, output, specimen):
        self.record, self.image = read(output, self.beam[3], specimen, receiver=self.receiver)
        self.output, self.message = output, ""
        self.changed.emit()

    def _observe(self):
        if self.beam is None:
            return
        manifest, trial, folder, receipt = self.beam
        specimen = self.specimen
        key = self.receiver, tuple(specimen.values())
        if key in self._cache:
            try:
                self._show(self._cache[key], specimen)
                return
            except _ERRORS:
                self._cache.pop(key)
        output = application_cache_root("fem_receiver")/uuid4().hex
        script = bundled_root()/"tools/nanoprobe_total_field/column_receiver.py"
        args = ["-u", str(script), str(output), "--profile", str(manifest), "--illumination", str(trial),
                "--projection", str(folder), "--specimen", specimen["specimen"], "--receiver", self.receiver]
        if self.inserted:
            args += ["--thickness-nm", str(self.thickness_nm), "--seed", str(self.seed)]
        self.worker = worker = QProcess(self)
        worker.setProcessChannelMode(QProcess.MergedChannels)

        def finished(code, status):
            if self.worker is not worker:
                return
            self._progress(worker)
            self.worker = None
            worker.deleteLater()
            try:
                if code or status != QProcess.NormalExit:
                    raise ValueError(worker.errorString() if status == QProcess.CrashExit else self.message)
                self._show(output, specimen)
                self._cache[key] = output
            except _ERRORS as exc:
                self._clear(f"Receiver unavailable. {exc}")
                self.notice.emit(self.message)

        worker.readyReadStandardOutput.connect(lambda: self._progress(worker))
        worker.finished.connect(finished)
        worker.errorOccurred.connect(lambda error: finished(1, QProcess.CrashExit)
                                     if error == QProcess.FailedToStart else None)
        worker.start(sys.executable, args)


class Holder(QWidget):
    """The Sample tab owns the only editor for the FEM specimen."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        box.addLayout(row)
        row.addWidget(QLabel("Sample"))
        self.material = WheelSafeComboBox()
        self.material.setObjectName("femSpecimenMaterial")
        self.material.addItem("Vacuum", "vacuum")
        self.material.addItem("Amorphous carbon", "amorphous_carbon")
        row.addWidget(self.material)
        self.inserted = QCheckBox("Inserted")
        self.inserted.setObjectName("femSpecimenInserted")
        self.inserted.setToolTip("Insert the selected foil at the specimen plane. Uncheck to return to vacuum.")
        row.addWidget(self.inserted)
        self.thickness = WheelSafeDoubleSpinBox()
        self.thickness.setObjectName("femSpecimenThickness")
        self.thickness.setKeyboardTracking(False)
        self.thickness.setRange(.5, 16.)
        self.thickness.setSingleStep(.5)
        self.thickness.setSuffix(" nm")
        row.addWidget(QLabel("Thickness"))
        row.addWidget(self.thickness)
        self.seed = WheelSafeSpinBox()
        self.seed.setObjectName("femSpecimenSeed")
        self.seed.setKeyboardTracking(False)
        self.seed.setRange(0, 2147483647)
        self.seed.setToolTip("The same seed and thickness reproduce the same carbon volume.")
        row.addWidget(QLabel("Film seed"))
        row.addWidget(self.seed)
        self.summary = QLabel()
        row.addWidget(self.summary)
        row.addStretch()
        help_text = QLabel("Insert the film to scatter the incident wave. Retract it to restore the vacuum "
                           "beam. Both use the current projection and receiver. The film uses a static "
                           "three-dimensional carbon distribution and elastic multislice propagation.")
        help_text.setWordWrap(True)
        box.addWidget(help_text)
        self.material.currentIndexChanged.connect(lambda index: self.inserted.setChecked(index == 1))
        self.inserted.toggled.connect(self._edit)
        self.thickness.valueChanged.connect(self._edit)
        self.seed.valueChanged.connect(self._edit)
        state.holder_changed.connect(self._sync)
        self._sync()

    def _edit(self):
        self.state.set_holder(self.inserted.isChecked(), self.thickness.value(), self.seed.value())

    def _sync(self):
        with QSignalBlocker(self.inserted), QSignalBlocker(self.thickness), QSignalBlocker(self.seed):
            self.inserted.setChecked(self.state.inserted)
            self.thickness.setValue(self.state.thickness_nm)
            self.seed.setValue(self.state.seed)
        with QSignalBlocker(self.material):
            self.material.setCurrentIndex(int(self.state.inserted))
        self.summary.setText("In beam" if self.state.inserted else "Retracted")


class ReceiverView(QWidget):
    """Physical receiver coordinates, common to Sample, Column Rays and Camera / screen."""
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.title = QLabel()
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.fit = QPushButton("Fit")
        self.fit.clicked.connect(self._fit)
        self.blur = QCheckBox("Phosphor PSF")
        self.blur.toggled.connect(self._display)
        self.stretch = QCheckBox("Contrast")
        self.stretch.setToolTip("Stretch the populated range without changing stored electron counts.")
        self.stretch.setChecked(True)
        self.stretch.toggled.connect(self._display)
        self.files = QPushButton("Files")
        self.files.clicked.connect(self._open)
        for w in (self.fit, self.stretch, self.blur, self.files):
            row.addWidget(w)
        row.addStretch()
        self.plot = pg.PlotWidget(background="#050816")
        self.plot.setMenuEnabled(False)
        self.plot.setAspectLocked()
        self.plot.disableAutoRange()
        self.plot.setMinimumHeight(140)
        self.plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plot.setLabel("bottom", "X (mm)")
        self.plot.setLabel("left", "Y (mm)")
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        layout.addWidget(self.plot, 1)
        self.integral = QLabel()
        self.integral.setAlignment(Qt.AlignCenter)
        self.integral.hide()
        layout.addWidget(self.integral, 1)
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        self.counts.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.counts)
        self._last = None
        self._extent = None
        state.changed.connect(self._refresh)
        self._refresh()

    def _open(self):
        if self.state.output:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.state.output)))

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh()

    def _refresh(self):
        record = self.state.record
        integral = bool(record and record["detector"] in ("haadf", "df", "bf"))
        self.integral.setVisible(integral)
        self.plot.setVisible(not integral)
        self.files.setEnabled(record is not None)
        for w in (self.stretch, self.fit):
            w.setVisible(not integral)
            w.setEnabled(record is not None)
        self._psf_available = bool(record and record.get("psf_yx_mm") and
                                   6.*max(record["psf_yx_mm"]) <= len(self.state.image)*record["pitch_um"]*.001)
        self.blur.setVisible(self._psf_available)
        if record is None:
            self.title.setText(self.state.message)
            self.image.clear()
            self.counts.clear()
            return
        name = READOUT_NAMES[record["detector"]]
        foil = record["specimen"]
        sample = "Vacuum" if not foil["thickness_nm"] else f"Amorphous carbon · {foil['thickness_nm']:g} nm"
        scale = (f"Imaging · {record['magnification']:,.0f}×" if record.get("mode") == "imaging"
                 else f"Diffraction · {record['length_mm']:.5g} mm")
        if self.state.beam:
            focus = self.state.beam[3]["geometry"]["detector"]
            if focus != record["detector"]:
                scale += f" at {READOUT_NAMES[focus]} · off focus plane"
        self.title.setText(f"<b>{name}</b>   ·   {sample}   ·   {scale}   ·   Z {record['z_mm']:,.2f} mm")
        if integral:
            self.image.clear()
            stats = record["frame"]["stats"]
            n = stats["counts"]
            self.integral.setText(f"<h2>{n['detected']:,} e⁻</h2>{stats['detected_pA']:.6g} pA"
                                  f"   ·   {stats['exposure_ms']:g} ms")
            self.counts.setText(f"{n['blocked']:,} blocked   ·   {n['missed']:,} outside active area"
                                f"   ·   {n['unresolved']:,} unresolved")
            return
        if not self.isVisible():
            return
        self._display()
        key = record["projection_sha256"], record["detector"]
        if self._last != key:
            self._last = key
            self._fit()

    def _fit(self):
        if self._extent:
            e = self._extent
            self.plot.setRange(xRange=(-e, e), yRange=(-e, e), padding=.04)

    def _display(self):
        record = self.state.record
        if record is None:
            return
        pitch = record["pitch_um"]*.001
        data = self.state.image.astype(np.float32)
        radius = len(data)*pitch/2.
        span = (max(5.*pitch, .5e-6*record["magnification"]) if record.get("mode") == "imaging"
                else record["length_mm"]*.040)
        self._extent = min(radius, span)
        unit = "e⁻/bin" if record["detector"] == "flu_screen" else "e⁻/pixel"
        psf = record["psf_yx_mm"]
        if self.blur.isChecked() and self._psf_available:
            from scipy.ndimage import gaussian_filter
            sigma = np.asarray(psf)/pitch
            if max(sigma) > 100.:
                # A physically broad phosphor PSF can exceed the entire probe-image window.
                from scipy.signal import fftconvolve
                x = np.arange(1-len(data), len(data))
                for axis, width in enumerate(sigma):
                    kernel = np.exp(-.5*(x/width)**2)/(np.sqrt(2*np.pi)*width)
                    data = fftconvolve(data, kernel.astype(np.float32).reshape((-1, 1) if axis == 0 else (1, -1)),
                                       mode="same", axes=axis)
            else:
                data = gaussian_filter(data, sigma, mode="constant")
            unit = f"response · σ {psf[1]:g} × {psf[0]:g} mm"
        hi = max(float(data.max()), 1.)
        low = 0.
        if self.stretch.isChecked():
            active = data[data > .25*hi]
            if active.size > 2:
                lower, upper = np.percentile(active, [1., 99.9])
                if upper > lower:
                    low, hi = float(lower), float(upper)
        self.image.setImage(data, autoLevels=False, levels=(low, hi))
        self.image.setRect(QRectF(-radius, -radius, 2.*radius, 2.*radius))
        stats = record["frame"]["stats"]
        n = stats["counts"]
        self.counts.setText(f"<b>{n['detected']:,} hits</b>   ·   {stats['detected_pA']:.5g} pA   ·   "
                            f"{stats['exposure_ms']:g} ms<br>{n['blocked']:,} blocked   ·   {n['missed']:,} missed"
                            f"   ·   {n['unresolved']:,} outside band<br>"
                            f"Display {low:.4g} – {hi:.4g} {unit}   ·   {pitch*1000.:.4g} µm sampling")
