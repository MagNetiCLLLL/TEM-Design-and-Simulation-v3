"""Fresh post-column FEM calibrations, isolated from the classical filter controls."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QProcess, QRectF, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from temsim.branding import application_cache_root
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from temsim.paths import bundled_root


_COLOURS = ("#67e8f9", "#ffbd59", "#c4a7ff")
_BACKGROUND = "#080e1b"
_CALIBRATION_INPUTS = ("count", "spacing_ev", "source_fwhm_ev", "source_sigma_um", "angle_mrad")


def calibration_button(parent):
    """Both entry points launch exactly the same independent entrance experiment."""
    button = QPushButton("EELS · FEM…", parent)
    button.setObjectName("eelsFEMCalibration")
    button.setToolTip(
        "Import entrance electrons or inject three known energies. "
        "Test the detector and physical slit independently of the column settings."
    )

    def open_dialog():
        dialog = EELSFEMDialog(parent)
        dialog.exec()
        dialog.deleteLater()

    button.clicked.connect(open_dialog)
    return button


def _load(directory):
    from temsim.fem.eels import load_result

    return load_result(directory)


def _text(value=""):
    label = QLabel(value)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


def _plot(x, y):
    plot = pg.PlotWidget(background=_BACKGROUND)
    plot.showGrid(x=True, y=True, alpha=0.16)
    for side, name in (("bottom", x), ("left", y)):
        plot.setLabel(side, name)
        axis = plot.getAxis(side)
        axis.enableAutoSIPrefix(False)
        axis.setTextPen("#cbd5e1")
    return plot


def _value(v, fmt=".5g"):
    return "—" if v is None else format(v, fmt)


class _Spectrum(QWidget):
    """Bin detector hits once. Axis switches never rebin or tag a detected pixel."""

    def __init__(self):
        super().__init__()
        self.loss = self.counts = None
        self.axis = WheelSafeComboBox()
        self.axis.setAccessibleName("Spectrum horizontal axis")
        self.axis.addItems(["Energy loss (eV)", "Detector channel"])
        self.axis.currentIndexChanged.connect(self._draw)
        self.all_channels = QCheckBox("Full detector")
        self.all_channels.toggled.connect(self._draw)
        self.readout = _text()
        self.fit = QPushButton("Fit spectrum")
        self.fit.clicked.connect(self._draw)
        controls = QHBoxLayout()
        for widget in (self.axis, self.all_channels, self.fit):
            controls.addWidget(widget)
        controls.addWidget(self.readout, 1)
        self.plot = _plot("Energy loss (eV)", "Detected electrons / channel")
        self.plot.scene().sigMouseMoved.connect(self._hover)
        self.plot.setObjectName("eelsFEMSpectrum")
        self.table = QTableWidget(3, 7)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setFixedHeight(
            self.table.horizontalHeader().sizeHint().height()
            + 3 * self.table.verticalHeader().defaultSectionSize()
            + 6
        )
        self.metrics = _text()
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.metrics)
        layout.addWidget(self.table)
        self.note = _text()
        layout.addWidget(self.note)

    def _rows(self, headers, rows, *, labelled):
        self.table.clear()
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(rows))
        self.table.setVisible(bool(rows))
        for i, values in enumerate(rows):
            for j, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                if labelled and not j:
                    item.setForeground(pg.mkBrush(_COLOURS[i]))
                self.table.setItem(i, j, item)

    def display(self, report, arrays):
        self.loss, self.counts = arrays["loss_axis_ev"], arrays["counts"]
        pixels = arrays["pixel"]
        if (
            self.loss.ndim != 1
            or len(self.loss) < 2
            or self.counts.shape != self.loss.shape
            or pixels.shape != (report["emitted"],)
            or np.any(pixels < -1)
            or np.any(pixels >= len(self.loss))
            or not np.array_equal(np.bincount(pixels[pixels >= 0], minlength=len(self.loss)), self.counts)
            or not np.isfinite(self.loss).all()
            or (self.counts < 0).any()
            or not (np.all(np.diff(self.loss) > 0) or np.all(np.diff(self.loss) < 0))
            or self.counts.sum() != report["detected"]
        ):
            raise ValueError("Detector counts or calibration are inconsistent")
        self.metrics.setText(
            f"Detector dispersion {report['dispersion_um_ev']:.5g} µm/eV   ·   "
            f"{report['ev_per_pixel']:.5g} eV/channel   ·   "
            f"Minimum separation {_value(report['separation_px'])} channels"
        )
        if report["lines"]:
            rows = [
                (
                    f"{row['loss_ev']:g}",
                    f"{row['emitted']:,}",
                    f"{row['detected']:,}",
                    f"{row['detected'] / row['emitted']:.2%}",
                    _value(row["mean_px"], ".3f"),
                    _value(row["fwhm_ev"]),
                    _value(row["purity"], ".2%"),
                )
                for row in report["lines"]
            ]
            self._rows(
                [
                    "Injected loss (eV)",
                    "Launched",
                    "Detected",
                    "Transmission",
                    "Mean channel",
                    "FWHM (eV)",
                    "Correct assignment",
                ],
                rows,
                labelled=True,
            )
            self.table.setToolTip("Correct assignment is the fraction of hits in the expected energy class.")
            self.note.setText(
                "Input classes are shown for verification. Widths exclude detector point spread."
            )
        else:
            peaks, ratios = report["peaks"], report["valley_ratios"]
            rows = [
                (
                    str(p["channel"]),
                    _value(p["loss_ev"], ".6g"),
                    f"{p['height']:,}",
                    _value(p["fwhm_ev"]),
                    _value(ratios[i], ".2%") if i + 1 < len(peaks) else "—",
                )
                for i, p in enumerate(peaks)
            ]
            self._rows(
                ["Peak channel", "Loss (eV)", "Height (electrons)", "FWHM (eV)", "Valley to next peak"],
                rows,
                labelled=False,
            )
            self.table.setToolTip("Valley count divided by the lower of the two adjacent peak heights.")
            self.note.setText(
                "Peak measurements use only detector counts. Widths exclude detector point spread."
                if peaks
                else "No prominent peaks found."
                if self.counts.any()
                else "No electrons reached the active strip."
            )
        self._draw()

    def _draw(self):
        if self.loss is None:
            return
        self.plot.clear()
        self.plot.setLabel("bottom", self.axis.currentText())
        # Keep the original channel order for hover readout, even at negative dispersion.
        axis = np.arange(len(self.loss)) if self.axis.currentIndex() else self.loss
        order = slice(None) if axis[0] < axis[-1] else slice(None, None, -1)
        x, y = axis[order], self.counts[order]
        edges = np.r_[x[0] - (x[1] - x[0]) / 2, 0.5 * (x[1:] + x[:-1]), x[-1] + (x[-1] - x[-2]) / 2]
        self.plot.plot(
            edges,
            y,
            stepMode="center",
            pen=pg.mkPen("#67e8f9", width=1.8),
            brush=pg.mkBrush(45, 212, 191, 62),
            fillLevel=0,
        )
        hits = np.flatnonzero(y)
        lo, hi = 0, len(x)
        if len(hits) and not self.all_channels.isChecked():
            pad = max(4, round((hits[-1] - hits[0]) * 0.12))
            lo, hi = max(0, hits[0] - pad), min(len(x), hits[-1] + 1 + pad)
        self.plot.setRange(
            xRange=(edges[lo], edges[hi]), yRange=(0.0, max(1.0, float(y.max()) * 1.1)), padding=0.0
        )
        self.readout.setText(f"{len(x):,} channels  ·  Hover over a channel for its count")
        self.cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#94a3b8"))
        self.cursor.hide()
        self.plot.addItem(self.cursor, ignoreBounds=True)

    def _hover(self, pos):
        view = self.plot.getViewBox()
        if self.loss is None or not view.sceneBoundingRect().contains(pos):
            return
        x = view.mapSceneToView(pos).x()
        by_channel = self.axis.currentIndex()
        i = (
            int(np.clip(round(x), 0, len(self.loss) - 1))
            if by_channel
            else int(np.argmin(abs(self.loss - x)))
        )
        self.cursor.setValue(i if by_channel else self.loss[i])
        self.cursor.show()
        self.readout.setText(f"Channel {i:,}  ·  {self.loss[i]:.5g} eV  ·  {self.counts[i]:,} electrons")


class _Transfer(QWidget):
    """Trace local transverse displacements along the curving branch centreline."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        keys = QHBoxLayout()
        self.legend = []
        for colour in _COLOURS:
            label = QLabel()
            label.setStyleSheet(f"color: {colour}; font-weight: bold;")
            self.legend.append(label)
            keys.addWidget(label)
        self.summary = _text()
        keys.addWidget(self.summary, 1)
        fit = QPushButton("Fit transfer")
        fit.clicked.connect(self._fit)
        keys.addWidget(fit)
        layout.addLayout(keys)
        self.plots = (
            _plot("", "Outward X (mm)"),
            _plot("Distance along the curved filter axis (mm)", "Vertical Y (mm)"),
        )
        self.plots[0].setXLink(self.plots[1])
        for view in self.plots:
            layout.addWidget(view, 1)
        layout.addWidget(
            _text(
                "Tracing starts at the entrance aperture. The horizontal axis follows "
                "the bend. Tracks end at an interception or the detector."
            )
        )

    def display(self, report, arrays):
        s, xy, line = arrays["s_mm"], arrays["xy_mm"], arrays["line"]
        if xy.shape != (len(line), len(s), 2) or not np.isfinite(s).all():
            raise ValueError("Filter path samples do not match their axial positions")
        labelled = bool(report["lines"])
        self.summary.setText(
            f"{len(line):,} representative trajectories  ·  "
            + ("Colour identifies the injected energy loss" if labelled else "Imported electrons")
        )
        for i, item in enumerate(self.legend):
            item.setVisible(labelled)
            item.setText(f"━  {report['lines'][i]['loss_ev']:g} eV   " if labelled else "")
        for index, plot in enumerate(self.plots):
            plot.clear()
            for i, (station, text) in enumerate(report["stations"]):
                boundary = pg.InfiniteLine(
                    station,
                    angle=90,
                    movable=False,
                    pen=pg.mkPen("#42546e", style=Qt.DashLine),
                    label=text if index == 0 else None,
                    labelOpts=dict(position=0.94 - 0.12 * (i % 3), color="#cfdeed", fill=_BACKGROUND),
                )
                plot.addItem(boundary, ignoreBounds=True)
            for k, colour in enumerate(_COLOURS if labelled else _COLOURS[:1]):
                values = xy[line == k, :, index] if labelled else xy[:, :, index]
                if len(values):
                    plot.plot(
                        np.tile(np.r_[s, np.nan], len(values)),
                        np.c_[values, np.full(len(values), np.nan)].ravel(),
                        pen=pg.mkPen(pg.mkColor(colour), width=1),
                        connect="finite",
                    )
        self.support = [float(s.min()), float(s.max())]
        self._fit()

    def _fit(self):
        for plot in self.plots:
            plot.autoRange(padding=0.14)
        self.plots[1].setXRange(*self.support, padding=0.04)


class _Prism(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.summary = _text()
        controls.addWidget(self.summary, 1)
        fit = QPushButton("Fit field")
        fit.clicked.connect(self._fit)
        controls.addWidget(fit)
        layout.addLayout(controls)
        row = QHBoxLayout()
        layout.addLayout(row, 1)
        self.map = _plot("Outward X (mm)", "Vertical Y (mm)")
        self.map.setAspectLocked(True)
        self.map.showGrid(x=False, y=False)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.map.addItem(self.image)
        self.colourbar = pg.ColorBarItem(
            values=(0, 1), colorMap=pg.colormap.get("viridis"), interactive=False, label="|B| (mT)"
        )
        self.colourbar.setImageItem(self.image, insert_in=self.map.getPlotItem())
        self.outlines = []
        self.profile = _plot("Outward X (mm)", "Midplane |B| (mT)")
        row.addWidget(self.map, 3)
        row.addWidget(self.profile, 2)
        layout.addWidget(
            _text(
                "White outlines mark iron poles and the return yoke. Amber outlines mark "
                "winding sections. Dimensions are simulator design values."
            )
        )

    def display(self, report, arrays):
        from temsim.fem.eels_magnets import sections

        x, y, field = arrays["field_x_mm"], arrays["field_y_mm"], arrays["field_mt"]
        if (
            len(x) < 2
            or len(y) < 2
            or field.shape != (len(y), len(x))
            or not np.isfinite(field).all()
            or not np.allclose(np.diff(x), x[1] - x[0])
            or not np.allclose(np.diff(y), y[1] - y[0])
        ):
            raise ValueError("Invalid prism field grid")
        self.summary.setText(
            f"Prism cross section  ·  {report['prism_current_a']:+.6g} A   ·   "
            f"Reference field {report['prism_field_mt']:.6g} mT"
        )
        dx, dy = x[1] - x[0], y[1] - y[0]
        self.colourbar.setLevels((0.0, float(field.max())))
        self.image.setImage(field, autoLevels=False, levels=(0.0, float(field.max())))
        self.image.setRect(QRectF(x[0] - dx * 0.5, y[0] - dy * 0.5, len(x) * dx, len(y) * dy))
        for curve in self.outlines:
            self.map.removeItem(curve)
        self.outlines.clear()
        for section in sections("prism"):
            colour = "#ffbd59" if section.material == "copper" else "#e2e8f0"
            xy = np.vstack((section.xy_mm, section.xy_mm[0]))
            self.outlines.append(self.map.plot(*xy.T, pen=pg.mkPen(colour, width=1.5)))
        self.profile.clear()
        j = int(np.argmin(abs(y)))
        elevation = 0.0 if abs(y[j]) < abs(dy) * 1.0e-10 else y[j]
        self.profile.setTitle(f"Transverse profile at Y = {elevation:.4g} mm")
        self.profile.plot(x, field[j], pen=pg.mkPen("#67e8f9", width=2))
        self._fit()

    def _fit(self):
        self.map.autoRange(padding=0.04)
        self.profile.autoRange(padding=0.06)


class _Slit(QWidget):
    """Compare physical incidence and downstream hits on the same slit coordinates."""

    def __init__(self):
        super().__init__()
        self.plot = _plot("Outward X at slit entrance (µm)", "Electrons / bin")
        self.summary = _text()
        fit = QPushButton("Fit beam")
        fit.clicked.connect(self._fit)
        box = QHBoxLayout()
        box.addWidget(self.summary, 1)
        box.addWidget(fit)
        layout = QVBoxLayout(self)
        layout.addLayout(box)
        layout.addWidget(self.plot, 1)
        layout.addWidget(
            _text(
                "Amber traces count all arrivals at the front face. Cyan traces count those "
                "same electrons that reach the detector. Dashed lines mark the inserted blades."
            )
        )

    def display(self, report, arrays):
        x = np.asarray(arrays["slit_x_mm"]) * 1000.0
        valid = np.isfinite(x)
        if (
            x.shape != arrays["pixel"].shape
            or valid.sum() != report["at_slit"]
            or np.any((arrays["pixel"] >= 0) & ~valid)
        ):
            raise ValueError("Slit and detector arrivals disagree")
        centre = 1000.0 * report["slit_centre_mm"]
        gap = report["slit_gap_um"]
        left, right = centre - gap / 2, centre + gap / 2
        self.plot.clear()
        text = f"Slit station {report['slit_s_mm']:.6g} mm from entrance   ·   "
        if report["slit_ev"] is not None:
            text += f"Open from {left:.6g} to {right:.6g} µm"
            band = pg.LinearRegionItem(
                (left, right),
                movable=False,
                brush=pg.mkBrush(16, 185, 129, 44),
                pen=pg.mkPen("#34d399", width=1.5, style=Qt.DashLine),
            )
            self.plot.addItem(band, ignoreBounds=True)
        else:
            text += f"Blades retracted   ·   {gap / 1000.0:g} mm clear"
        self.summary.setText(text)
        self.incident, limits = np.histogram(x[valid], bins=256)
        self.detected = np.histogram(x[arrays["pixel"] >= 0], bins=limits)[0]
        for counts, colour, fill in (
            (self.incident, "#ffbd59", (245, 158, 11, 64)),
            (self.detected, "#67e8f9", (8, 145, 178, 96)),
        ):
            self.plot.plot(
                limits,
                counts,
                stepMode="center",
                fillLevel=0,
                pen=pg.mkPen(colour, width=1.8),
                brush=pg.mkBrush(*fill),
            )
        self._fit()

    def _fit(self):
        self.plot.autoRange(padding=0.09)


class EELSFEMDialog(QDialog):
    """Runs the same CLI as the acceptance test, always in a new directory."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("EELS · FEM spectrometer calibration")
        self.resize(1180, 810)
        self.output = self.destination = self.entrance = None
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(bundled_root()))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.run = QPushButton("Run calibration")
        self.run.setProperty("calculationAction", True)
        self.run.clicked.connect(self.start)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self._cancel)
        self.folder = QPushButton("Open results")
        self.folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))))
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        title = _text("EELS   /   Post-column FEM")
        title.setStyleSheet("font-size: 17px; font-weight: 600;")
        bar.addWidget(title, 1)
        for button in (self.run, self.cancel, self.folder, close):
            button.setAutoDefault(False)
            bar.addWidget(button)
        source = QHBoxLayout()
        layout.addLayout(source)
        self.source = _text()
        source.addWidget(self.source, 1)
        self.browse = QPushButton("Load entrance NPZ…")
        self.browse.setToolTip(
            "One row per electron. Provide entrance (N, 4) with x, y in mm and dx/ds, dy/ds, "
            "and energy_ev (N,) with the electron kinetic energies in eV."
        )
        self.browse.clicked.connect(self._browse)
        self.reset = QPushButton("Use calibration beam")
        self.reset.clicked.connect(lambda: self.set_entrance(None))
        for button in (self.browse, self.reset):
            button.setAutoDefault(False)
            source.addWidget(button)
        self.controls = QWidget()
        layout.addWidget(self.controls)
        grid = QGridLayout(self.controls)
        grid.setContentsMargins(0, 0, 0, 0)
        self.inputs = {}
        self.input_labels = {}

        def field(r, c, key, label, unit, lo, hi, default, step, decimals=0):
            box = WheelSafeDoubleSpinBox() if decimals else WheelSafeSpinBox()
            if decimals:
                box.setDecimals(decimals)
            box.setRange(lo, hi)
            box.setSuffix(unit)
            box.setValue(default)
            box.setKeyboardTracking(False)
            box.setSingleStep(step)
            box.setAccessibleName(label)
            box.setObjectName(key)
            box.valueChanged.connect(self._clear)
            self.inputs[key] = box
            self.input_labels[key] = QLabel(label)
            grid.addWidget(self.input_labels[key], r, c * 2)
            grid.addWidget(box, r, c * 2 + 1)
            return box

        field(0, 0, "voltage_kv", "Beam voltage", " kV", 30, 300, 300, 10)
        field(0, 1, "count", "Electrons", "", 300, 1_000_000, 30_000, 3000)
        self.spacing = field(0, 2, "spacing_ev", "Loss step", " eV", 0.05, 100, 10, 1, 3)
        field(0, 3, "source_fwhm_ev", "Source FWHM", " eV", 0, 10, 0.3, 0.05, 3)
        field(1, 0, "source_sigma_um", "Spot σ per axis", " µm", 0, 1000, 0.1, 0.05, 3)
        angle = field(1, 1, "angle_mrad", "Semiangle", " mrad", 0, 3, 0.15, 0.05, 3)
        angle.setToolTip("Maximum inclination of the uniform angular disk at the filter entrance.")
        self.slit = QCheckBox("Insert slit")
        grid.addWidget(self.slit, 1, 4, 1, 2)
        self.refine = QCheckBox("Refine FEM mesh")
        grid.addWidget(self.refine, 1, 6, 1, 2)
        self.centre = field(2, 0, "centre_ev", "Slit centre", " eV", 0, 200, 10, 1, 3)
        self.width = field(2, 1, "slit_ev", "Slit width", " eV", 0.05, 200, 4, 1, 3)
        self.injected = _text()
        grid.addWidget(self.injected, 2, 4, 1, 4)
        self.slit.toggled.connect(self._clear)
        self.refine.toggled.connect(self._clear)

        self.status = _text()
        self.flow = _text()
        self.details = _text()
        layout.addWidget(self.status)
        layout.addWidget(self.flow)
        layout.addWidget(self.details)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.hint = _text()
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setStyleSheet("background: #080e1b; color: #b1c7e3; font-size: 14px;")
        self.pages.addWidget(self.hint)
        self.tabs = QTabWidget()
        self.pages.addWidget(self.tabs)
        self.spectrum = _Spectrum()
        self.transfer = _Transfer()
        self.prism = _Prism()
        self.slit_view = _Slit()
        self.tabs.addTab(self.spectrum, "Detector spectrum")
        self.tabs.addTab(self.transfer, "Filter transfer")
        self.tabs.addTab(self.prism, "Prism FEM")
        self.tabs.addTab(self.slit_view, "Slit plane")
        self._busy(False)
        self.set_entrance(None)

    def _browse(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load spectrometer entrance electrons", str(self.entrance or ""), "NumPy archive (*.npz)"
        )
        if filename:
            self.set_entrance(filename)

    def set_entrance(self, path):
        """Swap the source, preserving the inactive calibration parameters for return."""
        if self.destination is not None:
            raise RuntimeError("Stop the current trace before changing the source")
        self.entrance = Path(path).absolute() if path is not None else None
        imported = self.entrance is not None
        self.reset.setVisible(imported)
        for key in _CALIBRATION_INPUTS:
            self.inputs[key].setVisible(not imported)
            self.input_labels[key].setVisible(not imported)
        self.run.setText("Measure spectrum" if imported else "Run calibration")
        self.source.setText(
            f"Entrance electrons   ·   {self.entrance.name}"
            if imported
            else "Independent calibration beam at the filter entrance. "
            "Column and specimen settings are unchanged."
        )
        self.source.setToolTip(str(self.entrance) if imported else self.browse.toolTip())
        self.hint.setText(
            "Measure the imported electrons at the detector.\n"
            "Set the beam voltage to the zero-loss reference."
            if imported
            else "Run a calibration with the slit out to test separation.\n"
            "Insert the slit to test transmission of a selected loss."
        )
        self._clear()

    def settings(self):
        values = {key: box.value() for key, box in self.inputs.items()}
        if self.entrance is not None:
            for key in _CALIBRATION_INPUTS:
                values.pop(key)
            values["entrance"] = self.entrance
        if not self.slit.isChecked():
            values.pop("centre_ev")
            values["slit_ev"] = None
        values["refine"] = self.refine.isChecked()
        return values

    def arguments(self):
        args = []
        for key, value in self.settings().items():
            if key == "refine":
                if value:
                    args.append("--refine")
            elif value is not None:
                args.extend(["--" + key.replace("_", "-"), str(value)])
        return args

    def _clear(self):
        self.pages.setCurrentWidget(self.hint)
        self.folder.setEnabled(False)
        self.output = None
        self.status.setText(
            "Ready to trace the imported beam." if self.entrance else "Ready for a new calibration."
        )
        self.status.setStyleSheet("")
        self.flow.clear()
        self.details.clear()
        self.flow.hide()
        self.details.hide()
        self.centre.setEnabled(self.slit.isChecked())
        self.width.setEnabled(self.slit.isChecked())
        step = self.spacing.value()
        self.injected.setText(
            "Beam voltage sets the zero-loss reference."
            if self.entrance
            else f"Injected losses   0, {step:g} and {2 * step:g} eV"
        )

    def _show_result(self, directory):
        self._clear()
        try:
            report, arrays = _load(directory)
            settings = self.settings()
            if self.entrance is None:
                settings["emitted"] = settings.pop("count")
                if len(report["lines"]) != 3 or report.get("entrance_sha256") is not None:
                    raise ValueError("The selected calibration requires three known energies")
            else:
                path = settings.pop("entrance")
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if (
                    report["entrance_sha256"] != digest
                    or report["entrance_name"] != path.name
                    or report["status"] not in ("MEASURED", "INCOMPLETE")
                    or report["lines"]
                    or report["spacing_ev"] is not None
                    or not 1 <= report["emitted"] <= 1_000_000
                ):
                    raise ValueError("The spectrum does not match the imported entrance beam")
            if any(report[k] != v for k, v in settings.items()):
                raise ValueError("The result does not match the selected inputs")
            self.spectrum.display(report, arrays)
            self.transfer.display(report, arrays)
            self.prism.display(report, arrays)
            self.slit_view.display(report, arrays)
            self.flow.setText(
                f"Launched {report['emitted']:,}   →   Entered {report['entered']:,}   →   "
                f"At slit {report['at_slit']:,}   →   Through slit {report['passed_slit']:,}   →   "
                f"Detected {report['detected']:,}"
            )
            slit = f"Blade gap {report['slit_gap_um']:.5g} µm" if self.slit.isChecked() else "Slit retracted"
            self.details.setText(
                f"{slit}   ·   Slit dispersion {report['slit_um_ev']:.5g} µm/eV   ·   "
                f"Prism {report['prism_field_mt']:.6g} mT at {report['prism_current_a']:+.6g} A"
            )
            passed = report["status"] in ("PASS", "SELECTED")
            test = "Slit selection" if self.slit.isChecked() else "Energy separation"
            if self.entrance is not None:
                test = "Detector spectrum"
            self.status.setText(f"{test}   ·   {report['status']}   ·   {report['reason']}")
            colour = "#67e8f9" if report["status"] == "MEASURED" else "#4ade80" if passed else "#fdba74"
            self.status.setStyleSheet("font-weight: 600; color: " + colour)
        except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, BadZipFile) as exc:
            self.status.setText(f"Result could not be displayed. {exc}")
            return
        self.pages.setCurrentWidget(self.tabs)
        self.flow.show()
        self.details.show()
        self.output = directory
        self.folder.setEnabled(True)

    def _busy(self, busy):
        self.browse.setEnabled(not busy)
        self.reset.setEnabled(not busy)
        self.run.setEnabled(not busy)
        self.controls.setEnabled(not busy)
        self.cancel.setEnabled(busy)

    def start(self):
        if self.destination is not None:
            return
        self._clear()
        self._log = ""
        self._busy(True)
        self.destination = application_cache_root("fem_eels") / uuid4().hex
        self.status.setText("Solving the FEM magnetic fields and tracing the entrance electrons…")
        self.process.start(
            sys.executable,
            ["-u", "-m", "tools.nanoprobe_total_field.eels_fem", str(self.destination), *self.arguments()],
        )

    def _read(self):
        data = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        self._log = (self._log + data)[-4000:]
        if self.destination is not None and self._log.strip():
            self.status.setText(self._log.strip().splitlines()[-1][-400:])

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._finished(1, QProcess.CrashExit)

    def _finished(self, code, status):
        if self.destination is None:
            return
        self._read()
        out, self.destination = self.destination, None
        self._busy(False)
        if code or status != QProcess.NormalExit:
            detail = self._log.strip().splitlines()[-1] if self._log.strip() else self.process.errorString()
            self.status.setText(f"Spectrometer stopped. {detail}")
            return
        self._show_result(out)

    def _cancel(self):
        self.destination = None
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
        self.status.setText("Trace cancelled.")
        self._busy(False)

    def done(self, result):
        self._cancel()
        super().done(result)
