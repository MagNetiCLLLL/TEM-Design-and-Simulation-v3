"""Live object-plane measurement and independent diffraction exposures."""
from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QProcess, QRectF, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from temsim.branding import application_cache_root
from temsim.fem import normal_default
from temsim.fem.profiles import load_profile
from temsim.fem.ronchi_records import caption, diagnostics, load_frame, read_exposure, view_data
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from temsim.paths import bundled_root


def label(text):
    item = QLabel(text)
    item.setWordWrap(True)
    return item


def button(text, callback, row):
    item = QPushButton(text)
    item.clicked.connect(callback)
    row.addWidget(item)
    return item


def length(nm):
    for scale, unit in ((1.e9, "m"), (1.e6, "mm"), (1.e3, "µm"), (1., "nm")):
        if abs(nm) >= scale or unit == "nm":
            return f"{nm/scale:.5g} {unit}"


class RonchigramDialog(QDialog):
    def __init__(self, manifest, trial, report, parent=None, *, allow_exposure):
        super().__init__(parent)
        self.manifest, self.trial, self.report = manifest, Path(trial), report
        self.allow_exposure = allow_exposure
        self.destination = self.output = self.record = self.vacuum = self.frame = None
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.errorOccurred.connect(self._error)
        self.process.finished.connect(self._finished)
        self.setWindowTitle("Nanoprobe   ·   Object-plane aberrations" + (" and Ronchigram" if allow_exposure else ""))
        self.resize(1350 if allow_exposure else 695, 824)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        top.addWidget(QLabel(f"<b>Incident probe</b>   ·   {report['sample']:,} arrivals   ·   "
                             f"{report['sample_nA']*1000:,.4g} pA"))
        top.addStretch()
        self.axial = QCheckBox("Include axial controls")
        self.axial.setToolTip("Trace two independent monoenergetic pencils. Compare coefficients in the "
                              "table without adding any control rays to the recorded exposure.")
        plan = report["illumination"]
        self.axial.setVisible(normal_default.is_reference_profile(manifest)
                              and plan.get("geometry") == normal_default.DUAL_GAP
                              and normal_default.matches_relay(report, load_profile(manifest)))
        top.addWidget(self.axial)
        self.measure = button("Measure orders 1–9", lambda: self.start(False), top)
        self.expose = button("Expose carbon + vacuum", lambda: self.start(True), top)
        self.expose.setVisible(allow_exposure)
        self.folder = button("Open files", self._open, top)
        self.folder.setEnabled(False)
        middle = QHBoxLayout()
        layout.addLayout(middle, 1)
        left = QVBoxLayout()
        middle.addLayout(left, 10)
        self.distribution = WheelSafeComboBox()
        self.distribution.currentIndexChanged.connect(self._distribution)
        self.distribution.hide()
        left.addWidget(self.distribution)
        self.fit = label("Measure before the specimen from the current landing coordinates, directions and energies.")
        left.addWidget(self.fit)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Term", "Coefficient", "Axis (°)", "At 30 mrad", "Jackknife", "Δ to n=11"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        left.addWidget(self.table, 1)
        left.addWidget(label("Last three columns in pm. * marks a coefficient sensitive to source sampling or "
                             "fit order. Terms can cancel. Positive C10 places the focus upstream."))
        self.rms = label("Order increments are measured after lower orders and energy dependence.")
        left.addWidget(self.rms)
        if allow_exposure:
            self._camera(middle)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        self.status = label("Uses the current FEM illumination. No lens settings will change.")
        bottom.addWidget(self.status, 1)
        self.close_button = button("Close", self.reject, bottom)

    def _camera(self, middle):
        right = QVBoxLayout()
        middle.addLayout(right, 11)
        right.addWidget(label("<b>Amorphous carbon</b>   ·   Independent 300 mm diffraction camera   ·   "
                              "2048 × 2048 pixels   ·   28 µm pitch"))
        self.options = QWidget()
        right.addWidget(self.options)
        box = QVBoxLayout(self.options)
        box.setContentsMargins(0, 0, 0, 0)
        self.fields = {}
        for fields in (
            [("Film (nm)", "thickness-nm", .5, 16., 4.), ("Film seed", "film-seed", 0, 2147483647, 731),
             ("Time (ms)", "exposure-ms", .01, 10000., 1000.)],
            [("ΔC10 (nm)", "defocus-nm", -100., 100., 0.), ("ΔC12 (nm)", "astig-nm", -90., 90., 0.),
             ("Axis (°)", "azimuth-deg", -180., 180., 0.)],
        ):
            row = QHBoxLayout()
            box.addLayout(row)
            for name, key, low, high, default in fields:
                widget = WheelSafeSpinBox() if key == "film-seed" else WheelSafeDoubleSpinBox()
                widget.setRange(low, high)
                widget.setValue(default)
                self.fields[key] = widget
                row.addWidget(QLabel(name))
                row.addWidget(widget, 1)
        self.controls = QCheckBox("Add controls    ·    ΔC10 ±60 nm    ·    ΔC12 +35 nm at 30°")
        box.addWidget(self.controls)
        row = QHBoxLayout()
        right.addLayout(row)
        self.selection = WheelSafeComboBox()
        self.selection.currentIndexChanged.connect(self._select)
        row.addWidget(self.selection, 1)
        self.stretch = QCheckBox("Disk contrast")
        self.stretch.setToolTip("Set the black and white levels to the central intensity percentiles "
                                "inside the illuminated disk. The stored counts stay unchanged.")
        self.stretch.toggled.connect(self._display)
        self.stretch.setEnabled(False)
        row.addWidget(self.stretch)
        self.ratio = QCheckBox("Divide by vacuum")
        self.ratio.toggled.connect(self._display)
        self.ratio.setEnabled(False)
        row.addWidget(self.ratio)
        self.plot = pg.PlotWidget(background="#070c15")
        self.plot.setAspectLocked()
        self.plot.setLabel("bottom", "Camera X (nominal mrad)")
        self.plot.setLabel("left", "Camera Y (nominal mrad)")
        self.plot.setMenuEnabled(False)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        right.addWidget(self.plot, 1)
        self.legend = label("Raw counts by default. Dividing by a matching vacuum frame changes only the display.")
        self.counts = label("The exposure includes shot noise and preserves out-of-band losses.")
        right.addWidget(self.legend)
        right.addWidget(self.counts)

    def _open(self):
        if self.output:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))

    def _clear(self):
        self.output = self.record = self.vacuum = self.frame = None
        self.folder.setEnabled(False)
        self.table.setRowCount(0)
        self.distribution.clear()
        self.distribution.hide()
        self.study = None
        self.fit.clear()
        self.rms.clear()
        if self.allow_exposure:
            self.selection.clear()
            self.image.clear()
            self.legend.clear()
            self.counts.clear()
            self.ratio.setEnabled(False)
            self.ratio.setChecked(False)
            self.stretch.setEnabled(False)

    def load_folder(self, folder, *, exposure):
        self._clear()
        folder = Path(folder)
        report = self.report
        data = load_profile(folder/"aberrations.json")
        if (data["schema"] != "fem-specimen-aberrations-v1" or data["reference_mrad"] != 30.
                or data["illumination"] != report["illumination"]["mode"] or data["rays"] != report["sample"]
                or any(data[k] != report[k] for k in ("landings_sha256", "field_sha256"))):
            raise ValueError("Illumination changed. Retrace the current probe.")
        if exposure:
            if not self.allow_exposure:
                raise ValueError("Select Normal B with a linear diffraction projector")
            wave, self.record = read_exposure(folder, report)
            self.vacuum = load_frame(folder, self.record["frames"][0])
        self.output = folder
        self.folder.setEnabled(True)
        self.study = {"population": data}
        if (folder/"pencils.json").is_file():
            study = load_profile(folder/"pencils.json")
            if (study["schema"] != "normal-b-object-plane-v1"
                    or any(study[k] != report[k] for k in ("landings_sha256", "field_sha256"))
                    or any(data[k] != v for k, v in study["population"].items())):
                raise ValueError("Axial references do not match this incident population")
            self.study = study
        self.distribution.addItem("Full incident beam   ·   current weighted", "population")
        if "axial_tip" in self.study:
            self.distribution.addItem("Axial tip   ·   single energy through gun and column", "axial_tip")
            self.distribution.addItem("Fixed gun exit   ·   single energy through column", "axial_exit")
            self.distribution.show()
        self.status.setText("Specimen-plane fit complete. No projection terms included.")
        if exposure:
            self.selection.blockSignals(True)
            for item in self.record["frames"]:
                self.selection.addItem(caption(item["setting"]))
            self.selection.blockSignals(False)
            film = wave["film"]
            self.status.setText(f"Recorded film   ·   {film['thickness_nm']:g} nm   ·   Seed {film['seed']}   ·   "
                                f"{film['atom_count']:,} atoms   ·   {len(wave['channels'])} energy groups   ·   "
                                "Offsets affect only the incident wave.")
            self.selection.setCurrentIndex(1)

    def _distribution(self, index):
        if index < 0:
            return
        key = self.distribution.currentData()
        data = self.study[key]
        cc = "unavailable" if data["cc_mm"] is None else f"{data['cc_mm']:+.5g} mm"
        self.fit.setText(f"<b>Effective coefficients</b>   ·   Full beam at {data['energy_eV']/1000.:.6g} keV"
                         f"   ·   Effective Cc {cc}<br>Residual RMS {data['residual_rms_nm']*1000.:.4g} pm"
                         "   ·   Includes source correlations")
        if key != "population":
            chromatic = (f"   ·   Paraxial Cc {self.study['fixed_exit_cc']['cc_mm']:+.5g} mm"
                         if key == "axial_exit" else "")
            self.fit.setText(f"<b>Monoenergetic control</b>   ·   {data['rays']:,} arrivals{chromatic}<br>"
                             f"Residual RMS {data['residual_rms_nm']*1000.:.4g} pm   ·   "
                             "Control rays excluded from camera counts")
        self.table.setRowCount(len(data["terms"]))
        for i, (term, row) in enumerate(data["terms"].items()):
            angle = row["azimuth_deg"]
            cells = (term + ("" if row["above_sensitivity"] else " *"), length(row["value_nm"]),
                     "—" if angle is None else f"{angle:.2f}", f"{row['radial_pm']:.4g}",
                     f"{row['jackknife_pm']:.4g}", f"{row['order_change_pm']:.4g}")
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, item)
        values = "   ·   ".join(f"n{k} = {v:.3g}" for k, v in data["order_rms_pm"].items())
        self.rms.setText(f"<b>Orthogonal RMS increment by order (pm)</b><br>{values}")

    def _select(self, index):
        self.frame = None
        self.image.clear()
        self.counts.clear()
        self.legend.clear()
        if self.record is None or index < 0:
            return
        row = self.record["frames"][index]
        try:
            self.frame = load_frame(self.output, row) if index else self.vacuum
        except (KeyError, TypeError, ValueError, OSError) as exc:
            self.counts.setText(f"Cannot verify camera pixels. {exc}")
            return
        self.ratio.setEnabled(index > 0)
        if index == 0:
            self.ratio.setChecked(False)
        info = row["stats"]
        metrics = diagnostics(self.frame, self.vacuum, self.record["camera"])
        extra = []
        for key, name in (("rms_fraction_25_mrad", "RMS ≤25 mrad"),
                          ("raw_sixfold_25_30", "Sixfold 25–30 mrad"),
                          ("ratio_sixfold_25_30", "After division")):
            if metrics[key] is not None and (index or key == "raw_sixfold_25_30"):
                extra.append(f"{name} {metrics[key]:.2%}")
        self.counts.setToolTip("RMS difference to equal-dose vacuum after shot-noise subtraction. "
                               "Angular intensity harmonics do not measure C56 directly.")
        n = info["counts"]
        self.counts.setText(f"<b>{n['detected']:,} detected</b> of {n['incident']:,} incident   ·   "
                            f"{info['detected_pA']:.5g} pA   ·   {info['exposure_ms']:g} ms<br>"
                            f"{n['unresolved']:,} outside bandwidth   ·   {n['blocked']:,} blocked   ·   "
                            f"{n['missed']:,} missed<br>" + "   ·   ".join(extra))
        self._display()
        if index == 1:
            self.plot.autoRange(padding=.01)

    def _display(self):
        if self.frame is None:
            return
        ratio = self.selection.currentIndex() > 0 and self.ratio.isChecked()
        data, half = view_data(self.frame, self.vacuum, self.record["camera"], relative=ratio)
        self.stretch.setEnabled(not ratio)
        if ratio:
            levels = (.90, 1.10)
            self.legend.setText("Carbon / vacuum   ·   Black 0.90 to white 1.10   ·   Weak reference masked")
        else:
            levels = (0., max(1., float(np.percentile(data, 99.95))))
            if self.stretch.isChecked():
                ref, _ = view_data(self.vacuum, None, self.record["camera"])
                illuminated = data[ref >= max(25., .1*ref.max())]
                if illuminated.size:
                    lo, hi = np.percentile(illuminated, [.1, 99.9])
                    if hi > lo:
                        levels = (lo, hi)
            self.legend.setText(f"Raw counts   ·   Black {levels[0]:,.0f} to white {levels[1]:,.0f} electrons/pixel   ·   "
                                "Full detector saved as TIFF")
        self.image.setImage(data.astype(np.float32), levels=levels, autoLevels=False)
        self.image.setRect(QRectF(-half, -half, 2.*half, 2.*half))

    def start(self, exposure):
        if self.destination or exposure and not self.allow_exposure:
            return
        self._clear()
        root = application_cache_root("fem_ronchigram")
        self.destination = root/uuid4().hex
        self.exposing = exposure
        self._log = ""
        self._busy(True)
        self.status.setText("Verifying current specimen arrivals…")
        script = bundled_root()/"tools/nanoprobe_total_field/ronchigram.py"
        args = ["-u", str(script), str(self.destination), "--profile", str(self.manifest),
                "--illumination", str(self.trial)]
        if self.axial.isChecked():
            args.append("--axial-controls")
        if exposure:
            args += ["--camera-cache", str(root/"camera-B-300.npz")]
            for key, widget in self.fields.items():
                args.extend(["--"+key, str(widget.value())])
            if self.controls.isChecked():
                args.append("--controls")
        else:
            args.append("--orders-only")
        self.process.start(sys.executable, args)

    def _busy(self, busy):
        self.measure.setEnabled(not busy)
        self.axial.setEnabled(not busy)
        self.expose.setEnabled(not busy)
        if self.allow_exposure:
            self.options.setEnabled(not busy)
        self.close_button.setText("Cancel and close" if busy else "Close")

    def _read(self):
        self._log = (self._log + bytes(self.process.readAllStandardOutput()).decode(errors="replace"))[-3000:]
        if self._log.strip():
            self.status.setText(self._log.strip().splitlines()[-1][-500:])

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
            self.status.setText(f"Measurement stopped. {detail}")
            return
        try:
            self.load_folder(out, exposure=self.exposing)
        except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
            self._clear()
            self.status.setText(f"Cannot verify measurement. {exc}")

    def done(self, result):
        self.destination = None
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
        super().done(result)
