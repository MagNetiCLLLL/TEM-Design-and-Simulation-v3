"""Read-only plots for a full-column EELS acquisition."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from temsim.fem.eels_vacuum import is_mono, is_vacuum
from temsim.gui.fem_eels import _plot, _text
from temsim.gui.input_policy import WheelSafeComboBox
from temsim.gui.projection_angle_controls import ProjectionAngleControls
from temsim.gui.ray_plane_labels import label_options, position_plane_labels
from temsim.gui.ray_view_controls import view_button
from temsim.gui.transverse_projection import project_transverse_values, projection_axis_name


_CYAN, _GOLD, _VIOLET, _MUTED = "#62dfef", "#ffbd65", "#c4a2ff", "#95a9c5"
_CORE_MM = 0.01


def _expand(y):
    return np.arcsinh(np.asarray(y) / _CORE_MM)


def _physical(v):
    return _CORE_MM * np.sinh(np.clip(v, -100.0, 100.0))


class _LocalAxis(pg.AxisItem):
    """Use physical millimetres for all labels, including the expanded central region."""

    expanded = False

    def tickValues(self, minVal, maxVal, size):
        if not self.expanded:
            return super().tickValues(minVal, maxVal, size)
        left, right = sorted([minVal, maxVal])
        if right <= left or size <= 0:
            return []
        lo, hi = _physical([left, right])
        if right - left < 2.0:
            # Local zooms approach linearity. Place round physical ticks on
            # the transformed axis rather than rounding transformed locations.
            levels = super().tickValues(lo, hi, size)
            return [(spacing, _expand(values).tolist()) for spacing, values in levels]
        powers = 10.0 ** np.arange(-5, 45, dtype=float)
        ticks = [0.0] if left <= 0.0 <= right else []
        margin = 31.0 * (right - left) / size
        for factor in (1.0, 2.0, 5.0):
            for t in _expand(powers[::-1] * factor):
                for position in (-t, t):
                    if left <= position <= right and all(abs(position - y) >= margin for y in ticks):
                        ticks.append(float(position))
        return [(1.0, sorted(ticks))]

    def tickStrings(self, values, scale, spacing):
        if not self.expanded:
            return super().tickStrings(values, scale, spacing)
        return [f"{y:.7g}" for y in _physical(values)]


def _key(text, colour):
    label = QLabel("━  " + text)
    label.setStyleSheet(f"color: {colour}; font-weight: 600;")
    return label


def _trace_groups(report, packet):
    """Check the hand-off and keep the local transverse basis continuous through the bend."""
    column = report["column"]
    z, incident, ids = packet["z_mm"], packet["column_xy_mm"], packet["path_ids"]
    s, branch = packet["s_mm"], packet["xy_mm"]
    rows = packet["groups"] == 4
    n = int(rows.sum())
    if (
        z.ndim != 1
        or s.ndim != 1
        or len(z) < 2
        or len(s) < 2
        or not np.all(np.diff(z) > 0.0)
        or not np.all(np.diff(s) > 0.0)
        or not np.isclose(z[0], 0.0)
        or not np.isclose(s[0], 0.0)
        or not np.isclose(z[-1], column["entrance_z_mm"], rtol=0.0, atol=1.0e-6)
        or not z[0] < column["sample_z_mm"] < z[-1]
        or ids.shape != rows.shape
        or incident.shape != (len(ids), len(z), 2)
        or branch.shape != (n, len(s), 2)
        or not n
        or n > len(packet["source_ids"])
        or np.unique(ids).size != len(ids)
        or not np.array_equal(ids[rows], packet["source_ids"][:n])
    ):
        raise ValueError("Missing or mismatched tip, specimen or spectrometer trajectories")
    # The acquisition includes upstream leakage in the column history. Continue at
    # the physical entrance, with outward X opposite to column X.
    local = branch * np.array([-1.0, 1.0])
    if not np.isfinite(incident[rows]).all() or not np.allclose(
        incident[rows, -1], local[:, 0], rtol=1.0e-6, atol=1.0e-7
    ):
        raise ValueError("The column and spectrometer trajectories do not meet")
    hits = packet["pixel"][:n] >= 0
    if not np.isfinite(local[hits]).all():
        raise ValueError("A detector arrival has an incomplete path")
    loss = packet["loss_ev"][:n] > 0.0
    groups = []
    if (~rows).any():
        groups.append(("Column stop", _MUTED, z, incident[~rows], True))
    path = np.r_[z[:-1], z[-1] + s]
    for select, title, colour, stopped in (
        (~hits, "Filter stop or miss", _VIOLET, True),
        (hits & ~loss, "Zero loss", _CYAN, False),
        (hits & loss, "Inelastic", _GOLD, False),
    ):
        if select.any():
            xy = np.concatenate((incident[rows][select, :-1], local[select]), axis=1)
            groups.append((title, colour, path, xy, stopped))
    return path, groups


class ColumnRays(QWidget):
    """Longitudinal diagram with true arc length and one projection for every section."""

    def __init__(self):
        super().__init__()
        self.paths = []
        self.markers = []
        self.extent = None
        self.angle = ProjectionAngleControls()
        self.angle.label.setToolTip("Observe the transverse plane in the local frame along the beam.")
        self.angle.angle_changed.connect(self._project)
        self.fit = view_button("Fit rays", "eelsFitRays", "Show the entire path from tip to detector.")
        self.fit.clicked.connect(self._fit)
        self.references = view_button(
            "References", "eelsReferences", "Show the optical stations.", checked=True
        )
        self.references.toggled.connect(self._labels)
        self.expand = view_button(
            "Expand centre (asinh)",
            "eelsExpanded",
            "Use asinh(y / 0.01 mm) for the vertical display only. "
            "Tick labels remain in physical millimetres.",
        )
        self.expand.setCheckable(True)
        self.expand.toggled.connect(self._scale)
        self.stops = QCheckBox("Show stops")
        self.stops.setToolTip("Include intercepted paths and detector misses, then fit the diagram.")
        self.stops.toggled.connect(self._fit)
        self.summary = _text()
        self.summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row = QHBoxLayout()
        for widget in (self.angle, self.fit, self.references, self.expand, self.stops):
            row.addWidget(widget)
        row.addWidget(self.summary, 1)

        self.plot = _plot("Path from emitting tip (mm)", "Local X (mm)")
        self.plot.setObjectName("eelsFullRayDiagram")
        self.axis = _LocalAxis("left")
        self.plot.setAxisItems({"left": self.axis})
        self.axis.enableAutoSIPrefix(False)
        self.axis.setTextPen("#cbd5e1")
        self.axis.setWidth(84)
        self.plot.disableAutoRange()
        self.plot.getViewBox().sigXRangeChanged.connect(self._labels)
        self.plot.getViewBox().sigResized.connect(self._labels)
        self.keys = QHBoxLayout()
        self.keys.setSpacing(20)
        self.note = _text(
            "Distance follows the bent axis after the entrance aperture. "
            "Dashed lines mark apertures. Colours describe the final outcome of each tracked ID."
        )
        self.note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.keys.addWidget(self.note, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.plot, 1)
        layout.addLayout(self.keys)

    def display(self, report, packet):
        path, groups = _trace_groups(report, packet)
        self.extent = float(path[-1])
        self.markers.clear()
        self.plot.clear()
        for curve, s, xy, stopped, label in self.paths:
            self.keys.removeWidget(label)
            label.deleteLater()
        self.paths.clear()
        tracked = 0
        for title, colour, s, xy, stopped in groups:
            tracked += 0 if stopped else len(xy)
            tint = pg.mkColor(colour)
            sparse = not stopped and len(xy) < 5
            tint.setAlpha(115 if stopped else 255 if sparse else 175)
            curve = self.plot.plot(pen=pg.mkPen(tint, width=1.7 if sparse else 1), antialias=True)
            label = _key(f"{title}  {len(xy)}", colour)
            self.keys.insertWidget(len(self.paths), label)
            self.paths.append((curve, s, xy, stopped, label))
        column = report["column"]
        projector = column.get("projector", {})
        parts = []
        if is_mono(column):
            parts.append("Vacuum · mono at object plane")
        elif is_vacuum(column):
            parts.append("Vacuum · gun energy spread")
        elif "thickness_nm" in column.get("specimen", {}):
            parts.append(f"Si [110] {column['specimen']['thickness_nm']:.3f} nm")
        if "magnification" in projector:
            parts.append(f"Relay {abs(projector['magnification']):,.6g}×")
        noun = "path" if tracked == 1 else "paths"
        parts += [f"{tracked} detector {noun} shown", f"{self.extent:,.2f} mm from tip"]
        self.summary.setText("   ·   ".join(parts))
        self.summary.setToolTip("Representative histories only. The spectrum includes every detector hit.")
        z0 = report["column"]["entrance_z_mm"]
        for marker in report["column"]["markers"]:
            z, name = marker[:2]
            if z < z0 - 1.0e-6:
                self._marker(z, name)
        for number, plane in enumerate(projector.get("intermediate", {}).get("images", ()), 1):
            self._marker(plane["z_mm"], f"Image {number}", magnification=abs(plane["a"]))
        for distance, name in report["stations"]:
            name = {"EA": "Entrance aperture", "EELS": "EELS detector"}.get(name, name)
            self._marker(z0 + distance, name, branch=True)
        if not self.stops.isEnabled() and tracked:
            self.stops.setChecked(False)
        self.stops.setEnabled(any(g[4] for g in groups))
        if not tracked:
            self.stops.setChecked(True)
            self.stops.setEnabled(False)
        self._project(self.angle.angle_deg)
        self._fit()

    def _marker(self, z, name, branch=False, magnification=None):
        aperture = "aperture" in name.lower() or name in ("Slit", "Gun DPA")
        major = any(
            s in name.lower() for s in ("specimen", "vacuum", "si [110]", "detector", "prism", "entrance")
        )
        colour = (
            _MUTED
            if "[out]" in name
            else _GOLD
            if major or magnification is not None
            else _CYAN
            if aperture
            else _VIOLET
            if branch
            else "#b4cde7"
        )
        pen = pg.mkColor(colour)
        pen.setAlpha(170 if major or aperture else 105)
        mark = pg.InfiniteLine(
            pos=z,
            angle=90,
            movable=False,
            label=name,
            pen=pg.mkPen(pen, width=1.0, style=Qt.DashLine if aperture else Qt.DotLine),
            labelOpts=label_options(
                colour, bottom=aperture or name.startswith("M0") or magnification is not None
            ),
        )
        mark.setZValue(-5)
        info = f"{name} · {z:,.5f} mm from tip"
        if magnification is not None:
            info += f"\nParaxial image of the object plane · |A| = {magnification:.5g}×"
        mark.setToolTip(info)
        mark.label.setToolTip(mark.toolTip())
        self.plot.addItem(mark, ignoreBounds=True)
        self.markers.append((mark, major or aperture))

    def _labels(self, *_args):
        visible = self.references.isChecked()
        for mark, _ in self.markers:
            mark.setVisible(visible)
        if visible:
            position_plane_labels(
                self.plot.getViewBox(),
                ((mark.label, mark.value(), major) for mark, major in self.markers),
                bottom_rows=4,
            )

    def _project(self, angle):
        # Do not let a projection change reset a manually selected region.
        self.plot.disableAutoRange()
        scale = "mm · asinh" if self.axis.expanded else "mm"
        self.plot.setLabel("left", f"Local {projection_axis_name(angle)} ({scale})")
        for curve, s, xy, _, _ in self.paths:
            u = project_transverse_values(xy[..., 0], xy[..., 1], angle)
            if self.axis.expanded:
                u = _expand(u)
            curve.setData(
                np.tile(np.r_[s, np.nan], len(xy)),
                np.c_[u, np.full(len(xy), np.nan)].ravel(),
                connect="finite",
            )

    def _scale(self, expanded):
        self.axis.expanded = expanded
        self._project(self.angle.angle_deg)
        self._fit()

    def _fit(self):
        if self.extent is None:
            return
        low, high = -1.0e-7, 1.0e-7
        for curve, _, _, stopped, label in self.paths:
            visible = not stopped or self.stops.isChecked()
            curve.setVisible(visible)
            label.setVisible(visible)
            if visible:
                y = curve.yData
                low = min(low, float(np.nanmin(y, initial=0.0)))
                high = max(high, float(np.nanmax(y, initial=0.0)))
        span = high - low
        self.plot.setRange(
            xRange=(-0.012 * self.extent, 1.018 * self.extent),
            yRange=(low - 0.20 * span, high + 0.26 * span),
            padding=0.0,
        )
        self._labels()


def _energy_text(ev, mev, fmt=".4g"):
    if ev is None:
        return "—"
    return format(ev * 1000, fmt) + " meV" if mev else format(ev, fmt) + " eV"


def _bin_edges(x):
    return np.r_[x[0] - 0.5 * (x[1] - x[0]), 0.5 * (x[1:] + x[:-1]), x[-1] + 0.5 * (x[-1] - x[-2])]


def _survey_series(survey):
    """Check the composite channels reconstructed from unique strip arrivals."""
    if survey is None:
        return None
    columns = tuple(np.asarray(survey[k]) for k in ("relative_ev", "counts", "psf_e", "readout_e", "current_pA"))
    x, counts, _, _, current = columns
    if (
        x.ndim != 1 or len(x) < 2 or not np.all(np.diff(x) > 0.0)
        or any(v.shape != x.shape or not np.isfinite(v).all() for v in columns)
        or np.any(counts < 0) or np.any(counts != np.floor(counts)) or np.any(current < 0)
    ):
        raise ValueError("Invalid extended EELS survey channels")
    return columns


def _current_impacts(report, arrays, weights):
    """Collect arguments for an on-demand subpixel response on the physical strip."""
    from temsim.fem.eels import channels

    if "detector_x_mm" not in arrays and "detector_y_mm" not in arrays:
        return None
    pixel = arrays["pixel"]
    n = len(arrays["counts"])
    pitch = report["pitch_um"] * 0.001
    height = report["active_height_mm"]
    fwhm = report["sensor"]["psf_fwhm_px"]
    x, y = arrays["detector_x_mm"], arrays["detector_y_mm"]
    if (
        x.shape != pixel.shape or y.shape != pixel.shape or n != report.get("pixels", n)
        or not np.isfinite([pitch, height, fwhm]).all() or min(pitch, height) <= 0
        or not 0 <= fwhm <= n or not np.array_equal(channels(x, y, pitch, n, height)[0], pixel)
    ):
        raise ValueError("Invalid EELS coordinates for weighted detector response")
    hit = pixel >= 0
    return dict(x=x[hit]/pitch + n/2, y=y[hit]/pitch, n=n, height=height/pitch,
                fwhm=fwhm, weights=weights[hit] * 1e6)


class ColumnSpectrum(QWidget):
    """Display unmodified integer histograms and a separate readout in electron equivalents."""

    def __init__(self):
        super().__init__()
        self.data = None
        self.view = WheelSafeComboBox()
        self.view.addItems(["Low loss", "Full detector", "Channels"])
        self.view.setAccessibleName("Spectrum axis and range")
        self.view.currentIndexChanged.connect(self._draw)
        self.raw = QCheckBox("Raw arrivals")
        self.raw.setChecked(True)
        self.psf = QCheckBox("PSF only")
        self.noisy = QCheckBox("PSF + noise")
        self.noisy.setChecked(True)
        row = QHBoxLayout()
        row.addWidget(self.view)
        for box, colour in ((self.raw, _CYAN), (self.psf, _VIOLET), (self.noisy, _GOLD)):
            box.setStyleSheet(f"color: {colour}; font-weight: 600;")
            box.toggled.connect(self._curves)
            row.addWidget(box)
        self.current = QCheckBox("Weighted current")
        self.current.setToolTip(
            "Show absolute current per channel and the finite-strip PSF applied to individual hits.\n"
            "Electronic read noise applies to the count spectrum only."
        )
        self.current.toggled.connect(self._draw)
        self.current_key = _key("Raw current", _CYAN)
        self.current_psf_key = _key("Current + PSF", _VIOLET)
        for key in (self.current_key, self.current_psf_key):
            key.hide()
            row.addWidget(key)
        row.addWidget(self.current)
        self.fit = QPushButton("Fit spectrum")
        self.fit.clicked.connect(self._draw)
        row.addWidget(self.fit)
        self.cursor = _text()
        self.cursor.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        row.addWidget(self.cursor, 1)
        self.readout = _text()
        self.plot = _plot("Energy loss (eV)", "Electrons or equivalent / channel")
        self.plot.setObjectName("eelsColumnSpectrum")
        self.zero = _plot("Energy loss (eV)", "Electrons or equivalent / channel")
        self.zero.setObjectName("eelsZeroLoss")
        self.detail = _plot("Energy loss (eV)", "Electrons or equivalent / channel")
        self.detail.setObjectName("eelsLossDetail")
        self.lines = []
        self.half_line = None
        self.cross = []
        for plot in (self.plot, self.zero, self.detail):
            plot.getAxis("left").setWidth(84)
            plot.scene().sigMouseMoved.connect(lambda pos, p=plot: self._hover(p, pos))
        self.note = _text()
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.plot, 3)
        follow = QHBoxLayout()
        follow.addWidget(self.zero, 2)
        follow.addWidget(self.detail, 3)
        layout.addLayout(follow, 2)
        layout.addWidget(self.readout)
        layout.addWidget(self.note)

    def display(self, report, arrays, *, survey=None):
        x, counts, pixel = arrays["loss_axis_ev"], arrays["counts"], arrays["pixel"]
        psf, readout = arrays["psf_e"], arrays["readout_e"]
        if (
            x.ndim != 1
            or len(x) < 2
            or not np.isfinite(x).all()
            or not (np.all(np.diff(x) > 0.0) or np.all(np.diff(x) < 0.0))
            or any(v.shape != x.shape or not np.isfinite(v).all() for v in (counts, psf, readout))
            or pixel.ndim != 1
            or len(pixel) != report["emitted"]
            or pixel.dtype.kind not in "iu"
            or counts.dtype.kind not in "iu"
            or np.any(pixel < -1)
            or np.any(pixel >= len(x))
            or not np.array_equal(np.bincount(pixel[pixel >= 0], minlength=len(x)), counts)
            or report["detected"] != counts.sum()
        ):
            raise ValueError("Detector histogram and electron arrivals disagree")
        if bool(report.get("survey")) != (survey is not None):
            raise ValueError("Survey channels do not match the central exposure")
        self.survey = _survey_series(survey)
        self.survey_psf_pa = None
        if survey is not None and "psf_pA" in survey:
            signal = np.asarray(survey["psf_pA"], dtype=float)
            if (signal.shape != self.survey[0].shape or not np.isfinite(signal).all()
                    or np.any(signal < 0) or signal.sum() > self.survey[-1].sum() * (1 + 1.e-11)):
                raise ValueError("Invalid extended EELS survey PSF current")
            self.survey_psf_pa = signal
        calibration = report.get("zero_calibration")
        self.relative = calibration is not None
        self.zero_ev = float(calibration["zero_ev"]) if self.relative else 0.0
        if not np.isfinite(self.zero_ev) or (self.survey is not None and not self.relative):
            raise ValueError("Missing or invalid zero-loss calibration")
        # Translate the display grid only. Measurements and channel identities stay native.
        x = x - self.zero_ev
        self.data = x, counts, psf, readout
        self.current_pa = None
        self._impacts = None
        self.current_psf_pa = None
        self.weighted_width_ev = self.weighted_span_ev = None
        self.weighted_bounds = self.weighted_peak_ev = None
        self.weighted_regions = 0
        if "current_uA" in arrays:
            weights = np.asarray(arrays["current_uA"], dtype=float)
            if weights.shape != pixel.shape or not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError("Invalid detector current weights")
            hit = pixel >= 0
            per_bin = np.bincount(pixel[hit], weights[hit], minlength=len(x))
            if "weighted_counts" in arrays and not np.array_equal(arrays["weighted_counts"], per_bin):
                raise ValueError("Weighted spectrum disagrees with the detector arrivals")
            self.current_pa = per_bin * 1e6
            self._impacts = _current_impacts(report, arrays, weights)
        with QSignalBlocker(self.current):
            self.current.setChecked(False)
            self.current.setEnabled(self.current_pa is not None)
        self.valid = np.asarray(arrays.get("calibrated", np.ones_like(x, dtype=bool)), dtype=bool)
        if self.valid.shape != x.shape or not self.valid.any():
            raise ValueError("No supported detector calibration")
        sensor = report["sensor"]
        self.slit = report["slit_ev"]
        self.centre = report["centre_ev"] - self.zero_ev
        self.vacuum = is_vacuum(report["column"])
        self.mono = is_mono(report["column"]) and self.slit is None
        self.count_note = (
            "Each active-strip arrival contributes one raw count. "
            + (
                "Mono readout width includes the incident angular distribution, projector, spectrometer and detector."
                if self.mono
                else "Detector signals are primary-electron equivalents and may be negative after read noise."
            )
        )
        if self.survey is not None:
            self.count_note += " The composite uses separate exposures. Totals above refer to the central exposure."
        self.view.setItemText(0, "Zero loss" if self.vacuum and self.slit is None else "Low loss")
        self.zero_loss_strip = report.get("target_um_ev", 240.0) >= 1600.0
        self.zero_band = (-2.0, 2.0)
        peak = sensor["peak_ev"] - self.zero_ev if sensor.get("peak_ev") is not None else 0.0
        if self.mono:
            # Keep the native histogram in eV. Only the two initial viewports
            # and tick labels adapt to the narrow monoenergetic line.
            half_window = max(12 * report["ev_per_pixel"], 2.5 * (sensor["fwhm_ev"] or 0.0))
            self.zero_band = (peak - half_window, peak + half_window)
            self.mono_window = (peak - 5 * half_window, peak + 5 * half_window)
        elif self.vacuum or (self.zero_loss_strip and abs(x[-1] - x[0]) <= 4.0):
            # Vacuum surveys use a tighter detail around the measured peak.
            self.zero_band = (peak - 0.5, peak + 0.5)
        text = (
            f"PSF width {sensor['psf_fwhm_px']:.3g} px FWHM"
            f"    ·    Read noise {sensor['read_noise_e']:.4g} e⁻ RMS"
        )
        if self.relative:
            text += f"    ·    ZLP reference {self.zero_ev:+.6f} eV"
        if sensor["fwhm_ev"] is not None or sensor["raw_fwhm_ev"] is not None:
            text += (
                f"    ·    Local zero-loss FWHM   {_energy_text(sensor['raw_fwhm_ev'], self.mono)} raw"
                f"    /    {_energy_text(sensor['fwhm_ev'], self.mono)} readout"
            )
        self.landmarks = []
        measurement = report.get("measurement", {})
        self.readout.setToolTip("")
        self.half_bounds = None
        if measurement.get("half_span_ev") is not None:
            span = _energy_text(measurement["half_span_ev"], self.mono, ".5g")
            text += f"    ·    Readout span at half maximum {span}"
            self.readout.setToolTip(
                "The span runs between the outermost calibrated readout channels at or above half the "
                "zero-loss maximum. It includes gaps between separate peaks."
            )
            if sensor.get("peak_ev") is not None:
                height = readout[np.argmin(abs(x - peak))] * 0.5
                indices = np.flatnonzero(self.valid & (readout >= height))
                if len(indices) >= 2 and height > 0:
                    self.half_bounds = (indices[[0, -1]], height)
        if self.slit is None:
            if report.get("strip_centre_loss_ev") and report["strip_centre_loss_ev"] != self.zero_ev:
                self.landmarks.append(("Strip centre", report["strip_centre_loss_ev"] - self.zero_ev))
            if sensor.get("peak_ev") is not None:
                self.landmarks.append(("Zero-loss maximum", peak))
            if not self.vacuum and measurement.get("low_loss_counts", 0) > 0:
                self.landmarks.append(("Readout maximum in 12–22 eV", measurement["low_loss_peak_ev"] - self.zero_ev))
                text += f"    ·    {measurement['low_loss_counts']:,} hits in 12–22 eV"
        elif sensor.get("selection"):
            selection = sensor["selection"]
            text += (
                f"    ·    Final kinetic energy    {selection['target_detected']:,} in band"
                f"   /   {selection['other_detected']:,} outside"
            )
            band = measurement.get("specimen_band", {})
            if not self.vacuum and band.get("purity") is not None:
                text += f"    ·    Specimen loss purity {band['purity']:.3%}"
        self.count_readout = text
        self.count_tip = self.readout.toolTip()
        self._draw()

    def _measure_current(self):
        """Apply the same detector kernel once on first use, without read noise or peak fitting."""
        from temsim.fem import eels_sensor

        impacts = self._impacts
        signal = eels_sensor._spread(**impacts) if impacts["fwhm"] else self.current_pa.copy()
        self._impacts = None
        self.current_psf_pa = signal
        if not self.vacuum or self.slit is not None or not np.any(signal[self.valid] > 0):
            return
        axis = self.data[0]
        i = int(np.argmax(np.where(self.valid, signal, -np.inf)))
        # A separate high-loss exposure can contain a tail without the vacuum peak.
        if abs(axis[i]) > max(1., 2 * np.median(abs(np.diff(axis)))):
            return
        self.weighted_peak_ev = float(axis[i])
        self.weighted_width_ev = eels_sensor._width(axis, signal, self.valid, i)
        half = signal[i]*.5
        above = np.flatnonzero(self.valid & (signal >= half))
        self.weighted_regions = 1 + int(np.sum(np.diff(above) > 1))
        if len(above) >= 2:
            self.weighted_bounds = above[[0, -1]], half
            self.weighted_span_ev = float(abs(axis[above[-1]] - axis[above[0]]))

    def _current_caption(self):
        text = f"Detected current {self.current_pa.sum():.6g} pA"
        if self.current_psf_pa is not None:
            text += f"    ·    After finite strip PSF {self.current_psf_pa.sum():.6g} pA"
        if self.relative:
            text += f"    ·    ZLP reference {self.zero_ev:+.6f} eV"
        if self.weighted_peak_ev is not None:
            width = _energy_text(self.weighted_width_ev, True, ".5g") if self.weighted_width_ev is not None else "truncated"
            span = _energy_text(self.weighted_span_ev, True, ".5g")
            text += f"    ·    Weighted ZLP FWHM {width}    ·    Outer half span {span}"
            if self.weighted_regions > 1:
                text += f"    ·    {self.weighted_regions} half-height intervals"
        self.readout.setText(text)
        self.readout.setToolTip(
            "FWHM interpolates the half-height crossings around the maximum of the PSF current. "
            "Outer span uses the outermost calibrated channels at or above half height."
        )
        note = "Each arrival carries its source weight. Current excludes electronic read noise."
        if self.mono:
            note += " Mono response includes the incident phase space, projector and analyzer."
        if self.survey is not None:
            note += " Widths use the central exposure. The tail combines unique arrivals from separate exposures."
        self.note.setText(note)

    def _draw(self):
        if self.data is None:
            return
        loss, counts, psf, readout = self.data
        weighted = self.current.isChecked()
        if weighted and self._impacts is not None:
            self._measure_current()
        for box in (self.raw, self.psf, self.noisy):
            box.setEnabled(not weighted)
            box.setVisible(not weighted)
        self.current_key.setVisible(weighted)
        self.current_psf_key.setVisible(weighted and self.current_psf_pa is not None)
        if weighted:
            self._current_caption()
        else:
            self.readout.setText(self.count_readout)
            self.readout.setToolTip(self.count_tip)
            self.note.setText(self.count_note)
        mode = self.view.currentIndex()
        channel = mode == 2
        mev = self.mono and mode == 0
        x = np.arange(len(loss)) if channel else loss
        order = slice(None) if x[0] < x[-1] else slice(None, None, -1)
        x = x[order]
        edges = _bin_edges(x)
        lo, hi = edges[0], edges[-1]
        zero_band = self.zero_band
        mono_window = self.mono_window if self.mono else None
        if weighted and self.weighted_peak_ev is not None:
            mid = self.weighted_peak_ev
            half = max(12 * np.median(abs(np.diff(loss))), 2.5 * (self.weighted_width_ev or 0.))
            if self.weighted_bounds is not None:
                half = max(half, 1.3 * np.max(abs(loss[self.weighted_bounds[0]] - mid)))
            if not self.mono:
                half = max(half, .5)
            zero_band = mid - half, mid + half
            mono_window = mid - 5*half, mid + 5*half
        if mode == 0:
            if self.mono and counts[(loss >= mono_window[0]) & (loss <= mono_window[1])].any():
                lo, hi = max(lo, mono_window[0]), min(hi, mono_window[1])
            elif self.vacuum and self.slit is None:
                if counts[np.abs(loss) <= 2.0].any():
                    lo, hi = max(lo, -2.0), min(hi, 2.0)
            elif not self.zero_loss_strip and counts[(loss >= -5.0) & (loss <= 48.0)].any():
                lo, hi = max(lo, -5.0), min(hi, 48.0)
        self.lines.clear()
        self.cross.clear()
        self.survey_cross = None
        self.half_line = None
        # Detail panels have independent scales. Keep the zero-loss peak and the
        # much weaker valence signal legible without clipping negative noise.
        panes = [(self.plot, None, "")]
        if self.slit is None:
            panes.append((self.zero, zero_band, "Zero-loss region"))
            if self.vacuum:
                if self.survey is None:
                    self.detail.hide()
            else:
                panes.append((self.detail, (5.0, 45.0), "Low-loss region"))
        else:
            self.zero.hide()
            extent = max(1.0, self.slit * 1.3)
            panes.append((self.detail, (self.centre - extent, self.centre + extent), "Slit detail"))
        for plot, band, name in panes:
            plot.clear()
            axis = plot.getAxis("bottom")
            axis.setScale(1000.0 if mev else 1.0)
            energy_label = "Reference − kinetic energy" if self.vacuum else "Energy loss"
            if self.relative:
                energy_label = "Energy loss relative to ZLP"
            energy_label += " (meV)" if mev else " (eV)"
            plot.setLabel("bottom", "Detector channel" if channel else energy_label)
            a, b = lo, hi
            if band:
                band = (max(band[0], loss[self.valid].min()), min(band[1], loss[self.valid].max()))
                select = self.valid & (loss >= band[0]) & (loss <= band[1])
                show = bool(select.sum() > 1 and counts[select].any())
                plot.setVisible(show)
                if not show:
                    continue
                a, b = (min(x[select]), max(x[select])) if channel else band
                span = (
                    f"{band[0] * 1000:.4g} to {band[1] * 1000:.4g} meV" if mev
                    else f"{band[0]:.4g} to {band[1]:.4g} eV"
                )
                title = f"{counts[select].sum():,} calibrated hits"
                if weighted:
                    title = f"{self.current_pa[select].sum():.5g} pA"
                plot.setTitle(
                    f"{name}   ·   {title} within {span}",
                    color="#b4cde7",
                    size="10pt",
                )
            if self.slit is not None and not channel:
                region = pg.LinearRegionItem(
                    (self.centre - self.slit * 0.5, self.centre + self.slit * 0.5),
                    movable=False,
                    brush=pg.mkBrush(42, 200, 160, 35),
                    pen=pg.mkPen("#5ce6bd", width=1.3, style=Qt.DashLine),
                )
                region.setZValue(-10)
                region.setToolTip("Nominal kinetic-energy selection window")
                plot.addItem(region, ignoreBounds=True)
            if plot is self.plot and not channel:
                fmt = "+.6f" if self.mono and not mev else "+.3f"
                landmarks = self.landmarks
                if weighted:
                    landmarks = [(k, v) for k, v in self.landmarks if k == "Strip centre"]
                    if self.weighted_peak_ev is not None:
                        landmarks.append(("PSF current maximum", self.weighted_peak_ev))
                for name, energy in landmarks:
                    marker = pg.InfiniteLine(
                        energy,
                        angle=90,
                        movable=False,
                        label=f"{name}    {_energy_text(energy, mev, fmt)}",
                        pen=pg.mkPen("#9fb4cc", style=Qt.DotLine),
                        labelOpts=dict(
                            position=0.95, color="#c6defa", fill="#080e1b", anchors=[(0.0, 0.0)] * 2
                        ),
                    )
                    marker.setZValue(-1)
                    plot.addItem(marker, ignoreBounds=True)
            # The display axis can extend beyond the calibrated pencil sweep.
            bounds = np.flatnonzero(np.diff(np.r_[False, ~self.valid[order], False]))
            for i0, i1 in bounds.reshape(-1, 2):
                band_item = pg.LinearRegionItem(
                    (edges[i0], edges[i1]), movable=False, pen=None, brush=pg.mkBrush(125, 137, 157, 58)
                )
                band_item.setToolTip("Outside the detector energy calibration")
                plot.addItem(band_item, ignoreBounds=True)
            series = (self.current_pa,) if weighted else (counts, psf, readout)
            if weighted and self.current_psf_pa is not None:
                series += (self.current_psf_pa,)
            self._plot_channels(plot, x, edges, (a, b), [v[order] for v in series])
            limits = self.weighted_bounds if weighted else self.half_bounds
            if plot is self.zero and limits is not None:
                indices, height = limits
                ends = indices if channel else loss[indices]
                self.half_line = plot.plot(
                    ends, [height, height], pen=pg.mkPen(_GOLD, width=2, style=Qt.DashLine),
                    symbol="d", symbolSize=9, symbolBrush=_GOLD, symbolPen="#080e1b",
                )
                self.half_line.setToolTip(self.readout.toolTip())
            cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#dbeafe"))
            cursor.hide()
            plot.addItem(cursor, ignoreBounds=True)
            self.cross.append(cursor)
        if self.survey is not None:
            self._draw_survey()
        self._curves()
        annotation = "Grey outside calibration" if not self.valid.all() else "Hover for values"
        if self.slit is not None and not channel:
            annotation = "Green shows nominal window"
        self.cursor.setText(f"{counts.sum():,} detector hits   ·   {len(x):,} channels   ·   {annotation}")

    def _plot_channels(self, plot, x, edges, bounds, series):
        label = "Weighted current (pA / channel)" if self.current.isChecked() else "Electrons or equivalent / channel"
        plot.setLabel("left", label)
        # Both neighbouring samples can contribute to a segment crossing a view edge.
        first, last = np.searchsorted(x, bounds)
        visible = slice(max(0, first - 1), last + 1)
        high, low = 0.0, 0.0
        lines = []
        for i, (y, colour) in enumerate(zip(series, (_CYAN, _VIOLET, _GOLD))):
            high = max(high, float(y[visible].max(initial=0)))
            low = min(low, float(y[visible].min(initial=0)))
            if i == 0:
                curve = plot.plot(
                    edges, y, stepMode="center", pen=pg.mkPen(colour, width=1.5),
                    fillLevel=0.0, brush=pg.mkBrush(68, 211, 225, 50),
                )
            else:
                curve = plot.plot(x, y, pen=pg.mkPen(colour, width=1.6), antialias=True)
            lines.append(curve)
        self.lines.append(lines)
        high = high or 1.0
        top = high * (1.16 if self.mono and plot is self.plot else 1.095)
        plot.setRange(xRange=bounds, yRange=(low - 0.045 * high, top), padding=0.0)

    def _draw_survey(self):
        x, counts, psf, readout, current = self.survey
        plot = self.detail
        plot.clear()
        plot.show()
        plot.getAxis("bottom").setScale(1.0)
        plot.setLabel("bottom", "Energy loss relative to ZLP (eV)")
        edges = _bin_edges(x)
        # The primary exposure already shows the peak. Give its weak tail an
        # independent ordinate while retaining every original survey channel.
        lo = max(1.0, edges[0]) if x[-2] > 1.0 else edges[0]
        units = "pA" if self.current.isChecked() else "counts"
        plot.setTitle(
            f"High-loss tail   ·   Separate exposures · Unique arrivals   ·   {units} / channel",
            color="#b4cde7", size="10pt",
        )
        series = (current,) if self.current.isChecked() else (counts, psf, readout)
        if self.current.isChecked() and self.survey_psf_pa is not None:
            series += (self.survey_psf_pa,)
        self._plot_channels(plot, x, edges, (lo, edges[-1]), series)
        self.survey_cross = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#dbeafe"))
        self.survey_cross.hide()
        plot.addItem(self.survey_cross, ignoreBounds=True)

    def _curves(self):
        if self.current.isChecked():
            return
        choices = (self.raw, self.psf, self.noisy)
        if not any(box.isChecked() for box in choices):
            self.raw.setChecked(True)
        for curves in self.lines:
            for curve, box in zip(curves, choices):
                curve.setVisible(box.isChecked())
        if self.half_line is not None:
            self.half_line.setVisible(self.noisy.isChecked())

    def _hover(self, plot, pos):
        view = plot.getViewBox()
        if self.data is None or not view.sceneBoundingRect().contains(pos):
            return
        composite = plot is self.detail and self.survey is not None
        if composite:
            loss, counts, psf, readout, current = self.survey
        else:
            loss, counts, psf, readout = self.data
            current = self.current_pa
        channel = not composite and self.view.currentIndex() == 2
        axis = np.arange(len(loss)) if channel else loss
        target = view.mapSceneToView(pos).x()
        index = int(np.argmin(abs(axis - target)))
        for cursor in self.cross:
            cursor.setVisible(not composite)
            if not composite:
                cursor.setValue(axis[index])
        if self.survey_cross is not None:
            self.survey_cross.setVisible(composite)
            if composite:
                self.survey_cross.setValue(axis[index])
        mev = self.mono and self.view.currentIndex() == 0
        energy = _energy_text(loss[index], mev, ".5g") if composite or self.valid[index] else "Uncalibrated"
        origin = "Survey" if composite else f"Ch {index:,}"
        if self.current.isChecked():
            response = self.survey_psf_pa if composite else self.current_psf_pa
            text = f"{origin}   ·   {energy}   ·   {counts[index]:,} hits   ·   Raw {current[index]:.5g} pA"
            if response is not None:
                text += f"   ·   PSF {response[index]:.5g} pA"
            self.cursor.setText(text)
            return
        weighted = f"   ·   {current[index]:.5g} pA" if current is not None else ""
        self.cursor.setText(
            f"{origin}   ·   {energy}   ·   {counts[index]:,} hits{weighted}   ·   "
            f"PSF {psf[index]:.5g}   ·   Readout {readout[index]:.5g}"
        )


class SpectrometerField(QWidget):
    """Signed axial samples of the common magnetic solution used in this trace."""

    def __init__(self):
        super().__init__()
        self.curves, self.cursors, self.markers = [], [], []
        self.data = None
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.summary = _text()
        self.hover = _text()
        self.hover.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.fit = QPushButton("Fit field")
        self.fit.clicked.connect(self._fit)
        header.addWidget(self.summary, 1)
        header.addWidget(self.hover, 1)
        header.addWidget(self.fit)
        layout.addLayout(header)
        self.induction = _plot("", "Vertical field  By  (mT)")
        self.gradient = _plot(
            "Distance along the filter axis from entrance (mm)", "Field gradient  ∂By / ∂x  (T/m)"
        )
        self.induction.setXLink(self.gradient)
        for plot in (self.induction, self.gradient):
            layout.addWidget(plot, 1)
            plot.getAxis("left").setWidth(84)
            plot.disableAutoRange()
            plot.scene().sigMouseMoved.connect(lambda pos, p=plot: self._hover(p, pos))
        self.induction.getViewBox().sigResized.connect(self._labels)
        self.induction.getViewBox().sigXRangeChanged.connect(self._labels)
        layout.addWidget(
            _text(
                "Signed profiles on the mechanical reference orbit. "
                "The shaded sector is the magnetic prism. Positive local x points radially outwards."
            )
        )

    def _labels(self, *_args):
        position_plane_labels(
            self.induction.getViewBox(), ((mark.label, mark.value(), True) for mark in self.markers)
        )

    def display(self, report, packet):
        s, by, gradient = (np.asarray(packet[k]) for k in ("s_mm", "by_mt", "gradient_tm"))
        if any(a.shape != s.shape or not np.isfinite(a).all() for a in (by, gradient)):
            raise ValueError("Field profiles do not match spectrometer stations")
        self.data = s, by, gradient
        self.markers.clear()
        self.cursors.clear()
        self.curves.clear()
        meta = report["field"]
        self.summary.setText(
            f"3D magnetostatics   ·   {meta['nodes']:,} nodes   ·   Relative residual {meta['residual']:.3g}"
        )
        self.hover.setText("Hover for position, field and gradient")
        stations = {name: float(z) for z, name in report["stations"]}
        for plot, y, colour in ((self.induction, by, _CYAN), (self.gradient, gradient, _GOLD)):
            plot.clear()
            region = pg.LinearRegionItem(
                (stations["Prism in"], stations["Prism out"]),
                movable=False,
                pen=None,
                brush=pg.mkBrush(255, 189, 101, 20),
            )
            region.setZValue(-10)
            plot.addItem(region, ignoreBounds=True)
            for name, position in stations.items():
                mark = pg.InfiniteLine(
                    pos=position,
                    angle=90,
                    movable=False,
                    label=name if plot is self.induction else None,
                    labelOpts=label_options(_VIOLET if name.startswith("M") else _GOLD),
                    pen=pg.mkPen("#526681", style=Qt.DotLine),
                )
                plot.addItem(mark, ignoreBounds=True)
                if plot is self.induction:
                    self.markers.append(mark)
            plot.addLine(y=0.0, pen=pg.mkPen("#61738e"))
            self.curves.append(plot.plot(s, y, pen=pg.mkPen(colour, width=1.9), antialias=True))
            cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#dbeafe"))
            cursor.hide()
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)
        self._fit()

    def _fit(self):
        if self.data is None:
            return
        s, by, gradient = self.data
        self.gradient.setXRange(s[0], s[-1], padding=0.02)
        for plot, values, top in ((self.induction, by, 0.35), (self.gradient, gradient, 0.12)):
            lo, hi = min(0.0, values.min()), max(0.0, values.max())
            span = max(hi - lo, 1.0e-9)
            plot.setYRange(lo - 0.12 * span, hi + top * span, padding=0.0)
        self._labels()

    def _hover(self, plot, pos):
        view = plot.getViewBox()
        if self.data is None or not view.sceneBoundingRect().contains(pos):
            return
        s, by, gradient = self.data
        j = int(np.argmin(abs(s - view.mapSceneToView(pos).x())))
        for cursor in self.cursors:
            cursor.setValue(s[j])
            cursor.show()
        self.hover.setText(f"s {s[j]:,.4f} mm   ·   By {by[j]:+.5g} mT   ·   ∂By / ∂x {gradient[j]:+.5g} T/m")
