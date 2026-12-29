"""Position views for one FEM trace, independent of the editable column models."""
from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from temsim.fem.ray_paths import representative_indices
from temsim.gui.beam_colours import emission_colour
from temsim.gui.ray_view_controls import OBSERVATION_TAB, POSITION_TAB, RayPlaneNavigation
from temsim.gui.transverse_projection import (
    orthogonal_axis_name, projection_axis_name, transverse_view_coordinates,
)


def _plane(paths, z):
    """Interpolate only within a single recorded segment of the same source ID."""
    right = int(np.searchsorted(paths.z_mm, z))
    if right < len(paths.z_mm) and z == paths.z_mm[right]:
        xy = paths.xy_mm[:, right]
    elif right == 0 or right == len(paths.z_mm):
        return paths.source_ids[:0], np.empty((0, 2))
    else:
        low, high = paths.z_mm[right-1:right+1]
        t = (z-low)/(high-low)
        xy = (1.-t)*paths.xy_mm[:, right-1] + t*paths.xy_mm[:, right]
    valid = np.isfinite(xy).all(axis=1)
    if z == paths.z_mm[-1]:
        valid &= np.isin(paths.groups, (3, 4))
    return paths.source_ids[valid], xy[valid]


def _arrivals(folder, report, receiver=False):
    """Use the complete weighted census only with the current trace's receipt."""
    digest = report.get("path_sha256" if receiver else "landings_sha256")
    if not folder or not digest:
        return None
    path = Path(folder) / ("paths.npz" if receiver else "landings.npz")
    try:
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                return None
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                if receiver:
                    hit = data["all_hit"]
                    if hit.dtype.kind != "b" or hit.shape != (report["specimen_rays"],):
                        return None
                    ids, xy = data["all_ids"][hit], data["final_mm"][hit]
                    current = data["current_uA"][hit] * 1.e6
                    n, expected = report["detector_rays"], report["detector_pA"]
                else:
                    ids, xy = data["ray_ids"], data["end"][:, :2] * 1.e3
                    current = data["current_uA"] * 1.e6
                    n, expected = report["sample"], report["sample_nA"] * 1000.
        if (xy.shape == (n, 2) and ids.shape == current.shape == (n,) and ids.dtype.kind in "iu"
                and np.isfinite(xy).all() and np.isfinite(current).all() and np.all(current >= 0.)
                and np.isclose(current.sum(), expected, rtol=1.e-8, atol=1.e-9)):
            return ids, xy, current
    except (OSError, BadZipFile, ValueError, KeyError, IndexError, TypeError, EOFError):
        pass
    return None


def _spot():
    plot = pg.PlotWidget(background="#050816")
    plot.setMenuEnabled(False)
    plot.showGrid(x=True, y=True, alpha=.18)
    plot.setAspectLocked(True)
    plot.disableAutoRange()
    plot.getAxis("left").setWidth(67)
    plot.getAxis("bottom").setHeight(42)
    plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
    plot.setMinimumHeight(112)
    points = pg.ScatterPlotItem(size=5, pen=None, hoverable=True,
                                tip=lambda x, y, data: f"Source ID {data}\nU {x:.6g} · V {y:.6g}")
    plot.addItem(points)
    return plot, points


def _row(*widgets):
    row = QHBoxLayout()
    row.setSpacing(4)
    for widget in widgets:
        row.addWidget(widget)
    return row


def _label():
    label = QLabel()
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


class FEMBeamPanel(QWidget):
    """FEM tip coordinates and transverse positions at a selectable axial plane."""

    z_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(258)
        self._angle = 0.
        self._unit = "µm"
        self._scale = 1.e3
        self._incident = None
        self.tabs = QTabWidget()
        spots, observation = QWidget(), QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(spots)
        self.tabs.addTab(scroll, POSITION_TAB)
        self.tabs.addTab(observation, OBSERVATION_TAB)
        self.navigation = RayPlaneNavigation("femRay")
        self.z_spin = self.navigation.z_spin
        self.z_spin.valueChanged.connect(self.select_z)
        self.navigation.go.clicked.connect(lambda: self.select_z(self.z_spin.value()))
        self.tip = self.navigation.tip
        self.specimen = self.navigation.specimen
        self.receiver = self.navigation.receiver
        self.tip.clicked.connect(lambda: self.select_z(0.))
        self.specimen.clicked.connect(lambda: self.select_z(self._incident.z_mm[-1]))
        self.receiver.clicked.connect(lambda: self.select_z(self._projected.z_mm[-1]))
        self.source_plot, self.source_points = _spot()
        self.beam_plot, self.beam_points = _spot()
        self.source_plot.setToolTip("FEM tip-plane coordinates, coloured by position azimuth.")
        self.beam_plot.setToolTip("Colour follows the source ID. Grey points have no recorded tip coordinates.")
        self.fit_source = QPushButton("Fit source")
        self.fit_beam = QPushButton("Fit beam")
        self.fit_source.clicked.connect(lambda: self._fit(self.source_plot, self._source_xy))
        self.fit_beam.clicked.connect(lambda: self._fit(self.beam_plot, self._beam_xy))
        self.source_summary, self.beam_summary = _label(), _label()
        self.details = _label()
        self.details.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        outer.addWidget(self.navigation)
        outer.addWidget(self.tabs)
        view = QVBoxLayout(spots)
        view.setContentsMargins(4, 4, 4, 4)
        view.setSpacing(4)
        view.addLayout(_row(QLabel("Source position X-Y"), self.fit_source))
        view.addWidget(self.source_plot, 1)
        view.addWidget(self.source_summary)
        view.addLayout(_row(QLabel("Transverse beam X-Y"), self.fit_beam))
        view.addWidget(self.beam_plot, 1)
        view.addWidget(self.beam_summary)
        QVBoxLayout(observation).addWidget(self.details)
        self.clear()

    def clear(self):
        self._incident = self._projected = None
        self._sample = self._hits = None
        self._source_xy = self._beam_xy = np.empty((0, 2))
        self._source_ids = self._beam_ids = np.empty(0, dtype=np.int64)
        self._colours = {}
        self.source_points.clear()
        self.beam_points.clear()
        self.source_summary.setText("Waiting for FEM trajectories")
        self.beam_summary.clear()
        self.details.clear()
        with QSignalBlocker(self.z_spin):
            self.z_spin.setRange(0., 0.)
        self.navigation.setEnabled(False)
        self.setEnabled(False)

    def set_data(self, incident, projection, result, directory, *, projection_directory=None):
        if incident is None:
            self.clear()
            return
        new_trace = self._incident is not incident
        self._incident = incident
        self._projected = projection[1] if projection else None
        self._hits = _arrivals(projection_directory, projection[0], True) if projection else None
        self._sample = _arrivals(directory, result or {})
        self.navigation.setEnabled(True)
        self.setEnabled(True)
        self.receiver.setEnabled(bool(projection))
        self.tip.setEnabled(bool(abs(incident.z_mm[0]) < 1.e-9))
        with QSignalBlocker(self.z_spin):
            self.z_spin.setRange(incident.z_mm[0], (self._projected or incident).z_mm[-1])
        if new_trace:
            self._colours = {}
            self._source_xy = np.empty((0, 2))
            self.source_points.clear()
            if self.tip.isEnabled():
                ids, xy = _plane(incident, incident.z_mm[0])
                self._source_ids = ids
                self._source_xy = xy * 1.e6
                self._colours = {int(i): pg.mkBrush(emission_colour("source", az, int(i)))
                                 for i, az in zip(ids, np.arctan2(xy[:, 1], xy[:, 0]))}
                self._draw(self.source_points, ids, self._source_xy)
                self._fit(self.source_plot, self._source_xy)
                self.source_summary.setText(f"{len(ids):,} tip paths · colour by source azimuth")
            else:
                self.source_summary.setText("No tip coordinates recorded")
            self.fit_source.setEnabled(bool(len(self._source_xy)))
        self.select_z(incident.z_mm[-1] if new_trace else self.z_spin.value())

    def select_z(self, z_mm):
        if self._incident is None or not np.isfinite(z_mm):
            return
        segment = self._incident
        if self._projected and z_mm > segment.z_mm[-1] + 1.e-9:
            segment = self._projected
        z = float(np.clip(z_mm, segment.z_mm[0], segment.z_mm[-1]))
        endpoint = abs(z-segment.z_mm[-1]) <= 1.e-9
        if endpoint:
            z = float(segment.z_mm[-1])
        with QSignalBlocker(self.z_spin):
            self.z_spin.setValue(z)
        census = None
        label = f"Z = {z:.7f} mm"
        if endpoint:
            if segment is self._incident:
                census, label = self._sample, "Specimen"
            else:
                census, label = self._hits, "Receiver hits"
        if census is None:
            ids, xy = _plane(segment, z)
            current = None
            note = f"{len(ids):,} representative paths"
            detail = "Display sample only. Interpolation requires two recorded positions on the same trajectory."
        else:
            ids, xy, current = census
            note = f"{len(ids):,} arrivals · {current.sum():.6g} pA"
            detail = "Full population · weighted by absolute current. Grey points lack a recorded tip position."
        extent = np.max(np.abs(xy), initial=0.)
        self._scale, self._unit = ((1., "mm") if extent >= 1. else
                                   (1.e3, "µm") if extent >= .001 else (1.e6, "nm"))
        # Retain the same source colours as the full-length diagram. Draw
        # those paths last so the larger endpoint census cannot obscure them.
        if len(ids) > 2048:
            known = np.isin(ids, self._source_ids)
            matched = representative_indices(np.flatnonzero(known), 2048)
            selected = np.r_[representative_indices(np.flatnonzero(~known), 2048 - len(matched)), matched]
        else:
            selected = np.arange(len(ids))
        self._beam_ids = ids[selected]
        self._beam_xy = xy[selected]*self._scale
        self._draw(self.beam_points, self._beam_ids, self._beam_xy)
        self._axes()
        self._fit(self.beam_plot, self._beam_xy)
        self.fit_beam.setEnabled(bool(len(ids)))
        if len(selected) < len(ids):
            note += f" · {len(selected):,} shown"
        self.beam_summary.setText(f"{label} · {note}")
        if len(xy) and (current is None or current.sum() > 0.):
            centre = np.average(xy, axis=0, weights=current)
            rms = np.sqrt(np.average(np.sum((xy-centre)**2, axis=1), weights=current))
            x, y = centre*self._scale
            detail += (f"\n\nCentroid in physical X-Y ({self._unit})\n{x:.6g}, {y:.6g}"
                       f"\n\nRMS radius about centroid\n{rms*self._scale:.6g} {self._unit}")
        self.details.setText(f"{label} · {note}\n\n{detail}")
        self.z_changed.emit(z)

    def _axes(self):
        for plot, unit in ((self.source_plot, "nm"), (self.beam_plot, self._unit)):
            for axis, name in (("bottom", projection_axis_name), ("left", orthogonal_axis_name)):
                plot.getAxis(axis).setLabel(name(self._angle), units=unit, siPrefixEnableRanges=())

    def _draw(self, points, ids, xy):
        u, v = transverse_view_coordinates(*xy.T, self._angle)
        neutral = pg.mkBrush("#94a3b8")
        points.setData(x=u, y=v, data=ids, brush=[self._colours.get(i, neutral) for i in ids])

    @staticmethod
    def _fit(plot, xy):
        half = max(float(np.max(np.hypot(*xy.T), initial=0.))*1.08, 1.e-6)
        plot.setRange(xRange=(-half, half), yRange=(-half, half), padding=0.)

    def set_angle(self, angle_deg):
        """Change the display basis only, keeping both viewports unchanged."""
        self._angle = float(angle_deg)
        self._axes()
        if len(self._source_xy):
            self._draw(self.source_points, self._source_ids, self._source_xy)
        if len(self._beam_xy):
            self._draw(self.beam_points, self._beam_ids, self._beam_xy)
