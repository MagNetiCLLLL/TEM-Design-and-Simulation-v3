"""Single-electron emission and projected trajectories in the Ray Diagram."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from temsim.component_names import APERTURE_NAMES
from temsim.gui.compact_status_label import CompactStatusLabel
from temsim.gui.projection_angle_controls import ProjectionAngleControls
from temsim.gui.ray_plane_labels import label_options, position_plane_labels, short_name
from temsim.gui.single_electron_panel import SingleElectronPanel
from temsim.gui.transverse_projection import project_transverse_values, projection_axis_name


def _plane_name(key):
    """Accept editor component keys and preformatted FEM names."""
    if key == "projection_chamber_dpa_aperture":
        return "DPA aperture"
    if key == "selected_area_aperture":
        return "SA aperture"
    return short_name(key, APERTURE_NAMES.get(key, key.replace("_", " ")))


def _ray_plot(object_name):
    plot = pg.PlotWidget(background="#050816")
    plot.setObjectName(object_name)
    plot.setLabel("bottom", "Axial distance from emitting tip, Z", units="mm")
    plot.setLabel("left", "X", units="mm")
    for axis in ("left", "bottom"):
        plot.getAxis(axis).enableAutoSIPrefix(False)
    plot.showGrid(x=True, y=True, alpha=.18)
    return plot


class SingleElectronRays(QWidget):
    request_field_map = Signal()
    request_lens_scan = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._trace = None
        self.emission = SingleElectronPanel()
        self.projection_controls = ProjectionAngleControls()
        self.fit = QPushButton("Fit trajectory")
        self.field_map = QPushButton("Show field map")
        self.lens_scan = QPushButton("Lens current scan")
        controls = QHBoxLayout()
        controls.addWidget(self.projection_controls)
        controls.addWidget(self.fit)
        controls.addStretch()
        controls.addWidget(self.field_map)
        controls.addWidget(self.lens_scan)

        self.plot = _ray_plot("singleElectronRayPlot")
        self._planes = []
        self._landmarks = ()
        self._full_curve = None
        view = self.plot.getViewBox()
        view.sigXRangeChanged.connect(self._visible_curve)
        view.disableAutoRange()
        view.sigResized.connect(self._position_labels)
        view.sigXRangeChanged.connect(self._position_labels)
        self.trajectory = self.plot.plot(pen=pg.mkPen("#7dd3fc", width=1.8), antialias=True)
        self.origin = self.plot.plot(pen=None, symbol="o", symbolSize=8, symbolBrush="#4ade80",
                                     symbolPen="#052e16")
        self.endpoint = self.plot.plot(pen=None, symbol="d", symbolSize=13, symbolPen="#050816")
        self._units = "mm"
        self.status = CompactStatusLabel()
        layout = QVBoxLayout(self)
        layout.addWidget(self.emission)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        layout.addWidget(self.plot, 1)

        self.fit.clicked.connect(self._fit_trajectory)
        self.field_map.clicked.connect(self.request_field_map)
        self.emission.result_changed.connect(self.display_trace)
        self.lens_scan.clicked.connect(self.request_lens_scan)
        self.projection_controls.angle_changed.connect(self._project)
        self.display_trace(None)

    def _position_labels(self):
        entries = ((line.label, line.value(), line.priority) for line in self._planes)
        position_plane_labels(self.plot.getViewBox(), entries)

    def _mark_planes(self, landmarks):
        # Only draw references captured by this solver. An aperture line marks
        # its axial position, not a second ray or evidence of transmission.
        for key, z in landmarks:
            label = _plane_name(key)
            name = label.lower()
            aperture = "aperture" in name
            sample = "specimen" in name or "sample" in name
            detector = any(key in name for key in ("detector", "camera", "screen")) or name in {
                "bf", "df", "haadf",
            }
            colour = ("#fbbf24" if aperture else "#f0abfc" if sample else
                      "#5eead4" if detector else "#bfdbfe")
            ink = pg.mkColor(colour)
            ink.setAlpha(170 if aperture or sample or detector else 95)
            pen = pg.mkPen(ink, style=Qt.PenStyle.DashLine if aperture else Qt.PenStyle.DotLine)
            line = pg.InfiniteLine(pos=float(z), angle=90, movable=False, pen=pen, label=label,
                                   labelOpts=label_options(colour, bottom=aperture))
            line.priority = aperture or sample or detector
            line.setZValue(-1)
            line.setToolTip(f"{label}  ·  Z = {z:.8g} mm from tip")
            self.plot.addItem(line, ignoreBounds=True)
            self._planes.append(line)

    def display_trace(self, trace):
        self._full_curve = None
        self._trace = trace
        self.fit.setEnabled(trace is not None)
        self.projection_controls.setEnabled(trace is not None)
        landmarks = (tuple(map(tuple, trace.metadata.get("landmarks", ()))) if trace is not None
                     else self._landmarks if self.emission.retain_planes else ())
        same_planes = bool(landmarks) and landmarks == self._landmarks
        if not same_planes:
            for line in self._planes:
                self.plot.removeItem(line)
            self._planes.clear()
            self._landmarks = landmarks
            self._mark_planes(landmarks)
        if trace is None:
            for item in (self.trajectory, self.origin, self.endpoint):
                item.clear()
            self.status.setText("Choose Emit one electron to display its trajectory.")
            return
        info = trace.metadata
        self.emission.retain_planes = False
        component = _plane_name(info["component"])
        outcome = info["outcome"]
        colour = {"detected": "#5eead4", "intercepted": "#fb7185",
                  "absorbed": "#fb7185"}.get(outcome, "#fbbf24")
        self.endpoint.setSymbolBrush(colour)
        self.status.setText(
            f"End point  ·  {component}  ·  X {trace.x_mm[-1]:.7g} mm"
            f"  ·  Y {trace.y_mm[-1]:.7g} mm  ·  Z {trace.z_mm[-1]:.8g} mm"
        )
        self._project(self.projection_controls.angle_deg)
        if not (same_planes and info.get("cache_kind") in ("exact", "interpolated")):
            self._fit_trajectory()

    def _project(self, angle):
        self.plot.setLabel("left", projection_axis_name(angle), units=self._units)
        if self._trace is None:
            return
        # Keep the user's axial and transverse zoom while rotating the view.
        self.plot.getViewBox().disableAutoRange()
        trace = self._trace
        transverse = project_transverse_values(trace.x_mm, trace.y_mm, angle)
        self._full_curve = (trace.z_mm, transverse)
        self._visible_curve()
        self.origin.setData(trace.z_mm[:1], transverse[:1])
        self.endpoint.setData(trace.z_mm[-1:], transverse[-1:])

    def _visible_curve(self, *_):
        """Keep the full path for analysis. Draw real extrema in each visible bin."""
        if self._full_curve is None:
            return
        z, u = self._full_curve
        if not self._trace.metadata.get("cache_kind") or len(z) <= 6000 or np.any(np.diff(z) < 0):
            self.trajectory.setData(z, u)
            return
        lo, hi = self.plot.getViewBox().viewRange()[0]
        start = max(0, int(np.searchsorted(z, lo))-1)
        end = min(len(z), int(np.searchsorted(z, hi))+1)
        if end-start <= 6000:
            self.trajectory.setData(z[start:end], u[start:end])
            return
        width = (end-start+1499)//1500
        last = start+(end-start)//width*width
        block = u[start:last].reshape(-1, width)
        offset = np.arange(start, last, width)
        indices = np.unique(np.r_[start, offset+block.argmin(axis=1), offset+block.argmax(axis=1),
                                  np.arange(last-1, end)])
        self.trajectory.setData(z[indices], u[indices])

    def _fit_trajectory(self):
        if self._trace is None:
            return
        z, u = self._full_curve
        # Retain the entire instrument even if the electron stops in the gun.
        planes = [line.value() for line in self._planes]
        left, right = min([z.min(), *planes]), max([z.max(), *planes])
        margin = .04 * (right-left) if right > left else .001
        lo, hi = min(0., u.min()), max(0., u.max())
        span = max(hi-lo, 1.e-6)
        # Data and zoom stay in mm. Change the tick labels for very small rays.
        scale, self._units = (1.e6, "nm") if span < .001 else (1.e3, "µm") if span < 1. else (1., "mm")
        self.plot.getAxis("left").setScale(scale)
        self.plot.setLabel("left", projection_axis_name(self.projection_controls.angle_deg), units=self._units)
        self.plot.getViewBox().setRange(xRange=(left-margin, right+margin),
                                        yRange=(lo-.18*span, hi+.26*span),
                                        padding=0., disableAutoRange=True)
        self._position_labels()


class LensScanRays(QWidget):
    """Project the same physical emission in all three scanned magnetic fields."""

    request_scan = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("lensScanRays")
        self.data = ()
        self.ray_id = ""
        self.trajectories = []
        self.endpoints = []
        self.projection_controls = ProjectionAngleControls()
        self.fit = QPushButton("Fit trajectories")
        self.back = QPushButton("Back to lens current scan")
        controls = QHBoxLayout()
        controls.addWidget(self.projection_controls)
        controls.addWidget(self.fit)
        controls.addStretch()
        controls.addWidget(self.back)
        self.plot = _ray_plot("lensScanRayPlot")
        self.plot.addLegend(offset=(8, -8))
        self.status = CompactStatusLabel()
        self.end_status = CompactStatusLabel()
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.end_status)
        self.fit.clicked.connect(self._fit)
        self.back.clicked.connect(self.request_scan)
        self.projection_controls.angle_changed.connect(self._project)

    def display_traces(self, data, currents, ray_id):
        from temsim.gui.lens_tuning_scan import COLORS

        if len(data) != 3 or len(currents) != 3:
            raise ValueError("Select one emission at all three scan currents")
        self.data = data
        self.ray_id = ray_id
        self.plot.clear()
        self.trajectories.clear()
        self.endpoints.clear()
        emission = data[0][1]["emission"]
        self.status.setText(
            f"{ray_id}   ·   Tip X {emission['x_nm']:.6g} nm, Y {emission['y_nm']:.6g} nm"
            f"   ·   {emission['energy_ev']:.6g} eV"
            f"   ·   Local polar {emission['polar_deg']:.6g}°, azimuth {emission['azimuth_deg']:.6g}°"
        )
        styles = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine)
        summaries = []
        for i, ((xyz, meta), current) in enumerate(zip(data, currents, strict=True)):
            name = f"{current:+.10g} A"
            pen = pg.mkPen(COLORS[i], width=1.6, style=styles[i])
            self.trajectories.append(self.plot.plot(pen=pen, name=name))
            marker = self.plot.plot(pen=None, symbol=("o", "d", "t")[i],
                                    symbolSize=8, symbolBrush=COLORS[i], symbolPen=COLORS[i])
            self.endpoints.append(marker)
            x, y, z = xyz[-1]
            component = meta["component"].replace("_", " ")
            summaries.append(f"{name}  {component} ({x:.5g}, {y:.5g}, {z:.7g})")
        self.end_status.setText("End X, Y, Z (mm)   ·   " + "   ·   ".join(summaries))
        self._project(self.projection_controls.angle_deg)
        self._fit()

    def _project(self, angle):
        self.plot.setLabel("left", projection_axis_name(angle), units="mm")
        for (xyz, _), curve, endpoint in zip(self.data, self.trajectories, self.endpoints, strict=True):
            transverse = project_transverse_values(xyz[:, 0], xyz[:, 1], angle)
            curve.setData(xyz[:, 2], transverse)
            endpoint.setData(xyz[-1:, 2], transverse[-1:])
        self.plot.getViewBox().enableAutoRange(axis=pg.ViewBox.YAxis)

    def _fit(self):
        if self.trajectories:
            self.plot.getViewBox().autoRange(items=self.trajectories, padding=.04)
