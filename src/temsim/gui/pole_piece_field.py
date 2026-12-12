"""A longitudinal section of the archived magnetostatic FEM solution."""

import json
from dataclasses import dataclass
from hashlib import file_digest

import numpy as np
import pyqtgraph as pg
from shiboken6 import isValid
from PySide6.QtCore import QObject, QRunnable, QRectF, QThreadPool, Qt, Signal, Slot
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from temsim.gui.compact_status_label import CompactStatusLabel
from temsim.gui.input_policy import WheelSafeComboBox as QComboBox
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


FIELD_FILE = OPERATING_MODE_CONFIG_ROOT / "nanoprobe_total_field" / "pole-piece-field.npz"


@dataclass
class FieldSection:
    z: np.ndarray
    x: np.ndarray
    fields: dict
    materials: np.ndarray
    names: tuple
    boundaries: tuple
    metadata: dict


def _sample_axis(data, key):
    axis = data[key]
    if axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all():
        raise ValueError(f"Invalid field coordinates: {key}")
    steps = np.diff(axis)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-4, atol=1e-8):
        raise ValueError(f"Expected uniformly spaced, ascending {key}")
    return axis


def _material_boundaries(materials, z, x):
    # Each pair describes one material interface halfway between sample centres.
    dz, dx = (z[1] - z[0]) / 2, (x[1] - x[0]) / 2
    row, col = np.nonzero(materials[:, 1:] != materials[:, :-1])
    vertical_z = np.repeat(z[col] + dz, 2)
    vertical_x = np.column_stack((x[row] - dx, x[row] + dx)).ravel()
    row, col = np.nonzero(materials[1:] != materials[:-1])
    horizontal_z = np.column_stack((z[col] - dz, z[col] + dz)).ravel()
    horizontal_x = np.repeat(x[row] + dx, 2)
    return np.concatenate((vertical_z, horizontal_z)), np.concatenate((vertical_x, horizontal_x))


def load_field_section(path):
    receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != receipt["section_sha256"]:
            raise ValueError("The section differs from the completed FEM solve")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            return _unpack_section(data, receipt)


def _unpack_section(data, receipt):
    z = _sample_axis(data, "z_mm")
    x = _sample_axis(data, "x_mm")
    metadata = json.loads(str(data["metadata_json"].item()))
    for key in ("label", "working_point", "plane", "solver", "cells", "dofs", "order",
                "relative_residual", "mesh_sha256", "solution_sha256"):
        if key not in metadata:
            raise ValueError(f"Missing FEM result metadata: {key}")
    if any(metadata[key] != receipt[key] for key in ("mesh_sha256", "solution_sha256")):
        raise ValueError("The field section and native solution identities differ")
    if metadata["grid_axis_order"] != ["x_mm", "z_mm"] or metadata["field_units"] != "T":
        raise ValueError("Expected the X–Z section in millimetres with B in tesla")
    shape = (x.size, z.size)
    fields = {}
    for label, key in (("Bx", "bx_t"), ("By", "by_t"), ("Bz", "bz_t")):
        values = data[key]
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid FEM field samples: {key}")
        fields[label] = values
    materials = data["material_id"]
    names = tuple(str(value) for value in data["material_names"])
    if (materials.shape != shape or materials.dtype.kind not in "iu" or not names
            or materials.min() < 0 or materials.max() >= len(names)):
        raise ValueError("The material map and field grid do not match")
    fields["|B|"] = np.hypot(np.hypot(fields["Bx"], fields["By"]), fields["Bz"])
    return FieldSection(z, x, fields, materials, names, _material_boundaries(materials, z, x), metadata)


class _LoadSignals(QObject):
    finished = Signal(object, object, str)


class _LoadSection(QRunnable):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.signals = _LoadSignals()

    def run(self):
        try:
            profile = load_profile(self.path)
            if "field_section" in profile["assets"]:
                validate_active_fem_profile(profile)
                path = input_file(profile, "field_section")
                input_file(profile, "field_section_receipt")
                section = load_field_section(path)
                if section.metadata["solution_sha256"] != profile["solution_sha256"]:
                    raise ValueError("The section belongs to another FEM working point")
            else:
                section = load_field_section(FIELD_FILE)
                section.metadata["label"] += " (historical reference)"
            error = ""
        except Exception as exc:
            section, error = None, str(exc)
        # A user can close the application while the large section is still loading.
        if isValid(self.signals):
            self.signals.finished.emit(self, section, error)


class PolePieceFieldPage(QWidget):
    """Display the fixed FEM field and the projection of an electron traced in it."""

    single_ray_requested = Signal()
    lens_scan_requested = Signal()
    _TRAJECTORY_KEY = "X–Z projection  ·  ○ emission  ·  × endpoint"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._section = None
        self._loading = None
        self._profile_path = None
        self.status = QLabel("Open this tab to load the reference FEM field.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.component = QComboBox()
        self.component.addItems(("|B|", "Bz", "Bx", "By"))
        self.boundaries = QCheckBox("Material boundaries")
        self.boundaries.setChecked(True)
        self.boundaries.setToolTip("Outline sampled interfaces between magnetic materials and the surrounding nonmagnetic domain.")
        self.fit = QPushButton("Fit section")
        self.region = QComboBox()
        self.region.setAccessibleName("Pole-piece region")
        self.region.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.region.setMinimumContentsLength(12)
        self.region.addItem("Whole column", None)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Field"))
        controls.addWidget(self.component)
        controls.addWidget(QLabel("Region"))
        controls.addWidget(self.region, 1)
        controls.addWidget(self.boundaries)
        controls.addWidget(self.fit)

        self.single_electron_button = QPushButton("Show electron trajectory")
        self.single_electron_button.setCheckable(True)
        self.single_electron_button.setToolTip("Overlay the single-electron trajectory on the reference field.")
        self.trajectory_fit = QPushButton("Fit trajectory")
        self.trajectory_fit.setToolTip("Fit both axes to the emitted electron, including narrow near-axis paths.")
        self.single_ray = QPushButton("Single electron")
        self.single_ray.setToolTip("Open emission settings and the trajectory in Ray Diagram.")
        self.lens_scan = QPushButton("Lens current scan")
        self.lens_scan.setToolTip("Compare lens currents using these gun settings.")
        self.trajectory_key = CompactStatusLabel(self._TRAJECTORY_KEY)
        actions = QHBoxLayout()
        actions.addWidget(self.single_electron_button)
        actions.addWidget(self.trajectory_fit)
        actions.addWidget(self.single_ray)
        actions.addWidget(self.lens_scan)
        actions.addWidget(self.trajectory_key, 1)

        self.plot = pg.PlotWidget(background="#080e1b")
        self.plot.setObjectName("polePieceFEMFieldPlot")
        self.plot.setLabel("bottom", "Axial distance from emitting tip, Z", units="mm")
        self.plot.setLabel("left", "Transverse position, X", units="mm")
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.image = pg.ImageItem(axisOrder="row-major", autoDownsample=True)
        self.plot.addItem(self.image)
        self.outline = self.plot.plot(pen=pg.mkPen((226, 236, 245, 190), width=1))
        self.outline.setZValue(1)
        self.trajectory = self.plot.plot(pen=pg.mkPen("#ff8cd7", width=2),
                                         shadowPen=pg.mkPen("#301634", width=4))
        self.trajectory.setZValue(3)
        self.trajectory_markers = pg.ScatterPlotItem(size=10, pen=pg.mkPen("#fff5fc", width=1.5),
                                                     brush=pg.mkBrush("#932569"))
        self.trajectory_markers.setZValue(4)
        self.plot.addItem(self.trajectory_markers)
        self._trajectory_result = None
        self.colourbar = pg.ColorBarItem(values=(0., 1.), colorMap=pg.colormap.get("viridis"),
                                         label="Magnetic flux density (T)", rounding=1e-8, colorMapMenu=False)
        self.colourbar.setToolTip("Drag the colour limits to resolve weaker fields. Select a component to reset its scale.")
        self.colourbar.setImageItem(self.image, insert_in=self.plot.getPlotItem())
        self.colourbar.hide()
        self._diverging = pg.ColorMap((0., .5, 1.), ("#2166ac", "#f7f7f7", "#b2182b"))
        self.readout = CompactStatusLabel()
        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addLayout(controls)
        layout.addLayout(actions)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.readout)
        self.component.setEnabled(False)
        self.region.setEnabled(False)
        self.boundaries.setEnabled(False)
        self.fit.setEnabled(False)
        self.component.currentTextChanged.connect(self._draw_component)
        self.region.currentIndexChanged.connect(self._fit)
        self.boundaries.toggled.connect(self.outline.setVisible)
        self.fit.clicked.connect(self._fit)
        self.plot.scene().sigMouseMoved.connect(self._position_changed)
        self.single_electron_button.toggled.connect(self._show_single_electron)
        self.trajectory_fit.clicked.connect(self._fit_trajectory)
        self.single_ray.clicked.connect(self.single_ray_requested)
        self.lens_scan.clicked.connect(self.lens_scan_requested)
        self._show_single_electron(False)

    def set_single_electron_mode(self, active=True):
        self.single_electron_button.setChecked(active)

    def _show_single_electron(self, active):
        self.trajectory_key.setVisible(active)
        self.trajectory_fit.setVisible(active)
        self.lens_scan.setVisible(active)
        self.trajectory.setVisible(active)
        self.trajectory_markers.setVisible(active)
        self.trajectory_fit.setEnabled(self._section is not None and self._trajectory_result is not None)

    @Slot(object)
    def set_trajectory(self, result):
        self._trajectory_result = result
        self.trajectory.clear()
        self.trajectory_markers.clear()
        self.trajectory_fit.setEnabled(False)
        self.trajectory_key.setText(self._TRAJECTORY_KEY)
        if result is None or self._section is None:
            return
        if result.metadata.get("field_sha256") != self._section.metadata["solution_sha256"]:
            self._trajectory_result = None
            self.trajectory_key.setText("This trajectory belongs to a different magnetic field.")
            return
        z, x = result.z_mm, result.x_mm
        self.trajectory.setData(z, x)
        self.trajectory_markers.setData(x=[z[0], z[-1]], y=[x[0], x[-1]], symbol=["o", "x"])
        self.trajectory_fit.setEnabled(True)
        if self.single_electron_button.isChecked():
            region = self.region.currentData()
            if region is not None and (z.max() < region["z_min_mm"] or z.min() > region["z_max_mm"]):
                # The electron stopped outside the selected lens. Bring its path into view.
                self.region.setCurrentIndex(0)
            if self.region.currentData() is None:
                self._fit_trajectory()

    def _fit_trajectory(self):
        if self._trajectory_result is None:
            return

        def bounds(values):
            low, high = float(np.min(values)), float(np.max(values))
            # Keep axial launches and very short paths visible down to a 1 nm window.
            padding = max(.05 * (high - low), .5e-6)
            return low - padding, high + padding

        result = self._trajectory_result
        self.plot.setRange(xRange=bounds(result.z_mm), yRange=bounds(result.x_mm), padding=0)

    def showEvent(self, event):
        super().showEvent(event)
        self._load_section()

    def set_fem_profile(self, path):
        if path == self._profile_path:
            return
        self._profile_path = path
        self._section = self._loading = None
        self.image.clear()
        self.outline.clear()
        self.colourbar.hide()
        self.set_trajectory(None)
        self.region.clear()
        self.region.addItem("Whole column", None)
        if self.isVisible():
            self._load_section()

    def _load_section(self):
        if self._section is None and self._loading is None:
            self.status.setText("Loading the FEM field section.")
            self._loading = job = _LoadSection(self._profile_path or default_fem_profile())
            job.signals.finished.connect(self._loaded, Qt.ConnectionType.QueuedConnection)
            QThreadPool.globalInstance().start(job)

    @Slot(object, object, str)
    def _loaded(self, job, section, error):
        if self._loading is not job:
            return
        self._loading = None
        if section is None:
            self.status.setText(f"Could not load the pole-piece FEM field: {error}")
            return
        self._section = section
        z, x, info = section.z, section.x, section.metadata
        dz, dx = z[1] - z[0], x[1] - x[0]
        self._draw_component(self.component.currentText())
        self.image.setRect(QRectF(z[0] - dz / 2, x[0] - dx / 2, dz * len(z), dx * len(x)))
        self.outline.setData(*section.boundaries, connect="pairs")
        self.status.setText(
            f"{info['label']}  ·  {info['plane']}  ·  "
            f"{info['cells']:,} elements, order {info['order']}"
        )
        self.status.setToolTip(
            f"Working point: {info['working_point']}\nSolver: {info['solver']}\n"
            f"Degrees of freedom: {info['dofs']:,}\nRelative residual: {info['relative_residual']:.4g}\n"
            f"Mesh SHA-256: {info['mesh_sha256']}\nSolution SHA-256: {info['solution_sha256']}"
        )
        self.component.setEnabled(True)
        for region in info.get("pole_regions", ()):
            self.region.addItem(region["label"], region)
        self.region.setEnabled(self.region.count() > 1)
        self.fit.setEnabled(True)
        self.boundaries.setEnabled(True)
        self.colourbar.show()
        self._fit()
        self.set_trajectory(self._trajectory_result)

    def _draw_component(self, component):
        if self._section is None:
            return
        values = self._section.fields[component]
        magnitude = component == "|B|"
        limit = max(abs(float(values.min())), abs(float(values.max()))) or np.finfo(float).eps
        self.image.setImage(values, autoLevels=False)
        self.colourbar.setColorMap(pg.colormap.get("viridis") if magnitude else self._diverging)
        self.colourbar.setLevels((0. if magnitude else -limit, limit))

    def _fit(self, *_args):
        if self._section is not None:
            z, x = self._section.z, self._section.x
            region = self.region.currentData()
            if region is None:
                self.plot.setRange(xRange=(z[0], z[-1]), yRange=(x[0], x[-1]), padding=.01)
            else:
                radius = region["radius_mm"]
                self.plot.setRange(xRange=(region["z_min_mm"], region["z_max_mm"]),
                                   yRange=(-radius, radius), padding=.1)

    def _position_changed(self, pos):
        section = self._section
        if section is None:
            return
        view = self.plot.getViewBox()
        point = view.mapSceneToView(pos)
        iz = round((point.x() - section.z[0]) / (section.z[1] - section.z[0]))
        ix = round((point.y() - section.x[0]) / (section.x[1] - section.x[0]))
        if not view.sceneBoundingRect().contains(pos) or not (0 <= iz < len(section.z) and 0 <= ix < len(section.x)):
            self.readout.clear()
            return
        material = section.names[section.materials[ix, iz]]
        material = "air / nonmagnetic" if material == "air" else material.replace("_", " ")
        bx, by, bz = (section.fields[key][ix, iz] for key in ("Bx", "By", "Bz"))
        self.readout.setText(
            f"Z {section.z[iz]:g} mm, X {section.x[ix]:g} mm  ·  "
            f"(Bx, By, Bz) = ({bx:.5g}, {by:.5g}, {bz:.5g}) T  ·  {material}"
        )
