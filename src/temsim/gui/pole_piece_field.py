"""Longitudinal sections of the live C1/C2 fields and the reference column."""

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest, sha256

import numpy as np
import pyqtgraph as pg
from shiboken6 import isValid
from PySide6.QtCore import QObject, QRunnable, QRectF, QSignalBlocker, QThreadPool, Qt, Signal, Slot
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from temsim.gui.compact_status_label import CompactStatusLabel
from temsim.gui.input_policy import WheelSafeComboBox as QComboBox
from temsim.fem.normal_default import DUAL_GAP, DUAL_PITCH_MM, is_reference_profile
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


def _condenser_sections(profile, plan):
    """One fresh two-winding solve supplies all three pre-window display choices."""
    import tomllib
    from matplotlib.path import Path
    from scipy.interpolate import RegularGridInterpolator
    from temsim.cad.condenser_design import build_condenser
    from temsim.fem.condenser_study import study
    from temsim.fem.illumination import read_lenses
    from temsim.fem.lens_scan_fields import load_bore_table
    from temsim.fem.relay import reference
    from temsim.fem.split_condenser import SplitCondenser
    from temsim.physics.condenser_geometry_study import Pack, mesh_axes, solve_pair_maps

    geometry = plan["geometry"]
    amps = plan["lenses_A"]
    if (plan["reference"] != reference(profile) or amps != read_lenses(plan["current_A"])
            or not np.isfinite([amps["C1"], amps["C2"]]).all()):
        raise ValueError("The selected illumination and condenser winding inputs disagree")
    data = study(profile, meshes=())
    with input_file(profile, "column_manifest").open("rb") as stream:
        solids = build_condenser(tomllib.load(stream), data)[0][geometry]
    if geometry == DUAL_GAP:
        spec = plan["split"]
        pair = SplitCondenser(profile, load_bore_table(profile, "column"), pitch_mm=spec["pitch_mm"],
                              return_plate=True, retain_native=True)
        check = pair.summary()
        # Norm reductions can vary at the last bit with the BLAS thread count.
        # Keep the exact unit hashes and physical metadata authoritative.
        if (not np.allclose(check["residuals"], spec["residuals"], rtol=1.e-7, atol=1.e-14)
                or check != dict(spec, residuals=check["residuals"])):
            raise ValueError("The dual-gap FEM basis differs from the active trace. Retrace the beam.")
        maps = pair.native_maps
        label = "B · Dual-gap"
        gaps = [(f"C{i}", .5*(lo + hi)) for i, (lo, hi) in enumerate(spec["gaps_from_tip_mm"], 1)]
        del pair
    elif geometry == "installed" and plan.get("split") is None:
        # The original transport uses a 3-D basis. Its isolated R-Z comparison
        # shares the winding currents and section, but has its own solution ID.
        sections = data["sections_local_zr_mm"]
        packs = [Pack(**row) for row in data["packs_mm"]]
        axes = mesh_axes(sections, packs, DUAL_PITCH_MM, 170.)
        maps = solve_pair_maps(axes, sections["installed"], packs, data["relative_permeability"])
        label = "tecnai\u6781\u9774 · Shared gap"
        spacer = next(s for s in solids if s.key == "separator")
        gaps = [("Shared", data["exit_mm"] + np.mean([z for z, _ in spacer.shape["section_zr_mm"]]))]
    else:
        raise ValueError("Unknown C1/C2 pole assembly")

    # The display grid is independent of the FEM mesh. Reflect Br with odd
    # parity and Bz with even parity. Draw the exact CAD outlines on top.
    origin = data["exit_mm"]
    # build_condenser enforces a 300 mm cartridge and 90 mm housing radius.
    zz = np.arange(-4., 304.5, .5)
    x = np.arange(-94., 94.5, .5)
    z = zz + origin
    rr, axial = np.meshgrid(abs(x), zz, indexing="ij")
    zr = np.column_stack((axial.ravel(), rr.ravel()))
    materials = np.zeros(rr.shape, dtype=np.int16)
    names = ["air"]
    edges = []
    for solid in solids:
        vertices = np.array(solid.shape["section_zr_mm"])
        materials.ravel()[Path(vertices).contains_points(zr)] = len(names)
        names.append(solid.region)
        pairs = np.stack((vertices, np.roll(vertices, -1, axis=0)), axis=1).reshape(-1, 2)
        edges.extend((pairs, pairs * [1., -1.]))
    edge_z, edge_x = np.concatenate(edges).T
    boundaries = edge_z + origin, edge_x
    r, axis = maps[0].r_m, maps[0].z_m
    sample = (rr * .001, axial * .001)

    def project(field):
        return RegularGridInterpolator((r, axis), field)(sample)

    bx = [project(f.br_t) * np.sign(x[:, None]) for f in maps]
    bz = [project(f.bz_t) for f in maps]
    regions = [dict(label="Beam axis", z_min_mm=origin, z_max_mm=origin + 300., radius_mm=12.)]
    labels = []
    for i, pack in enumerate(data["packs_mm"], 1):
        regions.append(dict(label=f"C{i} winding", z_min_mm=origin + pack["start"],
                            z_max_mm=origin + pack["stop"], radius_mm=90.))
        labels.append((f"C{i}  ·  {pack['turns']} turns", origin + .5*(pack["start"] + pack["stop"]),
                       .5*(pack["inner"] + pack["outer"])))
    mesh = sha256(r.tobytes() + axis.tobytes()).hexdigest()
    views = {}
    for key, a, b in (("pair", amps["C1"], amps["C2"]), ("c1", 1., 0.), ("c2", 0., 1.)):
        radial, axial = a * bx[0] + b * bx[1], a * bz[0] + b * bz[1]
        fields = {"Bx": radial, "By": np.zeros_like(axial), "Bz": axial, "|B|": np.hypot(radial, axial)}
        identity = sha256((mesh + geometry).encode())
        identity.update((a * maps[0].a_phi_tm + b * maps[1].a_phi_tm).tobytes())
        info = dict(label=f"{label} · C1 {a:+.7g} A · C2 {b:+.7g} A",
                    plane="X–Z · isolated R–Z FEM before edge clipping",
                    solver=f"Linear A-phi, relative permeability {data['relative_permeability']:g}",
                    working_point=plan["field_sha256"], mesh_sha256=mesh, solution_sha256=identity.hexdigest(),
                    dofs=(len(r)-2)*(len(axis)-2), cells=2*(len(r)-1)*(len(axis)-1), order=1,
                    relative_residual=max(f.relative_residual for f in maps), pole_regions=regions,
                    gap_centres_mm=gaps, windings=labels)
        views[key] = FieldSection(z, x, fields, materials, tuple(names), boundaries, info)
    return views


class _LoadSignals(QObject):
    finished = Signal(object, object, str)


class _LoadSection(QRunnable):
    def __init__(self, path, plan=None):
        super().__init__()
        self.path = path
        self.plan = plan
        self.signals = _LoadSignals()

    def run(self):
        try:
            profile = load_profile(self.path)
            if self.plan is not None:
                section = _condenser_sections(profile, self.plan)
            elif "field_section" in profile["assets"]:
                validate_active_fem_profile(profile)
                path = input_file(profile, "field_section")
                input_file(profile, "field_section_receipt")
                section = load_field_section(path)
                if section.metadata["solution_sha256"] != profile["solution_sha256"]:
                    raise ValueError("The section belongs to another FEM working point")
            else:
                section = load_field_section(FIELD_FILE)
                section.metadata["label"] += " (historical reference)"
            if self.plan is None:
                section.metadata["label"] = "Full-column reference · " + section.metadata["label"]
                section = {"reference": section}
            error = ""
        except Exception as exc:
            section, error = None, str(exc)
        # A user can close the application while the large section is still loading.
        if isValid(self.signals):
            self.signals.finished.emit(self, section, error)


class PolePieceFieldPage(QWidget):
    """Keep the active C1/C2 solution separate from the fixed full-column reference."""

    single_ray_requested = Signal()
    lens_scan_requested = Signal()
    _TRAJECTORY_KEY = "X–Z projection  ·  ○ emission  ·  × endpoint"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._section = None
        self._views = {}
        self._plan = None
        self._loading = None
        self._profile_path = None
        self.status = QLabel("Open this tab to load the reference FEM field.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.source = QComboBox()
        self.source.setAccessibleName("FEM section and C1/C2 currents")
        self.source.addItem("Full-column reference", "reference")
        self.source.setToolTip("The full-column reference uses its own geometry and currents. "
                               "C1/C2 sections show both windings in the same linear magnetostatic solve.")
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
        controls.addWidget(self.source)
        controls.addWidget(QLabel("Field"))
        controls.addWidget(self.component)
        controls.addWidget(QLabel("Region"))
        controls.addWidget(self.region, 1)
        controls.addWidget(self.boundaries)
        controls.addWidget(self.fit)

        self.single_electron_button = QPushButton("Show electron trajectory")
        self.single_electron_button.setCheckable(True)
        self.single_electron_button.setToolTip("Overlay the trajectory on the corresponding field section.")
        self.trajectory_fit = QPushButton("Fit trajectory")
        self.trajectory_fit.setToolTip("Fit both axes to the emitted electron, including narrow near-axis paths.")
        self.single_ray = QPushButton("Single electron")
        self.single_ray.setToolTip("Open emission settings and the trajectory in Ray Diagram.")
        self.lens_scan = QPushButton("Lens current scan")
        self.lens_scan.setToolTip("Scan the full-column reference windings using these gun settings.")
        self.trajectory_key = CompactStatusLabel(self._TRAJECTORY_KEY)
        actions = QHBoxLayout()
        actions.addWidget(self.single_electron_button)
        actions.addWidget(self.trajectory_fit)
        actions.addWidget(self.single_ray)
        actions.addWidget(self.lens_scan)
        actions.addWidget(self.trajectory_key, 1)

        self.plot = pg.PlotWidget(background="#080e1b")
        self.plot.setObjectName("polePieceFEMFieldPlot")
        self.axis_plot = pg.PlotWidget(background="#080e1b")
        self.axis_plot.setObjectName("condenserAxialBz")
        self.axis_plot.setLabel("left", "On-axis Bz", units="mT")
        self.axis_plot.setLabel("bottom", "Axial distance from emitting tip, Z", units="mm")
        self.axis_plot.getAxis("left").enableAutoSIPrefix(False)
        self.axis_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.axis_plot.showGrid(x=True, y=True, alpha=.2)
        self.axis_plot.setMouseEnabled(x=False, y=False)
        self.axis_plot.setMinimumHeight(140)
        self.axis_plot.hide()
        self.plot.setLabel("bottom", "Axial distance from emitting tip, Z", units="mm")
        self.plot.setLabel("left", "Transverse position, X", units="mm")
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.image = pg.ImageItem(axisOrder="row-major", autoDownsample=True)
        self.plot.addItem(self.image)
        self.outline = self.plot.plot(pen=pg.mkPen((226, 236, 245, 190), width=1))
        self.outline.setZValue(1)
        self.winding_labels = []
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
        layout.addWidget(self.plot, 4)
        layout.addWidget(self.axis_plot, 1)
        layout.addWidget(self.readout)
        self.component.setEnabled(False)
        self.region.setEnabled(False)
        self.boundaries.setEnabled(False)
        self.fit.setEnabled(False)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.component.currentTextChanged.connect(self._draw_component)
        self.region.currentIndexChanged.connect(self._fit)
        self.boundaries.toggled.connect(self.outline.setVisible)
        self.boundaries.toggled.connect(self._show_labels)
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
        if active:
            key = "pair" if self._plan is not None else "reference"
            self.source.setCurrentIndex(self.source.findData(key))
        self.trajectory_key.setVisible(active)
        self.trajectory_fit.setVisible(active)
        self.lens_scan.setVisible(active)
        self.trajectory.setVisible(active)
        self.trajectory_markers.setVisible(active)
        self.trajectory_fit.setEnabled(self.trajectory.getData()[0] is not None)

    @Slot(object)
    def set_trajectory(self, result):
        self._trajectory_result = result
        self.trajectory.clear()
        self.trajectory_markers.clear()
        self.trajectory_fit.setEnabled(False)
        self.trajectory_key.setText(self._TRAJECTORY_KEY)
        if result is None or self._section is None:
            return
        pair = self._plan is not None
        if self.source.currentData() != ("pair" if pair else "reference"):
            return
        info = self._section.metadata
        expected = info["working_point"] if pair else info["solution_sha256"]
        if result.metadata.get("field_sha256") != expected:
            self._trajectory_result = None
            self.trajectory_key.setText("This trajectory belongs to a different magnetic field.")
            return
        z, x = result.z_mm, result.x_mm
        if pair:
            # The displayed native R-Z map has no hard edges. The overlay is
            # the actual transported path from the clipped column field.
            keep = (z >= self._section.z[0]) & (z <= self._section.z[-1])
            if not keep.any():
                self.trajectory_key.setText("The electron did not enter the C1/C2 section.")
                return
            z, x = z[keep], x[keep]
            self.trajectory_key.setText("C1/C2 · X–Z path in the hard-edge transport field")
        else:
            self.trajectory_markers.setData(x=[z[0], z[-1]], y=[x[0], x[-1]], symbol=["o", "x"])
        self.trajectory.setData(z, x)
        self.trajectory_fit.setEnabled(True)
        if self.single_electron_button.isChecked():
            region = self.region.currentData()
            if region is not None and (z.max() < region["z_min_mm"] or z.min() > region["z_max_mm"]):
                # The electron stopped outside the selected lens. Bring its path into view.
                self.region.setCurrentIndex(0)
            if self.region.currentData() is None:
                self._fit_trajectory()

    def _fit_trajectory(self):
        z, x = self.trajectory.getData()
        if z is None or not len(z):
            return

        def bounds(values):
            low, high = float(np.min(values)), float(np.max(values))
            # Keep axial launches and very short paths visible down to a 1 nm window.
            padding = max(.05 * (high - low), .5e-6)
            return low - padding, high + padding

        self.plot.setRange(xRange=bounds(z), yRange=bounds(x), padding=0)

    def showEvent(self, event):
        super().showEvent(event)
        self._load_section()

    def set_fem_profile(self, path):
        if path == self._profile_path:
            return
        self._profile_path = path
        self.set_trajectory(None)
        self._bind(None)

    def set_illumination_trial(self, plan):
        """A new trace may change the insert or either drive without changing the base profile."""
        if (plan is not None and (plan.get("geometry") not in (DUAL_GAP, "installed")
                                  or not is_reference_profile(self._profile_path or default_fem_profile()))):
            plan = None
        if plan != self._plan:
            self.set_trajectory(None)
            self._bind(plan)

    def _bind(self, plan):
        self._plan = deepcopy(plan)
        self._views.clear()
        self._loading = None  # Ignore late completions for a superseded profile or trace.
        with QSignalBlocker(self.source):
            self.source.clear()
            if plan is not None:
                self.source.addItem("C1 + C2 · trace currents", "pair")
                self.source.addItem("C1 +1 A · C2 off", "c1")
                self.source.addItem("C2 +1 A · C1 off", "c2")
            self.source.addItem("Full-column reference", "reference")
        self._source_changed()

    def _source_changed(self):
        self._section = None
        if self.source.currentData() != ("pair" if self._plan is not None else "reference"):
            self.single_electron_button.setChecked(False)
        self.image.clear()
        self.outline.clear()
        for label in self.winding_labels:
            self.plot.removeItem(label)
        self.winding_labels.clear()
        self.axis_plot.clear()
        self.axis_plot.hide()
        self.colourbar.hide()
        self.readout.clear()
        self.set_trajectory(self._trajectory_result)
        self.region.clear()
        for widget in (self.component, self.region, self.boundaries, self.fit):
            widget.setEnabled(False)
        if self.isVisible():
            self._load_section()

    def _load_section(self):
        key = self.source.currentData()
        if self._section is None and self._loading is None:
            if key in self._views:
                self._display(self._views[key])
                return
            plan = None if key == "reference" else self._plan
            self.status.setText("Solving both C1/C2 unit fields…" if plan else "Loading the full-column reference…")
            self._loading = job = _LoadSection(self._profile_path or default_fem_profile(), plan)
            job.signals.finished.connect(self._loaded, Qt.ConnectionType.QueuedConnection)
            QThreadPool.globalInstance().start(job)

    @Slot(object, object, str)
    def _loaded(self, job, section, error):
        if self._loading is not job:
            return
        self._loading = None
        if section is not None:
            self._views.update(section)
        if (job.plan is None) != (self.source.currentData() == "reference"):
            self._load_section()
            return
        if section is None:
            self.status.setText(f"Could not load the pole-piece FEM field: {error}")
            return
        self._display(self._views[self.source.currentData()])

    def _display(self, section):
        self.region.addItem("Whole column" if self.source.currentData() == "reference" else "Both windings", None)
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
        if "gap_centres_mm" in info:
            self._draw_axis()
        self._fit()
        self.set_trajectory(self._trajectory_result)

    def _show_labels(self, enabled):
        for label in self.winding_labels:
            label.setVisible(enabled)

    def _draw_axis(self):
        section = self._section
        bz = 1000. * section.fields["Bz"][len(section.x)//2]
        for title, centre, radius in section.metadata["windings"]:
            label = pg.TextItem(title, anchor=(.5, .5), color="#d5e5f7", fill=(8, 14, 27, 200))
            self.plot.addItem(label, ignoreBounds=True)
            label.setPos(centre, radius)
            label.setZValue(2)
            self.winding_labels.append(label)
        self._show_labels(self.boundaries.isChecked())
        self.axis_plot.show()
        self.axis_plot.setXLink(self.plot)
        self.axis_plot.plot(section.z, bz, pen=pg.mkPen("#67e8f9", width=2))
        low, high = min(0., float(bz.min())), max(0., float(bz.max()))
        self.axis_plot.setYRange(low, high, padding=.08)
        for title, centre in section.metadata["gap_centres_mm"]:
            value = np.interp(centre, section.z, bz)
            line = pg.InfiniteLine(pos=centre, angle=90, movable=False,
                                   pen=pg.mkPen("#91a2b8", style=Qt.PenStyle.DashLine),
                                   label=f"{title}  {value:+.4g} mT",
                                   labelOpts={"position": .8 if value <= (high + low)/2 else .2,
                                              "color": "#cddcec", "anchors": [(.5, .5)]*2,
                                              "fill": (8, 14, 27, 215)})
            self.axis_plot.addItem(line, ignoreBounds=True)

    def _draw_component(self, component):
        if self._section is None:
            return
        values = self._section.fields[component]
        magnitude = component == "|B|"
        self.outline.setPen(pg.mkPen((226, 236, 245, 190) if magnitude else (27, 53, 85, 175), width=1))
        visible = values
        region = self.region.currentData()
        if region and self.source.currentData() != "reference":
            z, x = self._section.z, self._section.x
            visible = values[np.ix_(abs(x) <= region["radius_mm"],
                                    (region["z_min_mm"] <= z) & (z <= region["z_max_mm"]))]
        limit = max(abs(float(visible.min())), abs(float(visible.max()))) or np.finfo(float).eps
        self.image.setImage(values, autoLevels=False)
        self.colourbar.setColorMap(pg.colormap.get("viridis") if magnitude else self._diverging)
        self.colourbar.setLevels((0. if magnitude else -limit, limit))

    def _fit(self, *_args):
        if self._section is not None:
            z, x = self._section.z, self._section.x
            region = self.region.currentData()
            if self.source.currentData() != "reference":
                self._draw_component(self.component.currentText())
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
