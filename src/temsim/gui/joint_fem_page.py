"""Interactive Ray Diagram for a fixed-excitation material-field FEM working point."""

import json
import sys
from pathlib import Path
from threading import Event
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QProcess, QRunnable, QSignalBlocker, Qt, QThreadPool, Signal, Slot, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from temsim.branding import application_cache_root
from temsim.fem import normal_default
from temsim.gui.fem_beam_panel import FEMBeamPanel
from temsim.gui.illumination_controls import DUAL_GAP_LABEL, TECNAI_LABEL, TEM_B, TEM_B_LABEL, tem_b_options
from temsim.gui.ray_plane_labels import label_options, position_plane_labels
from temsim.gui.ray_view_controls import RayViewBar, beam_toggle, clicked_plane, fit_ray_plot, ray_heading, ray_splitter
from temsim.gui.projector_controls import ProjectorBar
from temsim.gui.projector_fields import image_stages
from temsim.gui.transverse_projection import project_transverse_values, projection_axis_name
from temsim.fem.profiles import (CURRENT_FIELD_STATUS, TIP_PAIR_SCHEMA, default_c1_fem_profile, default_fem_profile, input_file,
                              load_profile, validate_active_fem_profile, validate_gun_handoff)
from temsim.paths import bundled_root


def _aperture_planes(profile, result, geometry):
    """Yield the actual FEM foil centres in tip mm, including retracted stations."""
    request = load_profile(input_file(profile, "electrodes"))["request"]
    plan = result.get("illumination") or {}
    incident = {
        "gun_aperture": ("Gun", None),
        "C1_aperture": ("C1", "c1_diameter_um"),
        "condenser_aperture_2": ("C2", "foil_diameter_um"),
        "condenser_aperture_3": ("C3", None),
    }
    for ring in request["rings"]:
        key = ring["key"]
        if key not in incident:
            continue
        name, override = incident[key]
        diameter = plan.get(override, 2e6 * ring["inner_m"])
        lo, hi = 1000. * ring["start_m"], 1000. * ring["stop_m"]
        yield key, name, .5 * (lo + hi), diameter, (lo, hi)
    if geometry is None:
        return
    # Use the captured projection, which includes any recording-train shift.
    # A station in planes_mm does not by itself intercept electrons.
    stops = {row["key"]: row for row in geometry["stops"]}
    for key, name in (("objective_aperture", "OL"), ("selected_area_aperture", "SA"),
                      ("projection_chamber_dpa_aperture", "DPA")):
        z = geometry["planes_mm"].get(key)
        if z is None or not geometry["sample_z_mm"] < z <= geometry["detector_z_mm"]:
            continue
        stop = stops.get(key)
        if stop is None:
            yield key, name, z, None, None
        else:
            yield key, name, z, 2000. * stop["radius_mm"], (stop["start_mm"], stop["end_mm"])


def _trial_excitation(plan):
    lines = ["Trial lens currents (A)"]
    lines.extend(f"{lens}  {current:.7g}" for lens, current in plan["lenses_A"].items())
    if plan.get("geometry") == normal_default.DUAL_GAP:
        lines.append("Normal B corrector currents (A)")
        lines.extend(f"{key}  {value:+.10g}" for key, value in plan["current_A"].items()
                     if "hexapole" in key or key in ("qpolx", "qpoly"))
    coils = plan.get("objective_field", {}).get("coil_at")
    if coils:
        lines.append("Auxiliary objective coils (A·turns)")
        lines.extend(f"Coil {i}  {amp_turns:+.7g}" for i, amp_turns in enumerate(coils, 1))
    return "\n".join(lines)


def _probe_summary(result, shared_gap=False):
    """Keep geometric landings, reconstructed wave widths and calibration distinct."""
    from temsim.gui.illumination_controls import geometric_screen_summary, objective_design, wave_probe_summary
    metrics = result.get("geometric_probe")
    if not metrics:
        return "Archived trace. Retrace for current interpolation and sampling diagnostics."
    if not metrics["sample"]:
        return "No particles reached the specimen."
    d50 = f"D50 {metrics['d50_nm']:.4g} nm   " if metrics.get("d50_nm") is not None else ""
    if result.get("illumination", {}).get("tem_b") is True:
        return (f"Parallel TEM illumination at specimen   RMS radius {metrics['rms_radius_nm']:.4g} nm   {d50}"
                f"D95 {metrics['d95_nm']:.4g} nm   Angular spread α95 {metrics['alpha95_mrad']:.4g} mrad   "
                f"Effective rays {metrics['effective_rays']:.2f} of {metrics['sample']:,}")
    lines = [
        f"Specimen geometry   RMS radius {metrics['rms_radius_nm']:.4g} nm   {d50}"
        f"D95 {metrics['d95_nm']:.4g} nm   α95 {metrics['alpha95_mrad']:.4g} mrad   "
        f"Effective rays {metrics['effective_rays']:.2f} of {metrics['sample']:,}"
    ]
    screen = geometric_screen_summary(result)
    if screen:
        lines.append(screen + "   ·   Sampling convergence unverified.")
    else:
        lines[0] += "   Sampling convergence unverified."
    wave = wave_probe_summary(result)
    if wave:
        lines.append(wave)
    focus = metrics.get("linear_focus")
    if focus:
        lines.append(f"Tangent estimates from specimen (+ downstream)   "
                     f"RMS minimum {focus['rms_offset_nm']:+.4g} nm   "
                     f"D95 minimum {focus['d95_offset_nm']:+.4g} nm")
    from temsim.fem.illumination import MODE_REPORT
    plan = result.get("illumination", {})
    mode = plan.get("mode", "nano_probe")
    report = result.get(MODE_REPORT.get(mode), {})
    diagnostics = report.get("relay_diagnostics", {}).get("positions", {})
    offsets = diagnostics.get("downstream_output", {}).get("waist_offset_mm", [])
    notes = []
    if len(offsets) == 1:
        notes.append(f"Output waist relative to virtual DP12 {offsets[0]:+.2f} mm.")
    if mode == "nano_probe_large_angle":
        correction = next((name for key, name in (
            ("cc_correction", "Cc and sidelobe"),
            ("threefold_correction", "threefold and chromatic"),
            ("higher_order_correction", "higher-order aberration"),
            ("large_angle_correction", "aberration"),
        ) if plan.get(key) is not None), None)
        if correction:
            design = objective_design(plan)
            if design:
                correction = f"experimental {design}"
            elif (plan.get("cc_correction") or {}).get("preserve_current"):
                correction = "current-preserving Cc"
            notes.append(f"Large Angle {correction} correction applied.")
            if "c1_diameter_um" in plan:
                notes.append(f"Fixed currents · C1 {plan['c1_diameter_um']:g} µm · C2 {plan['foil_diameter_um']:g} µm.")
                if "seed" in plan:
                    notes.append(f"Launch seed {plan['seed']}.")
        elif plan.get("coupled"):
            notes.append("Original Large Angle relay.")
        intervals = report.get("intervals")
        if intervals:
            count = sum(len(row.get("waist_z_mm", ())) for row in intervals.values())
            notes.append(f"Column crossovers {count} of 5   ·   {report.get('status', 'UNRESOLVED')}.")
        else:
            notes.append("Column crossover count unavailable.")
    if plan.get("coupled"):
        currents = plan["lenses_A"]
        notes.append(f"Coordinated C1/C2   C1 {currents['C1']:+.8g} A   C2 {currents['C2']:+.8g} A   "
                     f"Condition number {plan['coupled']['condition_number']:.4g}.")
    elif shared_gap:
        notes.append("C1 and C2 share a magnetic gap. Changing either current affects both images.")
    if notes:
        lines.append("  ".join(notes))
    return "\n".join(lines)


class _LoadSignals(QObject):
    profile_ready = Signal(object, object)
    finished = Signal(object, object, str)


class _TraceLoad(QRunnable):
    """Read the selected working point and its numerical particle tracks off-thread."""

    def __init__(self, manifest, output=None, *, normal_drives=None):
        super().__init__()
        self.manifest, self.output = manifest, output
        self.normal_drives = normal_drives
        self.cancelled = Event()
        self.signals = _LoadSignals()

    def run(self):
        if self.cancelled.is_set():
            return
        try:
            from temsim.fem.ray_paths import load_fem_ray_paths
            profile = load_profile(self.manifest)
            if profile.get("format") != "nanoprobe-total-field-v1":
                raise ValueError("The selected working point requires a total-field FEM solution.")
            validate_gun_handoff(profile)
            if self.cancelled.is_set():
                return
            self.signals.profile_ready.emit(self.cancelled, profile)
            receipt = validate_active_fem_profile(profile)
            if self.normal_drives is not None:
                self.normal_drives(profile)
                if not self.cancelled.is_set():
                    self.signals.finished.emit(self.cancelled, True, "")
                return
            shared_gap = any(w["source"].split("/")[0] in ("condenser_lens_1", "condenser_lens_2")
                             and w["basis"] == "shared cartridge separator"
                             for w in receipt["hard_edge_lens"]["windows"])
            if self.output is None:
                result_path = input_file(profile, "result")
            else:
                result_path = self.output / f"{profile['case']}-result.json"
            result = load_profile(result_path)
            if (result["field_sha256"] != profile["solution_sha256"]
                    or result["electrode_request_sha256"] != profile["electrode_request_sha256"]
                    or result["emitted"] != profile["source_count"]):
                raise ValueError("The trace and field identities differ.")
            source_digest = result.get("source_phase_current_sha256", "")
            if "source_sampling" in result and (
                    result["source_sampling"] != TIP_PAIR_SCHEMA or len(source_digest) != 64
                    or source_digest != profile.get("source_phase_current_sha256", source_digest)
                    or result["seed_archive_sha256"] != profile["assets"]["original_source"]["sha256"]):
                raise ValueError("The paired trace and archived tip seeds differ.")
            if self.cancelled.is_set():
                return
            tracks = load_fem_ray_paths(profile, output=self.output)
            payload = (result_path.parent, result, tracks, self.output is not None,
                       _probe_summary(result, shared_gap))
            error = ""
        except Exception as exc:
            payload, error = None, str(exc)
        if not self.cancelled.is_set():
            self.signals.finished.emit(self.cancelled, payload, error)


class JointFEMPage(QWidget):
    status_changed = Signal(str)
    profile_changed = Signal(object)
    illumination_changed = Signal()

    _RAY_GROUPS = (
        ("Intercepted in gun", "#94a3b8"),
        ("Intercepted by C2 exit", "#fb923c"),
        ("Intercepted after C2", "#facc15"),
        ("Reached specimen", "#60a5fa"),
        ("Detector hit", "#34d399"),
        ("Undetected", "#c084fc"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.geometry_editor = None
        self.probe_viewer = None
        self.profile = None
        self.result = None
        self.ray_paths = None
        self._replays = {}
        self._outdated_profiles = set()
        self._active = False
        self._load_token = None
        self._rebuild_destination = None
        self._trial = None
        self._trial_options = None
        self._resume_illumination = None
        self._rebuild_log = ""
        self.process.readyReadStandardOutput.connect(self._read_rebuild_output)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        controls.addWidget(QLabel("FEM reference"))
        self.working_point = QComboBox()
        self.working_point.setAccessibleName("Joint FEM working point")
        self.working_point.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.working_point.setMinimumContentsLength(12)
        reference = default_fem_profile()
        if normal_default.is_reference_profile(reference):
            self.working_point.addItem(f"Default  |  {DUAL_GAP_LABEL} · Normal", None)
            self.working_point.addItem(TEM_B_LABEL, TEM_B)
            self.working_point.addItem(f"{TECNAI_LABEL} · Normal halo", normal_default.DESIGN)
            self.working_point.addItem("Legacy reference  |  Original currents · 100,000 rays", str(reference))
        else:
            self.working_point.addItem("Nanoprobe Normal", str(reference))
        c1_control = default_c1_fem_profile()
        if c1_control.is_file():
            self.working_point.addItem("Nanoprobe Normal  |  C1 aperture control", str(c1_control))
        for saved in sorted(application_cache_root("fem_rebuilds").glob("*/working-point.json")):
            self.working_point.addItem(f"Rebuilt fields  |  {saved.parent.name}", str(saved))
        controls.addWidget(self.working_point, 1)
        self.retrace = QPushButton("Trace particles")
        self.retrace.clicked.connect(self._replay)
        controls.addWidget(self.retrace)
        self.restore = QPushButton("Restore reference")
        self.restore.clicked.connect(self._restore)
        controls.addWidget(self.restore)
        tools_row = QHBoxLayout()
        layout.addLayout(tools_row)
        self.open_folder = QPushButton("Open result folder")
        self.open_folder.setEnabled(False)
        self.open_folder.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))
        )
        tools_row.addWidget(self.open_folder)
        self.edit_geometry = QPushButton("Model Inspector…")
        self.edit_geometry.setToolTip("Edit the base instrument. The dual-gap insert is solved separately "
                                      "for B Nanoprobe and B Microprobe illumination.")
        self.edit_geometry.clicked.connect(self._edit_geometry)
        tools_row.addWidget(self.edit_geometry)
        self.rebuild = QPushButton("Rebuild fields…")
        self.rebuild.clicked.connect(self._rebuild)
        tools_row.addWidget(self.rebuild)
        self.view_probe = QPushButton("Diffraction probe…")
        self.view_probe.setToolTip("Inspect a saved specimen probe and diffraction pattern for this FEM reference.")
        self.view_probe.clicked.connect(self._view_probe)
        tools_row.addWidget(self.view_probe)
        self.si110 = QPushButton("Si [110] HAADF…")
        self.si110.clicked.connect(self._si110)
        tools_row.addWidget(self.si110)
        self.tem_camera = QPushButton("Si [110] TEM…")
        self.tem_camera.setToolTip("Record imaging or diffraction with a parallel Microprobe. "
                                   "The convergent Nanoprobe is a separate diagnostic.")
        self.tem_camera.clicked.connect(self._tem_camera)
        tools_row.addWidget(self.tem_camera)
        from temsim.gui.fem_eels import calibration_button
        self.eels_fem = calibration_button(self)
        tools_row.addWidget(self.eels_fem)
        from temsim.gui.eels_column import column_button
        self.eels_column = column_button(self)
        tools_row.addWidget(self.eels_column)
        tools_row.addStretch()
        self.projector = ProjectorBar()
        self.projector.changed.connect(self._overlay)
        layout.addWidget(self.projector)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.probe_details = QLabel()
        self.probe_details.setWordWrap(True)
        self.probe_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.probe_details)
        column = QWidget()
        ray_layout = QVBoxLayout(column)
        ray_layout.setContentsMargins(0, 0, 0, 0)
        ray_layout.setSpacing(3)
        self.heading = ray_heading()
        self.analysis_toggle = beam_toggle("femBeamAnalysis")
        heading_row = QHBoxLayout()
        heading_row.addWidget(self.heading, 1)
        heading_row.addWidget(self.analysis_toggle)
        ray_layout.addLayout(heading_row)
        self.view_controls_scroll = bar = RayViewBar("femRay")
        bar.references.setToolTip(
            "Show optical references and aperture centres. Cyan dashes mark inserted apertures. "
            "Grey [out] stations are retracted. Hover for the physical opening and Z range."
        )
        self.projection_controls = bar.angle
        self.fit = bar.fit
        self.arrivals = bar.arrivals
        self.arrivals.setChecked(True)
        self.arrivals.toggled.connect(self._show_ray_groups)
        self._crossovers = []
        bar.references.toggled.connect(self._show_markers)
        bar.crossovers.toggled.connect(self._show_markers)
        ray_layout.addWidget(bar)
        self.beam_panel = FEMBeamPanel()
        self.navigation = self.beam_panel.navigation
        ray_layout.addWidget(self.navigation, 0, Qt.AlignRight)
        self.plot = pg.PlotWidget(background="#050816")
        self.plot.setObjectName("femRayPlot")
        self.plot.setLabel("bottom", "Axial position", units="mm")
        self.plot.getAxis("left").setWidth(90)
        self.plot.setLabel("left", "X", units="mm")
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.addLegend(offset=(8, -8))
        self._curves = {}
        ray_layout.addWidget(self.plot, 1)
        self.ray_workspace_splitter = ray_splitter("femRaySplitter", column, self.beam_panel)
        layout.addWidget(self.ray_workspace_splitter, 1)
        self.analysis_toggle.toggled.connect(self.beam_panel.setVisible)
        self.plane_cursor = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#75e5fb", width=1.3))
        self.plane_cursor.setZValue(20)
        self.plane_cursor.setToolTip("Drag to inspect the transverse beam at this axial position")
        self.plane_cursor.sigDragged.connect(lambda line: self.beam_panel.select_z(line.value()))
        self.beam_panel.z_changed.connect(self.plane_cursor.setValue)
        self.plot.scene().sigMouseClicked.connect(self._inspect_plane)
        self.plot.getViewBox().sigResized.connect(self._position_plane_labels)
        self.plot.getViewBox().sigXRangeChanged.connect(self._position_plane_labels)
        self.projection_controls.angle_changed.connect(self._project_rays)
        self.projection_controls.angle_changed.connect(self.beam_panel.set_angle)
        self.fit.clicked.connect(self._fit_rays)
        self.working_point.currentIndexChanged.connect(self._reference_changed)
        self._clear_rays()
        self._set_job_controls(True)

    def _set_status(self, text):
        self.status.setText(text)
        self.status_changed.emit(text)

    def _clear_rays(self):
        self._close_probe()
        self.projector.reset()
        self.projection = None
        self._trial_options = self.output = None
        self.open_folder.setEnabled(False)
        self.status.setToolTip("")
        self.result = self.ray_paths = None
        self.probe_details.clear()
        self.plot.clear()
        self._crossovers.clear()
        self.heading.setText("Electron ray paths — waiting for FEM trajectories")
        self.beam_panel.clear()
        self._curves.clear()
        self.arrivals.setEnabled(False)
        self.fit.setEnabled(False)
        self.projection_controls.setEnabled(False)

    def _inspect_plane(self, event):
        z = clicked_plane(self.plot, event)
        if self._curves and z is not None:
            self.beam_panel.select_z(z)
            event.accept()

    def _project_rays(self, angle):
        # Only the projection changes. Leave both axes at the user's chosen zoom.
        self.plot.disableAutoRange()
        self.plot.setLabel("left", projection_axis_name(angle), units="mm")
        if self.ray_paths is None:
            return
        for group, curve in self._curves.items():
            paths = self.ray_paths if group <= 3 else self.projection[1]
            xy = paths.xy_mm[paths.groups == group]
            projected = project_transverse_values(xy[:, :, 0], xy[:, :, 1], angle)
            # A NaN per row breaks the line between different source particles.
            y = np.pad(projected, ((0, 0), (0, 1)), constant_values=np.nan).ravel()
            z = np.tile(np.append(paths.z_mm, np.nan), len(xy))
            curve.setData(z, y, connect="finite")

    def _show_markers(self):
        for item in self.plot.plotItem.items:
            if item in self._crossovers:
                item.setVisible(self.view_controls_scroll.crossovers.isChecked())
            elif isinstance(item, pg.InfiniteLine) and item is not self.plane_cursor:
                item.setVisible(self.view_controls_scroll.references.isChecked())
        self._position_plane_labels()

    def _show_ray_groups(self):
        selected = self.arrivals.isChecked() and 3 in self._curves
        legend = self.plot.plotItem.legend
        legend.clear()
        for group, curve in self._curves.items():
            curve.setVisible(not selected or group >= 3)
            if curve.isVisible():
                legend.addItem(curve, self._RAY_GROUPS[group][0])

    def _fit_rays(self):
        self._show_ray_groups()
        fit_ray_plot(self.plot, self._curves.values())

    def _overlay(self, projection):
        self.projection = projection
        if self.ray_paths is not None:
            self._draw_rays()

    def _draw_rays(self):
        from temsim.fem.ray_paths import incident_lens_markers

        self.plot.clear()
        self._crossovers.clear()
        self._curves = {}
        self.beam_panel.set_data(self.ray_paths, self.projection, self.result, self.output,
                                 projection_directory=self.projector.output if self.projection else None)
        full = self.projector.mode.currentData() is not None
        tip = abs(self.ray_paths.z_mm[0]) < 1.e-9
        if full and (not tip or self.projection is None):
            self.fit.setEnabled(False)
            self.arrivals.setEnabled(False)
            self.projection_controls.setEnabled(False)
            self.heading.setText("Ray diagram requires a calibrated projection" if tip else
                               "Gun trajectories unavailable · Retrace to display the full ray diagram")
            return
        if not full:
            self.heading.setText("Illumination only" if tip else "Column only · no recorded gun trajectories")
        for group, (_, colour) in enumerate(self._RAY_GROUPS):
            if group > 3 and self.projection is None:
                continue
            paths = self.ray_paths if group <= 3 else self.projection[1]
            if np.any(paths.groups == group):
                self._curves[group] = self.plot.plot(pen=pg.mkPen(colour, width=1), antialias=True)
        self._project_rays(self.projection_controls.angle_deg)
        markers = [(z, name) for z, name in incident_lens_markers(self.profile, self.result)
                   if z >= self.ray_paths.z_mm[0]]
        markers.append((self.result["sample_z_mm"], "OL · specimen"))
        self._mark_apertures(self.projection[0]["geometry"] if self.projection else None)
        if "illumination" in self.result:
            from temsim.fem.illumination import MODE_REPORT
            report = self.result[MODE_REPORT[self.illumination_mode]]
            for row in report["intervals"].values():
                for waist in row["waist_z_mm"]:
                    marker = pg.InfiniteLine(pos=waist, angle=90, movable=False,
                                             pen=pg.mkPen("#34d399", style=Qt.PenStyle.DashLine))
                    self._crossovers.append(marker)
                    marker.setToolTip(f"Weighted waist at {waist:.3f} mm")
                    self.plot.addItem(marker, ignoreBounds=True)
        if self.projection:
            data, _ = self.projection
            geometry = data["geometry"]
            peaks = data["field"]["peak_z_mm"]
            markers.extend((peaks[k], k) for k in ("DL", "IL", "P1", "P2"))
            receiver = {"flu_screen": "Fluorescent screen", "camera": "Camera", "haadf": "HAADF"}[geometry["detector"]]
            markers.append((geometry["detector_z_mm"], "Screen" if geometry["detector"] == "flu_screen" else receiver))
            for i, waist in enumerate(data.get("post_crossovers", {}).get("waists", ()), 1):
                marker = pg.ScatterPlotItem([waist["z_mm"]], [0.], symbol="d", size=11,
                                            brush="#69f1ff", pen=pg.mkPen("#0e5366", width=1.2))
                self._crossovers.append(marker)
                marker.setToolTip(f"Post-specimen RMS crossover {i} at {waist['z_mm']:.3f} mm from tip\n"
                                  f"{waist['from_specimen_mm']:.3f} mm downstream of specimen")
                self.plot.addItem(marker, ignoreBounds=True)
            stage = data["calibration"].get("image_corrector")
            if stage:
                self._mark_image_corrector(stage)
            if data["calibration"].get("physical_objective"):
                bore = next(s for s in geometry["stops"] if s["key"] == "ol_cartridge")
                start, end = bore["start_mm"], bore["end_mm"]
                marker = pg.InfiniteLine(pos=.5*(start+end), angle=90, movable=False, label="OL field trim",
                                         pen=pg.mkPen("#f69a5f", style=Qt.PenStyle.DashDotLine),
                                         labelOpts=label_options("#f69a5f"))
                marker.setToolTip(
                    f"Objective post-field cartridge · {start:.4f}–{end:.4f} mm from tip\n"
                    f"{len(stage['cartridge_A'])} windings · fixed bore Ø {2*bore['radius_mm']:g} mm\n"
                    "Shapes the field below the specimen. The movable objective aperture is separate."
                )
                marker.label.setToolTip(marker.toolTip())
                self.plot.addItem(marker, ignoreBounds=True)
            correction = data["calibration"].get("cs_corrector")
            if correction:
                z = correction["z_mm"]
                marker = pg.InfiniteLine(pos=z, angle=90, movable=False, label="Cs model",
                                         pen=pg.mkPen("#c4a7ff", style=Qt.PenStyle.DashDotLine),
                                         labelOpts={"position": .78, "color": "#c4a7ff",
                                                    "fill": pg.mkBrush(5, 8, 22, 185),
                                                    "anchors": [(.5, 0)]*2})
                marker.setToolTip(f"Equivalent projection Cs corrector at {z:.4f} mm from tip\n"
                                  "Thin multipole transfer model")
                self.plot.addItem(marker, ignoreBounds=True)
            planes = data["calibration"].get("intermediate_planes", {})
            for i, plane in enumerate(planes.get("images", ()), 1):
                z = plane["z_mm"]
                marker = pg.InfiniteLine(pos=z, angle=90, movable=False, label=f"Image {i}",
                                         pen=pg.mkPen("#fbbf24", style=Qt.PenStyle.DashLine),
                                         labelOpts={"position": .04, "color": "#fbbf24",
                                                    "fill": pg.mkBrush(5, 8, 22, 185),
                                                    "anchors": [(.5, 1)]*2})
                marker.setToolTip(f"Paraxial specimen image {i} (B = 0) at {z:.4f} mm\n"
                                  f"Cumulative |A| = {abs(plane['a']):,.5g} ×")
                self.plot.addItem(marker, ignoreBounds=True)
            self.heading.setText(f"Electron ray paths — Tip → {receiver} · {geometry['detector_z_mm']:,.2f} mm · "
                                 f"{len(self.projection[1].source_ids)} matched rays · open beam")
        self._mark_planes(self.plot, sorted(markers))
        end = self.projection[1].z_mm[-1] if self.projection else self.ray_paths.z_mm[-1]
        self.plane_cursor.setBounds((self.ray_paths.z_mm[0], end))
        self.plane_cursor.setValue(self.beam_panel.z_spin.value())
        self.plot.addItem(self.plane_cursor, ignoreBounds=True)
        self.fit.setEnabled(True)
        self.arrivals.setEnabled(3 in self._curves)
        self.projection_controls.setEnabled(True)
        self._fit_rays()
        self._show_markers()

    def _position_plane_labels(self):
        entries = ((item.label, item.value(), True) for item in self.plot.plotItem.items
                   if isinstance(item, pg.InfiniteLine) and getattr(item, "label", None) is not None)
        # The retracted OL and SA foils can both flank a nearby real image.
        position_plane_labels(self.plot.getViewBox(), entries, bottom_rows=4)

    def _mark_apertures(self, geometry):
        for key, name, z, diameter, faces in _aperture_planes(self.profile, self.result, geometry):
            if z < self.ray_paths.z_mm[0]:
                continue
            inserted = faces is not None
            colour = "#55e5fd" if inserted else "#9aa8ba"
            label = f"{name} aperture" + ("" if inserted else " [out]")
            line = pg.InfiniteLine(
                pos=z, angle=90, movable=False, label=label,
                pen=pg.mkPen(colour, width=1.55 if inserted else 1.,
                             style=Qt.PenStyle.DashLine if inserted else Qt.PenStyle.DotLine),
                labelOpts=label_options(colour, bottom=not inserted),
            )
            line.aperture_key = key
            title = {"OL": "Objective", "SA": "Selected-area", "DPA": "Projection chamber DPA"}.get(name, name)
            text = f"{title} aperture · Z = {z:.4f} mm from tip"
            if inserted:
                opening = f"{diameter:g} µm" if diameter < 1000 else f"{diameter/1000:g} mm"
                text += f"\nInserted · Ø {opening} · faces at {faces[0]:.4f} and {faces[1]:.4f} mm"
            else:
                text += "\nRetracted · no beam interception"
            line.setToolTip(text)
            line.label.setToolTip(text)
            self.plot.addItem(line, ignoreBounds=True)

    def _mark_image_corrector(self, stage):
        """Keep the transfer lens and hexapole labels distinct on the full tip-to-receiver view."""
        for i, key in enumerate(image_stages(stage)):
            z, current = stage["z_mm"][key], stage["currents_a"][key]
            multipole = key.startswith(("HP", "HX")) or key == "DP"
            color = ("#ff98c3" if current else "#a5adbe") if multipole else "#c4a7ff"
            label = "Image ADL" if key == "ADL" else key
            marker = pg.InfiniteLine(pos=z, angle=90, movable=False, label=label,
                                     pen=pg.mkPen(color, style=Qt.PenStyle.DashDotLine),
                                     labelOpts={"position": .985-.10*((i+2) % 3), "color": color,
                                                "fill": pg.mkBrush(5, 8, 22, 185),
                                                "anchors": [(.5, 0)]*2})
            role = "dodecapole" if key == "DP" else "hexapole" if multipole else "round lens"
            if key.startswith("HX"):
                role = "air-core hexapole"
            marker.setToolTip(f"Image corrector {role} {key} at {z:.4f} mm from tip\n"
                              f"Signed winding current {current:+.8g} A")
            self.plot.addItem(marker, ignoreBounds=True)

    @staticmethod
    def _mark_planes(plot, markers):
        for index, (z, label) in enumerate(markers):
            anchor = 0 if index <= 1 else 1 if index == len(markers)-1 else .5
            marker = pg.InfiniteLine(pos=z, angle=90, movable=False, label=label,
                                     pen=pg.mkPen("#64748b", style=Qt.PenStyle.DotLine),
                                     labelOpts={"position": .995 - .065 * (index % 3),
                                                "fill": pg.mkBrush(5, 8, 22, 185), "color": "#cbd5e1",
                                                "anchors": [(anchor, 0)]*2})
            marker.setToolTip(f"{label}   {z:.4f} mm")
            plot.addItem(marker, ignoreBounds=True)

    def _view_probe(self):
        from temsim.gui.fem_probe_view import FEMProbeView

        if self.probe_viewer is None:
            viewer = FEMProbeView(self.profile, self.total_field_manifest.with_name("probe.npz"), self)
            self.probe_viewer = viewer
            viewer.setAttribute(Qt.WA_DeleteOnClose)
            viewer.finished.connect(lambda _: setattr(self, "probe_viewer", None))
            viewer.show()
        else:
            self.probe_viewer.raise_()
            self.probe_viewer.activateWindow()

    def _close_probe(self):
        if self.probe_viewer is not None:
            self.probe_viewer.close()
        self.view_probe.setEnabled(False)

    def _edit_geometry(self):
        from temsim.gui.fem_geometry_editor import FEMGeometryEditor
        if self.geometry_editor is not None:
            self.geometry_editor.raise_()
            self.geometry_editor.activateWindow()
            return
        try:
            editor = FEMGeometryEditor(self.profile, self)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._set_status(f"Unable to open instrument geometry: {exc}")
            return
        self.geometry_editor = editor
        editor.setWindowModality(Qt.WindowModal)
        editor.setAttribute(Qt.WA_DeleteOnClose)
        editor.geometry_saved.connect(self._geometry_saved)
        editor.finished.connect(lambda _: setattr(self, "geometry_editor", None))
        editor.show()

    def _geometry_saved(self):
        self._close_probe()
        self.projector.reset()
        self._overlay(None)
        self._outdated_profiles.add(self.total_field_manifest)
        self.retrace.setEnabled(False)
        self.si110.setEnabled(False)
        self.tem_camera.setEnabled(False)
        self.illumination_changed.emit()
        self._set_status("Instrument geometry saved. Displayed trajectories use the previous FEM solution. Rebuild the fields for the edited instrument.")

    def _rebuild(self):
        from datetime import datetime
        from temsim.gui.fem_excitation_dialog import FEMExcitationDialog
        configured = self.working_point.currentData() in (None, normal_default.DESIGN, TEM_B)
        if (self.profile is None and not configured) or self.process.state() != QProcess.NotRunning:
            return
        try:
            if configured:
                dialog = FEMExcitationDialog(None, self, profile_path=self.total_field_manifest)
            else:
                dialog = FEMExcitationDialog(self.profile, self, profile_path=self.total_field_manifest)
            if not dialog.exec():
                return
            root = application_cache_root("fem_rebuilds")
            root.mkdir(parents=True, exist_ok=True)
            key = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
            destination = root / key
            settings_file = root / (key + "-settings.json")
            settings_file.write_text(json.dumps(dialog.settings, indent=2, allow_nan=False), encoding="utf-8")
        except (OSError, KeyError, TypeError, ValueError, BadZipFile) as exc:
            self._set_status(f"Unable to prepare field inputs: {exc}")
            return
        self._rebuild_destination = destination
        self._rebuild_log = ""
        self._set_job_controls(False)
        self._set_status("Solving the installed instrument fields, then tracing the paired source…")
        args = [str(bundled_root() / "tools/nanoprobe_total_field/rebuild.py"), str(destination)]
        if not configured:
            args.extend(["--profile", str(self.total_field_manifest)])
        self.process.start(sys.executable, [*args, "--settings", str(settings_file)])

    def _read_rebuild_output(self):
        if self._rebuild_destination is not None or self._trial is not None:
            chunk = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
            self._rebuild_log = (self._rebuild_log + chunk)[-4000:]
            lines = self._rebuild_log.rstrip().splitlines()
            if lines:
                action = "Tracing illumination" if self._trial is not None else "Rebuilding FEM fields"
                self._set_status(f"{action} · {lines[-1][-400:]}")

    def _set_job_controls(self, enabled):
        ready = enabled and self.profile is not None
        self.projector.setEnabled(ready and self.projector.inputs is not None)
        canonical = self.profile is not None and normal_default.is_reference_profile(self.total_field_manifest)
        self.restore.setText("Restore default" if canonical else "Restore reference")
        self.restore.setVisible(self._trial_options is not None or
                                (canonical and self.working_point.currentData() is not None))
        self.restore.setEnabled(enabled)
        self.retrace.setEnabled(ready and (self.result is not None or self._trial_options is not None)
                                and self.total_field_manifest not in self._outdated_profiles)
        self.view_probe.setEnabled(self.retrace.isEnabled() and not self._trial_options
                                   and self.total_field_manifest.with_name("probe.npz").is_file())
        measured = self.retrace.isEnabled() and self.result is not None
        self.si110.setEnabled(measured)
        self.tem_camera.setEnabled(measured)
        configured = self.working_point.currentData() in (None, normal_default.DESIGN, TEM_B)
        self.rebuild.setEnabled(ready or (enabled and configured))
        self.edit_geometry.setEnabled(ready)
        self.working_point.setEnabled(enabled)

    def _reference_changed(self):
        # An explicit selection supersedes even a still-loading session.
        self._resume_illumination = None
        self.start()

    def _restore(self):
        self._resume_illumination = None
        if normal_default.is_reference_profile(self.total_field_manifest) and self.working_point.currentIndex():
            self.working_point.setCurrentIndex(0)
        else:
            self.start()

    def _preset(self):
        selected = self.working_point.currentData()
        if selected == TEM_B:
            return "micro_probe", tem_b_options()
        if selected is None:
            return normal_default.MODE, normal_default.dual_gap_options()
        if selected == normal_default.DESIGN:
            return normal_default.MODE, normal_default.options()
        return None

    def start(self):
        if self.process.state() != QProcess.NotRunning:
            return
        self._active = True
        self._cancel_load()
        self._clear_rays()
        self.illumination_changed.emit()
        selected = self.working_point.currentData()
        self.total_field_manifest = default_fem_profile() if self._preset() else Path(selected)
        self.profile_changed.emit(self.total_field_manifest)
        self.profile = None
        self.retrace.setText("Retrace particles")
        self._set_job_controls(True)
        if not self.total_field_manifest.is_file():
            self._set_status(CURRENT_FIELD_STATUS if self._preset() else "Saved FEM working point unavailable.")
            return
        if self._preset():
            drives = normal_default.dual_gap_drives if selected in (None, TEM_B) else normal_default.configured_currents
            self._load_trace(normal_drives=drives)
        else:
            self._load_trace(self._replays.get(self.total_field_manifest))

    def _cancel_load(self):
        if self._load_token is not None:
            self._load_token.set()
            self._load_token = None

    def _load_trace(self, output=None, *, normal_drives=None):
        self._cancel_load()
        job = _TraceLoad(self.total_field_manifest, output, normal_drives=normal_drives)
        self._load_token = job.cancelled
        job.signals.profile_ready.connect(self._profile_ready, Qt.QueuedConnection)
        job.signals.finished.connect(self._trace_loaded, Qt.QueuedConnection)
        self.retrace.setEnabled(False)
        self.view_probe.setEnabled(False)
        self.si110.setEnabled(False)
        self.tem_camera.setEnabled(False)
        self.rebuild.setEnabled(False)
        self.edit_geometry.setEnabled(False)
        self._set_status("Checking installed FEM fields and illumination settings…" if normal_drives is not None
                         else "Loading FEM particle trajectories for the selected working point…")
        QThreadPool.globalInstance().start(job)

    @Slot(object, object)
    def _profile_ready(self, token, profile):
        if self._load_token is token:
            self.profile = profile

    @Slot(object, object, str)
    def _trace_loaded(self, token, payload, error):
        if self._load_token is not token:
            return
        self._load_token = None
        self._set_job_controls(True)
        if payload is None:
            source = ("Microprobe inputs" if self.working_point.currentData() == TEM_B else
                      "Normal inputs" if self._preset() else "FEM trajectories")
            message = f"Unable to load {source}: {error}"
            if self.ray_paths is not None:
                message += " (Showing the previous completed trace.)"
            self._set_status(message)
            return
        try:
            if self._resume_illumination or self._preset():
                self._trial_options = self._resume_illumination or self._preset()
                self._resume_illumination = None
                self.retrace.setText(f"Retrace {normal_default.COUNT:,} particles"
                                     if self._trial_options == self._preset() else "Retrace trial")
                self._run_illumination(*self._trial_options)
                return
            output, result, tracks, is_replay, probe_details = payload
            self._clear_rays()
            self.output = output
            self.result, self.ray_paths = result, tracks
            self._draw_rays()
            self.probe_details.setText(probe_details)
            if is_replay:
                self._replays[self.total_field_manifest] = output
            source = "Retraced" if is_replay else "Saved trace"
            self.status.setToolTip(self.profile.get("qualification", ""))
            self._set_status(
                f"{source} · {len(tracks.source_ids):,} representative rays shown · "
                f"{result['emitted']:,} emitted · {result['C2_transmitted']:,} through C2 · "
                f"{result['sample']:,} at specimen ({result['sample_nA']:.4g} nA)"
            )
            self.retrace.setText(f"Retrace {result['emitted']:,} particles")
            self._set_job_controls(True)
            self.open_folder.setEnabled(True)
            if self.total_field_manifest in self._outdated_profiles:
                self._geometry_saved()
            else:
                self.projector.bind(self.total_field_manifest, self.profile, result, tracks,
                                    output if is_replay else None)
        except (KeyError, IndexError, OSError, TypeError, ValueError, BadZipFile) as exc:
            self._clear_rays()
            self._set_job_controls(True)
            self.illumination_changed.emit()
            self._set_status(f"Unable to display FEM trajectories: {exc}")

    @property
    def illumination_mode(self):
        pending = self._resume_illumination or self._trial_options or self._preset()
        return (self.result or {}).get("illumination", {}).get("mode", pending[0] if pending else "nano_probe")

    @property
    def trial_directory(self):
        if self._trial_options and self.output and self.total_field_manifest not in self._outdated_profiles:
            return self.output
        return None

    def _tem_camera(self):
        from temsim.gui.fem_tem_camera import TEMCameraDialog
        mode = "diffraction" if self.projector.mode.currentData() in (
            ("diffraction", "camera"), ("diffraction", "flu_screen")) else "imaging"
        dialog = TEMCameraDialog(self.total_field_manifest, self.profile, self.trial_directory, self,
                                 mode=mode, projector_model=self.projector.material.currentData())
        # A changed trial must never be presented as the current beam.
        result = self.result or {}
        plan = result.get("illumination", {})
        normal = plan.get("geometry") == normal_default.DUAL_GAP and plan.get("mode") == normal_default.MODE
        if normal or plan.get("tem_b"):
            source = dialog.sources.get("current")
            if (not source or source.normal != normal or source.tem_b != bool(plan.get("tem_b"))
                    or source.digest != result.get("landings_sha256")
                    or source.field != result.get("field_sha256")):
                dialog.deleteLater()
                self._set_status("The selected specimen arrivals changed. Retrace the beam before an exposure.")
                return
        dialog.exec()
        dialog.deleteLater()

    def _si110(self):
        from temsim.gui.fem_si110 import Si110Dialog
        if self.trial_directory and not (self.trial_directory / "landings.npz").is_file():
            self._set_status("The selected illumination has no landing file. Retrace before starting a scan.")
            return
        length = self.projector.targets[("diffraction", "haadf")]
        dialog = Si110Dialog(self.total_field_manifest, self.profile, self.trial_directory, self,
                             camera_length=length, projector_model=self.projector.material.currentData())
        dialog.exec()
        dialog.deleteLater()

    def apply_illumination(self, mode):
        from temsim.gui.illumination_controls import FEMIlluminationDialog
        if not self.retrace.isEnabled() or self.process.state() != QProcess.NotRunning:
            self._set_status("Load a current FEM reference and finish its running job first.")
            return
        dialog = FEMIlluminationDialog(mode, self.profile, self.total_field_manifest, self)
        dialog.select_normal_trial((self.result or {}).get("illumination", {}))
        if dialog.exec():
            self._run_illumination(mode, dialog.arguments())

    def _run_illumination(self, mode, options):
        root = application_cache_root("fem_illumination") / uuid4().hex
        self._trial = root / mode, mode, options
        self._rebuild_log = ""
        self._set_job_controls(False)
        self._set_status("Tracing a new weighted population from the FEM emitter…")
        script = bundled_root() / "tools/nanoprobe_total_field/illumination.py"
        self.process.start(sys.executable, ["-u", str(script), str(root), "--profile",
                                            str(self.total_field_manifest), *options])

    def _show_illumination(self, directory, mode, options, *, projection=None):
        from temsim.fem.illumination import MODE_REPORT
        from temsim.fem.ray_paths import load_illumination_paths
        from temsim.fem.relay import reference
        from temsim.gui.illumination_controls import MODES, objective_design, relay_label
        dual = "--split-return" in options
        tem_b = "--tem-b" in options
        default = (normal_default.is_reference_profile(self.total_field_manifest)
                   and mode == normal_default.MODE
                   and options in (normal_default.options(), normal_default.dual_gap_options()))
        if default:
            report = normal_default.verify(directory, self.profile, dual_gap=dual)
        else:
            report = load_profile(directory / "result.json")
        plan = report["illumination"]
        if tem_b:
            if (mode != "micro_probe" or plan.get("tem_b") is not True
                    or plan != load_profile(directory / "proposal.json")
                    or options != tem_b_options(plan["count"], plan["seed"])
                    or not normal_default.matches_tem_b(report, self.profile)):
                raise ValueError("Parallel TEM illumination does not match the requested B Microprobe launch")
        elif plan.get("tem_b"):
            raise ValueError("Unexpected parallel TEM illumination for this trial")
        if dual and not default:
            from temsim.fem.illumination import read_lenses, set_lenses
            normal_default.check_dual_gap(plan)
            overrides = dict(options[i+1].split("=") for i, flag in enumerate(options) if flag == "--current")
            expected = set_lenses(normal_default.dual_gap_drives(self.profile),
                                  {name: float(value) for name, value in overrides.items()})
            if (plan != load_profile(directory / "proposal.json")
                    or plan["current_A"] != expected or plan["lenses_A"] != read_lenses(expected)
                    or plan["round_only"] or plan["focus_calibration"] is not None
                    or plan["seed"] != int(options[options.index("--seed")+1])
                    or plan["count"] != int(options[options.index("--count")+1])
                    or plan["foil_diameter_um"] != normal_default.APERTURE_UM):
                raise ValueError("Dual-gap currents, launch or aperture differ from the requested trial")
        if ((plan["geometry"] == normal_default.DUAL_GAP) != dual
                or plan["mode"] != mode or plan["reference"] != reference(self.profile)
                or plan["field_sha256"] != report["field_sha256"]
                or report["emitted"] != plan["count"]):
            raise ValueError("Mismatched illumination, source or field")
        paths = load_illumination_paths(directory, report)
        details = _probe_summary(report, shared_gap=plan["geometry"] == "installed")
        excitation = _trial_excitation(plan)
        column = report[MODE_REPORT[mode]]
        objective = objective_design(plan)
        if dual or tem_b:
            drives = plan["lenses_A"]
            design = f"{DUAL_GAP_LABEL} · C1 {drives['C1']:+.8g} A · C2 {drives['C2']:+.8g} A"
            if tem_b:
                design += f" · Parallel TEM · Mini {drives['Mini']:+.8g} A"
        elif plan["geometry"] == "installed" and not objective:
            design = TECNAI_LABEL
        else:
            design = f"experimental {objective}" if objective else f"{plan['geometry']} geometry"
        if "--relay" in options:
            design += " + " + relay_label(mode, options)
        sampling = report.get("source_sampling", {})
        method = sampling.get("method") if isinstance(sampling, dict) else sampling
        population = f"{method} · seed {plan['seed']} · " if method and "seed" in plan else ""
        runs = sampling.get("runs", []) if isinstance(sampling, dict) else []
        if (default or tem_b) and len(runs) > 1:
            population = f"{method} · base seed {plan['seed']} · {len(runs)} batches · "
            excitation += "\nLaunch batches\n" + "\n".join(
                f"{row['emitted']:,} emitted · seed {row['seed']}" for row in runs)
        waists = sum(len(row["waist_z_mm"]) for row in column["intervals"].values())
        status = (
            f"Retraced · {MODES[mode]} · {design} · "
            f"{plan['foil_diameter_um']:g} µm C2 · "
            f"{population}{report['emitted']:,} emitted · {report['gun_exit']:,} at gun exit · "
            f"{report['C2_transmitted']:,} through C2 · "
            f"{report['sample']:,} at specimen ({report['sample_nA']*1000:.6g} pA weighted) · "
            f"Gun {report['gun_crossovers']['status']} · Column {column['status']} ({waists} crossovers) · "
            "Green dashed lines mark measured waists.")
        self._clear_rays()
        self.output = directory
        self.result, self.ray_paths = report, paths
        self._draw_rays()
        self._trial_options = mode, options
        if dual or tem_b or "--tecnai" in options or self.working_point.currentData() == TEM_B:
            # Apply mode can change the cartridge independently of the reference
            # combo. Reflect only a completed trial, without launching it twice.
            with QSignalBlocker(self.working_point):
                if dual:
                    self.working_point.setCurrentIndex(0)
                elif tem_b:
                    self.working_point.setCurrentIndex(self.working_point.findData(TEM_B))
                elif "--tecnai" in options:
                    self.working_point.setCurrentIndex(self.working_point.findData(normal_default.DESIGN))
                else:
                    self.working_point.setCurrentIndex(self.working_point.findData(str(self.total_field_manifest)))
        self.probe_details.setText(details)
        self.open_folder.setEnabled(True)
        self.retrace.setText(f"Retrace {report['emitted']:,} particles" if default or tem_b else "Retrace trial")
        self._set_status(status)
        self.status.setToolTip(excitation)
        if self.total_field_manifest in self._outdated_profiles:
            self._geometry_saved()
            return
        self.projector.bind(self.total_field_manifest, self.profile, report, paths, directory, projection=projection)
        self.illumination_changed.emit()

    def _replay(self):
        if not self.retrace.isEnabled() or self.process.state() != QProcess.NotRunning:
            return
        if isinstance(self._trial_options, tuple):
            self._run_illumination(*self._trial_options)
            return
        self._run_destination = application_cache_root("joint_fem_runs") / uuid4().hex
        self._set_job_controls(False)
        self._set_status(f"Retracing {self.profile['source_count']:,} particles in the selected FEM fields…")
        script = bundled_root() / "tools/nanoprobe_total_field/replay.py"
        args = [str(script), str(self._run_destination), "--profile", str(self.total_field_manifest)]
        if normal_default.is_reference_profile(self.total_field_manifest):
            args.append("--legacy-reference")
        self.process.start(sys.executable, args)

    def _finished(self, code, exit_status):
        if not self._active:
            return
        if self._trial is not None:
            self._read_rebuild_output()
            trial, self._trial = self._trial, None
            try:
                if code or exit_status != QProcess.NormalExit:
                    raise ValueError(self._rebuild_log[-850:] or "Worker exited unexpectedly")
                self._show_illumination(*trial)
            except (KeyError, IndexError, OSError, TypeError, ValueError, BadZipFile) as exc:
                if self.output is None or self.output == trial[0]:
                    self._clear_rays()
                    self._trial_options = self._preset()
                    self.illumination_changed.emit()
                    self._set_status(f"Illumination trial failed. {exc}")
                else:
                    self._set_status(f"Illumination trial failed. {exc} (Showing the previous completed trace.)")
            self._set_job_controls(True)
            return
        self._set_job_controls(True)
        if self._rebuild_destination is not None:
            self._read_rebuild_output()
            manifest = self._rebuild_destination / "working-point.json"
            self._rebuild_destination = None
            if code or exit_status != QProcess.NormalExit or not manifest.is_file():
                self._set_status(f"Field rebuild failed. {self._rebuild_log[-1400:]}")
                return
            self.working_point.addItem(f"Rebuilt fields  |  {manifest.parent.name}", str(manifest))
            self.working_point.setCurrentIndex(self.working_point.count() - 1)
            return
        if code or exit_status != QProcess.NormalExit:
            message = bytes(self.process.readAllStandardOutput()).decode(
                errors="replace"
            )
            self._set_status(f"Trace failed. {message[-1500:]}")
            return
        self._load_trace(self._run_destination)

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._trial = None
            self._set_job_controls(True)
            self._rebuild_destination = None
            self._set_status(
                f"Could not start particle transport: {self.process.errorString()}"
            )

    def _stop_process(self):
        if self.process.state() != QProcess.NotRunning:
            if self.process.processId():
                import psutil
                try:
                    children = psutil.Process(self.process.processId()).children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in reversed(children):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
            self.process.kill()
            self.process.waitForFinished(3000)
        return self.process.state() == QProcess.NotRunning

    def cancel_run(self):
        if self.projector.worker is not None:
            self.projector.cancel()
        if self.process.state() == QProcess.NotRunning:
            return
        self._active = False
        stopped = self._stop_process()
        self._active = True
        if stopped:
            self._rebuild_destination = None
            self._trial = None
            self._set_job_controls(True)
            self._set_status("FEM calculation cancelled. The selected working point is ready.")

    def shutdown(self):
        self._active = False
        if not self._stop_process():
            self._active = True
            return False
        self._cancel_load()
        self._close_probe()
        self.projector.reset()
        # Keep the method's last applied options across editor visits, never its trajectories.
        if self._trial_options is not None:
            self._resume_illumination = self._trial_options
        self._rebuild_destination = None
        self._trial = None
        return True
