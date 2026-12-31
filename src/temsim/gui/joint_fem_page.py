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
    QGraphicsItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from temsim.branding import application_cache_root
from temsim.fem import normal_default
from temsim.optics.mode_checks import measured_cone, microprobe_cone_summary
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


# A live trajectory can stop upstream before any projector handoff.
# The same ID is retained in the projector packet with no downstream data.
_CLIPPED = 6
_OFF_AXIS = 7


def _preview_rows(preview):
    """Render the same particle IDs on both sides, retaining rare detector misses."""
    if preview is None or not preview[1]:
        return None
    front, (data, back) = preview
    count = len(front.source_ids)
    if (count <= 16 or not data.get("preview_only") or not np.all(np.isin(front.groups, (3, _CLIPPED, _OFF_AXIS)))
            or not np.array_equal(front.source_ids, back.source_ids)):
        return None
    rows = np.linspace(0, count-1, 16, dtype=int)
    # Keep at least one of each class, even a single clipped ID in a
    # larger packet that also contains detector hits and downstream misses.
    for group in np.setdiff1d(back.groups, back.groups[rows]):
        chosen = back.groups[rows]
        last_duplicate = next(i for i in reversed(range(len(rows))) if chosen[i] in chosen[:i])
        rows[last_duplicate] = np.flatnonzero(back.groups == group)[0]
    return rows


def _preview_heading(preview, selected, title):
    # Prioritize provisional status and losses over the (possibly elided)
    # instrument name. Neither the previous match count nor a detector
    # census applies to this subset.
    detail = ""
    if preview[1] and preview[1][0].get("preview_only"):
        groups = preview[0].groups
        stopped = np.count_nonzero(groups == _CLIPPED)
        pending = np.count_nonzero(groups == _OFF_AXIS)
        if pending:
            detail += f" · {pending}/{len(groups)} off-axis paths incomplete"
        if stopped:
            detail += f" · {stopped}/{len(groups)} preview rays stopped before specimen"
        rows = _preview_rows(preview)
        shown = groups if rows is None else groups[rows]
        count = np.count_nonzero(shown == 3) if selected else len(shown)
        detail += f" · {count} drawn"
    return f"Live preview{detail} | Full counts pending | {title}"


def _normal_b_label(options=()):
    source = "Cold FEG (MG)" if "--mg-feg" in options else "Default"
    if "--current" in options or "--probe-current" in options:
        source = "Manual · Cold FEG (MG)" if "--mg-feg" in options else "Manual"
    return f"{source}  |  {DUAL_GAP_LABEL} · Normal"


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
    if result.get("illumination", {}).get("mode") == "micro_probe":
        cone = result.get("incident_cone") or {}
        maximum = cone.get("alpha_max_mrad")
        outer = "αmax unresolved   " if maximum is None else f"αmax {maximum:.4g} mrad   "
        return (f"TEM illuminated area at specimen   RMS radius {metrics['rms_radius_nm']:.4g} nm   {d50}"
                f"D95 {metrics['d95_nm']:.4g} nm   Angular spread α95 {metrics['alpha95_mrad']:.4g} mrad   "
                f"{outer}Effective rays {metrics['effective_rays']:.2f} of {metrics['sample']:,}")
    lines = [
        f"Specimen geometry   RMS radius {metrics['rms_radius_nm']:.4g} nm   {d50}"
        f"D95 {metrics['d95_nm']:.4g} nm   α95 {metrics['alpha95_mrad']:.4g} mrad   "
        f"Effective rays {metrics['effective_rays']:.2f} of {metrics['sample']:,}"
    ]
    screen = geometric_screen_summary(result)
    if screen:
        lines.append(screen + "   Sampling convergence unverified.")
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
    live_reset = Signal()
    job_state_changed = Signal()

    _RAY_GROUPS = (
        ("Intercepted in gun", "#94a3b8"),
        ("Intercepted by C2 exit", "#fb923c"),
        ("Intercepted after C2", "#facc15"),
        ("Reached specimen", "#60a5fa"),
        ("Detector hit", "#34d399"),
        ("Undetected", "#c084fc"),
        ("Intercepted before specimen", "#fb923c"),
        ("Off axis · full trace pending", "#f472b6"),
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
        # Keep only successful B launches. A switch always traces fresh particles.
        self._illumination_settings = {}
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
            self.working_point.addItem(_normal_b_label(), None)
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
        self.ronchi = QPushButton("Probe aberrations…")
        self.ronchi.clicked.connect(self._ronchigram)
        tools_row.addWidget(self.ronchi)
        self.tem_camera = QPushButton("TEM test exposure…")
        self.tem_camera.setToolTip("Optional Si [110] exposure for recorded spots or image modulation. "
                                   "The HRTEM transfer check runs without a specimen.")
        self.tem_camera.clicked.connect(self._tem_camera)
        tools_row.addWidget(self.tem_camera)
        self.hrtem = QPushButton("HRTEM transfer…")
        self.hrtem.clicked.connect(self._hrtem)
        self.hrtem.hide()
        tools_row.addWidget(self.hrtem)
        from temsim.gui.fem_eels import calibration_button
        self.eels_fem = calibration_button(self)
        tools_row.addWidget(self.eels_fem)
        from temsim.gui.eels_column import column_button
        self.eels_column = column_button(self)
        tools_row.addWidget(self.eels_column)
        tools_row.addStretch()
        from temsim.gui.fem_column_observation import ColumnObservation, READOUT_NAMES
        from temsim.gui.fem_column_scan import ColumnScanPanel
        from temsim.gui.input_policy import WheelSafeComboBox
        self.column_observation = ColumnObservation(self)
        self.column_observation.notice.connect(self._set_status)
        self._preview = None
        self.projector = ProjectorBar()
        self.projector.changed.connect(self._overlay)
        self.readout = WheelSafeComboBox()
        self.readout.setAccessibleName("Physical readout")
        self.readout.setToolTip("Read one installed surface at a time. Other receivers are retracted. "
                                "Lens currents and the calibration plane stay fixed.")
        for key, label in READOUT_NAMES.items():
            self.readout.addItem(label, key)
        self.readout.currentIndexChanged.connect(
            lambda: self.column_observation.set_receiver(self.readout.currentData()))
        self.readout_label = QLabel("Readout")
        self.projector.readout_row.addWidget(self.readout_label)
        self.projector.readout_row.addWidget(self.readout)
        layout.addWidget(self.projector)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.probe_details = QLabel()
        self.probe_details.setWordWrap(True)
        self.probe_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.probe_details)
        self.validation_label = QLabel()
        self.validation_label.setWordWrap(True)
        self.validation_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.validation_label)
        self.projector.mode.currentIndexChanged.connect(self._sync_validation)
        self.projector.material.currentIndexChanged.connect(self._sync_validation)
        column = QWidget()
        ray_layout = QVBoxLayout(column)
        ray_layout.setContentsMargins(0, 0, 0, 0)
        ray_layout.setSpacing(3)
        self.heading = ray_heading()
        self.analysis_toggle = beam_toggle("femBeamAnalysis")
        heading_row = QHBoxLayout()
        heading_row.addWidget(self.heading, 1)
        heading_row.addWidget(self.analysis_toggle)
        self.live_tuning_toggle = QToolButton()
        self.live_tuning_toggle.setObjectName("femLiveTuningToggle")
        self.live_tuning_toggle.hide()  # The main window supplies the dock action.
        heading_row.addWidget(self.live_tuning_toggle)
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
        self._image_planes = []
        self._image_markers = {}
        self._scene_projection = None
        self._scene_title = ""
        self._hold_live_axes = False
        self._axis_angle = None
        bar.references.toggled.connect(self._show_markers)
        bar.crossovers.toggled.connect(self._show_markers)
        ray_layout.addWidget(bar)
        self.beam_panel = FEMBeamPanel()
        self.receiver_view = self.column_observation.make_view(self.beam_panel)
        self.receiver_tab = self.beam_panel.tabs.addTab(self.receiver_view, "Flu screen")
        self.beam_panel.tabs.setTabVisible(self.receiver_tab, False)
        self.scan_panel = ColumnScanPanel(self.column_observation, self.beam_panel)
        self.scan_tab = self.beam_panel.tabs.addTab(self.scan_panel, "AC scan")
        self.beam_panel.tabs.setTabVisible(self.scan_tab, False)
        self.column_observation.receiver_changed.connect(self._readout_changed)
        self.beam_panel.receiver.clicked.connect(self._observe_receiver)
        self.column_observation.holder_changed.connect(self._holder_changed)
        self.navigation = self.beam_panel.navigation
        ray_layout.addWidget(self.navigation, 0, Qt.AlignRight)
        self.plot = pg.PlotWidget(background="#050816")
        self.plot.setObjectName("femRayPlot")
        # Every live C2 step replaces both dense ray paths. Tiling
        # the damage region makes Qt clip the paths repeatedly. Use one paint
        # for the plot, without changing resolution or the displayed points.
        self.plot.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.plot.setLabel("bottom", "Axial position", units="mm")
        self.plot.getAxis("left").setWidth(90)
        self.plot.setLabel("left", "X", units="mm")
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
            # QPicture replays every grid line even when only the rays change.
            # Qt invalidates the device cache on axis edits, zoom or resize.
            self.plot.getAxis(axis).setCacheMode(QGraphicsItem.DeviceCoordinateCache)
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

    def _hold_readout_space(self, hold):
        # Hiding the accepted numbers normally resizes the plot and lays
        # out every optical marker again. Keep the same viewport and pixel
        # scale through the drag. Never reserve a row that was already hidden.
        for label in (self.probe_details, self.projector.info, self.validation_label, self.projector.crossovers):
            policy = label.sizePolicy()
            retain = hold and not label.isHidden()
            if policy.retainSizeWhenHidden() != retain:
                policy.setRetainSizeWhenHidden(retain)
                label.setSizePolicy(policy)

    def _clear_rays(self):
        self._hold_readout_space(False)
        self._close_probe()
        self.column_observation.reset()
        self.projector.reset()
        self.projection = self._preview = None
        self._trial_options = self.output = None
        self.ronchi.setEnabled(False)
        self.open_folder.setEnabled(False)
        self.status.setToolTip("")
        self.result = self.ray_paths = None
        self.probe_details.clear()
        self.probe_details.show()
        self.projector.info.show()
        self.validation_label.clear()
        self.validation_label.hide()
        self.hrtem.hide()
        self.plot.clear()
        self._scene_projection = None
        self._image_planes.clear()
        self._image_markers.clear()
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

    def _project_rays(self, angle, *, downstream_only=False):
        # Only the projection changes. Leave both axes at the user's chosen zoom.
        self.plot.disableAutoRange()
        if angle != self._axis_angle:
            self.plot.setLabel("left", projection_axis_name(angle), units="mm")
            self._axis_angle = angle
        incident, projection = self._preview or (self.ray_paths, self.projection)
        if incident is None:
            return
        rows = _preview_rows(self._preview)
        for group, curve in self._curves.items():
            upstream = group <= 3 or group in (_CLIPPED, _OFF_AXIS)
            if (upstream and downstream_only) or (not upstream and projection is None):
                continue
            paths = incident if upstream else projection[1]
            if rows is None:
                chosen = paths.groups == group
                xy = paths.xy_mm if chosen.all() else paths.xy_mm[chosen]
            else:
                xy = paths.xy_mm[rows[paths.groups[rows] == group]]
            # The default X view needs no rotation. Keep all observed points,
            # including NaN tails for clipped rays, and one break between IDs.
            y = np.empty((len(xy), len(paths.z_mm) + 1))
            y[:, :-1] = xy[:, :, 0] if angle == 0. else project_transverse_values(
                xy[:, :, 0], xy[:, :, 1], angle)
            y[:, -1] = np.nan
            y = y.ravel()
            z = curve.xData
            if (z is None or len(z) != len(y) or not np.array_equal(z[:len(paths.z_mm)], paths.z_mm)
                    or not np.isnan(z[len(paths.z_mm)])):
                z = np.tile(np.append(paths.z_mm, np.nan), len(xy))
            # Keep all samples and breaks, including detector misses. Only the
            # provisional stroke skips antialiasing, even on a reused curve.
            curve.setData(z, y, connect="finite", antialias=self._preview is None)

    def _show_markers(self):
        for item in self.plot.plotItem.items:
            if self._preview and (item in self._crossovers or item in self._image_planes):
                item.hide()
            elif item in self._crossovers:
                item.setVisible(self.view_controls_scroll.crossovers.isChecked())
            elif isinstance(item, pg.InfiniteLine) and item is not self.plane_cursor:
                item.setVisible(self.view_controls_scroll.references.isChecked())
        self._position_plane_labels()

    def _show_ray_groups(self):
        selected = self.arrivals.isChecked() and 3 in self._curves
        legend = self.plot.plotItem.legend
        visible = []
        for group, curve in self._curves.items():
            curve.setVisible(not selected or group in (3, 4, 5))
            if curve.isVisible():
                visible.append((curve, self._RAY_GROUPS[group][0]))
        if [sample.item for sample, _ in legend.items] != [curve for curve, _ in visible]:
            legend.clear()
            for curve, caption in visible:
                legend.addItem(curve, caption)
        if self._preview:
            self.heading.setText(_preview_heading(self._preview, selected, self._scene_title))

    def _fit_rays(self):
        self._show_ray_groups()
        extent = None
        if self._preview and self._preview[1]:
            # A clipped last ray does not move the receiver.
            extent = self._preview[0].z_mm[0], self._preview[1][1].z_mm[-1]
        fit_ray_plot(self.plot, self._curves.values(), extent=extent)

    def _sync_validation(self):
        from temsim.fem.probe_screen import assessment
        from temsim.gui.projector_controls import PROBE_SCREEN

        option = self.projector.mode.currentData()
        active = self.result is not None and self.retrace.isEnabled()
        choice = assessment(self.result or {}, *(option or (None, None)))
        task = choice["task"]
        plan = (self.result or {}).get("illumination", {})
        nano = plan.get("mode") in ("nano_probe", "nano_probe_large_angle")
        self.ronchi.setVisible(nano)
        self.ronchi.setEnabled(active and nano and self.trial_directory is not None)
        self.ronchi.setToolTip("Measure orders 1–9 upstream of the specimen. No receiver exposure.")
        planar = bool(nano and option and option[1] in ("flu_screen", "camera"))
        self.readout_label.setVisible(planar)
        self.readout.setVisible(planar)
        self.beam_panel.tabs.setTabVisible(self.receiver_tab, planar)
        self.beam_panel.tabs.setTabVisible(self.scan_tab, planar)
        if planar:
            self.beam_panel.tabs.setTabText(self.receiver_tab, self.readout.currentText())
        manual_projection = bool(self.projection and self.projection[0].get("manual_projector"))
        self.si110.setEnabled(active and not manual_projection and task == "nanoprobe_diffraction")
        manual_tem = bool(plan.get("tem_b") and plan.get("condenser_overrides_A"))
        self.tem_camera.setEnabled(active and not manual_projection and not manual_tem and task in ("hrtem", "diffraction_spots"))
        transfer = self.projection[0].get("hrtem_transfer", {}) if self.projection else {}
        self.hrtem.setVisible(active and task == "hrtem" and transfer.get("status") == "MEASURED")
        self.validation_label.setVisible(active and option is not None)
        self.validation_label.clear()
        if not active or option is None:
            return
        data = self.projection[0] if self.projection else {}
        if planar and self.column_observation.inserted:
            state = self.column_observation
            plane = "objective image" if option[0] == "imaging" else "objective back focal plane"
            text = (f"Amorphous carbon · {state.thickness_nm:g} nm · Film seed {state.seed} · Relaying the {plane}. "
                    "The geometric ray overlay is an open-beam reference.")
        elif task == "nanoprobe_diffraction":
            if planar:
                text = "Vacuum · Insert a film in the Sample tab to observe diffraction at the selected receiver."
            else:
                text = "Nanoprobe diffraction · Open beam transmission · Optional Si [110] scan with actual DF counts."
        elif task == "vacuum_probe":
            from temsim.fem.probe_observation import observation_summary
            if "vacuum_probe" in data:
                text = observation_summary(data["vacuum_probe"])
            elif option == PROBE_SCREEN:
                text = "Vacuum probe · Calibrate the screen to compare its image with the object plane."
            else:
                text = "Vacuum probe · Select Imaging · fluorescent screen for probe alignment."
            text += " Tune the probe at the object plane. Correct projection errors downstream."
        elif task == "diffraction_spots":
            cone = data.get("incident_cone") or self.result.get("incident_cone") or {}
            extent = microprobe_cone_summary(cone.get("alpha_max_mrad"), cone)
            text = (f"TEM diffraction · {extent} · "
                    "Check diffracted spots in a recorded exposure.")
            spot = data.get("direct_spot")
            if spot and spot["status"] == "MEASURED":
                text += f" Direct spot D95 {spot['d95_um']:.4g} µm on the receiver."
        else:
            from temsim.fem.tem_evidence import transfer_summary
            text = (transfer_summary(data["hrtem_transfer"]) if "hrtem_transfer" in data else
                    "HRTEM · Calibrate imaging at the camera to check phase transfer and detector sampling.")
        if manual_projection:
            text += " Manual projection currents. Calibrate before a preset Si [110] test exposure."
        if manual_tem:
            text += (" Manual Microprobe currents are active. The Si [110] test exposure requires "
                     "automatic B collimation. The current beam has been retained.")
        self.validation_label.setText(text)

    def _observe_receiver(self):
        if self.beam_panel.tabs.isTabVisible(self.receiver_tab):
            self.analysis_toggle.setChecked(True)
            self.beam_panel.tabs.setCurrentIndex(self.receiver_tab)

    def _readout_changed(self):
        with QSignalBlocker(self.readout):
            self.readout.setCurrentIndex(self.readout.findData(self.column_observation.receiver))
        self._holder_changed()

    def _holder_changed(self):
        self._sync_validation()
        if self.beam_panel.tabs.currentIndex() != self.scan_tab:
            self._observe_receiver()

    def _overlay(self, projection):
        self.projection = projection
        if self.ray_paths is not None:
            if self._hold_live_axes and projection is None and self._scene_projection:
                # Manual projector commands clear the accepted census on launch.
                # Keep only the static layout until the worker returns paths.
                self.beam_panel.clear()
                self.plane_cursor.hide()
                for item in (*self._curves.values(), *self._crossovers, *self._image_planes):
                    item.hide()
                self.heading.setText("Waiting for updated projector paths")
            else:
                self._draw_rays()
            if projection and self.projector.mode.currentData() == ("imaging", "flu_screen"):
                self.beam_panel.select_z(projection[1].z_mm[-1])
        self._sync_validation()
        if not projection or not self.projector.inputs:
            self.column_observation.reset()
            return
        manifest, _, _, _, trial = self.projector.inputs
        self.column_observation.bind(manifest, trial, self.projector.output, projection[0])
        if self.column_observation.beam and self.beam_panel.tabs.currentIndex() != self.scan_tab:
            self._observe_receiver()

    def _sync_ray_curves(self, incident, projection):
        """Change the visible classes without rebuilding the optical layout."""
        downstream = projection[1] if projection else None
        for group, (_, colour) in enumerate(self._RAY_GROUPS):
            paths = incident if group <= 3 or group in (_CLIPPED, _OFF_AXIS) else downstream
            if paths is not None and np.any(paths.groups == group):
                if group not in self._curves:
                    self._curves[group] = self.plot.plot(pen=pg.mkPen(colour, width=1))
            elif group in self._curves:
                self.plot.removeItem(self._curves.pop(group))
        self.arrivals.setEnabled(3 in self._curves)

    def _update_live_groups(self, preview):
        self._preview = preview
        self._sync_ray_curves(*preview)
        self._project_rays(self.projection_controls.angle_deg)
        self._show_ray_groups()

    def _reuse_live_axes(self, preview):
        """Retain only the geometry of an unchanged, full tip-to-receiver plot."""
        if not self._scene_projection or not preview[1] or 3 not in self._curves:
            return False
        front, (data, back) = preview
        original, old_back = self._scene_projection
        ids, groups = old_back.source_ids, old_back.groups
        if data.get("compact") and len(ids) > 16 and np.all(groups == 4):
            rows = np.linspace(0, len(ids)-1, 16, dtype=int)
            ids = ids[rows]
        if (not data.get("preview_only") or not np.all(np.isin(front.groups, (3, _CLIPPED, _OFF_AXIS)))
                or data["geometry"] != original["geometry"]
                or data["field"]["peak_z_mm"] != original["field"]["peak_z_mm"]
                or any(original["calibration"].get(k) != data["calibration"].get(k)
                       for k in ("image_corrector", "physical_objective", "cs_corrector"))
                or not np.array_equal(front.z_mm, self.ray_paths.z_mm)
                or not np.array_equal(back.z_mm, old_back.z_mm)
                or not np.array_equal(front.source_ids, ids)
                or not np.array_equal(back.source_ids, ids)
                or not np.array_equal(front.groups == _CLIPPED, back.groups == _CLIPPED)
                or not np.array_equal(front.groups == _OFF_AXIS, back.groups == _OFF_AXIS)):
            return False
        self.beam_panel.clear()
        self.plane_cursor.hide()
        for item in (*self._crossovers, *self._image_planes):
            item.hide()
        self._update_live_groups(preview)
        return True

    def _draw_rays(self, *, preview=None):
        from temsim.fem.ray_paths import incident_lens_markers

        if self._preview and self._preview[1] and preview and preview[1] and self._curves:
            old, (old_data, old_down) = self._preview
            new, (new_data, new_down) = preview
            # Hits and interception classes can change while the measured
            # planes and all source IDs remain fixed.
            if (old_data == new_data and old_data.get("preview_only")
                    and np.array_equal(old.source_ids, new.source_ids)
                    and np.array_equal(old_down.source_ids, new_down.source_ids)
                    and np.array_equal(old.z_mm, new.z_mm)
                    and np.array_equal(old_down.z_mm, new_down.z_mm)):
                if (not np.array_equal(old.groups, new.groups)
                        or not np.array_equal(old_down.groups, new_down.groups)):
                    self._update_live_groups(preview)
                    return
                self._preview = preview
                same_upstream = np.array_equal(old.xy_mm, new.xy_mm)
                self._project_rays(self.projection_controls.angle_deg, downstream_only=same_upstream)
                return
        if bool(preview) != bool(self._preview):
            self._hold_readout_space(bool(preview))
        self.probe_details.setVisible(not preview)
        self.projector.info.setVisible(not preview)
        if preview:
            self.validation_label.hide()
            self.projector.crossovers.hide()
            self.hrtem.hide()
            if not self._preview and self._reuse_live_axes(preview):
                return
        elif self._preview:
            self.projector.crossovers.setVisible(bool(self.projector.crossovers.text()))
        self.plot.clear()
        self._scene_projection = None
        self._image_planes.clear()
        self._image_markers.clear()
        self._crossovers.clear()
        self._curves = {}
        self._preview = preview
        incident, projection = preview or (self.ray_paths, self.projection)
        if preview:
            self.beam_panel.clear()
        else:
            self.beam_panel.set_data(incident, projection, self.result, self.output,
                                     projection_directory=self.projector.output if projection else None)
        full = self.projector.mode.currentData() is not None
        tip = abs(incident.z_mm[0]) < 1.e-9
        if full and (not tip or projection is None):
            self.fit.setEnabled(False)
            self.arrivals.setEnabled(False)
            self.projection_controls.setEnabled(False)
            self.heading.setText("Ray diagram requires a calibrated projection" if tip else
                               "Gun trajectories unavailable · Retrace to display the full ray diagram")
            return
        if not full:
            self.heading.setText("Illumination only" if tip else "Column only · no recorded gun trajectories")
        self._sync_ray_curves(incident, projection)
        self._project_rays(self.projection_controls.angle_deg)
        markers = [(z, name) for z, name in incident_lens_markers(self.profile, self.result)
                   if z >= incident.z_mm[0]]
        markers.append((self.result["sample_z_mm"], "OL · specimen"))
        self._mark_apertures(projection[0]["geometry"] if projection else None)
        if not preview and "illumination" in self.result:
            from temsim.fem.illumination import MODE_REPORT
            report = self.result[MODE_REPORT[self.illumination_mode]]
            for row in report["intervals"].values():
                for waist in row["waist_z_mm"]:
                    marker = pg.InfiniteLine(pos=waist, angle=90, movable=False,
                                             pen=pg.mkPen("#34d399", style=Qt.PenStyle.DashLine))
                    self._crossovers.append(marker)
                    marker.setToolTip(f"Weighted waist at {waist:.3f} mm")
                    self.plot.addItem(marker, ignoreBounds=True)
        if projection:
            data, _ = projection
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
                self._image_planes.append(marker)
                marker.setToolTip(f"Paraxial specimen image {i} (B = 0) at {z:.4f} mm\n"
                                  f"Cumulative |A| = {abs(plane['a']):,.5g} ×")
                self.plot.addItem(marker, ignoreBounds=True)
            self._scene_title = f"Tip → {receiver} · {geometry['detector_z_mm']:,.2f} mm · open beam"
            if not preview:
                self.heading.setText(f"Electron ray paths — {self._scene_title} · "
                                     f"{len(projection[1].source_ids)} matched rays")
        else:
            self._scene_title = self.heading.text()
        self._mark_planes(self.plot, sorted(markers))
        for marker in self.plot.plotItem.items:
            if isinstance(marker, pg.InfiniteLine) and getattr(marker, "label", None) is not None:
                marker.label.textItem.setCacheMode(QGraphicsItem.DeviceCoordinateCache)
        end = projection[1].z_mm[-1] if projection else incident.z_mm[-1]
        self.plane_cursor.setBounds((incident.z_mm[0], end))
        self.plane_cursor.setValue(self.beam_panel.z_spin.value())
        if not preview:
            self._scene_projection = projection
            self.plane_cursor.show()
            self.plot.addItem(self.plane_cursor, ignoreBounds=True)
        self.fit.setEnabled(True)
        self.projection_controls.setEnabled(True)
        if preview:
            # Live edits retain the user's viewport. Avoid a full auto-fit and
            # two rounds of label layout before restoring the same view.
            self._show_ray_groups()
        else:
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
            title = f"Image corrector {role} {key} at {z:.4f} mm from tip"
            self._image_markers[key] = marker, title, multipole, bool(current)
            marker.setToolTip(f"{title}\nSigned winding current {current:+.8g} A")
            self.plot.addItem(marker, ignoreBounds=True)
        if stage.get("cartridge_A") and stage.get("rotation_rad"):
            from temsim.fem.image_drives import read
            self._set_image_currents(read(stage))

    def _set_image_currents(self, currents, *, live=False):
        """Keep marker readouts tied to the displayed packet, including skew drives."""
        for key, (marker, title, multipole, powered) in self._image_markers.items():
            if key in currents:
                enabled = bool(currents[key])
                value = f"{currents[key]:+.12g} A"
            elif key+" X" in currents and key+" Y" in currents:
                x, y = currents[key+" X"], currents[key+" Y"]
                enabled = bool(x or y)
                value = f"X {x:+.12g} A, Y {y:+.12g} A"
            else:
                continue
            text = f"{title}\n{'Preview' if live else 'Signed winding current'} {value}"
            if marker.toolTip() != text:
                marker.setToolTip(text)
            if multipole and enabled != powered:
                color = "#ff98c3" if enabled else "#a5adbe"
                marker.setPen(pg.mkPen(color, style=Qt.PenStyle.DashDotLine))
                marker.label.setColor(color)
                self._image_markers[key] = marker, title, multipole, enabled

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
        self._illumination_settings.clear()
        self._resume_illumination = None
        if self.working_point.itemData(0) is None:
            self.working_point.setItemText(0, _normal_b_label())
            self.working_point.setItemText(self.working_point.findData(TEM_B), TEM_B_LABEL)
        self._close_probe()
        self.column_observation.reset()
        self.projector.reset()
        self._overlay(None)
        self._outdated_profiles.add(self.total_field_manifest)
        self.retrace.setEnabled(False)
        self.live_reset.emit()
        self.si110.setEnabled(False)
        self.ronchi.setEnabled(False)
        self.tem_camera.setEnabled(False)
        self.validation_label.hide()
        self.hrtem.hide()
        self.illumination_changed.emit()
        self._set_status("Instrument geometry saved. Displayed trajectories use the previous FEM solution. Rebuild the fields for the edited instrument.")

    def _rebuild(self):
        self.live_reset.emit()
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
        if not enabled:
            if self.projector.worker is not None:
                self.projector.cancel()
            self.column_observation.reset()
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
        self._sync_validation()
        configured = self.working_point.currentData() in (None, normal_default.DESIGN, TEM_B)
        self.rebuild.setEnabled(ready or (enabled and configured))
        self.edit_geometry.setEnabled(ready)
        self.working_point.setEnabled(enabled)
        self.job_state_changed.emit()

    def _reference_changed(self):
        # An explicit selection supersedes even a still-loading session.
        self._resume_illumination = None
        if self.working_point.currentData() in (None, TEM_B):
            mode, _ = self._preset()
            saved = self._illumination_settings.get((default_fem_profile(), mode))
            if saved:
                self._resume_illumination = mode, list(saved[1])
        self.start()

    def _restore(self):
        self.live_reset.emit()
        self._resume_illumination = None
        if self.working_point.currentData() == TEM_B:
            self._illumination_settings.pop((default_fem_profile(), "micro_probe"), None)
            self.working_point.setItemText(self.working_point.currentIndex(), TEM_B_LABEL)
            self.start()
            return
        if normal_default.is_reference_profile(self.total_field_manifest):
            self._illumination_settings.pop((default_fem_profile(), normal_default.MODE), None)
            self.working_point.setItemText(0, _normal_b_label())
            if self.working_point.currentIndex():
                self.working_point.setCurrentIndex(0)
                return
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
        self.live_reset.emit()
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
        self.column_observation.reset()
        self._cancel_load()
        job = _TraceLoad(self.total_field_manifest, output, normal_drives=normal_drives)
        self._load_token = job.cancelled
        job.signals.profile_ready.connect(self._profile_ready, Qt.QueuedConnection)
        job.signals.finished.connect(self._trace_loaded, Qt.QueuedConnection)
        self.retrace.setEnabled(False)
        self.view_probe.setEnabled(False)
        self.si110.setEnabled(False)
        self.ronchi.setEnabled(False)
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

    def _hrtem(self):
        if self.hrtem.isHidden() or not self.projection:
            return
        from temsim.gui.fem_tem_camera import HRTEMTransferDialog
        dialog = HRTEMTransferDialog(self.projection[0], self)
        dialog.exec()
        dialog.deleteLater()

    def _tem_camera(self):
        if not self.tem_camera.isEnabled():
            return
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

    def _ronchigram(self):
        if not self.ronchi.isEnabled() or not self.trial_directory:
            return
        from temsim.gui.fem_ronchigram import RonchigramDialog
        dialog = RonchigramDialog(self.total_field_manifest, self.trial_directory, self.result, self,
                                  allow_exposure=False)
        dialog.exec()
        dialog.deleteLater()

    def _si110(self):
        if not self.si110.isEnabled():
            return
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
        plan = (self.result or {}).get("illumination", {})
        if plan.get("mode") != mode:
            saved = self._illumination_settings.get((self.total_field_manifest, mode))
            plan = saved[0] if saved else {}
        dialog.select_normal_trial(plan)
        if dialog.exec():
            self.live_reset.emit()
            self._run_illumination(mode, dialog.arguments())

    def _run_illumination(self, mode, options):
        root = application_cache_root("fem_illumination") / uuid4().hex
        self._trial = root / mode, mode, options
        self._rebuild_log = ""
        self._set_job_controls(False)
        # Keep the private cache with this FEM page only. Its folder is never
        # an optical option, a working point, or part of an exported replay.
        cache = []
        if ("--split-return" in options or "--tem-b" in options) and "--gun-cache" not in options:
            from PySide6.QtCore import QTemporaryDir
            if not hasattr(self, "_gun_session"):
                self._gun_session = QTemporaryDir()
                self.destroyed.connect(self._gun_session.remove)
            if self._gun_session.isValid():
                cache = ["--gun-cache-dir", self._gun_session.path()]
        self._set_status("Checking the FEM source and tracing the selected illumination…")
        script = bundled_root() / "tools/nanoprobe_total_field/illumination.py"
        self.process.start(sys.executable, ["-u", str(script), str(root), "--profile",
                                            str(self.total_field_manifest), *options, *cache])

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
            currents = plan.get("condenser_overrides_A")
            eligible = normal_default.matches_adjusted_tem_b if currents else normal_default.matches_tem_b
            if (mode != "micro_probe" or plan.get("tem_b") is not True
                    or plan != load_profile(directory / "proposal.json")
                    or not eligible(report, self.profile)
                    or options != tem_b_options(plan["count"], plan["seed"], currents)):
                raise ValueError("TEM illumination does not match the requested B Microprobe launch")
            if currents:
                from temsim.fem.projector import trial_trace
                verified, _ = trial_trace(directory, self.profile)
                if measured_cone(report.get("incident_cone")) != verified["incident_cone"]:
                    raise ValueError("Microprobe angular spread differs from the measured landings")
                report["incident_cone"] = verified["incident_cone"]
        elif plan.get("tem_b"):
            raise ValueError("Unexpected parallel TEM illumination for this trial")
        if dual and not default:
            from temsim.fem.illumination import read_lenses, set_lenses
            normal_default.check_dual_gap(plan)
            overrides = dict(options[i+1].split("=") for i, flag in enumerate(options) if flag == "--current")
            from temsim.physics import mg_emission
            regulated = "--mg-feg" in options
            sampling = report.get("source_sampling", {})
            if regulated:
                if sampling != mg_emission.sampling(plan["count"], plan["seed"]):
                    raise ValueError("The regulated Cold FEG launch changed")
                drives = normal_default.mg_relay(self.profile)["current_A"]
            else:
                if isinstance(sampling, dict) and sampling.get("method") == mg_emission.METHOD:
                    raise ValueError("Unexpected regulated Cold FEG launch")
                drives = normal_default.dual_gap_drives(self.profile)
            expected = set_lenses(drives, {name: float(value) for name, value in overrides.items()})
            trim = dict(options[i+1].split("=") for i, flag in enumerate(options) if flag == "--probe-current")
            if not trim.keys() <= normal_default.PROBE_TRIMS.keys():
                raise ValueError("Unknown Normal B probe winding")
            expected.update({name: float(value) for name, value in trim.items()})
            if regulated and expected == drives:
                normal_default.verify(directory, self.profile, dual_gap=True, emitted=plan["count"],
                                      seed=plan["seed"], mg_feg=True)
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
                family = "Manual TEM" if plan.get("condenser_overrides_A") else "Parallel TEM"
                design += f" · {family} · C3 {drives['C3']:+.8g} A · Mini {drives['Mini']:+.8g} A"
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
        if dual or tem_b:
            self._illumination_settings[(self.total_field_manifest, mode)] = plan, tuple(options)
        if dual or tem_b or "--tecnai" in options or self.working_point.currentData() == TEM_B:
            # Apply mode can change the cartridge independently of the reference
            # combo. Reflect only a completed trial, without launching it twice.
            with QSignalBlocker(self.working_point):
                if dual:
                    self.working_point.setItemText(0, _normal_b_label(options))
                    self.working_point.setCurrentIndex(0)
                elif tem_b:
                    index = self.working_point.findData(TEM_B)
                    label = (f"{DUAL_GAP_LABEL} · Microprobe · Manual" if plan.get("condenser_overrides_A")
                             else TEM_B_LABEL)
                    self.working_point.setItemText(index, label)
                    self.working_point.setCurrentIndex(index)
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
        self.live_reset.emit()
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
                    # A retry must use the requested currents, even after a failed mode switch.
                    self._trial_options = trial[1:]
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
        self.live_reset.emit()
        self.scan_panel.cancel()
        self.column_observation.cancel()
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
        self.live_reset.emit()
        self._cancel_load()
        self._close_probe()
        self.scan_panel.cancel()
        self.column_observation.reset()
        self.projector.reset()
        # Keep the method's last applied options across editor visits, never its trajectories.
        if self._trial_options is not None:
            self._resume_illumination = self._trial_options
        self._rebuild_destination = None
        self._trial = None
        return True
