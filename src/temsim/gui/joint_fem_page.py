"""Interactive Ray Diagram for a fixed-excitation material-field FEM working point."""

import json
import sys
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QProcess, QRunnable, Qt, QThreadPool, Signal, Slot, QUrl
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
from temsim.gui.projection_angle_controls import ProjectionAngleControls
from temsim.gui.transverse_projection import project_transverse_values, projection_axis_name
from temsim.fem.profiles import (CURRENT_FIELD_STATUS, TIP_PAIR_SCHEMA, default_c1_fem_profile, default_fem_profile, input_file,
                              load_profile, validate_active_fem_profile, validate_gun_handoff)
from temsim.paths import bundled_root


def _probe_summary(result, shared_gap=False):
    """Keep static geometric diagnostics distinct from calibration and wave resolution."""
    metrics = result.get("geometric_probe")
    if not metrics:
        return "Archived trace. Retrace for current interpolation and sampling diagnostics."
    if not metrics["sample"]:
        return "No particles reached the specimen."
    lines = [
        f"Specimen geometry   RMS radius {metrics['rms_radius_nm']:.4g} nm   "
        f"D95 {metrics['d95_nm']:.4g} nm   α95 {metrics['alpha95_mrad']:.4g} mrad   "
        f"Effective rays {metrics['effective_rays']:.2f} of {metrics['sample']:,}   "
        "Sampling convergence unverified."
    ]
    focus = metrics.get("linear_focus")
    if focus:
        lines.append(f"Tangent estimates from specimen (+ downstream)   "
                     f"RMS minimum {focus['rms_offset_nm']:+.4g} nm   "
                     f"D95 minimum {focus['d95_offset_nm']:+.4g} nm")
    report = result.get("relative_crossovers", {})
    diagnostics = report.get("relay_diagnostics", {}).get("positions", {})
    offsets = diagnostics.get("downstream_output", {}).get("waist_offset_mm", [])
    notes = []
    if len(offsets) == 1:
        notes.append(f"Output waist relative to virtual DP12 {offsets[0]:+.2f} mm.")
    if shared_gap:
        notes.append("C1 and C2 share a magnetic gap. Independent zoom is unverified.")
    if notes:
        lines.append("  ".join(notes))
    return "\n".join(lines)


class _LoadSignals(QObject):
    profile_ready = Signal(object, object)
    finished = Signal(object, object, str)


class _TraceLoad(QRunnable):
    """Read the selected working point and its numerical particle tracks off-thread."""

    def __init__(self, manifest, output=None):
        super().__init__()
        self.manifest, self.output = manifest, output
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

    _RAY_GROUPS = (
        ("Intercepted in gun", "#94a3b8"),
        ("Intercepted by C2 exit", "#fb923c"),
        ("Intercepted after C2", "#facc15"),
        ("Reached specimen", "#60a5fa"),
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
        self._rebuild_log = ""
        self.process.readyReadStandardOutput.connect(self._read_rebuild_output)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        controls.addWidget(QLabel("FEM working point"))
        self.working_point = QComboBox()
        self.working_point.setAccessibleName("Joint FEM working point")
        self.working_point.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.working_point.setMinimumContentsLength(12)
        self.working_point.addItem("Nanoprobe Normal", None)
        c1_control = default_c1_fem_profile()
        if c1_control.is_file():
            self.working_point.addItem("Nanoprobe Normal  |  C1 aperture control", str(c1_control))
        for saved in sorted(application_cache_root("fem_rebuilds").glob("*/working-point.json")):
            self.working_point.addItem(f"Rebuilt fields  |  {saved.parent.name}", str(saved))
        controls.addWidget(self.working_point, 1)
        self.retrace = QPushButton("Trace particles")
        self.retrace.clicked.connect(self._replay)
        controls.addWidget(self.retrace)
        tools_row = QHBoxLayout()
        layout.addLayout(tools_row)
        self.open_folder = QPushButton("Open result folder")
        self.open_folder.setEnabled(False)
        self.open_folder.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))
        )
        tools_row.addWidget(self.open_folder)
        self.edit_geometry = QPushButton("Model Inspector…")
        self.edit_geometry.setToolTip("Edit instrument geometry, assign magnetic materials and open their B–H sources.")
        self.edit_geometry.clicked.connect(self._edit_geometry)
        tools_row.addWidget(self.edit_geometry)
        self.rebuild = QPushButton("Rebuild fields…")
        self.rebuild.clicked.connect(self._rebuild)
        tools_row.addWidget(self.rebuild)
        self.view_probe = QPushButton("Diffraction probe…")
        self.view_probe.setToolTip("Inspect a saved specimen probe and diffraction pattern for this FEM reference.")
        self.view_probe.clicked.connect(self._view_probe)
        tools_row.addWidget(self.view_probe)
        tools_row.addStretch()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.probe_details = QLabel()
        self.probe_details.setWordWrap(True)
        self.probe_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.probe_details)
        view_controls = QHBoxLayout()
        self.projection_controls = ProjectionAngleControls()
        view_controls.addWidget(self.projection_controls)
        self.fit = QPushButton("Fit rays")
        view_controls.addWidget(self.fit)
        view_controls.addStretch()
        layout.addLayout(view_controls)
        self.plot = pg.PlotWidget(background="#050816")
        self.plot.setObjectName("femRayPlot")
        self.plot.setLabel("bottom", "Axial distance from emitting tip", units="mm")
        self.plot.setLabel("left", "X", units="mm")
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.addLegend(offset=(8, -8))
        self._curves = {}
        layout.addWidget(self.plot, 1)
        self.projection_controls.angle_changed.connect(self._project_rays)
        self.fit.clicked.connect(self._fit_rays)
        self.working_point.currentIndexChanged.connect(self.start)
        self._clear_rays()
        self._set_job_controls(True)

    def _set_status(self, text):
        self.status.setText(text)
        self.status_changed.emit(text)

    def _clear_rays(self):
        self._close_probe()
        self.result = self.ray_paths = None
        self.probe_details.clear()
        self.plot.clear()
        self._curves.clear()
        self.fit.setEnabled(False)
        self.projection_controls.setEnabled(False)

    def _project_rays(self, angle):
        self.plot.setLabel("left", projection_axis_name(angle), units="mm")
        if self.ray_paths is None:
            return
        paths = self.ray_paths
        for group, curve in self._curves.items():
            xy = paths.xy_mm[paths.groups == group]
            projected = project_transverse_values(xy[:, :, 0], xy[:, :, 1], angle)
            # A NaN per row breaks the line between different source particles.
            y = np.pad(projected, ((0, 0), (0, 1)), constant_values=np.nan).ravel()
            z = np.tile(np.append(paths.z_mm, np.nan), len(xy))
            curve.setData(z, y, connect="finite")

    def _fit_rays(self):
        if self._curves:
            self.plot.getViewBox().autoRange(items=list(self._curves.values()), padding=0.03)

    def _draw_rays(self):
        self._curves = {}
        for group, (label, colour) in enumerate(self._RAY_GROUPS):
            if np.any(self.ray_paths.groups == group):
                self._curves[group] = self.plot.plot(pen=pg.mkPen(colour, width=1), name=label)
        self._project_rays(self.projection_controls.angle_deg)
        markers = [(self.result["gun_exit_z_mm"], "Gun exit")]
        labels = {"C2_exit": "C2 exit", "C3_mid": "C3", "ADL_mid": "ADL", "HP2_mid": "HP2"}
        for key, plane in self.result.get("planes", {}).items():
            if key in labels:
                markers.append((plane[0], labels[key]))
        markers.append((self.result["sample_z_mm"], "Specimen"))
        for index, (z, label) in enumerate(markers):
            marker = pg.InfiniteLine(pos=z, angle=90, movable=False, label=label,
                                     pen=pg.mkPen("#64748b", style=Qt.PenStyle.DotLine),
                                     labelOpts={"position": .96 if index % 2 == 0 else .89,
                                                "color": "#cbd5e1", "anchors": [(1, 1), (1, 1)]})
            self.plot.addItem(marker, ignoreBounds=True)
        self.fit.setEnabled(True)
        self.projection_controls.setEnabled(True)
        self._fit_rays()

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
        self._outdated_profiles.add(self.total_field_manifest)
        self.retrace.setEnabled(False)
        self._set_status("Instrument geometry saved. Displayed trajectories use the previous FEM solution. Rebuild the fields for the edited instrument.")

    def _rebuild(self):
        from datetime import datetime
        from temsim.gui.fem_excitation_dialog import FEMExcitationDialog
        if self.profile is None or self.process.state() != QProcess.NotRunning:
            return
        try:
            dialog = FEMExcitationDialog(self.profile, self, profile_path=self.total_field_manifest)
            if not dialog.exec():
                return
            root = application_cache_root("fem_rebuilds")
            root.mkdir(parents=True, exist_ok=True)
            key = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
            destination = root / key
            settings_file = root / (key + "-settings.json")
            settings_file.write_text(json.dumps(dialog.settings, indent=2, allow_nan=False), encoding="utf-8")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self._set_status(f"Unable to prepare field inputs: {exc}")
            return
        self._rebuild_destination = destination
        self._rebuild_log = ""
        self._set_job_controls(False)
        self._set_status("Solving the installed instrument fields, then tracing the paired source…")
        self.process.start(sys.executable, [str(bundled_root() / "tools/nanoprobe_total_field/rebuild.py"),
                           str(destination), "--profile", str(self.total_field_manifest), "--settings", str(settings_file)])

    def _read_rebuild_output(self):
        if self._rebuild_destination is not None:
            chunk = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
            self._rebuild_log = (self._rebuild_log + chunk)[-4000:]
            lines = self._rebuild_log.rstrip().splitlines()
            if lines:
                self._set_status(f"Rebuilding FEM fields · {lines[-1][-400:]}")

    def _set_job_controls(self, enabled):
        ready = enabled and self.profile is not None
        self.retrace.setEnabled(ready and self.result is not None
                                and self.total_field_manifest not in self._outdated_profiles)
        self.view_probe.setEnabled(self.retrace.isEnabled())
        self.rebuild.setEnabled(ready)
        self.edit_geometry.setEnabled(ready)
        self.working_point.setEnabled(enabled)

    def start(self):
        if self.process.state() != QProcess.NotRunning:
            return
        self._active = True
        self._cancel_load()
        self._clear_rays()
        self.open_folder.setEnabled(False)
        self.output = None
        selected = self.working_point.currentData()
        self.total_field_manifest = default_fem_profile() if selected is None else Path(selected)
        self.profile_changed.emit(self.total_field_manifest)
        self.profile = None
        self.status.setToolTip("")
        self.retrace.setText("Retrace particles")
        self._set_job_controls(True)
        if not self.total_field_manifest.is_file():
            self._set_status(CURRENT_FIELD_STATUS if selected is None else "Saved FEM working point unavailable.")
            return
        self._load_trace(self._replays.get(self.total_field_manifest))

    def _cancel_load(self):
        if self._load_token is not None:
            self._load_token.set()
            self._load_token = None

    def _load_trace(self, output=None):
        self._cancel_load()
        job = _TraceLoad(self.total_field_manifest, output)
        self._load_token = job.cancelled
        job.signals.profile_ready.connect(self._profile_ready, Qt.QueuedConnection)
        job.signals.finished.connect(self._trace_loaded, Qt.QueuedConnection)
        self.retrace.setEnabled(False)
        self.view_probe.setEnabled(False)
        self.rebuild.setEnabled(False)
        self.edit_geometry.setEnabled(False)
        self._set_status("Loading FEM particle trajectories for the selected working point…")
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
            message = f"Unable to display FEM trajectories: {error}"
            if self.ray_paths is not None:
                message += " (Showing the previous completed trace.)"
            self._set_status(message)
            return
        try:
            output, result, tracks, is_replay, probe_details = payload
            self._clear_rays()
            self.result, self.ray_paths = result, tracks
            self._draw_rays()
            self.probe_details.setText(probe_details)
            self.output = output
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
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            self._clear_rays()
            self._set_status(f"Unable to display FEM trajectories: {exc}")

    def _replay(self):
        if not self.retrace.isEnabled() or self.process.state() != QProcess.NotRunning:
            return
        self._run_destination = application_cache_root("joint_fem_runs") / uuid4().hex
        self._set_job_controls(False)
        self._set_status(f"Retracing {self.profile['source_count']:,} particles in the selected FEM fields…")
        script = bundled_root() / "tools/nanoprobe_total_field/replay.py"
        self.process.start(sys.executable, [str(script), str(self._run_destination), "--profile", str(self.total_field_manifest)])

    def _finished(self, code, exit_status):
        if not self._active:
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
        if self.process.state() == QProcess.NotRunning:
            return
        self._active = False
        stopped = self._stop_process()
        self._active = True
        if stopped:
            self._rebuild_destination = None
            self._set_job_controls(True)
            self._set_status("FEM calculation cancelled. The selected working point is ready.")

    def shutdown(self):
        self._close_probe()
        self._active = False
        self._cancel_load()
        if not self._stop_process():
            self._active = True
            return False
        self._rebuild_destination = None
        return True
