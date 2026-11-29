"""Desktop presentation of the solved, fixed-excitation joint FEM instrument."""

import json
import sys
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QProcess, Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from temsim.branding import application_cache_root
from temsim.gui.simulation_menu import OPTICS_LABELS
from temsim.joint_fem import CURRENT_FIELD_STATUS, TIP_PAIR_SCHEMA, current_total_profile, input_file, load_profile, validate_gun_handoff
from temsim.paths import OPERATING_MODE_CONFIG_ROOT, project_root


class FigureView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))

    def load(self, path):
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            raise ValueError(f"Could not read {path.name}")
        self.scene().clear()
        self.scene().addPixmap(pixmap).setTransformationMode(Qt.SmoothTransformation)
        self.scene().setSceneRect(self.scene().itemsBoundingRect())
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)


class JointFEMPage(QWidget):
    open_editor = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.geometry_editor = None
        self._rebuild_destination = None
        self._rebuild_log = ""
        self.process.readyReadStandardOutput.connect(self._read_rebuild_output)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.mode_selector = QComboBox()
        self.mode_selector.setAccessibleName("Calculation mode")
        for key, label in OPTICS_LABELS.items():
            self.mode_selector.addItem(label, key)
        self.mode_selector.activated.connect(self._choose_model)
        controls.addWidget(self.mode_selector)
        self.working_point = QComboBox()
        self.working_point.setAccessibleName("Joint FEM working point")
        self.working_point.addItem("Nanoprobe Normal  |  Current total-field FEM", None)
        c1_control = OPERATING_MODE_CONFIG_ROOT / "c1_aperture_control/working-point.json"
        if c1_control.is_file():
            self.working_point.addItem("Nanoprobe Normal  |  C1 aperture control", str(c1_control))
        for saved in sorted(application_cache_root("fem_rebuilds").glob("*/working-point.json")):
            self.working_point.addItem(f"Rebuilt fields  |  {saved.parent.name}", str(saved))
        controls.addWidget(self.working_point)
        controls.addStretch()
        self.retrace = QPushButton("Trace particles")
        self.retrace.clicked.connect(self._replay)
        controls.addWidget(self.retrace)
        self.open_folder = QPushButton("Open result folder")
        self.open_folder.setEnabled(False)
        self.open_folder.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))
        )
        controls.addWidget(self.open_folder)
        self.edit_geometry = QPushButton("Model Inspector…")
        self.edit_geometry.setToolTip("Edit instrument geometry, assign magnetic materials and open their B–H sources.")
        self.edit_geometry.clicked.connect(self._edit_geometry)
        controls.addWidget(self.edit_geometry)
        self.rebuild = QPushButton("Rebuild fields…")
        self.rebuild.clicked.connect(self._rebuild)
        controls.addWidget(self.rebuild)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        tabs = QTabWidget()
        self.result_tabs = tabs
        layout.addWidget(tabs, 1)
        self.column = FigureView()
        self.condenser = FigureView()
        self.sample = FigureView()
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        tabs.addTab(self.column, "Column trajectories")
        tabs.addTab(self.condenser, "C2 to HP2 centroid")
        tabs.addTab(self.sample, "Specimen landings")
        tabs.addTab(self.details, "Field and excitation")
        self.working_point.currentIndexChanged.connect(self.start)

    def _choose_model(self, index):
        key = self.mode_selector.itemData(index)
        self.mode_selector.setCurrentIndex(0)
        if key in {"thin", "coil"}:
            self.open_editor.emit(key)

    def _edit_geometry(self):
        from temsim.gui.fem_geometry_editor import FEMGeometryEditor
        if self.geometry_editor is not None:
            self.geometry_editor.raise_()
            self.geometry_editor.activateWindow()
            return
        try:
            editor = FEMGeometryEditor(self.profile, self)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.status.setText(f"Unable to open instrument geometry: {exc}")
            return
        self.geometry_editor = editor
        editor.setWindowModality(Qt.WindowModal)
        editor.setAttribute(Qt.WA_DeleteOnClose)
        editor.geometry_saved.connect(self._geometry_saved)
        editor.finished.connect(lambda _: setattr(self, "geometry_editor", None))
        editor.show()

    def _geometry_saved(self):
        self.retrace.setEnabled(False)
        self.status.setText("Instrument geometry saved. Displayed trajectories use the previous FEM solution. Rebuild the fields for the edited instrument.")

    def _rebuild(self):
        from datetime import datetime
        from temsim.gui.fem_excitation_dialog import FEMExcitationDialog
        if self.profile is None or self.process.state() != QProcess.NotRunning:
            return
        try:
            dialog = FEMExcitationDialog(self.profile, self)
            if not dialog.exec():
                return
            root = application_cache_root("fem_rebuilds")
            root.mkdir(parents=True, exist_ok=True)
            key = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
            destination = root / key
            settings_file = root / (key + "-settings.json")
            settings_file.write_text(json.dumps(dialog.settings, indent=2, allow_nan=False), encoding="utf-8")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.status.setText(f"Unable to prepare field inputs: {exc}")
            return
        self._rebuild_destination = destination
        self._rebuild_log = ""
        self._set_job_controls(False)
        self.status.setText("Solving the installed instrument fields, then tracing the paired source…")
        self.process.start(sys.executable, [str(project_root() / "tools/nanoprobe_total_field/rebuild.py"),
                           str(destination), "--profile", str(self.total_field_manifest), "--settings", str(settings_file)])

    def _read_rebuild_output(self):
        if self._rebuild_destination is not None:
            chunk = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
            self._rebuild_log = (self._rebuild_log + chunk)[-4000:]
            lines = self._rebuild_log.rstrip().splitlines()
            if lines:
                self.status.setText(f"Rebuilding FEM fields · {lines[-1][-400:]}")

    def _set_job_controls(self, enabled):
        for widget in (self.retrace, self.rebuild, self.mode_selector, self.edit_geometry, self.working_point):
            widget.setEnabled(enabled)

    def start(self):
        if self.process.state() != QProcess.NotRunning:
            return
        self.output = application_cache_root("joint_fem_runs") / uuid4().hex
        self.open_folder.setEnabled(False)
        self.column.scene().clear()
        self.condenser.scene().clear()
        self.sample.scene().clear()
        self.details.clear()
        selected = self.working_point.currentData()
        manifest = current_total_profile() if selected is None else Path(selected)
        self.profile = None
        self.rebuild.setEnabled(False)
        self.retrace.setEnabled(False)
        try:
            if selected is None and not manifest.is_file():
                self.retrace.setText("Current field unavailable")
                self.status.setText(CURRENT_FIELD_STATUS)
                return
            self.profile = load_profile(manifest)
            if self.profile.get("format") != "nanoprobe-total-field-v1":
                raise ValueError("The current working point requires a total-field FEM solution.")
        except (ValueError, KeyError, OSError) as exc:
            self.status.setText(f"Unable to load working point: {exc}")
            return
        self.total_field_manifest = manifest
        self.rebuild.setEnabled(True)
        try:
            validate_gun_handoff(self.profile)
            for key in self.profile["assets"]:
                input_file(self.profile, key)
            self.output = input_file(self.profile, "result").parent
            self._show_total_field()
        except (ValueError, KeyError, OSError) as exc:
            self.status.setText(f"Unable to open the saved total-field trace: {exc}")

    def _replay(self):
        self.output = application_cache_root("joint_fem_runs") / uuid4().hex
        self.open_folder.setEnabled(False)
        self._set_job_controls(False)
        self.status.setText("Tracing 50,000 equal-current diametric pairs from the tip in the saved total fields…")
        script = project_root() / "tools/nanoprobe_total_field/replay.py"
        self.process.start(sys.executable, [str(script), str(self.output), "--profile", str(self.total_field_manifest)])

    def _show_total_field(self):
        case = self.profile["case"]
        result = load_profile(self.output / f"{case}-result.json")
        if (result["field_sha256"] != self.profile["solution_sha256"]
                or result["electrode_request_sha256"] != self.profile["electrode_request_sha256"]
                or result["emitted"] != self.profile["source_count"]):
            raise ValueError("The trace and field identities differ.")
        if "source_sampling" in result:
            if (result["source_sampling"] != TIP_PAIR_SCHEMA
                    or len(result["source_phase_current_sha256"]) != 64
                    or result["seed_archive_sha256"] != self.profile["assets"]["original_source"]["sha256"]):
                raise ValueError("The paired trace and archived tip seeds differ.")
            source_label = "Diametric equal-current pairs"
        else:
            source_label = "Saved original emission"
        self.column.load(self.output / f"{case}-full-column.png")
        self.condenser.load(self.output / f"{case}-centroid.png")
        self.sample.load(self.output / f"{case}-specimen.png")
        self.result_tabs.setTabText(1,"C2 to HP2 centroid")
        # Older verified archives contain a pass/fail flag for post-C2 halo
        # current. Present their measured values without modifying the archive.
        if "post_c2_acceptance" in result:
            old = result.pop("post_c2_acceptance")
            result.setdefault("post_c2_excursions", {k: v for k, v in old.items()
                if k not in ("max_outside_fraction", "passed", "status", "criterion")})
        self.details.setPlainText(json.dumps({"working_point":self.profile,"trace":result},indent=2))
        labels = [source_label, f"{result['emitted']:,} emitted",
                  f"{result['C2_transmitted']:,} through C2", f"{result['sample']:,} at specimen",
                  f"{result['sample_nA']:.4g} nA"]
        if "cells" in self.profile and "finite_element_order" in self.profile:
            labels.append(f"{self.profile['cells']:,} tetrahedra (P{self.profile['finite_element_order']})")
        for key, label in (("c1_aperture_um", "C1"), ("c2_aperture_um", "C2"), ("c3_aperture_um", "C3")):
            if key in self.profile:
                labels.append(f"{label} opening {self.profile[key]:g} µm")
        halo = result.get("post_c2_excursions")
        if halo and halo["outside_fraction"] is not None:
            labels.append(f"{halo['outside_fraction']:.2%} of C2 current exceeded r = {halo['radius_um']:g} µm")
        crossovers = result.get("relative_crossovers")
        labels.append(f"Relative crossover positions: {crossovers['status']}"
                      if crossovers else "Relative crossover positions: not evaluated in this trace")
        self.status.setText("  ·  ".join(labels) + ".  " + self.profile["qualification"])
        self.retrace.setText("Retrace 100,000 paired particles")
        self.retrace.setEnabled(True)
        self.open_folder.setEnabled(True)

    def _finished(self, code, exit_status):
        self._set_job_controls(True)
        if self._rebuild_destination is not None:
            self._read_rebuild_output()
            manifest = self._rebuild_destination / "working-point.json"
            self._rebuild_destination = None
            if code or exit_status != QProcess.NormalExit or not manifest.is_file():
                self.retrace.setEnabled(False)
                self.status.setText(f"Field rebuild failed. {self._rebuild_log[-1400:]}")
                return
            self.working_point.addItem(f"Rebuilt fields  |  {manifest.parent.name}", str(manifest))
            self.working_point.setCurrentIndex(self.working_point.count() - 1)
            return
        if code or exit_status != QProcess.NormalExit:
            message = bytes(self.process.readAllStandardOutput()).decode(
                errors="replace"
            )
            self.status.setText(f"Trace failed. {message[-1500:]}")
            return
        try:
            self._show_total_field()
        except (OSError, KeyError, ValueError) as exc:
            self.status.setText(f"Unable to present this trace: {exc}")

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._set_job_controls(True)
            self._rebuild_destination = None
            self.status.setText(
                f"Could not start particle transport: {self.process.errorString()}"
            )

    def shutdown(self):
        if self.process.state() != QProcess.NotRunning:
            if self._rebuild_destination is not None and self.process.processId():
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
