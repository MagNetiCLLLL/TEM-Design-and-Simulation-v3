"""Gun emission controls for tracing one electron in the displayed FEM fields."""

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PySide6.QtCore import QProcess, Signal
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
    QPushButton, QVBoxLayout, QWidget,
)

from temsim.gui.compact_status_label import CompactStatusLabel
from temsim.gui.input_policy import WheelSafeDoubleSpinBox
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile


@dataclass(frozen=True)
class SingleElectronTrace:
    x_mm: np.ndarray
    y_mm: np.ndarray
    z_mm: np.ndarray
    metadata: dict
    launch: dict

    @property
    def outcome_text(self):
        if self.metadata["outcome"] == "reached_specimen":
            return "Reached the specimen upper surface"
        return f"Intercepted by {self.metadata['component'].replace('_', ' ')}"

    @property
    def summary(self):
        energy = self.metadata["final_energy_ev"]
        return f"{self.outcome_text} at Z = {self.z_mm[-1]:.7g} mm  ·  Final kinetic energy {energy:.7g} eV"

    @classmethod
    def read(cls, path, launch, profile, *, proposal=None):
        with np.load(path, allow_pickle=False) as data:
            x, y, z = (data[key] for key in ("x_mm", "y_mm", "z_mm"))
            info = json.loads(str(data["metadata_json"].item()))
        if (z.ndim != 1 or not len(z) or x.shape != z.shape or y.shape != z.shape
                or not all(np.isfinite(axis).all() for axis in (x, y, z))):
            raise ValueError("Invalid single-electron trajectory coordinates")
        if info["emission"] != launch or info["initial_energy_ev"] != launch["energy_ev"]:
            raise ValueError("The trajectory belongs to different gun emission settings")
        plan = load_profile(proposal) if proposal is not None else None
        expected_field = profile["solution_sha256"] if plan is None else plan["field_sha256"]
        if (info["working_point"] != profile["case"]
                or info["field_sha256"] != expected_field
                or (plan is not None and info.get("foil_diameter_um") != plan["foil_diameter_um"])
                or info["electrode_request_sha256"] != profile["electrode_request_sha256"]):
            raise ValueError("The trajectory belongs to different FEM fields")
        if info["outcome"] not in {"intercepted", "reached_specimen"} or not info["component"]:
            raise ValueError("Unrecognised single-electron endpoint")
        if not math.isfinite(info["final_energy_ev"]) or info["final_energy_ev"] < 0:
            raise ValueError("Invalid final kinetic energy")
        return cls(x, y, z, info, launch)


class SingleElectronPanel(QWidget):
    result_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("singleElectronEmissionPanel")
        self.result = None
        self._profile_path = None
        self._working_profile = None
        self._work = None
        self._cancelled = False
        self._closed = False
        self._launch = {}
        self._symmetry = False
        self._proposal = None
        self._log = ""
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_log)
        self.process.errorOccurred.connect(self._process_error)
        self.process.finished.connect(self._finished)
        self.process.started.connect(self._started)
        self.inputs = {}
        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        position_tip = ("Transverse offset from the gun axis on the emitting tip. The reference cathode's "
                        "emitting radius is 98.48 nm. Z follows its surface.")
        self._add_input(controls, 0, 0, "x_nm", "Tip X", " nm", -100, 100, 0, 3, 1, position_tip)
        self._add_input(controls, 0, 1, "y_nm", "Tip Y", " nm", -100, 100, 0, 3, 1, position_tip)
        self._add_input(controls, 2, 0, "energy_ev", "Kinetic energy", " eV", .001, 1000, .3, 3, .1,
                        "Kinetic energy at emission, before acceleration by the gun.")
        self._add_input(controls, 1, 0, "polar_deg", "Polar angle", "°", 0, 89.999, 0, 3, 1,
                        "Angle from the outward surface normal at the chosen emission point.")
        self._add_input(controls, 1, 1, "azimuth_deg", "Azimuth", "°", 0, 360, 0, 3, 1,
                        "Measured in the local tangent plane from projected +X toward normal × X.")
        self.emit_button = QPushButton("Emit one electron")
        self.emit_button.setObjectName("emitOneElectron")
        self.emit_button.setProperty("calculationAction", True)
        self.symmetry_button = QPushButton("Check symmetric pairs")
        self.symmetry_button.setToolTip("Audit the reference field and trace an axial electron plus eight opposite pairs.")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        actions = QHBoxLayout()
        actions.addWidget(self.emit_button)
        actions.addWidget(self.symmetry_button)
        actions.addWidget(self.cancel_button)
        controls.addLayout(actions, 2, 2, 1, 2)
        self.status = CompactStatusLabel("Choose an emission point and direction on the gun tip.")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        self.emit_button.clicked.connect(lambda: self.emit_electron())
        self.symmetry_button.clicked.connect(lambda: self.emit_electron(symmetry=True))
        self.cancel_button.clicked.connect(self.cancel)

    def _add_input(self, grid, row, column, key, label, units, low, high, default, decimals, step, tip):
        control = WheelSafeDoubleSpinBox()
        control.setAccessibleName(label)
        control.setObjectName(f"singleElectron_{key}")
        control.setDecimals(decimals)
        control.setRange(low, high)
        control.setSuffix(units)
        control.setSingleStep(step)
        control.setValue(default)
        control.setKeyboardTracking(False)
        control.setToolTip(tip)
        control.valueChanged.connect(self._parameters_changed)
        caption = QLabel(label)
        caption.setBuddy(control)
        caption.setToolTip(tip)
        grid.addWidget(caption, row, column * 2)
        grid.addWidget(control, row, column * 2 + 1)
        self.inputs[key] = control

    def _parameters_changed(self):
        if self.result is not None:
            self.result = None
            self.result_changed.emit(None)
        if self._work is not None:
            self.cancel()
        else:
            self.status.setText("Emission parameters changed. Emit one electron to trace this launch.")

    def _set_running(self, running):
        self.emit_button.setEnabled(not running and not self._closed)
        self.symmetry_button.setEnabled(not running and not self._closed)
        self.cancel_button.setEnabled(running and not self._cancelled)
        for control in self.inputs.values():
            control.setEnabled(not running and not self._closed)

    def set_fem_profile(self, path):
        if self._profile_path != path:
            self._profile_path = path
            self.cancel()
            if self.result is not None:
                self.result = None
                self.result_changed.emit(None)
            self.status.setText("Emit an electron in the selected FEM working point.")

    def set_illumination_trial(self, proposal):
        if self._proposal != proposal:
            self.cancel()
            if self.result is not None:
                self.result = None
                self.result_changed.emit(None)
            self._proposal = proposal
            self.status.setText("Emit one electron with the displayed illumination field and aperture."
                                if proposal else "Emit one electron in the FEM reference.")
            self.emit_button.setToolTip("Trace one electron with the displayed illumination field and aperture."
                                        if proposal else "Trace one electron in the FEM reference.")
            self.symmetry_button.setText("Check trial pairs" if proposal else "Check symmetric pairs")
            self.symmetry_button.setToolTip("Trace eight opposite launch pairs in the last illumination trial."
                                            if proposal else "Trace eight opposite launch pairs in the FEM reference.")

    def emit_electron(self, *, symmetry=False):
        if self._closed or self._work is not None:
            return
        self._symmetry = symmetry
        for box in self.inputs.values():
            box.interpretText()
        self._launch = {key: box.value() for key, box in self.inputs.items()}
        try:
            profile_path = self._profile_path or default_fem_profile()
            self._working_profile = load_profile(profile_path)
            validate_active_fem_profile(self._working_profile)
            self._work = TemporaryDirectory(prefix="temsim-electron-", ignore_cleanup_errors=True)
            work = Path(self._work.name)
            request = work / "launch.json"
            request.write_text(json.dumps(self._launch, allow_nan=False), encoding="utf-8")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._release_work()
            self.status.setText(f"Could not prepare the emission: {exc}")
            return
        self._log = ""
        self._cancelled = False
        self._set_running(True)
        if symmetry:
            args = ["-m", "temsim.fem.symmetry", "--profile", str(profile_path),
                    "--output", str(work / "symmetry.json")]
            if self._proposal:
                args.extend(["--proposal", str(self._proposal)])
            self.status.setText("Checking winding support, axial emission and eight opposite pairs…")
            self.process.start(sys.executable, args)
            return
        self.status.setText("Tracing one electron from the emitting tip…")
        args = ["-m", "temsim.fem.single_electron", "--request", str(request),
                "--output", str(work / "trajectory.npz"), "--profile", str(profile_path)]
        if self._proposal:
            args.extend(["--proposal", str(self._proposal)])
        self.process.start(sys.executable, args)

    def _started(self):
        if self._cancelled:
            self.process.kill()

    def _read_log(self):
        chunk = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._log = (self._log + chunk)[-4000:]

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart and self._work is not None:
            self._release_work()
            self._set_running(False)
            self.status.setText(f"Could not start the electron calculation: {self.process.errorString()}")

    def _release_work(self):
        if self._work is not None:
            self._work.cleanup()
            self._work = None

    def _show_pairs(self, report):
        if any(report[k] != self._working_profile[k] for k in ("solution_sha256", "electrode_request_sha256")):
            raise ValueError("Pair results belong to another FEM reference")
        if self._proposal and report["field_sha256"] != load_profile(self._proposal)["field_sha256"]:
            raise ValueError("The trial field changed during the check")
        dialog = QDialog(self)
        dialog.setWindowTitle("Single-electron symmetry")
        dialog.resize(740, 390)
        layout = QVBoxLayout(dialog)
        title = QLabel(report["summary"])
        title.setWordWrap(True)
        layout.addWidget(title)
        mode = report["trial_mode"] or "FEM reference"
        lines = [f"{mode}   ·   C2 {report['foil_diameter_um']:g} µm   ·   0.3 eV tip emission",
                 "Opposite pairs in the same field up to the first odd multipole.",
                 "The rotated field control covers the entire path of both electrons.", ""]
        for row in report["pairs"]:
            if "rotated_control" not in row:
                continue
            early = row["before_odd"]["max_nm"]*1000
            full = row["rotated_control"]["max_nm"]*1000
            lines.append(f"{row['launch']}°   ·   {early:.3g} pm   ·   rotated {full:.3g} pm"
                         f"   ·   {' / '.join(row['endpoints'])}")
        lines.extend(report["issues"])
        text = QPlainTextEdit("\n".join(lines))
        text.setReadOnly(True)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        dialog.finished.connect(dialog.deleteLater)
        layout.addWidget(buttons)
        dialog.open()

    def _finished(self, code, exit_status):
        if self._work is None:
            return
        self._read_log()
        trace = None
        try:
            if self._cancelled:
                message = "Emission cancelled."
            elif code or exit_status != QProcess.ExitStatus.NormalExit:
                reason = self._log.strip().splitlines()[-1] if self._log.strip() else self.process.errorString()
                message = f"Electron calculation failed: {reason}"
            elif self._symmetry:
                report = load_profile(Path(self._work.name) / "symmetry.json")
                self._show_pairs(report)
                message = report["summary"]
            else:
                trace = SingleElectronTrace.read(Path(self._work.name) / "trajectory.npz", self._launch,
                                                 self._working_profile, proposal=self._proposal)
                message = trace.summary
        except (OSError, ValueError, KeyError, TypeError) as exc:
            message = f"Could not read the electron trajectory: {exc}"
        finally:
            self._release_work()
        self._set_running(False)
        if self._closed:
            return
        if not self._symmetry and trace is None and self.result is not None:
            message += " Showing the previous completed trajectory."
        self.status.setText(message)
        if trace is not None:
            self.result = trace
            self.result_changed.emit(trace)

    def cancel(self):
        if self._work is not None:
            self._cancelled = True
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling the emission…")
            self.process.kill()

    def shutdown(self):
        self._closed = True
        self.cancel()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.waitForFinished(3000)
        stopped = self.process.state() == QProcess.ProcessState.NotRunning
        if stopped:
            self._release_work()
        self._set_running(not stopped)
        return stopped
