"""Gun emission controls for the active electron column."""

import hashlib

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PySide6.QtCore import QProcess, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
    QInputDialog, QPushButton, QVBoxLayout, QWidget,
)

from temsim.single_ray_cache import SingleRayCache
from temsim.single_ray_job import request_bytes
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
        action = {"detected": "Detected by", "missed": "Missed", "absorbed": "Absorbed by",
                  "exited": "Exited at", "intercepted": "Intercepted by"}[self.metadata["outcome"]]
        return f"{action} {self.metadata['component'].replace('_', ' ')}"

    @property
    def summary(self):
        if self.metadata.get("cache_kind") == "recorded":
            return (f"Recorded electron #{self.metadata['source_id']} · {self.outcome_text} · "
                    "display samples only · no new count · launch controls unchanged")
        if self.metadata.get("cache_kind") == "interpolated":
            return (f"Interpolated preview · {self.metadata['component']} · no count"
                    f" · validation residual {self.metadata['validation_mm'] * 1.e6:.3g} nm"
                    " · Trace exact to verify")
        energy = self.metadata["final_energy_ev"]
        status = f"{self.outcome_text} at Z = {self.z_mm[-1]:.7g} mm  ·  Final kinetic energy {energy:.7g} eV"
        if self.metadata.get("mode"):
            specimen = self.metadata.get("sample")
            sample = f"  ·  {specimen.replace('_', ' ')}" if isinstance(specimen, str) else ""
            status = f"{self.metadata['mode'].capitalize()}{sample}  ·  {status}"
        if self.metadata.get("cache_kind") == "exact":
            return "Exact replay · no new count · " + status
        reused = self.metadata.get("reused_segments")
        return status + (" · reused " + ", ".join(reused) if reused else "")

    @classmethod
    def read(cls, path, launch, profile=None, *, proposal=None, context=None, digest=None):
        with np.load(path, allow_pickle=False) as data:
            x, y, z = (data[key] for key in ("x_mm", "y_mm", "z_mm"))
            info = json.loads(str(data["metadata_json"].item()))
        if (z.ndim != 1 or not len(z) or x.shape != z.shape or y.shape != z.shape
                or not all(np.isfinite(axis).all() for axis in (x, y, z))):
            raise ValueError("Invalid single-electron trajectory coordinates")
        if info["emission"] != launch or info["initial_energy_ev"] != launch["energy_ev"]:
            raise ValueError("The trajectory belongs to different gun emission settings")
        if not math.isfinite(info["final_energy_ev"]) or info["final_energy_ev"] < 0:
            raise ValueError("Invalid final kinetic energy")
        if context is not None:
            if (not digest or info.get("request_sha256") != digest
                    or any(info.get(key) != context[key] for key in ("method", "mode", "illumination"))):
                raise ValueError("The trajectory belongs to different column settings")
            if (info["outcome"] not in {"intercepted", "detected", "absorbed", "missed", "exited"}
                    or not info["component"]):
                raise ValueError("Invalid column endpoint")
            if context["method"] == "hard_edge_lens_fem" and (
                    info["field_sha256"] != context["field_sha256"] or info["detector"] != context["receiver"]):
                raise ValueError("The FEM field or receiver changed")
            return cls(x, y, z, info, launch)
        plan = load_profile(proposal) if proposal is not None else None
        expected_field = profile["solution_sha256"] if plan is None else plan["field_sha256"]
        if (info["working_point"] != profile["case"]
                or info["field_sha256"] != expected_field
                or (plan is not None and info.get("foil_diameter_um") != plan["foil_diameter_um"])
                or info["electrode_request_sha256"] != profile["electrode_request_sha256"]):
            raise ValueError("The trajectory belongs to different FEM fields")
        if info["outcome"] not in {"intercepted", "reached_specimen"} or not info["component"]:
            raise ValueError("Unrecognised single-electron endpoint")
        return cls(x, y, z, info, launch)


class SingleElectronPanel(QWidget):
    result_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("singleElectronEmissionPanel")
        self.result = None
        self.cache = SingleRayCache()
        self._cache_key = None
        self.preview_identity = None
        self.recorded_paths = None
        self.retain_planes = False
        self._buffer = b""
        self._worker = False
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(45)
        self._debounce.timeout.connect(self._auto_emit)
        self._method = "hard_edge_lens_fem"
        self._context = None
        self._digest = None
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
        position_tip = "Transverse offset from the gun axis. Z follows the active cathode surface."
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
        self.recorded_button = QPushButton("Recorded rays…")
        self.recorded_button.setToolTip("Replay a complete path by source ID from the active population.")
        self.recorded_button.clicked.connect(self._choose_recorded)
        actions.addWidget(self.recorded_button)
        self.live = QCheckBox("Preview on edit")
        self.live.setToolTip("After an edit, replay, interpolate or trace an exact electron if required.")
        self.live.toggled.connect(lambda enabled: None if enabled else self._debounce.stop())
        self.exact_button = QPushButton("Trace exact")
        self.exact_button.setToolTip("Bypass trajectory replay and interpolation. Reuse only verified unchanged segments.")
        self.exact_button.clicked.connect(lambda: self.emit_electron(exact=True))
        actions.addWidget(self.live)
        actions.addWidget(self.emit_button)
        actions.addWidget(self.exact_button)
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

    def bind_column(self, method, context):
        changed = self._context is None or self._method != method
        self._method, self._context = method, context
        self.symmetry_button.setVisible(method == "hard_edge_lens_fem")
        if changed:
            self.invalidate()
            self.status.setText("Emit one electron through the active column to its receiver.")
            self.emit_button.setToolTip("Trace the current gun, lenses, specimen and detector.")

    def _choose_recorded(self):
        if self._closed or self._work is not None or not self.recorded_paths:
            return
        self._debounce.stop()
        try:
            key = self._key()
            records = self.recorded_paths()
            if not records:
                raise ValueError("No matched paths. Trace the current column first.")
            selected, ok = QInputDialog.getItem(self, "Recorded electron",
                "Source ID from the active population", [str(i) for i in records], 0, False)
            if not ok or self._closed:
                return
            if key != self._key() or self._work is not None:
                raise ValueError("The active column changed. Select a path again.")
            self.result = records[int(selected)]
            self.status.setText(self.result.summary)
            self.result_changed.emit(self.result)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
            self.status.setText(f"Cannot replay recorded ray · {exc}")

    def invalidate(self, *, launch_only=False):
        self._debounce.stop()
        self.cancel()
        if self.result is not None or (self.retain_planes and not launch_only):
            self.result = None
            self.retain_planes = launch_only
            self.result_changed.emit(None)
            self.status.setText("Column changed. Emit one electron to update the path.")

    def invalidate_fem(self, *_):
        if self._method == "hard_edge_lens_fem":
            self.invalidate()

    def _parameters_changed(self):
        self.invalidate(launch_only=True)
        if self._work is None:
            self.status.setText("Emission parameters changed. Emit one electron to trace this launch.")
            if self.live.isChecked() and self._context:
                self._debounce.start()

    def _auto_emit(self):
        if self.isVisible() and self.live.isChecked():
            self.emit_electron()

    def _set_running(self, running):
        self.emit_button.setEnabled(not running and not self._closed)
        self.symmetry_button.setEnabled(not running and not self._closed)
        self.exact_button.setEnabled(not running and not self._closed)
        self.recorded_button.setEnabled(not running and not self._closed)
        self.cancel_button.setEnabled(running and not self._cancelled)
        for control in self.inputs.values():
            control.setEnabled(not running and not self._closed)

    def set_fem_profile(self, path):
        if self._profile_path != path:
            self._profile_path = path
            if self._method != "hard_edge_lens_fem":
                return
            self.invalidate()
            self.status.setText("Emit an electron in the selected FEM working point.")

    def set_illumination_trial(self, proposal):
        if self._proposal != proposal:
            self._proposal = proposal
            if self._method != "hard_edge_lens_fem":
                return
            self.invalidate()
            self.status.setText("Emit one electron with the displayed illumination field and aperture."
                                if proposal else "Emit one electron in the FEM reference.")
            self.emit_button.setToolTip("Trace one electron with the displayed illumination field and aperture."
                                        if proposal else "Trace one electron in the FEM reference.")
            self.symmetry_button.setText("Check trial pairs" if proposal else "Check symmetric pairs")
            self.symmetry_button.setToolTip("Trace eight opposite launch pairs in the last illumination trial."
                                            if proposal else "Trace eight opposite launch pairs in the FEM reference.")

    def _key(self, context=None):
        if self.preview_identity is not None:
            return self.preview_identity()
        return hashlib.sha256(request_bytes(context or self._context(), {})).hexdigest()

    def _cached(self):
        record = self.cache.get(self._cache_key, self._launch)
        if record is None:
            return False
        xyz, info = record
        self.result = SingleElectronTrace(*xyz.T, info, self._launch.copy())
        self.status.setText(self.result.summary)
        self.result_changed.emit(self.result)
        return True

    def emit_electron(self, *, symmetry=False, exact=False):
        if self._closed or self._work is not None:
            return
        if symmetry and self._method != "hard_edge_lens_fem":
            return
        if not symmetry:
            self.invalidate(launch_only=True)
        if symmetry and self._worker:
            self._stop_worker()
        self._symmetry = symmetry
        for box in self.inputs.values():
            box.interpretText()
        self._debounce.stop()
        self._launch = {key: box.value() for key, box in self.inputs.items()}
        try:
            self._digest = None
            if not symmetry and self._context:
                self._cache_key = self._key()
                if not exact and self._cached():
                    return
                payload = request_bytes(self._context(), self._launch)
                self._digest = hashlib.sha256(payload).hexdigest()
            else:
                profile_path = self._profile_path or default_fem_profile()
                self._working_profile = load_profile(profile_path)
                validate_active_fem_profile(self._working_profile)
                payload = json.dumps(self._launch, allow_nan=False).encode("utf8")
            self._work = TemporaryDirectory(prefix="temsim-electron-", ignore_cleanup_errors=True)
            work = Path(self._work.name)
            request = work / "launch.json"
            request.write_bytes(payload)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self._release_work()
            self.status.setText(f"Could not prepare the emission: {exc}")
            return
        self._log = ""
        self._buffer = b""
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
        if self._digest:
            target = str(work / "trajectory.npz")
            if self._worker and self.process.state() == QProcess.ProcessState.Running:
                command = json.dumps(dict(request=str(request), output=target)) + "\n"
                if self.process.write(command.encode("ascii")) < 0:
                    self.process.kill()
            else:
                self._worker = True
                self.process.start(sys.executable, ["-m", "temsim.single_ray_job", "--request", str(request),
                                                    "--output", target, "--serve"])
            return
        args = ["-m", "temsim.fem.single_electron", "--request", str(request),
                "--output", str(work / "trajectory.npz"), "--profile", str(profile_path)]
        if self._proposal:
            args.extend(["--proposal", str(self._proposal)])
        self.process.start(sys.executable, args)

    def _started(self):
        if self._cancelled:
            self.process.kill()

    def _read_log(self):
        self._buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self._buffer:
            row, self._buffer = self._buffer.split(b"\n", 1)
            line = row.decode("utf-8", errors="replace").rstrip()
            if self._worker and line.startswith("TEM_RAY_READY "):
                if self._work is not None and not self._cancelled:
                    try:
                        reply = json.loads(line.split(" ", 1)[1])
                        ok = reply["ok"]
                        if not ok:
                            self._log = reply["error"]
                    except (ValueError, KeyError, TypeError):
                        self._log, ok = "Invalid worker response", False
                    self._complete(0 if ok else 1, QProcess.ExitStatus.NormalExit)
                continue
            self._log = (self._log + line + "\n")[-4000:]
            if not self._cancelled and self._digest and line.startswith("Single ray |"):
                self.status.setText(line)
        self._buffer = self._buffer[-8000:]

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
        self._read_log()
        self._worker = False
        if self._work is not None:
            self._complete(code, exit_status)

    def _complete(self, code, exit_status):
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
                current = self._context() if self._digest else None
                if current is not None and hashlib.sha256(request_bytes(current, self._launch)).hexdigest() != self._digest:
                    raise ValueError("Column settings changed during emission")
                trace = SingleElectronTrace.read(Path(self._work.name) / "trajectory.npz", self._launch,
                                                 self._working_profile, proposal=self._proposal,
                                                 context=current, digest=self._digest)
                if self._digest:
                    if self._cache_key != self._key(current):
                        raise ValueError("Column identity changed during emission")
                    self.cache.put(self._cache_key, self._launch,
                                   np.column_stack((trace.x_mm, trace.y_mm, trace.z_mm)), trace.metadata)
                message = trace.summary
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            message = f"Could not read the electron trajectory: {exc}"
        finally:
            self._release_work()
        self._set_running(False)
        if self._closed:
            return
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

    def _stop_worker(self):
        if self._worker and self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(1200):
                self.process.kill()
                self.process.waitForFinished(1500)
        self._worker = False

    def shutdown(self):
        self._debounce.stop()
        self._closed = True
        self.cancel()
        self._stop_worker()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.waitForFinished(3000)
        stopped = self.process.state() == QProcess.ProcessState.NotRunning
        if stopped:
            self._release_work()
        self._set_running(not stopped)
        return stopped
