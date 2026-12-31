"""Specimen-free phase transfer and optional TEM test exposures."""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStackedLayout, QVBoxLayout, QWidget,
)

from temsim.branding import application_cache_root
from temsim.fem import normal_default
from temsim.fem.projector_options import check_projector_model
from temsim.fem.tem_camera import (
    TEM_B_MAGNIFICATION, TEM_B_LENGTH_MM, TEM_B_IMAGE_APERTURE_UM, TEM_B_DIFFRACTION_APERTURE_UM,
)
from temsim.gui.illumination_controls import TEM_B, supports_tem_b, tem_b_options
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from temsim.gui.projector_controls import CameraMatch, ProjectorModelBox
from temsim.gui.projector_fields import post_field_caption
from temsim.paths import bundled_root


CAMERA_SIDE = 2048
CHIP_PITCHES_UM = (2.5, 28.)


@dataclass(frozen=True)
class _CameraSource:
    directory: Path
    digest: str
    field: str
    installed: bool
    normal: bool
    tem_b: bool


def _camera_source(trial, profile, *, require_default_launch=False):
    """Match the original landings to a Microprobe or current Normal B trial."""
    if trial is None:
        return None
    from temsim.fem.profiles import load_profile
    from temsim.fem.relay import reference
    try:
        report = load_profile(trial / "result.json")
        plan = report["illumination"]
        if require_default_launch and (report.get("emitted") != normal_default.COUNT
                                       or plan.get("count") != normal_default.COUNT
                                       or plan.get("seed") != normal_default.SEED):
            return None
        normal = (plan.get("geometry") == normal_default.DUAL_GAP
                  and normal_default.matches_relay(report, profile))
        tem_b = normal_default.matches_tem_b(report, profile)
        if plan.get("tem_b") and not tem_b:
            return None
        if ((normal or plan["mode"] == "micro_probe") and plan["reference"] == reference(profile)
                and plan["field_sha256"] == report["field_sha256"]):
            with (trial / "landings.npz").open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest == report["landings_sha256"]:
                installed = plan.get("geometry") == "installed" and not plan.get("split")
                return _CameraSource(trial, digest, plan["field_sha256"], installed, normal, tem_b)
    except (OSError, TypeError, ValueError, KeyError):
        pass
    return None


def _read_camera(directory, profile):
    from temsim.fem.tem_camera import load_camera
    return load_camera(directory, profile)


def _field(row, label, bounds, default, step, suffix="", decimals=0):
    widget = WheelSafeDoubleSpinBox() if decimals else WheelSafeSpinBox()
    if decimals:
        widget.setDecimals(decimals)
    widget.setAccessibleName(label)
    widget.setRange(*bounds)
    widget.setValue(default)
    widget.setSingleStep(step)
    widget.setSuffix(suffix)
    widget.setKeyboardTracking(False)
    row.addWidget(QLabel(label))
    row.addWidget(widget, 1)
    return widget


class HRTEMTransferDialog(QDialog):
    """Show the sampled response of the current relay and sensor, without a test crystal."""

    def __init__(self, receipt, parent=None):
        import pyqtgraph as pg
        from temsim.fem.tem_evidence import transfer_summary

        super().__init__(parent)
        record = receipt["hrtem_transfer"]
        self.setWindowTitle("HRTEM · Phase contrast transfer")
        self.resize(860, 490)
        layout = QVBoxLayout(self)
        title = QLabel(transfer_summary(record))
        title.setWordWrap(True)
        layout.addWidget(title)
        plot = pg.PlotWidget()
        plot.setLabel("bottom", "Object spatial frequency (nm⁻¹)")
        plot.setLabel("left", "Weak-phase response |CTF|")
        for axis in ("left", "bottom"):
            plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.showGrid(x=True, y=True, alpha=.2)
        plot.addLegend()
        q = record["frequency_nm_inv"]
        for key, name, colour in (("ctf_min", "Minimum", "#b691df"),
                                  ("ctf_max", "Maximum", "#eab454"),
                                  ("ctf_mean", "Mean", "#38cbea")):
            plot.plot(q, record[key], pen=pg.mkPen(colour, width=2), name=name)
        plot.setYRange(0., min(1., max(.1, max(record["ctf_max"])*1.1)), padding=.03)
        layout.addWidget(plot, 1)
        info = QLabel(f'{len(record["energies_eV"])} energy groups · {record["hits"]:,} / '
                      f'{record["rays"]:,} pupil rays reached the camera · {record["scope"]}')
        info.setWordWrap(True)
        layout.addWidget(info)


class TEMCameraDialog(QDialog):
    def __init__(self, manifest, profile, trial=None, parent=None, *, mode="imaging", projector_model="linear"):
        super().__init__(parent)
        if mode not in ("imaging", "diffraction"):
            raise ValueError("Select imaging or diffraction for the TEM camera")
        self.setWindowTitle("Si [110]   ·   TEM camera")
        self.resize(1020, 760)
        self.manifest, self.profile = manifest, profile
        self.output = self.destination = self._plot = None
        self._tracing = False
        self._log = ""
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        layout.addLayout(header)
        self.mode = WheelSafeComboBox()
        self.mode.setAccessibleName("Camera mode")
        self.mode.addItem("TEM imaging", "imaging")
        self.mode.addItem("TEM diffraction", "diffraction")
        self.mode.setCurrentIndex(self.mode.findData(mode))
        self.source = WheelSafeComboBox()
        self.source.setAccessibleName("Illumination")
        self.sources = {}
        self.data_root = bundled_root() / "docs/nanoprobe/data"
        current = _camera_source(trial, profile)
        if current:
            self.sources["current"] = current
            label = ("Diagnostic · Nanoprobe Normal B" if current.normal else
                     "Current B Microprobe · Parallel TEM" if current.tem_b else "Current Microprobe trial")
            self.source.addItem(label, "current")
        if not (current and current.tem_b) and supports_tem_b(manifest, profile):
            self.source.addItem("B Microprobe · Trace 100,000 for TEM", TEM_B)
        installed = _camera_source(self.data_root / "installed_c12/micro_probe", profile)
        if installed and installed.installed:
            self.sources["installed"] = installed
            self.source.addItem("Installed C1/C2 · Microprobe", "installed")
        self.split_index = self.source.count()
        self.source.addItem("Split C1/C2 · reference", None)
        self.source.setCurrentIndex(self._default_source(projector_model))
        self.defaults = QPushButton("Restore defaults")
        self.defaults.clicked.connect(self._defaults)
        self.run = QPushButton("Run exposure")
        self.run.clicked.connect(self.start)
        self.folder = QPushButton("Open results")
        self.folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))))
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        for widget in (self.mode, self.source, self.defaults, self.run, self.folder, self.close_button):
            header.addWidget(widget)

        self.controls = QWidget()
        layout.addWidget(self.controls)
        form = QVBoxLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        common = QHBoxLayout()
        form.addLayout(common)
        self.exposure = _field(common, "Exposure", (.01, 1.e6), 10000., 100., " ms", 2)
        self.seed = _field(common, "Shot seed", (0, 2**31 - 1), 4721, 1)
        self.cells = _field(common, "Si repeats", (1, 64), 16, 1)
        self.cells.setToolTip("Each [110] repeat contains two Si planes, 0.385 nm in total.")
        self.panels = QStackedLayout()
        form.addLayout(self.panels)
        rows = []
        for _ in range(2):
            page = QWidget()
            self.panels.addWidget(page)
            row = QHBoxLayout(page)
            row.setContentsMargins(0, 0, 0, 0)
            rows.append(row)
        self.magnification = _field(rows[0], "Magnification", (10000, 400000), 400000, 10000, " ×")
        self.magnification.setToolTip(
            "Si [110] exposures have their own magnification, independent of the open-beam ray diagram. "
            "The convergent Nanoprobe diagnostic supports a fine-pitch sensor at 100,000×.")
        self.underfocus = _field(rows[0], "Underfocus", (-200., 200.), 70., 1., " nm", 2)
        self.image_aperture = _field(rows[0], "OL aperture Ø", (1., 34.), 30., 1., " µm", 2)
        self.chip_label = QLabel("Pixel pitch")
        self.chip = WheelSafeComboBox()
        self.chip.setAccessibleName("Imaging camera pixel pitch")
        for pitch in CHIP_PITCHES_UM:
            self.chip.addItem(f"{pitch:g} µm", pitch)
        self.chip.setToolTip("Simulated 2,048 × 2,048 sensor at the same camera plane. "
                             "A smaller pitch narrows the active area. The open beam and diffraction "
                             "use the original 28 µm sensor. Pixel spacing alone does not establish resolution.")
        rows[0].addWidget(self.chip_label)
        rows[0].addWidget(self.chip)
        self.length = _field(rows[1], "Camera length", (150., 1200.), 500., 10., " mm", 2)
        self.diffraction_aperture = _field(rows[1], "OL aperture Ø", (0., 500.), 0., 1., " µm", 2)
        self.diffraction_aperture.setSpecialValueText("Out")
        model = QHBoxLayout()
        form.addLayout(model)
        self.material = ProjectorModelBox(projector_model)
        model.addWidget(QLabel("Projector"))
        model.addWidget(self.material)
        # Exposure settings start independently at 10,000× and 50 mm.
        self.auto_match = CameraMatch(checked=False)
        model.addWidget(self.auto_match)
        model.addWidget(self.auto_match.preview)
        self.note = QLabel()
        self.note.setWordWrap(True)
        model.addWidget(self.note, 1)
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignCenter)
        self.picture.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.picture.setMinimumSize(480, 280)
        layout.addWidget(self.picture, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)

        self._initial = {field: field.value() for field in (
            self.exposure, self.seed, self.cells, self.magnification, self.underfocus,
            self.image_aperture, self.length, self.diffraction_aperture)}
        self._normal_defaults = {self.exposure: 1., self.seed: 4721, self.cells: 2,
                                 self.magnification: 100000, self.underfocus: 0., self.image_aperture: 100.,
                                 self.length: 50., self.diffraction_aperture: 280.}
        self._tem_defaults = {**self._initial, self.magnification: TEM_B_MAGNIFICATION,
                              self.length: TEM_B_LENGTH_MM, self.image_aperture: TEM_B_IMAGE_APERTURE_UM,
                              self.diffraction_aperture: TEM_B_DIFFRACTION_APERTURE_UM}
        self._family = None
        self._saved = {}
        for field in self._initial:
            field.valueChanged.connect(self._reset)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.length.valueChanged.connect(self._sync_match)
        self.magnification.valueChanged.connect(self._sync_match)
        self.auto_match.toggled.connect(self._sync_match)
        self.chip.currentIndexChanged.connect(self._reset)
        self.source.currentIndexChanged.connect(self._select_source)
        self.material.currentIndexChanged.connect(self._reset)
        self.material.currentIndexChanged.connect(self._sync_match)
        self._select_source()

    def _default_source(self, model):
        current = self.sources.get("current")
        if current and not current.normal:
            return self.source.findData("current")
        if model == "linear" and self.source.findData(TEM_B) >= 0:
            return self.source.findData(TEM_B)
        if model == "linear" and "installed" in self.sources:
            return self.source.findData("installed")
        return self.split_index

    @property
    def _normal(self):
        return self._family == "nano"

    def _preset(self):
        return {"nano": self._normal_defaults, TEM_B: self._tem_defaults, "legacy": self._initial}[self._family]

    def _select_source(self):
        key = self.source.currentData()
        source = self.sources.get(key)
        normal = bool(source and source.normal)
        family = "nano" if normal else TEM_B if key == TEM_B or (source and source.tem_b) else "legacy"
        if self._family != family:
            if self._family is not None:
                self._saved[self._family] = {field: field.value() for field in self._initial}
            self._family = family
            values = self._saved.get(family, self._preset())
            for field in self._initial:
                field.blockSignals(True)
            self.image_aperture.setMaximum(100. if normal else 34.)
            self.diffraction_aperture.setRange(*((1., 280.) if normal else (0., 500.)))
            self.diffraction_aperture.setSpecialValueText("" if normal else "Out")
            self.length.setRange(150. if family == "legacy" else 50., 5000. if family == TEM_B else 1200.)
            self.magnification.setMinimum(100 if family == TEM_B else 10000)
            self.exposure.setSingleStep(.1 if normal else 100.)
            for field, value in values.items():
                field.setValue(value)
                field.blockSignals(False)
        self._sync_match()
        self._reset()

    def _sync_match(self, *, restore=None):
        enabled = self._family == TEM_B and self.material.currentData() == "linear"
        self.auto_match.setVisible(enabled)
        mode = self.mode.currentData()
        target = None
        if enabled:
            from temsim.fem.diffraction_zoom import LENGTHS
            from temsim.fem.projector_zoom import TARGETS
            if self.magnification.value() in TARGETS and self.length.value() in LENGTHS:
                target = self.magnification.value() if mode == "imaging" else self.length.value()
            self.length.setToolTip("Calibrated lengths (mm) · " + ", ".join(map(str, LENGTHS)))
        else:
            self.length.setToolTip("")
        self.auto_match.sync((mode, "camera"), target, restore=restore)

    def _mode_changed(self):
        mode = self.mode.currentData()
        origin, destination = self.magnification, self.length
        if mode == "imaging":
            origin, destination = destination, origin
        target, restore = self.auto_match.transition((mode, "camera"), origin.value())
        if target is not None:
            with QSignalBlocker(destination):
                destination.setValue(target)
        self._sync_match(restore=restore)
        self._reset()

    def _defaults(self):
        self._saved.clear()
        self._family = None
        self.auto_match.setChecked(False)
        self.chip.blockSignals(True)
        self.chip.setCurrentIndex(0)
        self.chip.blockSignals(False)
        self.source.blockSignals(True)
        self.source.setCurrentIndex(self._default_source("linear"))
        self.source.blockSignals(False)
        self.material.blockSignals(True)
        self.material.setCurrentIndex(self.material.findData("linear"))
        self.material.setToolTip(self.material.notice())
        self.material.blockSignals(False)
        self._select_source()

    def _selectable_chip(self):
        return (self._normal and self.mode.currentData() == "imaging"
                and self.material.currentData() == "linear" and self.magnification.value() == 100000)

    def _sampling_note(self):
        selectable = self._selectable_chip()
        self.chip_label.setVisible(selectable)
        self.chip.setVisible(selectable)
        if self._family == TEM_B:
            launch = self.source.currentData() == TEM_B and TEM_B not in self.sources
            note = ("Run exposure first traces 100,000 particles from the tip." if launch else
                    "Using the measured central current density of this beam.")
            sampling = (f" · {28_000 / self.magnification.value():.4g} nm/pixel at specimen"
                        if self.mode.currentData() == "imaging" else "")
            return f"B Microprobe · parallel TEM · 28 µm camera{sampling}. {note}"
        if not self._normal:
            return ("Coherent parallel illumination · static Si [110] · ideal camera. "
                    "Some settings may exceed the projector or wave sampling limits.")
        if self.mode.currentData() == "diffraction":
            return "Nanoprobe diagnostic · convergent illumination · overlapping diffraction disks · 28 µm camera"
        pitch = self.chip.currentData() if selectable else CHIP_PITCHES_UM[-1]
        step_pm = pitch*1.e6/self.magnification.value()
        setting = "Mh · 100,000×" if selectable else "Trial exposure"
        return (f"Nanoprobe diagnostic · {setting} · convergent illumination · {pitch*CAMERA_SIDE/1000:g} mm sensor width · "
                f"Nominal object sampling {step_pm:.5g} pm/pixel · {step_pm*CAMERA_SIDE/1000:.5g} nm field")

    def _settings(self, *, defaults=False):
        image = self.mode.currentData() == "imaging"
        preset = self._preset()

        def get(widget):
            return preset[widget] if defaults else widget.value()

        return dict(mode=self.mode.currentData(), exposure_ms=get(self.exposure), seed=get(self.seed),
                    cells=get(self.cells), target=get(self.magnification if image else self.length),
                    underfocus_nm=get(self.underfocus) if image else 0.,
                    objective_um=get(self.image_aperture if image else self.diffraction_aperture))

    def _clear(self):
        self.output = self._plot = None
        self.picture.clear()
        self.folder.setEnabled(False)

    def _reset(self):
        self._clear()
        self.panels.setCurrentIndex(self.mode.currentIndex())
        self.note.setText(self._sampling_note())
        self.picture.setText("Run exposure to calculate the camera counts for these settings.")
        self.status.setText("Ready. The selected FEM working point will stay unchanged.")
        model = self.material.currentData()
        if model != "linear":
            self.status.setText(self.material.notice())
            if (model == "nonlinear" and self.mode.currentData() == "imaging"
                    and self.magnification.value() > 10000):
                self.status.setText(self.material.notice() + " Installed poles have been verified at 10,000×. "
                                    "For the 400,000× B–H trial select Compact poles · nonlinear B–H.")
        source = self.source.currentData()
        if self._settings() == self._settings(defaults=True):
            if source == "installed" and model == "linear":
                data = self.data_root / "installed_c12"
            elif source is None:
                data = self.data_root if model == "linear" else self.data_root / "projector_bh" / model
            else:
                return
            example = data / ("tem_" + self.mode.currentData())
            if (example / "camera.npz").is_file():
                self._show(example, self.material.example_label())

    def _show(self, directory, label):
        self._clear()
        try:
            image, meta = _read_camera(directory, self.profile)
            check_projector_model(meta.get("projection", {}), self.material.currentData())
            caption = post_field_caption(meta.get("projection", {}))
            if any(meta[key] != value for key, value in self._settings().items()):
                raise ValueError("Camera settings differ from the displayed controls")
            source = self.sources.get(self.source.currentData())
            if self._family == TEM_B and (not source or not meta.get("tem_b") or meta.get("convergent")):
                raise ValueError("Exposure lacks the selected parallel B Microprobe")
            if self._normal and (not meta.get("convergent") or meta.get("tem_b")):
                raise ValueError("The Nanoprobe diagnostic requires a convergent exposure")
            if meta["source"] != ("trial" if source else "bundled"):
                raise ValueError("Exposure and selected illumination differ")
            if source and (source.digest != meta["source_sha256"]
                           or source.field != meta["projection"]["incident_sha256"]
                           or source != _camera_source(source.directory, self.profile)):
                raise ValueError("The illumination trial has changed")
            from temsim.fem.image_column import REVISION
            cal = meta.get("projection", {}).get("calibration", {})
            old = cal.get("branch") in ("normal-b-projection-v1", "normal-b-projection-v2")
            if cal.get("branch") == "normal-b-projection-v3":
                old = (cal["image_corrector"].get("revision") != REVISION
                       or cal.get("band_optimized") is not True
                       or cal.get("physical_objective") is not True)
            history = ("baseline", "previous", "equivalent", "original_insert", "prior_joint", "prior_band",
                       "prior_chromatic")
            if source and (source.normal or source.tem_b) and (old or any(meta.get(key) for key in history)):
                raise ValueError("An earlier calibration cannot replace the current camera exposure")
            if source and (source.normal or source.tem_b):
                geometry = meta["projection"]["geometry"]
                pitch = self.chip.currentData() if self._selectable_chip() else CHIP_PITCHES_UM[-1]
                if geometry["pitch_um"] != pitch or geometry["pixels"] != CAMERA_SIDE:
                    raise ValueError("Exposure and selected camera pixel pitch differ")
            plot = QPixmap()
            if not plot.loadFromData((directory / "camera.png").read_bytes()):
                raise ValueError("Cannot read camera plot")
            counts = meta["counts"]
            evidence = ""
            if not meta.get("convergent"):
                from temsim.fem.tem_evidence import camera_evidence, evidence_summary
                evaluation = camera_evidence(image, meta, directory=directory)
                evidence = "\n" + evidence_summary(evaluation)
            self.status.setText(
                f"{label} · {image.shape[1]:,} × {image.shape[0]:,} pixels · "
                f"{meta['thickness_nm']:.3f} nm Si · {meta['current_pa']:.5g} pA on the illuminated area"
                f"{' · ' + caption if caption else ''}\n"
                f"{counts['detected']:,} camera hits from {counts['incident']:,} incident electrons · "
                f"{counts['blocked']:,} blocked · {counts['missed']:,} missed · "
                f"{counts['unresolved']:,} unresolved{evidence}")
            self._plot = plot
            self._fit_plot()
            self.output = directory
            self.folder.setEnabled(True)
        except (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile) as exc:
            self.status.setText(f"Could not display the camera exposure. {exc}")

    def _fit_plot(self):
        if self._plot is not None:
            self.picture.setPixmap(self._plot.scaled(self.picture.size(), Qt.KeepAspectRatio,
                                                     Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_plot()

    def arguments(self):
        if self.source.currentData() == TEM_B and TEM_B not in self.sources:
            return ["--profile", str(self.manifest), *tem_b_options()]
        settings = self._settings()
        args = ["--profile", str(self.manifest), "--mode", settings["mode"],
                "--target", str(settings["target"]), "--cells", str(settings["cells"]),
                "--exposure-ms", str(settings["exposure_ms"]), "--seed", str(settings["seed"])]
        if settings["mode"] == "imaging":
            args.extend(["--underfocus-nm", str(settings["underfocus_nm"])])
        if self._selectable_chip():
            args.extend(["--pitch-um", str(self.chip.currentData())])
        elif self._family == TEM_B and settings["mode"] == "imaging":
            args.extend(["--pitch-um", "28.0"])
        if settings["objective_um"] or self._family == TEM_B:
            args.extend(["--objective-um", str(settings["objective_um"])])
        source = self.sources.get(self.source.currentData())
        if source:
            args.extend(["--illumination", str(source.directory)])
        return args + self.material.arguments()

    def _busy(self, running):
        for widget in (self.mode, self.source, self.defaults, self.run, self.controls):
            widget.setEnabled(not running)
        self.close_button.setText("Cancel and close" if running else "Close")

    def start(self):
        if self.destination is not None:
            return
        self._clear()
        source = self.sources.get(self.source.currentData())
        if source and source != _camera_source(source.directory, self.profile):
            self.status.setText("The illumination trial changed. Reopen the dialog with a matching trial.")
            return
        self.destination = application_cache_root("fem_tem_camera") / uuid4().hex
        self._log = ""
        self._busy(True)
        self._tracing = self.source.currentData() == TEM_B and source is None
        if self._tracing:
            self.status.setText("Tracing 100,000 particles for parallel B Microprobe illumination…")
            script = bundled_root() / "tools/nanoprobe_total_field/illumination.py"
            self.process.start(sys.executable, ["-u", str(script), str(self.destination), *self.arguments()])
            return
        self.status.setText("Preparing the Si exit wave and camera projection…")
        script = bundled_root() / "tools/nanoprobe_total_field/tem_camera.py"
        self.process.start(sys.executable, ["-u", str(script), str(self.destination), *self.arguments()])

    def _read(self):
        text = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        self._log = (self._log + text)[-4000:]
        if self.destination is not None and self._log.strip():
            self.status.setText(self._log.strip().splitlines()[-1][-500:])

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._finished(1, QProcess.CrashExit)

    def _finished(self, code, status):
        if self.destination is None:
            return
        self._read()
        out, self.destination = self.destination, None
        tracing, self._tracing = self._tracing, False
        self._busy(False)
        if code or status != QProcess.NormalExit:
            detail = self._log.strip().splitlines()[-1] if self._log.strip() else self.process.errorString()
            self.status.setText(f"Exposure stopped. {detail}")
        elif tracing:
            source = _camera_source(out / "micro_probe", self.profile, require_default_launch=True)
            if not source or not source.tem_b:
                self.status.setText("No matching B Microprobe arrivals. Exposure stopped.")
                return
            self.sources[TEM_B] = source
            self.source.setItemText(self.source.findData(TEM_B), "B Microprobe · Traced for TEM")
            self.note.setText(self._sampling_note())
            self.start()
        else:
            self._show(out, "Calculated")

    def done(self, result):
        self.destination = None
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
        super().done(result)
