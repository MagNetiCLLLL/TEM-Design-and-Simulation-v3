"""View and recalculate a Si [110] STEM scan independently of the active working point."""
from __future__ import annotations

import hashlib
import sys
from uuid import uuid4

from PySide6.QtCore import QProcess, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from temsim.branding import application_cache_root
from temsim.fem import normal_default
from temsim.fem.profiles import load_profile
from temsim.fem.projector_options import check_projector_model
from temsim.fem.relay import reference
from temsim.fem.detector_counts import load_scan
from temsim.fem.si110 import doublet_evidence
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from temsim.gui.projector_controls import ProjectorModelBox
from temsim.paths import bundled_root


class Si110Dialog(QDialog):
    def __init__(self, manifest, profile, trial=None, parent=None, *, camera_length=50., projector_model="linear"):
        super().__init__(parent)
        self.setWindowTitle("Si [110]   ·   FEM STEM")
        self.resize(970, 685)
        self.manifest, self.profile, self.trial = manifest, profile, trial
        self.output = self.destination = None
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self._log = ""
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        layout.addLayout(header)
        self.variant = WheelSafeComboBox()
        self._trial_pixels = None
        if trial and (trial / "landings.npz").is_file():
            self.variant.addItem("Current illumination trial · reuse arrivals", "illumination")
            try:
                self._trial_pixels = normal_default.haadf_pixels(load_profile(trial / "result.json"))
            except (OSError, ValueError):
                pass  # The worker validates the complete trial before using any arrivals.
        if manifest.with_name("plate-design.json").is_file():
            if profile["c2_aperture_um"] >= 60:
                self.variant.addItem("Relay · 60 µm C2 · full bandwidth", "neither")
            self.variant.addItem("Relay · ideal slit and phase plate", "both")
            if manifest.with_name("plate-landings.npz").is_file():
                self.variant.addItem("Augmented · reuse 100,000-launch archive", "archived")
        self.variant.addItem("FEM reference · original currents", "installed")
        self.run = QPushButton("Run scan")
        self.run.clicked.connect(self.start)
        self.paths_button = QPushButton("Scattered paths")
        self.paths_button.setCheckable(True)
        self.paths_button.toggled.connect(self._display)
        self.folder = QPushButton("Open results")
        self.folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))))
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        for widget in (self.variant, self.run, self.paths_button, self.folder, self.close_button):
            header.addWidget(widget)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.length = WheelSafeDoubleSpinBox()
        self.length.setRange(.01, 10000.)
        self.length.setValue(camera_length)
        self.length.setSuffix(" mm")
        self.dwell = WheelSafeDoubleSpinBox()
        self.dwell.setRange(.01, 1.e7)
        self.dwell.setValue(1000.)
        self.dwell.setSuffix(" µs")
        self.seed = WheelSafeSpinBox()
        self.seed.setRange(0, 2**31-1)
        self.seed.setValue(4721)
        self.objective = WheelSafeDoubleSpinBox()
        self.objective.setRange(0., 5000.)
        self.objective.setSpecialValueText("Out")
        self.objective.setSuffix(" µm")
        self.parameters = [("HAADF length", self.length, "--camera-length-mm", 50.),
                           ("Dwell", self.dwell, "--dwell-us", 1000.),
                           ("Shot seed", self.seed, "--shot-seed", 4721),
                           ("OL aperture Ø", self.objective, "--objective-um", 0.)]
        for text, field, _, _ in self.parameters:
            field.setKeyboardTracking(False)
            field.valueChanged.connect(self._reset)
            controls.addWidget(QLabel(text))
            controls.addWidget(field, 1)
        model = QHBoxLayout()
        layout.addLayout(model)
        self.material = ProjectorModelBox(projector_model)
        self.material.currentIndexChanged.connect(self._reset)
        model.addWidget(QLabel("Projector"))
        model.addWidget(self.material, 1)
        self.pixels = WheelSafeComboBox()
        self.pixels.setAccessibleName("Si [110] wave grid")
        self.pixels.setToolTip("Square multislice grid at 4 pm pitch. The scan still has 17 × 17 positions.")
        self.pixels.addItem("Auto", None)
        for size in sorted({512, normal_default.DUAL_GAP_HAADF_PIXELS, 1024, normal_default.MG_HAADF_PIXELS, 1536}):
            self.pixels.addItem(f"{size} × {size}", size)
        self.pixels.currentIndexChanged.connect(self._reset)
        model.addWidget(QLabel("Wave grid"))
        model.addWidget(self.pixels)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignCenter)
        self.picture.setMinimumHeight(310)
        layout.addWidget(self.picture, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.variant.currentIndexChanged.connect(self._reset)
        self._reset()

    def _clear_image(self):
        self.output = None
        self.folder.setEnabled(False)
        self.paths_button.setChecked(False)
        self.paths_button.setEnabled(False)
        self.picture.clear()
        self.plots = None

    def _display(self, paths):
        self.paths_button.setText("Count image" if paths else "Scattered paths")
        if self.plots:
            pixmap = self.plots[int(paths)]
            self.picture.setPixmap(pixmap.scaled(900, 455, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _reset(self):
        self._clear_image()
        self.status.setText("Ready. Use Run scan to calculate this design. The FEM reference stays unchanged.")
        model = self.material.currentData()
        if model != "linear":
            self.status.setText(self.material.notice())
        variant = self.variant.currentData()
        auto = self._trial_pixels if variant == "illumination" else normal_default.haadf_pixels({})
        self.pixels.setItemText(0, f"Auto · {auto} × {auto}" if auto else "Auto")
        self._grid_size = self.pixels.currentData() or auto
        source = ("Reusing the saved specimen arrivals." if variant in ("illumination", "archived")
                  else "New traces use 4,096 launches.")
        if variant == "illumination":
            source += " Fixed Normal presets use the vacuum probe peak as the scan origin before scattering."
        self.note.setText("17 × 17 static Si · elastic multislice · Poisson arrivals · ideal HAADF. "
                          "The projector is calibrated in diffraction mode at the annulus. "
                          f"{source} Broad probes may exceed the wave grid.")
        if variant in ("archived", "neither") and self._detector_args() == self.material.arguments():
            data = bundled_root() / "docs/nanoprobe/data"
            if model != "linear":
                data = data / "projector_bh" / model
            name = "si110_hits_relay" if variant == "neither" else "si110_hits_augmented"
            example = data / name
            if (example / "si110.npz").is_file():
                self._show(example / "si110.npz", example / "si110.png", self.material.example_label())

    def _show(self, archive, png, label):
        self._clear_image()
        try:
            _, _, arrays, meta = load_scan(archive)
            selected = self.variant.currentData()
            projection = meta["projection"]
            check_projector_model(projection, self.material.currentData())
            aperture = next((2000*s["radius_mm"] for s in projection["geometry"]["stops"]
                             if s["key"] == "objective_aperture"), 0.)
            if (hashlib.sha256(png.read_bytes()).hexdigest() != meta["plot_sha256"]
                    or (self._grid_size is not None and self._grid_size != meta["pixels"])
                    or self.length.value() != projection["calibration"]["target"]
                    or self.dwell.value() != meta["dwell_us"] or self.seed.value() != meta["shot_seed"]
                    or abs(self.objective.value()-aperture)>1.e-7):
                raise ValueError("Plot, wave grid or detector settings differ from the stored counts")
            if (meta["reference"] != reference(self.profile)
                    or meta["variant"] != ("both" if selected == "archived" else selected)):
                raise ValueError("The scan belongs to another FEM design")
            if selected == "illumination":
                normal_default.check_scan_source(self.trial, archive.parent, meta)
            if selected == "neither" and meta["beam_selection"].get("insert_um") != 60.:
                raise ValueError("Unexpected C2 insert")
            if selected in ("archived", "both", "neither"):
                design = load_profile(self.manifest.with_name("plate-design.json"))
                if (meta["field_sha256"] != design["field_sha256"]
                        or design["reference"] != meta["reference"]):
                    raise ValueError("Relay design differs from saved scan")
            paths = archive.with_name("haadf_paths.png")
            if hashlib.sha256(paths.read_bytes()).hexdigest() != meta["paths_plot_sha256"]:
                raise ValueError("Projected paths differ from the scan")
            plots = (QPixmap(str(png)), QPixmap(str(paths)))
            if any(pixmap.isNull() for pixmap in plots):
                raise ValueError("Cannot read scan plot")
            evidence = doublet_evidence(arrays["detected"])
            dip = evidence.get("midpoint_dip_relative_to_weaker_column")
            contrast = f"midpoint dip {dip:.1%}" if dip is not None else "dip unavailable"
            outcome = f"Si [110] doublet {evidence['status']}"
            if "left" in evidence:
                outcome += (" · two local maxima" if evidence["nominal_columns_both_local_maxima"]
                            else " · no distinct pair at registered sites")
                outcome += (f" · L / valley / R {evidence['left']:,} / {evidence['midpoint']:,} / {evidence['right']:,}"
                            f" · p bound {evidence['p_bound']:.2g}")
            registration = meta.get("scan_registration")
            correction = ""
            if registration and registration["method"] == "vacuum-peak-v1":
                dx, dy = registration["applied_shift_xy_nm"]
                correction = f" · Vacuum peak correction (x, y) = ({dx*1000:+.2f}, {dy*1000:+.2f}) pm"
            warning = " ".join(meta["wave"].get("warnings", []))
            count = meta["emitted"]
            if selected == "archived" and count != 100000:
                raise ValueError("The stored scan does not match the 100,000-launch archive")
            totals = meta["counts"]
            angles = meta["detector_mrad"]
            active = (f"Accepted range {angles[0]:.2f}–{angles[1]:.2f} mrad"
                      if angles else "No transmitted channels reach HAADF")
            self.status.setText(f"{label} · {count:,} launched · {meta['sample_pA']:.6g} pA · "
                                f"{active} · {outcome} · {contrast}{correction}\n"
                                f"{totals['detected']:,} hits from {totals['incident']:,} electrons · "
                                f"{totals['blocked']:,} blocked · {totals['missed']:,} missed · "
                                f"{totals['unresolved']:,} outside wave bandwidth   {warning}")
            self.plots = plots
            self.paths_button.setEnabled(True)
            self._display(False)
            self.output = archive.parent
            self.folder.setEnabled(True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.setText(f"Could not display this scan. {exc}")

    def _detector_args(self):
        args = [arg for _, widget, flag, default in self.parameters if widget.value() != default
                for arg in (flag, str(widget.value()))]
        if self.pixels.currentData() is not None:
            args += ["--pixels", str(self.pixels.currentData())]
        return args + self.material.arguments()

    def arguments(self):
        variant = self.variant.currentData()
        if variant == "illumination":
            return ["--illumination", str(self.trial), *self._detector_args()]
        if variant == "archived":
            return ["--archived", *self._detector_args()]
        args = ["--variant", variant]
        if variant == "neither":
            args += ["--aperture-um", "60"]
        return args + self._detector_args()

    def start(self):
        if self.destination is not None:
            return
        self.destination = application_cache_root("fem_si110") / uuid4().hex
        self._log = ""
        self._clear_image()
        self.run.setEnabled(False)
        self.variant.setEnabled(False)
        self.material.setEnabled(False)
        self.pixels.setEnabled(False)
        for _, field, _, _ in self.parameters:
            field.setEnabled(False)
        self.close_button.setText("Cancel and close")
        self.status.setText("Preparing FEM wave reconstruction…")
        script = bundled_root() / "tools/nanoprobe_total_field/si110_image.py"
        self.process.start(sys.executable, ["-u", str(script), str(self.destination),
                                            "--profile", str(self.manifest), *self.arguments()])

    def _read(self):
        self._log = (self._log + bytes(self.process.readAllStandardOutput()).decode(errors="replace"))[-3000:]
        if self._log.strip():
            self.status.setText(self._log.strip().splitlines()[-1][-500:])

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._finished(1, QProcess.CrashExit)

    def _finished(self, code, status):
        if self.destination is None:
            return
        self._read()
        out, self.destination = self.destination, None
        self.run.setEnabled(True)
        self.variant.setEnabled(True)
        self.material.setEnabled(True)
        self.pixels.setEnabled(True)
        for _, field, _, _ in self.parameters:
            field.setEnabled(True)
        self.close_button.setText("Close")
        if code or status != QProcess.NormalExit:
            error = self._log.strip().splitlines()[-1] if self._log.strip() else self.process.errorString()
            self.status.setText(f"Scan stopped. {error}")
        else:
            self._show(out / "si110.npz", out / "si110.png", "Calculated")

    def done(self, result):
        if self.process.state() != QProcess.NotRunning:
            self.destination = None
            self.process.kill()
            self.process.waitForFinished(3000)
        super().done(result)
