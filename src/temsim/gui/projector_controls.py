"""Independent downstream FEM worker, tied to the currently displayed incident rays."""
from __future__ import annotations

import hashlib
import sys
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QProcess, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from temsim.branding import application_cache_root
from temsim.fem.profiles import load_profile
from temsim.fem.projector_options import MODELS, MODEL_HELP, check_projector_model
from temsim.fem.ray_paths import FEMRayPaths
from temsim.fem.relay import reference
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox
from temsim.gui.projector_fields import image_stages, post_field_caption
from temsim.paths import bundled_root


class ProjectorModelBox(WheelSafeComboBox):
    """Select the projector geometry and material law independently of the incident beam."""

    def __init__(self, model="linear"):
        super().__init__()
        self.setAccessibleName("Projector geometry and magnetic materials")
        for key, label in MODELS.items():
            if key == "compact_linear":
                label = "Trial · " + label
            self.addItem(label, key)
            self.setItemData(self.count()-1, self._help(key), Qt.ToolTipRole)
        if model not in MODELS:
            raise ValueError("Unknown projector model")
        self.setCurrentIndex(self.findData(model))
        self.setToolTip(self.notice())
        self.currentIndexChanged.connect(lambda: self.setToolTip(self.notice()))

    def arguments(self):
        selected = self.currentData()
        args = ["--nonlinear-projector"] if selected in ("nonlinear", "compact") else []
        if selected in ("compact_linear", "compact"):
            args.append("--compact-projector")
        return args

    @staticmethod
    def _help(key):
        if key == "compact_linear":
            return "Design trial with identical compact pole shapes. " + MODEL_HELP[key]
        return MODEL_HELP[key]

    def notice(self):
        return self._help(self.currentData())

    def example_label(self):
        return "Saved design trial" if self.currentData() in ("compact_linear", "compact") else "Saved example"


def _projection_tooltip(data, model):
    cal = data["calibration"]
    if model == "compact_linear":
        groups = [("Installed-equivalent drives (A)", cal["currents_a"]),
                  ("Simulated winding currents (A)", cal["coil_currents_a"])]
    else:
        groups = [("Signed currents (A)", cal["currents_a"])]
    lines = []
    if cal.get("branch") == "normal-b-projection-v1":
        lines.append("Normal B · optimized projection with the illumination objective held fixed")
    caption = post_field_caption(data)
    if caption:
        lines.append("Normal B · " + caption)
        if cal.get("band_optimized") and cal["mode"] == "imaging":
            lines.append(f"High tension {cal['high_tension_V']/1000:g} kV · Reference {cal['energy_ev']:,.6f} eV")
            if cal.get("chromatic_trim"):
                count = len(cal["image_corrector"]["post_axis_T"])
                lines.append(f"OL chromatic trim · {count} fixed axial coefficients for all ray energies")
            lines.append("The open beam uses the original camera. Select the Si imaging sensor in Si [110] TEM.")
        if cal.get("physical_objective"):
            profile = data["field"]["post_objective"]
            leak = profile["leakage"]
            lines.append(f"OL cartridge   ·   Sample increment {leak['sample_T']:+.5g} T"
                         f"   ·   Upstream peak {leak['upstream_peak_T']:.5g} T")
            lines.append("The incident illumination and main OL current stay fixed during the projection check.")
            for tag, current in cal["image_corrector"]["cartridge_A"].items():
                turns = profile["hardware"]["packs"][tag]["turns"]
                lines.append(f"{tag}   {turns} turns   {current:+.7g} A")
        else:
            lines.append("The illumination and OL current stay fixed. The post-field assumes ideal isolation.")
        lines.append("Select Lens fields → Show OL post-field to compare axial profiles.")
        if "image_corrector" in cal:
            stage = cal["image_corrector"]
            lines.append("Image corrector   ·   Centre from tip   ·   Signed winding current")
            for key in image_stages(stage):
                lines.append(f"{key}   {stage['z_mm'][key]:,.3f} mm   {stage['currents_a'][key]:+.8g} A")
        elif cal["mode"] == "imaging":
            lines.append(f"Equivalent multipole transfer at {cal['cs_corrector']['z_mm']:,.4f} mm from tip. "
                         "Individual corrector poles are not resolved.")
            if "strengths" in cal["cs_corrector"]:
                lines.append("Radial correction coefficients at design energy")
                for order, value in zip((3, 5, 7), cal["cs_corrector"]["strengths"]):
                    lines.append(f"Order {order}   {value:+.8g} mm^−{order}")
    for title, currents in groups:
        lines.append(title)
        lines.extend(f"{key}   {current:+.8g}" for key, current in currents.items())
    planes = cal.get("intermediate_planes")
    if planes is not None:
        lines.append("Paraxial specimen images (B = 0, amber) · cumulative magnification")
        for i, plane in enumerate(planes["images"], 1):
            lines.append(f"Image {i}   z = {plane['z_mm']:.4f} mm   |A| = {abs(plane['a']):,.5g} ×")
        lines.append("Diffraction planes (A = 0) · angular scale")
        for plane in planes["diffraction"]:
            lines.append(f"z = {plane['z_mm']:.4f} mm   |B| = {abs(plane['b_mm']):.5g} mm")
        lines.append("Green waist markers describe the illumination beam only.")
    survey = data.get("post_crossovers", {})
    if survey.get("status") == "MEASURED":
        lines.append(f"Post-specimen RMS crossovers · {survey['rays']:,} current-weighted hits")
        for i, plane in enumerate(survey["waists"], 1):
            lines.append(f"W{i}   z = {plane['z_mm']:.3f} mm   (+{plane['from_specimen_mm']:.3f} mm from specimen)")
        lines.append("Cyan diamonds mark two-sided minima. Specimen and receiver excluded.")
    return "\n".join([*lines, data["energy_source"], data["scope"]])


def load_projection(folder, profile, result, upstream, mode, detector, target, *, model="linear"):
    """Reject a disconnected or stale overlay, even for profiles of identical length."""
    data = load_profile(folder / "projection.json")
    check_projector_model(data, model)
    post_field_caption(data)
    cal = data["calibration"]
    path = folder / "paths.npz"
    if (data["reference"] != reference(profile) or data["incident_sha256"] != result["field_sha256"]
            or ("illumination" in result and (not result.get("landings_sha256")
                or data.get("incident_landings_sha256") != result["landings_sha256"]))
            or data["validation"]["status"] != "PASS" or cal["mode"] != mode
            or cal["target"] != target or data["geometry"]["detector"] != detector
            or data["specimen_rays"] != result["sample"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != data["path_sha256"]):
        raise ValueError("Projection and selected beam or calibration disagree")
    with np.load(path, allow_pickle=False) as a:
        z, xy, ids, hit = (a[k] for k in ("z_mm", "xy_mm", "source_ids", "hit"))
        source = upstream.groups == 3
        corrector = cal.get("cs_corrector")
        if corrector and not np.any(np.isclose(z, corrector["z_mm"], atol=1.e-8, rtol=0.)):
            raise ValueError("Recorded paths omit the projection Cs corrector")
        stage = cal.get("image_corrector")
        if stage and any(not np.any(np.isclose(z, stage["z_mm"][k], atol=1.e-8, rtol=0.)) for k in image_stages(stage)):
            raise ValueError("Recorded paths omit a physical image corrector plane")
        if (not np.array_equal(upstream.source_ids[source], ids) or z.ndim != 1 or z.size < 2
                or xy.shape != (len(ids), len(z), 2) or hit.shape != ids.shape or hit.dtype.kind != "b"
                or not np.isfinite(xy[hit]).all() or not np.isfinite(z).all()
                or not np.allclose(xy[:,0], upstream.xy_mm[source,-1], rtol=1.e-6, atol=1.e-8)
                or not np.allclose(z[[0,-1]], [upstream.z_mm[-1], data["geometry"]["detector_z_mm"]],
                                   atol=1.e-7, rtol=0.) or not np.all(np.diff(z)>0)):
            raise ValueError("Projection does not continue the displayed paths at the specimen")
        if "illumination" in result:
            all_ids, hits, weights = (a[k] for k in ("all_ids", "all_hit", "current_uA"))
            if (all_ids.shape != (result["sample"],) or hits.shape != all_ids.shape or hits.dtype.kind != "b"
                    or len(np.unique(all_ids)) != len(all_ids) or not np.array_equal(all_ids[:len(ids)], ids)
                    or not np.array_equal(hits[:len(ids)], hit) or hits.sum() != data["detector_rays"]
                    or weights.shape != hits.shape or not np.isfinite(weights).all() or (weights < 0.).any()
                    or not np.isclose(weights[hits].sum()*1.e6, data["detector_pA"], rtol=1.e-8, atol=1.e-9)
                    or not np.isclose(weights.sum()*1.e3, result["sample_nA"], rtol=1.e-8, atol=0.)
                    or not np.allclose(xy[:, -1], a["final_mm"][:len(ids)], equal_nan=True)):
                raise ValueError("Projected paths and detector census disagree")
            if "post_crossovers" in data:
                from temsim.fem.projector_crossovers import validate_survey
                validate_survey(data, z, hits, weights)
        return data, FEMRayPaths(z, xy, ids, np.where(hit, 4, 5))


class ProjectorBar(QWidget):
    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None
        self.inputs = self.output = None
        self._field_data = self._field_dialog = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel("Projector"))
        self.mode = WheelSafeComboBox()
        for name, option in (("Diffraction · fluorescent screen", ("diffraction", "flu_screen")),
                             ("Imaging · camera", ("imaging", "camera")),
                             ("Diffraction · HAADF", ("diffraction", "haadf")),
                             ("Illumination only", None),
                             ("Diffraction · camera", ("diffraction", "camera"))):
            self.mode.addItem(name, option)
        self.scale = WheelSafeDoubleSpinBox()
        self.scale.setKeyboardTracking(False)
        self.material = ProjectorModelBox()
        self.apply = QPushButton("Calibrate")
        self.folder = QPushButton("Projection files")
        self.folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))))
        for widget in (self.mode, self.scale, self.apply, self.folder):
            row.addWidget(widget)
        row.addStretch()
        model = QHBoxLayout()
        layout.addLayout(model)
        model.addWidget(self.material)
        self.fields = QPushButton("Lens fields…")
        self.fields.setAccessibleName("Inspect installed projector fields and pole geometry")
        self.fields.clicked.connect(self._show_fields)
        model.addWidget(self.fields)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        model.addWidget(self.info, 1)
        self.crossovers = QLabel()
        self.crossovers.setWordWrap(True)
        self.crossovers.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.crossovers.hide()
        layout.addWidget(self.crossovers)
        self.targets = {("diffraction", "camera"): 50., ("imaging", "camera"): 100000.,
                        ("diffraction", "haadf"): 50., ("diffraction", "flu_screen"): 50.}
        self._image_targets = {}
        self._illumination = "nano_probe"
        self._switch()
        self.mode.currentIndexChanged.connect(self._switch)
        self.scale.valueChanged.connect(self._edit)
        self.material.currentIndexChanged.connect(self._model_changed)
        self.apply.clicked.connect(self.run)
        self.reset()

    def _switch(self):
        option = self.mode.currentData()
        self.scale.setEnabled(bool(option))
        self.material.setEnabled(bool(option))
        self.apply.setEnabled(bool(option))
        if option:
            image = option[0] == "imaging"
            self.scale.blockSignals(True)
            self.scale.setDecimals(0 if image else 2)
            self.scale.setRange(1 if image else .01, 1.e7 if image else 1.e4)
            self.scale.setSingleStep(10000 if image else 5)
            self.scale.setSuffix(" ×" if image else " mm")
            self.scale.setToolTip("Target magnification" if image else "Target camera length")
            self.scale.setValue(self.targets[option])
            self.scale.blockSignals(False)
        if self.inputs:
            self.run()
        else:
            self._set_fields(None)

    def _model_changed(self):
        self.cancel()
        self.changed.emit(None)
        self.info.setText("Calibrate to retrace the open beam. " + self.material.notice())

    def _edit(self):
        self.targets[self.mode.currentData()] = self.scale.value()
        if self.mode.currentData() == ("imaging", "camera"):
            self._image_targets[self._illumination] = self.scale.value()
        self.cancel()
        self.changed.emit(None)
        self.info.setText("Target changed. Calibrate to retrace the open beam.")

    def cancel(self):
        self._set_fields(None)
        self.crossovers.clear()
        self.crossovers.hide()
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.kill()
            worker.waitForFinished(3000)
            worker.deleteLater()
            self.info.setText("Projector calculation cancelled.")
        self.folder.setEnabled(False)
        self.output = None
        self.info.setToolTip("")
        self.apply.setEnabled(bool(self.mode.currentData()))

    def _set_fields(self, data):
        from temsim.gui.projector_fields import check_fields
        if self._field_dialog is not None:
            self._field_dialog.close()
        self._field_data = None
        tip = "Calibrate the installed linear projector to compare its four fields and pole sections."
        if self.material.currentData() == "linear" and data is not None:
            try:
                check_fields(data)
            except (KeyError, ValueError, TypeError, IndexError, OverflowError):
                tip = "This projection has no valid installed field profiles."
            else:
                self._field_data = data
                tip = "Compare DL, IL, P1 and P2 at the current calibration."
                if data["field"].get("post_objective"):
                    tip += " Select Show OL post-field to inspect the change downstream of the specimen."
                if "image_corrector" in data["calibration"]:
                    tip += " Select Image corrector for the transfer lens and multipole geometry."
        self.fields.setEnabled(self._field_data is not None)
        self.fields.setToolTip(tip)

    def _show_fields(self):
        from temsim.gui.projector_fields import ProjectorFieldsDialog
        if self._field_data is None:
            return
        if self._field_dialog is None:
            self._field_dialog = dialog = ProjectorFieldsDialog(self._field_data, self)

            def finished():
                self._field_dialog = None
                dialog.deleteLater()

            dialog.finished.connect(finished)
            dialog.show()
        else:
            self._field_dialog.raise_()
            self._field_dialog.activateWindow()

    def reset(self):
        self.cancel()
        self.inputs = None
        self.info.clear()
        self.setEnabled(False)

    def bind(self, manifest, profile, result, paths, incident=None, *, projection=None):
        from temsim.fem.projector import imaging_default
        self._illumination = result.get("illumination", {}).get("mode", "nano_probe")
        self.targets[("imaging", "camera")] = self._image_targets.get(self._illumination, imaging_default(result))
        self.inputs = manifest, profile, result, paths, incident
        self.setEnabled(True)
        if projection is None:
            self._switch()
        else:
            self.cancel()
            self._display(projection)

    def _display(self, out):
        _, profile, result, paths, _ = self.inputs
        mode, detector = self.mode.currentData()
        model = self.material.currentData()
        data, projected = load_projection(out, profile, result, paths, mode, detector, self.scale.value(), model=model)
        measured = data["validation"]
        value = (f"|A| {measured['a_norm']:,.2f} × · |B| {measured['b_norm_mm']:.4g} mm"
                 if mode == "imaging" else
                 f"|B| {measured['b_norm_mm']:.5g} mm · |A| {measured['a_norm']:.3g}")
        turned = f" · {data['turned']:,} turned back" if data.get("turned", 0) else ""
        planes = data["calibration"].get("intermediate_planes")
        images = ""
        if planes is not None:
            count = len(planes["images"])
            images = f" · {count} intermediate image{'s' if count != 1 else ''}"
        caption = post_field_caption(data)
        correction = f" · {caption}" if caption else ""
        cal = data["calibration"]
        if cal.get("band_optimized") and mode == "imaging":
            value += f" · Reference {cal['energy_ev']:,.3f} eV"
            correction += f" · {data['geometry']['pitch_um']:g} µm camera"
        self.info.setText(f"Paraxial check passed · {value}{images}{correction} · Open beam {data['detector_rays']:,} / "
                          f"{data['specimen_rays']:,} rays detected · {data['detector_pA']:.5g} pA · "
                          f"{data['blocked']:,} blocked · {data['missed']:,} missed{turned}")
        self.info.setToolTip(_projection_tooltip(data, model))
        survey = data.get("post_crossovers")
        if survey and survey["status"] == "MEASURED":
            waists = ", ".join(f"{row['z_mm']:.2f}" for row in survey["waists"]) or "none"
            angular = "unavailable" if planes is None else (
                ", ".join(f"{row['z_mm']:.2f}" for row in planes["diffraction"]) or "none")
            self.crossovers.setText(
                f"Post-specimen RMS crossovers ({survey['count']}, cyan)   {waists}     |     "
                f"Angular planes (A = 0)   {angular}     |     z in mm from tip, endpoints excluded")
            self.crossovers.setToolTip(
                f"{survey['rays']:,} common receiver hits. Current-weighted RMS about the centroid. "
                f"Both transverse widths expand on both sides with at least "
                f"{survey['min_shoulder_ratio']:g}× radial growth. Amber markers indicate specimen images (B = 0).")
            self.crossovers.show()
        elif survey:
            self.crossovers.setText(f"Post-specimen crossovers unresolved · {survey['reason']}")
            self.crossovers.setToolTip("")
            self.crossovers.show()
        self.output = out
        self.folder.setEnabled(True)
        self._set_fields(data)
        self.changed.emit((data, projected))

    def run(self):
        if not self.inputs:
            return
        self.cancel()
        self.changed.emit(None)
        option = self.mode.currentData()
        if option is None:
            self.info.clear()
            return
        mode, detector = option
        manifest, profile, result, paths, incident = self.inputs
        if not result["sample"]:
            self.info.setText("No specimen arrivals to project.")
            return
        self.apply.setEnabled(False)
        self.info.setText("Calibrating DL, IL, P1 and P2 and tracing the open beam… " + self.material.notice())
        out = application_cache_root("fem_projector") / uuid4().hex
        script = bundled_root() / "tools/nanoprobe_total_field/projector_trace.py"
        target = self.scale.value()
        beam = ["--incident", str(incident)] if incident else ["--reference"]
        args = ["-u", str(script), str(out), "--profile", str(manifest), "--mode", mode,
                "--detector", detector, "--target", str(target), *beam, *self.material.arguments()]
        self.worker = worker = QProcess(self)
        worker.setProcessChannelMode(QProcess.MergedChannels)

        def finished(code, status):
            if self.worker is not worker:
                return
            self.worker = None
            self.apply.setEnabled(True)
            worker.deleteLater()
            try:
                if code or status != QProcess.NormalExit:
                    log = bytes(worker.readAllStandardOutput()).decode(errors="replace").strip()
                    raise ValueError(log.splitlines()[-1][-420:] if log else worker.errorString())
                self._display(out)
            except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
                self.info.setText(f"Projection unavailable. {exc}")

        worker.finished.connect(finished)
        worker.errorOccurred.connect(lambda e: finished(1, QProcess.CrashExit)
                                     if e == QProcess.FailedToStart else None)
        worker.start(sys.executable, args)
