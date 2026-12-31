"""Independent downstream FEM worker, tied to the currently displayed incident rays."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import QProcess, QSignalBlocker, QTemporaryDir, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from temsim.branding import application_cache_root
from temsim.fem import normal_default, projection_state
from temsim.fem.profiles import load_profile
from temsim.fem.projector_options import MODELS, MODEL_HELP, check_projector_model
from temsim.fem.ray_paths import FEMRayPaths
from temsim.fem.relay import reference
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox
from temsim.gui.projector_fields import image_stages, post_field_caption
from temsim.paths import bundled_root


IMAGE = ("imaging", "camera")
PROBE_SCREEN = ("imaging", "flu_screen")
DIFFRACTION = ("diffraction", "camera")
PROJECTION_ERRORS = (ValueError, TypeError, KeyError, IndexError, OSError, BadZipFile, EOFError, OverflowError)


def _normal_b(profile, result):
    return projection_state.on_b_column(result, profile) or normal_default.matches_b_projector(result, profile)


def _orientation(cal):
    zoom = cal.get("zoom") or cal["diffraction_zoom"]
    label = f"{zoom['band']} · Image" if "zoom" in cal else "Diffraction"
    return (f"{label} rotation {zoom['rotation_deg']:+.5f}°"
            f" · Δ {zoom['angle_error_deg']:+.3g}°")


def _cone_label(survey):
    if survey.get("illumination_mode") == "micro_probe":
        return f"Microprobe α95 {survey['survey_cone_mrad']:.4g} mrad"
    return "Nanoprobe 30 mrad"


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
    if mount := data.get("sa_mount"):
        lines.append(f"Fixed SA station {mount['centre_mm']:.6f} mm"
                     f" · {mount['scope']}")
    if sa := cal.get("sa_plane"):
        lines.append(f"First image {sa['image_z_mm']:.6f} mm · {sa['magnification']:.4f}×"
                     f" · Δz {sa['error_mm']*1.e3:+.4g} µm · Pencil Δz {sa['pencil_error_mm']*1.e3:+.4g} µm")
    if zoom := cal.get("zoom") or cal.get("diffraction_zoom"):
        lines.append(f"{_orientation(cal)} from {zoom['target_rotation_deg']:+.5f}°")
        if "diffraction_zoom" in cal:
            lines.append(f"Measured camera length {data['validation']['b_norm_mm']:.8f} mm")
            if survey := data.get("diffraction_survey"):
                lines.append(f"Chief rays · {survey['usable_mrad']:.5g} mrad · {survey['azimuths']} azimuths"
                             " · ≤ 1% radial error · ≤ 0.1° angular error")
                lines.append(f"Clear semiangle includes the sampled D95 {survey['diameter95_nm']:.5g} nm"
                             f" and α95 {survey['alpha95_mrad']:.5g} mrad.")
        if adapter := data.get("camera_adapter"):
            lines.append(f"Camera tube {adapter['start_mm']:.2f}–{adapter['end_mm']:.2f} mm"
                         f" · Wall {adapter['wall_mm']:.2f} mm · {adapter['scope']}")
            if "dpa_radius_mm" in adapter:
                lines.append(f"Fixed DPA Ø {2*adapter['dpa_radius_mm']:g} mm at {adapter['dpa_z_mm']:.2f} mm"
                             f" · Plate Ø {2*adapter['dpa_plate_radius_mm']:g} × {adapter['dpa_thickness_mm']:g} mm")
        if "zoom_survey" in data:
            survey = data["zoom_survey"]
            lines.append(f"Chief-ray field diameter at specimen {survey['effective_diameter_um']:.5g} µm"
                         f" · {survey['azimuths']} azimuths · ≤ {survey['radial_tolerance']:.3%} radial error"
                         f" · ≤ {survey['angular_tolerance_deg']:g}° angular error")
            if cone := survey.get("survey_cone", survey.get("normal_cone")):
                lines.append(f"Field edge at {_cone_label(survey)} · {cone['hits']}/{cone['rays']} camera hits")
                if cone["hits"]:
                    lines.append(f"Maximum displacement from chief ray · {cone['max_offset_nm']:.5g} nm at specimen")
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
            lines.append("The open beam uses the original camera. Si [110] TEM has separate exposure settings.")
        if cal.get("physical_objective"):
            profile = data["field"]["post_objective"]
            leak = profile["leakage"]
            lines.append(f"OL cartridge   ·   Sample increment {leak['sample_T']:+.5g} T"
                         f"   ·   Upstream peak {leak['upstream_peak_T']:.5g} T")
            lines.append("The same OL series current sets the incident and projected fields.")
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
            if currents := stage.get("winding_currents_a"):
                lines.extend(f"{key}   {value:+.10g} A" for key, value in currents.items() if " " in key)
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
        previous = 1.
        for i, plane in enumerate(planes["images"], 1):
            current = abs(plane["a"])
            lines.append(f"Image {i}   z = {plane['z_mm']:.4f} mm   |A| = {current:,.5g} ×"
                         f"   Stage {current/previous:.5g} ×")
            previous = current
        if "zoom" in cal:
            lines.append(f"Final stage to camera   {abs(cal['a'])/previous:.5g} ×")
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
    source_mode = (result.get("illumination") or {}).get("mode", "nano_probe")
    family = projection_state.family_of(data)
    if "illumination_mode" in data and data["illumination_mode"] != source_mode:
        raise ValueError("Projection belongs to a different incident illumination")
    manual = data.get("manual_projector") is True
    if manual:
        from temsim.fem.projector_mesh import verify_receipt
        from temsim.fem.projector import objective_current
        if cal["currents_a"]["OL"] != objective_current(profile, result):
            raise ValueError("The objective current differs across the specimen")
        from temsim.fem.sa_mount import validate_mount
        if not _normal_b(profile, result) or not data.get("incident_landings_sha256"):
            raise ValueError("Manual projection requires a current Normal B beam")
        projection_state.freeze_projection(data)
        verify_receipt(data)
        validate_mount(data)
        if detector == "camera" or family == "wide":
            from temsim.fem.camera_adapter import validate_adapter
            validate_adapter(data)
    tem_diff = False
    if (not manual and mode == "diffraction" and model == "linear" and family == "wide"
            and _normal_b(profile, result)):
        from temsim.fem.diffraction_zoom import LENGTHS, validate_diffraction
        tem_diff = (detector == "camera" and target in LENGTHS) or (detector == "flu_screen" and target == 50.)
        if tem_diff:
            if "diffraction_zoom" not in cal:
                raise ValueError("Missing TEM camera length calibration. Recalibrate.")
            validate_diffraction(data)
            if ((survey := data.get("diffraction_survey"))
                    and (survey["alpha95_mrad"] != result["geometric_probe"]["alpha95_mrad"]
                         or survey["diameter95_nm"] != result["geometric_probe"]["d95_nm"])):
                raise ValueError("Diffraction field survey differs from the active illumination")
    if not tem_diff and ("diffraction_zoom" in cal or "diffraction_survey" in data):
        raise ValueError("Diffraction calibration and selected beam or receiver disagree.")
    if cal.get("fixed_image_insert"):
        from temsim.fem.projector_zoom import probe_diffraction_readout
        from temsim.fem.projector_mesh import verify_receipt
        if family != "standard" or model != "linear":
            raise ValueError("The frozen Nanoprobe insert belongs to a different beam or material")
        probe_diffraction_readout(cal, data["validation"])
        verify_receipt(data)
        if detector == "camera":
            from temsim.fem.camera_adapter import validate_adapter
            validate_adapter(data)
    screen = (mode, detector) == PROBE_SCREEN
    if not manual and screen and model == "linear" and _normal_b(profile, result):
        from temsim.fem.projector_zoom import probe_screen_readout
        from temsim.fem.projector_mesh import verify_receipt
        if cal.get("probe_screen") != probe_screen_readout(cal, data["validation"]):
            raise ValueError("Missing or stale fluorescent screen imaging calibration")
        verify_receipt(data)
        if family == "wide":
            from temsim.fem.camera_adapter import validate_adapter
            validate_adapter(data)
    elif "probe_screen" in cal:
        raise ValueError("Screen calibration does not match this receiver")
    imaging = not manual and (mode, detector) == IMAGE and model == "linear" and _normal_b(profile, result)
    if imaging or "zoom" in cal:
        from temsim.fem.projector_zoom import TARGETS, readout
        preset = imaging and target in TARGETS
        if (preset != ("zoom" in cal)
                or preset and (cal["target"] != target or cal["zoom"] != readout(
                    cal, data["validation"], illumination_mode=projection_state.table_for(family)))):
            raise ValueError("Projection lacks a matching Normal B magnification calibration. Recalibrate.")
        if preset:
            from temsim.fem.camera_adapter import validate_adapter
            validate_adapter(data)
        survey = data.get("zoom_survey")
        if survey is not None and (not preset or survey["target"] != target
                                   or survey.get("illumination_mode", "nano_probe") != source_mode
                                   or (survey.get("illumination_mode") == "micro_probe"
                                       and survey["survey_cone_mrad"] != result["geometric_probe"]["alpha95_mrad"])
                                   or survey["target_rotation_deg"] != cal["zoom"]["target_rotation_deg"]):
            raise ValueError("The field survey differs from the selected imaging calibration")
    if not manual and not tem_diff and (cal.get("physical_objective") or "zoom" in cal):
        from temsim.fem.sa_mount import KEY, validate_mount
        from temsim.fem.sa_plane import validate_sa
        validate_mount(data)
        if (mode == "diffraction" or "zoom" in cal or "probe_screen" in cal
                or any(s["key"] == KEY for s in data["geometry"]["stops"])):
            validate_sa(cal, data["geometry"]["planes_mm"])
    path = folder / "paths.npz"
    if (data["reference"] != reference(profile) or data["incident_sha256"] != result["field_sha256"]
            or ("illumination" in result and (not result.get("landings_sha256")
                or data.get("incident_landings_sha256") != result["landings_sha256"]))
            or data["validation"]["status"] != ("MEASURED" if manual else "PASS") or cal["mode"] != mode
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


class CameraMatch(QCheckBox):
    """One reversible camera transition. An edit recomputes the nearest preset."""

    def __init__(self, *, checked):
        super().__init__("Auto match")
        self.setChecked(checked)
        self.setToolTip("On a camera mode change, minimize the Euclidean distance between signed "
                        "winding currents. Switch straight back to restore the original setting. "
                        "Selecting a new preset starts a new match.")
        self.preview = QLabel()
        self.preview.setToolTip(self.toolTip())
        self._next_setting = None
        self.restore = None

    def sync(self, option, value, *, restore=None):
        """Preview the next camera target, including the exact reverse of a many-to-one match."""
        self._next_setting = None
        self.restore = restore
        self.preview.hide()
        if self.isHidden() or not self.isChecked():
            return
        if value is None:
            self.preview.setText("Custom · manual")
            self.preview.setToolTip("Choose calibrated values in both modes to resume matching.")
            self.preview.show()
            return
        other = DIFFRACTION if option == IMAGE else IMAGE
        if restore is None:
            from temsim.fem.diffraction_zoom import nearest
            try:
                target, distance = nearest(option[0], value)
            except PROJECTION_ERRORS as exc:
                self.preview.setText("Match unavailable")
                self.preview.setToolTip(str(exc))
                self.preview.show()
                return
        else:
            target, distance = restore
        self._next_setting = other, target, distance
        label = f"{target:,.0f} mm" if other == DIFFRACTION else f"{target:,.0f}×"
        prefix = "Return" if restore else "Nearest"
        self.preview.setToolTip(self.toolTip())
        self.preview.setText(f"{prefix} {label} · ‖ΔI‖ {distance:.3g} A")
        self.preview.show()

    def transition(self, option, origin):
        if self._next_setting and self._next_setting[0] == option:
            _, target, distance = self._next_setting
            return target, (origin, distance)
        return None, None


class ProjectorBar(QWidget):
    changed = Signal(object)
    preview_ready = Signal(object)
    prepare_live = Signal(object)
    job_finished = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None
        self.inputs = self.output = None
        self._camera_outputs = {}
        self._basis_session = None
        self._field_data = self._field_dialog = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel("Projector"))
        # Keep the legacy (mode, focus plane) preset keys for file and session
        # compatibility. Neither selector chooses the instrument readout.
        self.mode = WheelSafeComboBox(self)
        self.mode.hide()
        self.projection = WheelSafeComboBox()
        self.projection.setAccessibleName("Projection mode")
        self.projection.setToolTip("Imaging relays the objective image. Diffraction relays its back focal plane.")
        self.projection.addItem("Diffraction", "diffraction")
        self.projection.addItem("Imaging", "imaging")
        self.projection.addItem("Illumination only", None)
        self.reference_plane = WheelSafeComboBox()
        self.reference_plane.setAccessibleName("Projection focus plane")
        self.reference_plane.setToolTip("Calibrate the lenses for this plane. Use Readout to change detector without refocusing.")
        self.reference_plane.addItem("Focus at screen", "flu_screen")
        self.reference_plane.addItem("Focus at camera", "camera")
        self.reference_plane.addItem("Focus at HAADF", "haadf")
        self.projection.currentIndexChanged.connect(self._choose_projection)
        self.reference_plane.currentIndexChanged.connect(self._choose_projection)
        for name, option in (("Diffraction · fluorescent screen", ("diffraction", "flu_screen")),
                             ("Imaging · camera", IMAGE),
                             ("Diffraction · HAADF", ("diffraction", "haadf")),
                             ("Illumination only", None),
                             ("Diffraction · camera", DIFFRACTION),
                             ("Imaging · fluorescent screen", PROBE_SCREEN)):
            self.mode.addItem(name, option)
        self.scale = WheelSafeDoubleSpinBox()
        self.scale.setKeyboardTracking(False)
        self.zoom = WheelSafeComboBox()
        self.zoom.setAccessibleName("Normal B imaging band and magnification")
        self.zoom.setToolTip("Select an imaging preset to retrace the current specimen arrivals. "
                             "Custom targets use the general projector without a common orientation constraint.")
        self.length = WheelSafeComboBox()
        # Both selectors are populated after the first show, when the beam is bound.
        for combo in (self.zoom, self.length):
            combo.setSizeAdjustPolicy(combo.SizeAdjustPolicy.AdjustToContents)
        self.length.setAccessibleName("TEM diffraction camera length")
        self.length.setToolTip("Calibrated camera lengths share the imaging orientation and SA plane. "
                               "Custom lengths use the general projector.")
        self.auto_match = CameraMatch(checked=True)
        self.match = self.auto_match.preview
        self._normal_b = False
        self.sa = WheelSafeComboBox()
        self.sa.setAccessibleName("Selected-area aperture")
        self.sa.setToolTip("Insert a physical foil at the fixed first image in calibrated imaging "
                           "and diffraction presets.")
        self.sa.addItem("SA aperture · out", None)
        for diameter in (20, 50, 100, 200, 400):
            self.sa.addItem(f"SA aperture · {diameter} µm", diameter)
        self.material = ProjectorModelBox()
        self.apply = QPushButton("Calibrate")
        self.apply.setToolTip("Always recompute this projection. Returning to a previously run projection "
                              "preset rechecks its files and reuses it for the same incident beam.")
        self.folder = QPushButton("Projection files")
        self.folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))))
        for widget in (self.projection, self.reference_plane, self.zoom, self.length, self.scale, self.auto_match, self.match,
                       self.sa, self.apply, self.folder):
            row.addWidget(widget)
        self.readout_row = QHBoxLayout()
        row.addLayout(self.readout_row)
        row.addStretch()
        model = QHBoxLayout()
        layout.addLayout(model)
        self.relay = WheelSafeComboBox()
        self.relay.setAccessibleName("Projection relay")
        self.relay.setToolTip("Choose the projection calibration and physical outlet independently of illumination. "
                              "Standard uses the high-angle insert. Wide-field provides the full TEM length series.")
        for key, name in projection_state.FAMILIES.items():
            self.relay.addItem(name, key)
        model.addWidget(self.relay)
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
        self.targets = self._defaults(100000.)
        self._illumination = "nano_probe"
        self._relay_initialized = False
        self._held = None
        self._live_projection_inputs = None
        self._pending_edit = False
        self._targets_by_context = {(self.relay.currentData(), self.material.currentData()): self.targets}
        self._switch()
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.zoom.currentIndexChanged.connect(self._select_preset)
        self.length.currentIndexChanged.connect(self._select_preset)
        self.auto_match.toggled.connect(self._sync_match)
        self.sa.currentIndexChanged.connect(self.run)
        self.scale.valueChanged.connect(self._edit)
        self.material.currentIndexChanged.connect(self._model_changed)
        self.relay.currentIndexChanged.connect(self._relay_changed)
        self.apply.clicked.connect(self.run)
        self.reset()

    def _sync_zoom(self, *, restore=None):
        option = self.mode.currentData()
        installed = self._normal_b and self.material.currentData() == "linear"
        image = installed and option == IMAGE
        self.relay.setVisible(installed)
        tem = installed and self.relay.currentData() == "wide" and option in (IMAGE, DIFFRACTION)
        self.zoom.setVisible(image)
        self.length.setVisible(tem and option == DIFFRACTION)
        self.auto_match.setVisible(tem)
        if image:
            with QSignalBlocker(self.zoom):
                if not self.zoom.count():
                    from temsim.fem.projector_zoom import TARGETS
                    for target, band in TARGETS.items():
                        self.zoom.addItem(f"{band} · {target:,}×", target)
                    self.zoom.addItem("Custom…", None)
                index = self.zoom.findData(int(self.scale.value()))
                self.zoom.setCurrentIndex(self.zoom.count()-1 if index < 0 else index)
        if not self.length.isHidden():
            with QSignalBlocker(self.length):
                if not self.length.count():
                    from temsim.fem.diffraction_zoom import LENGTHS
                    for target in LENGTHS:
                        self.length.addItem(f"{target:,} mm", target)
                    self.length.addItem("Custom…", None)
                target = self.scale.value()
                index = self.length.findData(int(target)) if target.is_integer() else -1
                self.length.setCurrentIndex(self.length.count()-1 if index < 0 else index)
        self.scale.setVisible(all(combo.isHidden() or combo.currentData() is None
                                  for combo in (self.zoom, self.length)))
        self._sync_sa()
        self._sync_match(restore=restore)

    def _sync_sa(self):
        from temsim.fem.projector_zoom import TARGETS
        option = self.mode.currentData()
        image = option == IMAGE and self.zoom.currentData() in TARGETS
        diff = (self.length.currentData() is not None if not self.length.isHidden()
                else option in (("diffraction", "flu_screen"), DIFFRACTION) and self.scale.value() == 50.)
        self.sa.setVisible(self.sa.currentData() is not None or
                           (self._normal_b and self.material.currentData() == "linear"
                            and (image or diff or option == PROBE_SCREEN)))

    def _select_preset(self):
        combo = self.zoom if self.mode.currentData() == IMAGE else self.length
        if combo.isHidden():
            return
        target = combo.currentData()
        if target is None:
            # Editing alone leaves the last physical preset and its foil in place.
            self.scale.show()
            self._sync_match()
            self.scale.setFocus()
            self.scale.selectAll()
            return
        with QSignalBlocker(self.scale):
            self.scale.setValue(target)
        self.targets[self.mode.currentData()] = target
        self._sync_zoom()
        self.run(reuse=True)

    def _sync_match(self, *, restore=None):
        target = self.scale.value() if self.scale.isHidden() else None
        if not self.auto_match.isHidden():
            from temsim.fem.diffraction_zoom import LENGTHS, TARGETS
            if self.targets[IMAGE] not in TARGETS or self.targets[DIFFRACTION] not in LENGTHS:
                target = None
        self.auto_match.sync(self.mode.currentData(), target, restore=restore)

    def _choose_projection(self):
        mode = self.projection.currentData()
        plane = self.reference_plane.currentData()
        key = (mode, plane) if mode else None
        for i in range(self.mode.count()):
            if self.mode.itemData(i) == key:
                self.mode.setCurrentIndex(i)
                return
        self._sync_projection_selectors()

    def _sync_projection_selectors(self):
        key = self.mode.currentData()
        with QSignalBlocker(self.projection), QSignalBlocker(self.reference_plane):
            self.projection.setCurrentIndex(self.projection.findData(key[0]) if key else 2)
            if key:
                self.reference_plane.setCurrentIndex(self.reference_plane.findData(key[1]))
        focus = self.reference_plane.currentData()
        self.reference_plane.setEnabled(key is not None)
        self.reference_plane.model().item(2).setEnabled(key not in (IMAGE, PROBE_SCREEN))
        self.projection.model().item(1).setEnabled(focus in ("camera", "flu_screen"))

    def _mode_changed(self):
        option = self.mode.currentData()
        target, restore = self.auto_match.transition(option, self.scale.value())
        if target is not None:
            self.targets[option] = target
        self._switch(restore=restore)

    def _switch(self, *, retrace=True, restore=None, rebind=False):
        self._sync_projection_selectors()
        option = self.mode.currentData()
        self.scale.setEnabled(bool(option) and option != PROBE_SCREEN)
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
        self._sync_zoom(restore=restore)
        if self.inputs and retrace:
            self.run(reuse=True, rebind=rebind)
        else:
            self._set_fields(None)

    def _relay_changed(self):
        self._relay_initialized = True
        self._camera_outputs.clear()
        self._model_changed()

    def _model_changed(self):
        self._pending_edit = bool(self.inputs)
        self.cancel()
        self.changed.emit(None)
        if self.inputs:
            self._select_context(self.inputs[2])
            self._switch(retrace=False)
        self.info.setText("Calibrate to retrace the open beam. " + self.material.notice())

    def _edit(self):
        self._pending_edit = bool(self.inputs)
        self.targets[self.mode.currentData()] = self.scale.value()
        self._sync_zoom()
        self.cancel()
        self.changed.emit(None)
        general = any(not control.isHidden() and control.currentData() is None for control in (self.zoom, self.length))
        self.info.setText("Custom target. Calibrate the general projector without an orientation constraint."
                          if general else "Target changed. Calibrate to retrace the open beam.")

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
        if worker is not None:
            self.job_finished.emit(False)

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
        self._camera_outputs.clear()
        self.inputs = None
        self._live_projection_inputs = None
        # Detach invalid rays without touching the relay, camera return path or lens settings.
        self.info.clear()
        self.setEnabled(False)

    @staticmethod
    def _defaults(image):
        from temsim.fem.projector_zoom import SCREEN_MAGNIFICATION
        return {DIFFRACTION: 50., IMAGE: image, PROBE_SCREEN: float(SCREEN_MAGNIFICATION), ("diffraction", "haadf"): 50., ("diffraction", "flu_screen"): 50.}

    def _select_context(self, result, *, supplied=False):
        from temsim.fem.projector import imaging_default
        self._illumination = result.get("illumination", {}).get("mode", "nano_probe")
        if not self._relay_initialized and self._normal_b:
            with QSignalBlocker(self.relay):
                self.relay.setCurrentIndex(self.relay.findData(projection_state.initial_family(self._illumination)))
            self._relay_initialized = True
        key = self.relay.currentData(), self.material.currentData()
        self.targets = self._targets_by_context.setdefault(key, self._defaults(imaging_default(result, key[0])))
        if supplied and self.mode.currentData() is not None:
            self.targets[self.mode.currentData()] = self.scale.value()

    def bind(self, manifest, profile, result, paths, incident=None, *, projection=None):
        self._camera_outputs.clear()
        self._normal_b = _normal_b(profile, result)
        self._select_context(result, supplied=projection is not None)
        self.inputs = manifest, profile, result, paths, incident
        self.setEnabled(True)
        self._switch(retrace=projection is None, restore=self.auto_match.restore, rebind=True)
        if projection is not None:
            self.cancel()
            self.changed.emit(None)
            self._display(projection)

    def _controls(self):
        return (self.material.currentData(), self.relay.currentData(), self.mode.currentData(),
                self.scale.value(), self.sa.currentData())

    def _camera_key(self):
        if self.inputs and self.inputs[4]:
            result, option = self.inputs[2], self.mode.currentData()
            if (result.get("landings_sha256") and option and option[1] in ("camera", "flu_screen")
                    and (result.get("illumination") or {}).get("mode") in ("nano_probe", "nano_probe_large_angle")):
                return ("nano", self.material.currentData(), option, self.scale.value(), self.sa.currentData())
        # Only the two calibrated TEM camera selectors expose Auto match.
        # Scope the file index to this bind, even for identical field hashes.
        if self.auto_match.isHidden() or not self.scale.isHidden():
            return None
        return self.mode.currentData(), self.scale.value(), self.sa.currentData()

    def _display(self, out, *, reuse=False, expected=None):
        _, profile, result, paths, _ = self.inputs
        mode, detector = self.mode.currentData()
        model = self.material.currentData()
        data, projected = load_projection(out, profile, result, paths, mode, detector, self.scale.value(), model=model)
        if expected is not None and projection_state.freeze_projection(data) != expected:
            raise ValueError("The projector response differs from the requested drives or hardware")
        if "projection_family" in data and projection_state.family_of(data) != self.relay.currentData():
            raise ValueError("The projection belongs to a different relay")
        foil = next((s for s in data["geometry"].get("stops", ()) if s["key"] == "selected_area_aperture"), None)
        diameter = 2000.*foil["radius_mm"] if foil else None
        if self.sa.currentData() != diameter:
            raise ValueError("Stored projection uses a different SA aperture")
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
        if sa := data["calibration"].get("sa_plane"):
            images += f" · SA at image 1 · {sa['aperture_z_mm']:.6f} mm"
            if self.sa.currentData() is not None:
                images += f" · Selected Ø {self.sa.currentData()/sa['magnification']:.4g} µm at specimen"
        caption = post_field_caption(data)
        correction = f" · {caption}" if caption else ""
        cal = data["calibration"]
        if "zoom" in cal or "diffraction_zoom" in cal:
            value += f" · {_orientation(cal)}"
            if survey := data.get("diffraction_survey"):
                if survey.get("bundles") and not survey["bundles"][0]["transmitted"]:
                    value += f" · Chief ±{survey['usable_mrad']:.5g} mrad · D95 cone clipped on axis"
                elif survey.get("clear_mrad") is not None:
                    value += f" · Clear semiangle {survey['clear_mrad']:.5g} mrad"
            if adapter := data.get("camera_adapter"):
                if "dpa_radius_mm" in adapter:
                    value += (f" · TEM exit Ø {2*adapter['throat_radius_mm']:g} mm"
                              f" · DPA Ø {2*adapter['dpa_radius_mm']:g} mm"
                              f" · Camera tube Ø {2*adapter['inner_radius_mm']:g} mm")
                else:
                    value += f" · BF → camera tube Ø {2*adapter['inner_radius_mm']:g} mm"
            if "zoom_survey" in data:
                value += f" · Chief-ray Ø {data['zoom_survey']['effective_diameter_um']:.4g} µm"
                field = data["zoom_survey"]
                clear = field.get("clear_diameter_um", field.get("clear_30mrad_diameter_um"))
                if clear is not None:
                    value += f" · {_cone_label(field)} clear Ø {clear:.4g} µm"
        elif cal.get("fixed_image_insert"):
            from temsim.fem.projector_zoom import probe_diffraction_readout
            axis = probe_diffraction_readout(cal, measured)
            value += f" · Fixed corrector · Rotation {axis['rotation_deg']:+.5f}°"
        elif "probe_screen" in cal:
            value += f" · Screen rotation {cal['probe_screen']['rotation_deg']:+.5f}°"
        elif (mode == "imaging" or not self.length.isHidden()) and self._normal_b and model == "linear":
            value += " · Custom projection (orientation unconstrained)"
        if cal.get("band_optimized") and mode == "imaging":
            value += f" · Reference {cal['energy_ev']:,.3f} eV"
            if detector == "camera":
                correction += f" · {data['geometry']['pitch_um']:g} µm camera"
        status = ("Manual currents · uncalibrated" if data.get("manual_projector") else
                  "Rechecked session result" if reuse else
                  "Lens currents held" if data.get("held_projector") else "Paraxial check passed")
        self.info.setText(f"{status} · {value}{images}{correction} · Open beam {data['detector_rays']:,} / "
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
        self._held = ((self._controls(), projection_state.freeze_projection(data))
                      if "projection_family" in data else None)
        self._live_projection_inputs = (self.inputs if self._held and self.inputs[4] and cal.get("physical_objective") else None)
        self._pending_edit = False
        self.output = out
        self.folder.setEnabled(True)
        self._set_fields(data)
        if not data.get("manual_projector") and (key := self._camera_key()) is not None:
            self._camera_outputs[key] = out
        self.changed.emit((data, projected))

    def run(self, *, reuse=False, rebind=False, manual_setting=None):
        if not self.inputs:
            return
        if not self.scale.isHidden() and any(not c.isHidden() for c in (self.zoom, self.length)):
            self._sync_zoom()
        self.cancel()
        self.changed.emit(None)
        option = self.mode.currentData()
        if option is None:
            self.info.clear()
            return
        if rebind and self._pending_edit:
            self.info.setText("Projection edit pending. Select Calibrate to apply it to the new beam.")
            return
        self._pending_edit = False
        mode, detector = option
        manifest, profile, result, paths, incident = self.inputs
        if not result["sample"]:
            self.info.setText("No specimen arrivals to project.")
            return
        if (key := self._camera_key()) is not None:
            prior = self._camera_outputs.pop(key, None)
            if reuse and prior is not None:
                try:
                    self._display(prior, reuse=True)
                    return
                except PROJECTION_ERRORS:
                    # A missing or stale result cannot stand in for a new solve.
                    self.cancel()
        self.apply.setEnabled(False)
        setting = next((combo.currentText() + " · " for combo in (self.zoom, self.length) if not combo.isHidden()), "")
        held = self._held[1] if rebind and self._held and self._held[0] == self._controls() else None
        if manual_setting is not None:
            held = manual_setting
        elif held and self._normal_b and self.material.currentData() == "linear":
            # The newly accepted beam fixes the one series OL winding. Keep
            # the downstream drive settings, but remeasure the relay when
            # the same winding changes its post-specimen field.
            ol = result.get("illumination", {}).get("lenses_A", {}).get("OL")
            if ol is not None and held["currents_a"]["OL"] != ol:
                held = projection_state.edit_drives(held, {"OL": ol})
        action = ("Tracing at manual projector currents… " if held and held.get("manual_projector") else
                  "Tracing the new beam at the existing lens currents… " if held is not None else
                  "Calibrating DL, IL, P1 and P2 and tracing the open beam… ")
        self.info.setText(setting + action + self.material.notice())
        out = application_cache_root("fem_projector") / uuid4().hex
        script = bundled_root() / "tools/nanoprobe_total_field/projector_trace.py"
        target = self.scale.value()
        beam = ["--incident", str(incident)] if incident else ["--reference"]
        args = ["-u", str(script), str(out), "--profile", str(manifest),
                "--projection-family", self.relay.currentData(), "--mode", mode,
                "--detector", detector, "--target", str(target), *beam, *self.material.arguments()]
        if self._normal_b and self.material.currentData() == "linear":
            if self._basis_session is None:
                self._basis_session = QTemporaryDir()
            if self._basis_session.isValid():
                args.extend(["--session-basis", self._basis_session.path()])
        if held is not None:
            args.extend(["--held-projection", json.dumps(held, allow_nan=False, separators=(",", ":"))])
        # Legacy geometric references have no verified Nanoprobe population.
        # The selector's fallback mode alone cannot identify a specimen wave.
        if (incident and (result.get("illumination") or {}).get("mode") in ("nano_probe", "nano_probe_large_angle")
                and mode in ("imaging", "diffraction") and detector in ("flu_screen", "camera")):
            args.append("--record-receiver")
        self.worker = worker = QProcess(self)
        worker.setProcessChannelMode(QProcess.MergedChannels)
        log_tail = bytearray()
        if "--session-basis" in args and incident and (held is not None or detector in ("camera", "flu_screen")):
            preview = Path(self._basis_session.path()) / ("preview-" + out.name)
            args.extend(["--live-preview", str(preview)])
            request = self._controls()
            inputs = self.inputs

            def read_progress():
                if worker is not self.worker:
                    return
                while worker.canReadLine():
                    line = bytes(worker.readLine())
                    log_tail.extend(line)
                    del log_tail[:-2000]
                    if (line.strip() != b"LIVE_PREVIEW_READY" or inputs is not self.inputs
                            or request != self._controls()):
                        continue
                    try:
                        from temsim.fem.projector_preview import load_live_preview
                        packet = load_live_preview(preview, profile, result, paths, mode, detector,
                                                   target, expected=held)
                    except PROJECTION_ERRORS:
                        continue
                    finally:
                        for filename in ("preview.npz", "preview.sha256"):
                            try:
                                (preview / filename).unlink(missing_ok=True)
                            except OSError:
                                pass
                    if held is None:
                        self.prepare_live.emit(packet)
                    else:
                        self.preview_ready.emit(packet)

            worker.readyReadStandardOutput.connect(read_progress)
        if self.sa.currentData() is not None:
            args.extend(["--selected-area-um", str(self.sa.currentData())])

        def finished(code, status):
            if self.worker is not worker:
                return
            self.worker = None
            self.apply.setEnabled(True)
            worker.deleteLater()
            accepted = False
            try:
                if code or status != QProcess.NormalExit:
                    log = (bytes(log_tail) + bytes(worker.readAllStandardOutput())).decode(errors="replace").strip()
                    raise ValueError(log.splitlines()[-1][-420:] if log else worker.errorString())
                self._display(out, expected=held)
                accepted = True
            except PROJECTION_ERRORS as exc:
                self.info.setText(f"Projection unavailable. {exc}")
            finally:
                self.job_finished.emit(accepted)

        worker.finished.connect(finished)
        worker.errorOccurred.connect(lambda e: finished(1, QProcess.CrashExit)
                                     if e == QProcess.FailedToStart else None)
        worker.start(sys.executable, args)
