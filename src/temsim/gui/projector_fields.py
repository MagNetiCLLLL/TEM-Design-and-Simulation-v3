"""Read-only field and pole comparisons from one installed FEM projection."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from temsim.fem.projector_options import check_projector_model
from temsim.fem.image_column import BAND_CENTRES, CENTRES, DODECA, JOINT_CENTRES, REVISION, ROUND
from temsim.gui.objective_cartridge_view import check_cartridge

LENSES = ("DL", "IL", "P1", "P2")
HEADERS = ("Lens", "Drive\nA", "Peak Bz\nT", "FWHM\nmm", "Gap\nmm", "Upper bore\nradius (mm)",
           "Lower bore\nradius (mm)", "Coil length\nmm", "Turns")


def image_stages(stage):
    """Keep original and shielded insert receipts distinct."""
    if stage.get("revision") == REVISION:
        if "auxiliary_hexapoles" in stage:
            return tuple(BAND_CENTRES)
        return tuple(JOINT_CENTRES)
    if stage.get("revision") is None:
        return tuple(CENTRES)
    raise ValueError("Unknown image corrector revision")


def _check_chromatic_trim(cal, profile, z, delta):
    """Link the fitted imaging coefficients to the actual downstream field."""
    from temsim.fem.post_objective import COEFFICIENTS_T, modes

    corrector = cal.get("image_corrector", {})
    flag = cal.get("chromatic_trim", False)
    if flag is False and "post_axis_T" not in corrector and profile.get("design") != "chromatic-imaging-v1":
        return False
    if (flag is not True or cal.get("mode") != "imaging" or cal.get("band_optimized") is not True
            or "auxiliary_hexapoles" not in corrector or profile.get("design") != "chromatic-imaging-v1"):
        raise ValueError("Inconsistent chromatic trim identity")
    settings = np.asarray(corrector.get("post_axis_T"), dtype=float)
    if (settings.shape != (len(COEFFICIENTS_T),) or not np.isfinite(settings).all()
            or not np.array_equal(settings, profile.get("axis_coefficients_T"))):
        raise ValueError("Mismatched chromatic trim coefficients")
    expected = modes(z-z[0], np.zeros(1))[:, 0, :] @ settings
    if not np.allclose(expected, delta, rtol=1.e-10, atol=1.e-10):
        raise ValueError("Recorded field differs from the chromatic trim")
    return True


def post_field_caption(data):
    """Check the projection record before showing its post-field or correction state."""
    cal = data.get("calibration", {})
    field = data.get("field", {})
    physical = cal.get("branch") == "normal-b-projection-v3"
    from temsim.fem.projection_state import family_of
    multipoles = cal.get("mode") == "imaging"
    manual = data.get("manual_projector") is True
    if manual:
        # Incremental edits may excite just one of the installed multipoles.
        from temsim.fem.projection_state import freeze_projection
        freeze_projection(data)
    if cal.get("probe_screen"):
        if not physical or not multipoles or cal.get("detector") != "flu_screen":
            raise ValueError("Invalid imaging screen relay")
        multipoles = family_of(data) == "standard"
    if cal.get("fixed_image_insert"):
        from temsim.fem.projector_zoom import probe_diffraction_readout
        if not physical or not cal.get("physical_objective") or family_of(data) != "standard":
            raise ValueError("Frozen image insert requires the standard projection relay")
        probe_diffraction_readout(cal, data["validation"])
        multipoles = True
    zoom = cal.get("zoom")
    if zoom is not None:
        from temsim.fem.projector_zoom import BANDS
        if (not isinstance(zoom, dict) or not physical or not cal.get("physical_objective") or not multipoles
                or cal["target"] not in BANDS.get(zoom.get("band"), ())
                or type(zoom.get("multipoles_enabled")) is not bool):
            raise ValueError("Invalid Normal B imaging preset")
        multipoles = zoom["multipoles_enabled"]
    if (physical != ("image_corrector" in cal) or physical != ("image_insert" in field)
            or (physical and "cs_corrector" in cal)
            or (not physical and (cal.get("chromatic_trim") or cal.get("physical_objective")))):
        raise ValueError("Inconsistent image corrector identity")
    if not physical and cal.get("branch") != "normal-b-projection-v2":
        if "post_objective" in field or "cs_corrector" in cal:
            raise ValueError("Missing post-field calibration identity")
        return ""
    geometry = data["geometry"]
    profile = field["post_objective"]
    z, old, new = (np.asarray(profile[k], dtype=float) for k in ("z_mm", "before_t", "after_t"))
    if (z.ndim != 1 or len(z) < 3 or old.shape != z.shape or new.shape != z.shape
            or not np.isfinite([z, old, new]).all() or not np.all(np.diff(z) > 0)
            or not math.isclose(z[0], geometry["sample_z_mm"], abs_tol=1.e-7, rel_tol=0.)
            or z[-1] >= geometry["detector_z_mm"]):
        raise ValueError("Invalid post-field profile or specimen handoff")
    cartridge = check_cartridge(cal, geometry, profile, new-old)
    if not cartridge and not math.isclose(old[0], new[0], abs_tol=1.e-9, rel_tol=0.):
        raise ValueError("Invalid specimen handoff for ideal post-field")
    if ("main_A" in profile and profile["main_A"] != cal["currents_a"]["OL"]
            or "peak_axis_trim_T" in profile and not math.isclose(
                np.max(np.abs(new-old)), profile["peak_axis_trim_T"], abs_tol=1.e-10)):
        raise ValueError("Stale OL excitation or trim amplitude")
    if physical:
        chromatic = _check_chromatic_trim(cal, profile, z, new-old)
        correction = cal["image_corrector"]
        centres, drives = correction["z_mm"], correction["currents_a"]
        installed = field["image_insert"]
        keys = image_stages(correction)
        if cartridge and "HX1" not in keys:
            raise ValueError("Cartridge requires the complete joint magnetic solve")
        if set(keys) != centres.keys() or drives.keys() != centres.keys():
            raise ValueError("Inconsistent image corrector position or current")
        positions = [z[-1], *[centres[k] for k in keys], geometry["detector_z_mm"]]
        if (not all(math.isfinite(v) for v in positions) or min(np.diff(positions)) <= 0.
                or correction != installed
                or any(centres[k] != geometry["planes_mm"][k] or not math.isfinite(drives[k])
                       for k in keys)
                or any(drives[k] != field["round_transfer_A"][k] for k in ROUND)):
            raise ValueError("Inconsistent image corrector position or current")
        active = [bool(drives[k]) for k in ("HP1", "HP2")]
        if not manual and active != [multipoles]*2:
            raise ValueError("Hexapole excitation differs from the projection mode")
        if "DP" in keys:
            joint = field["transfer_fem"]
            if (not joint["shield"] or correction["joint_sha256"] != joint["bore_sha256"]
                    or correction["joint_scale"] != joint["scale"]
                    or correction["rotation_rad"]["HP2"] != joint["hp2_rad"]):
                raise ValueError("Inconsistent joint magnetic solve")
            if not manual and bool(drives["DP"]) != active[0]:
                raise ValueError("Dodecapole excitation differs from the projection mode")
            auxiliary = "HX1" in keys
            if (auxiliary != bool(joint.get("auxiliary"))
                    or auxiliary and (not cal.get("band_optimized") or not (active[0] or cartridge))
                    or cartridge and (joint.get("hardware") != profile["hardware"]
                                      or not joint.get("local_sha256")
                                      or profile.get("local_sha256") != joint["local_sha256"])):
                raise ValueError("Auxiliary hexapoles disagree with the magnetic solve or imaging mode")
            if auxiliary:
                if (centres != BAND_CENTRES or correction["auxiliary_hexapoles"] != DODECA
                        or any((not manual and bool(drives[k]) != active[0])
                               or not math.isfinite(correction["rotation_rad"].get(k, np.nan))
                               for k in ("HX1", "HX2"))):
                    raise ValueError("Invalid auxiliary hexapole geometry, current or clocking")
            field_label = ("Wound OL cartridge" if cartridge else
                           "OL chromatic trim" if chromatic else "Shaped OL post-field")
            if manual:
                enabled = [name for name in keys if name not in ROUND and drives[name]]
                poles = ", ".join(enabled) or "off"
                return f"{field_label} · TL11 shield · Image multipoles {poles}"
            poles = "HP + DP on" if active[0] else "HP + DP off"
            if zoom is not None:
                return f"{field_label} · TL11 shield · HP + HX + DP {'on' if multipoles else 'off'}"
            return f"{field_label} · TL11 shield · {poles}" + (" · HX1 + HX2 installed" if auxiliary else "")
        return "Shaped OL post-field · " + ("Image hexapoles on" if active[0] else "Image hexapoles off")
    corrector = cal.get("cs_corrector")
    if cal["mode"] == "imaging":
        if not corrector or not z[-1] < corrector["z_mm"] < geometry["detector_z_mm"]:
            raise ValueError("Invalid equivalent Cs corrector plane")
        return "Shaped OL post-field · equivalent Cs model"
    if corrector:
        raise ValueError("Unexpected imaging correction in diffraction mode")
    return "Shaped OL post-field · Cs corrector off"


def check_fields(data):
    """Reject partial or misregistered profiles without invalidating a usable ray overlay."""
    from temsim.fem.projector_profiles import principal_lobe

    check_projector_model(data, "linear")
    post_field_caption(data)
    profiles = data["lens_profiles"]
    if not isinstance(profiles, dict) or profiles.keys() != set(LENSES):
        raise ValueError("Missing installed lens profiles")
    for name in LENSES:
        p = profiles[name]
        z, b = (np.asarray(p[k], dtype=float) for k in ("z_mm", "bz_t"))
        centre, peak = p["gap_center_mm"], p["peak_z_mm"]
        dims = ("gap_mm", "upper_radius_mm", "lower_radius_mm", "turns", "coil_length_mm", "fwhm_mm")
        if (any(not math.isfinite(p[k]) or p[k] <= 0 for k in dims)
                or not math.isfinite(p["current_a"]) or p["current_a"] != data["calibration"]["currents_a"][name]
                or z.ndim != 1 or len(z) < 3 or z.shape != b.shape
                or not np.isfinite([z, b]).all() or not np.all(np.diff(z) > 0)
                or not z[0] <= centre <= z[-1] or not z[0] <= peak <= z[-1]
                or not math.isfinite(p["peak_t"]) or b[np.argmax(abs(b))] != p["peak_t"]
                or bool(p["current_a"]) != bool(p["peak_t"])):
            raise ValueError(f"Invalid {name} field")
        if p["peak_t"]:
            i, _, _, width = principal_lobe(z, b)
            if z[i] != peak or not math.isclose(width, p["fwhm_mm"], abs_tol=1.e-7):
                raise ValueError(f"Inconsistent {name} peak or width")
        for side, direction in (("upper", -1), ("lower", 1)):
            points = np.asarray(p[f"{side}_zr_mm"], dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                    or not np.isfinite(points).all() or np.min(points[:, 1]) < 0):
                raise ValueError(f"Invalid {name} pole section")
            face = np.isclose(points[:, 0], centre + direction*p["gap_mm"]/2, atol=1.e-7, rtol=0)
            if not face.any() or not math.isclose(points[face, 1].min(), p[f"{side}_radius_mm"]):
                raise ValueError(f"Misaligned {name} pole face")
        if not (0 < p["coil_inner_mm"] < p["coil_outer_mm"] < math.inf
                and math.isclose(p["coil_stop_mm"] - p["coil_start_mm"], p["coil_length_mm"],
                                 abs_tol=1.e-6)):
            raise ValueError(f"Invalid {name} winding")


class ProjectorFieldsDialog(QDialog):
    """Compare the isolated winding responses and inspect each actual pole section."""

    def __init__(self, data, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.profiles = data["lens_profiles"]
        self.post = data["field"].get("post_objective")
        self.cartridge = data["calibration"].get("physical_objective", False)
        self.correction = data["calibration"].get("cs_corrector")
        self.image_corrector = data["calibration"].get("image_corrector")
        self.setWindowTitle("Installed projector fields · Hard-Edge Lens FEM")
        self.resize(1050, 659)
        layout = QVBoxLayout(self)
        cal = data["calibration"]
        setting = (f"Imaging at {cal['target']:,.0f}×" if cal["mode"] == "imaging"
                   else f"Diffraction at {cal['target']:g} mm")
        if "zoom" in cal:
            setting = f"{cal['zoom']['band']} · {setting} · {cal['zoom']['rotation_deg']:+.4f}°"
        detector = {"haadf": "HAADF", "camera": "camera", "flu_screen": "fluorescent screen"}[
            data["geometry"]["detector"]]
        trim = ("   ·   Wound OL cartridge" if self.cartridge else
                "   ·   OL chromatic trim" if cal.get("chromatic_trim") else "")
        self.title = title = QLabel(f"Installed poles   ·   Fixed permeability   ·   {setting}   ·   {detector}{trim}")
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        tools = QHBoxLayout()
        self.objective = QCheckBox("Show OL post-field")
        self.objective.setToolTip("Inspect the post-specimen cartridge geometry, currents and reverse leakage."
                                  if self.cartridge else "Compare shaped and unmodified objective fields downstream of the specimen.")
        self.objective.setVisible(self.post is not None)
        tools.addWidget(self.objective)
        self.insert = QCheckBox("Image corrector")
        self.insert.setVisible(self.image_corrector is not None)
        self.insert.setToolTip("Inspect transfer lenses, magnetic returns, windings and hexapole clocking.")
        tools.addWidget(self.insert)
        self.normalize = QCheckBox("Normalize each peak for display")
        self.normalize.setToolTip("Divide by the magnitude of each lens peak. Currents and FWHM stay fixed.")
        self.full = QCheckBox("Full pole and coil section")
        tools.addWidget(self.normalize)
        tools.addStretch()
        tools.addWidget(self.full)
        layout.addLayout(tools)
        self.canvas = FigureCanvasQTAgg(Figure(layout="constrained", dpi=100))
        self.canvas.setAccessibleName("Axial fields relative to gap centres and selected pole cross section")
        self.canvas.setMinimumSize(710, 270)
        layout.addWidget(self.canvas, 1)
        self.detail = QLabel()
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.table = QTableWidget(len(LENSES), len(HEADERS))
        self.table.setAccessibleName("Select a lens to inspect its pole section and field")
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setAlternatingRowColors(True)
        for row, name in enumerate(LENSES):
            p = self.profiles[name]
            values = (name, f"{cal['currents_a'][name]:+.5g}", f"{p['peak_t']:+.5g}",
                      f"{p['fwhm_mm']:.3f}", f"{p['gap_mm']:g}", f"{p['upper_radius_mm']:g}",
                      f"{p['lower_radius_mm']:g}", f"{p['coil_length_mm']:g}", f"{p['turns']:g}")
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, item)
        self.table.resizeRowsToContents()
        self.table.setFixedHeight(self.table.verticalHeader().length() +
                                  self.table.horizontalHeader().sizeHint().height() + 2*self.table.frameWidth())
        layout.addWidget(self.table)
        footer = QHBoxLayout()
        self.hint = QLabel("Select a lens row to inspect its section. Widths use the main |Bz| peak.")
        footer.addWidget(self.hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        self.table.selectRow(0)
        self.table.currentCellChanged.connect(self._draw)
        self.objective.toggled.connect(lambda checked: self._change_view(checked, self.insert))
        self.insert.toggled.connect(lambda checked: self._change_view(checked, self.objective))
        self.normalize.toggled.connect(self._draw)
        self.full.toggled.connect(self._draw)
        self._draw()

    def _change_view(self, checked, other):
        if checked:
            with QSignalBlocker(other):
                other.setChecked(False)
        self._draw()

    def _draw(self):
        from temsim.fem.projector_profiles import principal_lobe

        fig = self.canvas.figure
        fig.clear()
        bg, ink = self.palette().base().color(), self.palette().text().color().name()
        dark = bg.lightness() < 128
        colors = (("#71bcff", "#ffaa61", "#64d7b0", "#e0adff") if dark else
                  ("#1666a0", "#b14c00", "#007566", "#7746a7"))
        fig.set_facecolor(bg.name())
        post = self.post is not None and self.objective.isChecked()
        insert = self.image_corrector is not None and self.insert.isChecked()
        for control in (self.table, self.hint, self.full, self.normalize):
            control.setVisible(not post and not insert)
        if post and self.cartridge:
            from temsim.gui.objective_cartridge_view import draw_cartridge
            self.detail.setText(draw_cartridge(fig, self.post, self.image_corrector, ink, colors))
            self.canvas.draw_idle()
            return
        if insert:
            from temsim.gui.image_corrector_view import draw_insert
            try:
                self.detail.setText(draw_insert(fig, self.image_corrector, ink, colors))
            except (OSError, KeyError, TypeError, ValueError):
                fig.clear()
                self.detail.setText("The image corrector geometry differs from the recorded projection. Recalibrate.")
            self.canvas.draw_idle()
            return
        field, pole = fig.subplots(1, 2)
        for axis in (field, pole):
            axis.set_facecolor(bg.name())
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["bottom", "left"]].set_color(ink)
            axis.tick_params(colors=ink, labelsize=9)
            axis.set_xlabel("Distance from specimen (mm)" if post else "Distance from gap centre (mm)",
                            color=ink, fontsize=10)
            axis.grid(color=ink, alpha=.1)
            axis.axvline(0, color=ink, lw=.8, ls=":", alpha=.5)
        if post:
            self._draw_objective(field, pole, ink, colors)
            return
        selected = max(0, self.table.currentRow())
        relative = self.normalize.isChecked()
        for i, name in enumerate(LENSES):
            p = self.profiles[name]
            b = np.asarray(p["bz_t"])
            z = np.asarray(p["z_mm"])-p["gap_center_mm"]
            if relative and p["peak_t"]:
                b = b/abs(p["peak_t"])
            field.plot(z, b,
                       label=name, color=colors[i], ls=("-", "--", "-.", ":")[i],
                       linewidth=2.6 if i == selected else 1.7, zorder=5 if i == selected else 3)
            if i == selected and p["peak_t"]:
                peak, left, _, width = principal_lobe(z, b)
                half = b[peak]/2.
                zl = np.interp(abs(half), abs(b[left:left+2]), z[left:left+2])
                field.plot([zl, zl+width], [half, half], color=colors[i], marker="o",
                           ms=5, lw=1.6, zorder=6, markeredgecolor=bg.name())
        field.set_title("Individual winding contributions", color=ink, fontsize=11, weight="bold")
        field.set_ylabel("Bz / |peak Bz|" if relative else "Axial field Bz (T)", color=ink, fontsize=10)
        field.legend(frameon=False, labelcolor=ink, loc="upper right", fontsize=9)
        name = LENSES[selected]
        p = self.profiles[name]
        centre = p["gap_center_mm"]
        pole.set_title(f"{name}   ·   " + ("Full section" if self.full.isChecked() else "Pole tips"),
                       color=ink, fontsize=11, weight="bold")
        pole.set_ylabel("Radial position (mm)", color=ink, fontsize=10)
        for key in ("upper_zr_mm", "lower_zr_mm"):
            z, r = np.asarray(p[key]).T
            pole.fill(z-centre, r, fc=colors[selected], ec=colors[selected], alpha=.7)
        z0, z1 = p["coil_start_mm"]-centre, p["coil_stop_mm"]-centre
        r0, r1 = p["coil_inner_mm"], p["coil_outer_mm"]
        pole.fill([z0, z1, z1, z0], [r0, r0, r1, r1], fc="#daa545", ec=ink, hatch="///", alpha=.6)
        if self.full.isChecked():
            pole.margins(.05)
            pole.set_ylim(bottom=0)
        else:
            span = max(35., p["gap_mm"]/2+22.)
            pole.set_xlim(-span, span)
            pole.set_ylim(0., max(42., max(p["upper_radius_mm"], p["lower_radius_mm"])+12.))
        pole.set_aspect("equal", adjustable="box")
        self.detail.setText(
            f"{name}   ·   Gap centre {centre:,.2f} mm from tip   ·   Peak at {p['peak_z_mm']:,.2f} mm"
            f"   ·   Coil spans radii {r0:g}–{r1:g} mm (hatched)")
        self.canvas.draw_idle()

    def _draw_objective(self, field, delta, ink, colors):
        z, old, new = (np.asarray(self.post[k]) for k in ("z_mm", "before_t", "after_t"))
        s = z-z[0]
        change = 1000.*(new-old)
        peak = np.argmax(np.abs(change))
        field.set_title("Objective after the specimen", color=ink, fontsize=11, weight="bold")
        field.set_ylabel("Axial field Bz (T)", color=ink)
        field.plot(s, old, label="Original", color=colors[0], lw=2.8)
        field.plot(s, new, label="Shaped", color=colors[2], lw=1.9, ls="--")
        field.legend(frameon=False, labelcolor=ink, fontsize=9)
        delta.set_title("Shaped minus original", color=ink, fontsize=11, weight="bold")
        delta.set_ylabel("Change in Bz (mT)", color=ink)
        delta.axhline(0, color=ink, lw=.8, alpha=.5)
        delta.plot(s, change, color=colors[1], lw=2.)
        delta.plot(s[peak], change[peak], "o", color=colors[1])
        model = ("Equivalent Cs transfer model at "
                 f"{self.correction['z_mm']:,.3f} mm from tip, separate from the field plot."
                 if self.correction else "The imaging Cs corrector is off.")
        if self.image_corrector:
            current = self.image_corrector["currents_a"]
            multipoles = [k for k in image_stages(self.image_corrector) if k not in ROUND]
            model = "Image multipoles   ·   " + "   ·   ".join(f"{k} {current[k]:+.6g} A" for k in multipoles)
        self.detail.setText(
            f"Post-field shape model   ·   Specimen {z[0]:,.3f} mm from tip   ·   Bz at specimen {new[0]:+.6g} T"
            f"   ·   Largest change {change[peak]:+.5g} mT at +{s[peak]:.3f} mm\n"
            f"The model assumes ideal isolation from the illumination field. {model}")
        self.canvas.draw_idle()
