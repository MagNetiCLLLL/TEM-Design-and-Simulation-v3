"""Method-neutral controls and readout for the incident column."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal, QObject, QRunnable, QSignalBlocker, QThreadPool
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from temsim.fem import normal_default
from temsim.gui.input_policy import (
    WheelSafeComboBox as QComboBox, WheelSafeDoubleSpinBox as QDoubleSpinBox, WheelSafeSpinBox,
)
from temsim.gui.simulation_menu import OPTICS_LABELS, editor_optics_mode
from temsim.operating_modes import condenser_mode_key


MODES = {"nano_probe": "Nanoprobe Normal", "nano_probe_large_angle": "Nanoprobe Large",
         "micro_probe": "Microprobe"}

DUAL_GAP_LABEL = "B · Dual-gap"
TEM_B = "tem_b"
TEM_B_LABEL = f"{DUAL_GAP_LABEL} · Microprobe · Parallel TEM"
TECNAI_LABEL = "tecnai\u6781\u9774"


# The Nano relay is independent of the main objective. Its round lenses
# use the series-current interface, while the other trims are single packs.
B_RELAY_LENSES = ("ADL", "TL22", "TL21", "TL12")
B_PROBE_DRIVES = {k: k for k in B_RELAY_LENSES} | normal_default.PROBE_TRIMS


def _probe_drives(currents, lenses):
    return {k: lenses[k] for k in B_RELAY_LENSES} | {k: currents[k] for k in normal_default.PROBE_TRIMS}


def _set_drive(box, value):
    """Keep the original ampere value when a spin box rounds its display."""
    box.setValue(value)
    box._drive_reference = box.value(), value


def _drive_value(box):
    shown = box.value()
    display, original = getattr(box, "_drive_reference", (shown, shown))
    return original if shown == display else shown


def _illumination_options(currents):
    if not currents.keys() <= set(normal_default.B_ILLUMINATION_LENSES):
        raise ValueError("Expected only C1, C2, C3, Mini or OL currents")
    return [item for name in normal_default.B_ILLUMINATION_LENSES if name in currents
            for item in ("--current", f"{name}={currents[name]}")]


def tem_b_options(count=normal_default.COUNT, seed=normal_default.SEED, currents=None):
    """Keep the parallel TEM launch independent of the convergent Normal relay."""
    return ["--mode", "micro_probe", "--tem-b", "--count", str(count), "--seed", str(seed),
            *_illumination_options(currents or {})]


def normal_b_options(count, seed, currents, probe, *, regulated):
    if not probe.keys() <= B_PROBE_DRIVES.keys():
        raise ValueError("Unknown B relay or corrector winding")
    args = normal_default.dual_gap_options(count, seed)
    if regulated:
        args.append("--mg-feg")
    args.extend(_illumination_options(currents))
    for name, value in probe.items():
        args.extend(["--current" if name in B_RELAY_LENSES else "--probe-current", f"{name}={value}"])
    return args


def supports_tem_b(manifest, profile):
    if not normal_default.is_reference_profile(manifest):
        return False
    try:
        normal_default.dual_gap_drives(profile)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


_FIXED_NORMAL = {
    "normal_geometry": ("Higher-order geometry", "higher-order Normal relay"),
    "normal_focus": ("C50 and objective focus", "Normal C50 and objective focus"),
    "normal_sixfold": ("Sixfold and halo", "Normal sixfold and halo"),
    "normal_halo": ("Normal halo", "Normal halo"),
}

# CLI switch, default population, independent launch seed and label for each fixed replay.
_FIXED_LARGE = {
    "fixed_large": ("--fixed-large-angle", 16384, 8107, "fixed currents"),
    "high_order_large": ("--higher-order-large-angle", 65536, 19271, "higher-order correction"),
    "achromatic_large": ("--threefold-large-angle", 65536, 19271, "threefold and chromatic correction"),
    "cc_large": ("--cc-large-angle", 131072, 43153, "Cc and sidelobe correction"),
    "flux_large": ("--flux-large-angle", 262144, 69847, "Current-preserving Cc correction"),
    "objective_large": ("--objective-large-angle", 524288, 98731, "Objective field design"),
    "coil_large": ("--coil-large-angle", 524288, 98731, "Objective coil FEM"),
    "geometric_large": ("--geometric-large-angle", 524288, 98731, "Higher-order geometry"),
    "outer_large": ("--outer-large-angle", 524288, 98731, "C83, C90 and outer current"),
}
_OBJECTIVE_DESIGNS = {
    "objective_large": "large_angle_objective",
    "coil_large": "large_angle_coil",
    "geometric_large": "large_angle_geometric",
    "outer_large": "large_angle_outer",
}


class IlluminationBar(QWidget):
    method_requested = Signal(str)
    apply_requested = Signal(str)
    report_requested = Signal()

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.method = QComboBox()
        self.mode = QComboBox()
        for key, label in OPTICS_LABELS.items():
            self.method.addItem(label, key)
        for key, label in MODES.items():
            self.mode.addItem(label, key)
        self.method.setAccessibleName("Column calculation method")
        self.mode.setAccessibleName("Illumination mode to apply")
        self.method.activated.connect(lambda _: self.method_requested.emit(self.method.currentData()))
        self.apply = QPushButton("Apply mode…")
        self.apply.clicked.connect(lambda: self.apply_requested.emit(self.mode.currentData()))
        self.report = QPushButton("Beam && crossovers…")
        self.report.clicked.connect(self.report_requested.emit)
        self.report.setToolTip("Inspect the last completed trace for this method")
        for widget in (self.method, self.mode, self.apply, self.report):
            layout.addWidget(widget)
        layout.addStretch()
        self._last = None

    def sync(self, state, fem_mode=None, *, reset_mode=False):
        method = "hard_edge_lens_fem" if fem_mode else editor_optics_mode(state)
        mode = fem_mode or condenser_mode_key(state)
        self.method.setCurrentIndex(self.method.findData(method) if method else -1)
        if reset_mode or (method, mode) != self._last:
            self.mode.setCurrentIndex(self.mode.findData(mode))
            self._last = method, mode
        self.apply.setEnabled(method is not None)
        self.report.setEnabled(method is not None)


def _value(value, unit):
    return f"{value:.5g} {unit}" if value is not None and math.isfinite(value) else "Unavailable"


def _normal_relay(key):
    from temsim.paths import bundled_root
    if key == normal_default.DESIGN:
        return normal_default.relay_path()
    return bundled_root() / "docs/nanoprobe/data" / key / "relay.json"


def relay_label(mode, options):
    """Describe a completed relay trace from its original worker arguments."""
    if mode == "nano_probe" and "--relay" in options:
        if "--split-return" in options:
            return "Normal B relay · Cold FEG (MG)" if "--mg-feg" in options else "Normal B relay"
        relay = options[options.index("--relay")+1]
        for key, (_, label) in _FIXED_NORMAL.items():
            if relay == str(_normal_relay(key)):
                return label
    return "relay"


def objective_design(plan):
    """Identify the experimental field in a completed trace independently of the current selection."""
    spec = plan.get("objective_field")
    if spec is None:
        return None
    if spec.get("schema") != "objective-coil-fem-v1":
        return "objective field"
    if "outer_correction" in plan:
        return "C83, C90 and outer current"
    return "higher-order geometry" if "geometric_correction" in plan else "objective coil FEM"


def geometric_screen_summary(result):
    """Never reuse a historical geometric threshold as a resolution verdict."""
    if not result.get("geometric_probe"):
        return ""
    mode = (result.get("illumination") or {}).get("mode")
    if mode == "micro_probe":
        return "TEM · D50 and D95 describe the illuminated area."
    return "Geometric diameters describe the incident probe."


def wave_probe_summary(result):
    """Keep reconstructed wave diameters separate from specimen landing statistics."""
    cc = result.get("fixed_exit_cc", {}).get("cc_mm")
    diagnostic = f"Fixed gun-exit Cc {_value(cc, 'mm')}" if cc is not None else ""
    if result.get("cc_error"):
        diagnostic = f"Cc unavailable. {result['cc_error']}"
    if result.get("wave_error"):
        return "\n".join(filter(None, (diagnostic, f"Wave optics unavailable. {result['wave_error']}")))
    wave = result.get("wave_probe")
    if not isinstance(wave, dict) or not wave:
        return diagnostic
    text = (f"Wave optics   D50 {_value(wave.get('d50_nm'), 'nm')}   "
            f"D95 {_value(wave.get('d95_nm'), 'nm')}")
    if "alpha95_mrad" in wave:
        text += f"   α95 {_value(wave['alpha95_mrad'], 'mrad')}"
    if "modes" in wave:
        text += f"   {wave['modes']} energy channels"
    if diagnostic:
        text += "   " + diagnostic
    plan = result.get("illumination", {})
    outer = "outer_correction" in plan
    current = wave.get("sample_pA") if outer else None
    fractions = []
    for key, label in (("outside_05_fraction", "r > 0.25 nm" if outer else "Halo outside 0.5 nm diameter"),
                       ("outside_10_fraction", "r > 0.50 nm" if outer else "Far tail outside 1 nm diameter"),
                       ("third_harmonic_fraction", "Normalized third harmonic")):
        value = wave.get(key)
        if value is not None and math.isfinite(value):
            item = f"{label} {value:.2%}"
            if key.startswith("outside_") and current is not None and math.isfinite(current):
                item += f" ({_value(value*current, 'pA')})"
            fractions.append(item)
    if fractions:
        text += "\n" + "   ".join(fractions)
    if outer:
        remote = []
        for radius in ("0.75", "1.00"):
            tail = wave.get("tails", {}).get(radius, {})
            if "current_pA" in tail and "peak_pA_nm2" in tail:
                remote.append(f"r > {radius} nm {_value(tail['current_pA'], 'pA')}"
                              f"   peak {_value(tail['peak_pA_nm2'], 'pA/nm²')}")
        if remote:
            text += "\n" + "     ".join(remote)
        terms = result.get("outer_terms", {})
        if all(key in terms for key in ("C83", "C90")):
            text += (f"\nOrder 9 fit   C83 {_value(terms['C83']['value_nm']*1.e-9, 'm')}"
                     f"   C90 {_value(terms['C90']['value_nm']*1.e-9, 'm')}")
        elif result.get("outer_terms_error"):
            text += f"\nOrder 9 fit unavailable. {result['outer_terms_error']}"
    fit = result.get("threefold_diagnostics")
    if fit:
        text += (f"\nThreefold RMS {_value(fit.get('threefold_rms_nm'), 'nm')}   "
                 f"Energy-correlated RMS {_value(fit.get('energy_rms_nm'), 'nm')}")
    design = objective_design(plan)
    if design:
        geometric = "geometric_correction" in plan or outer
        tool = "geometric_wave.py" if geometric else "objective_wave.py"
        text += f"\nExperimental {design}. See {tool} for the separate fine energy comparison."
    if wave.get("warnings"):
        text += "\n" + " ".join(wave["warnings"])
    return text


def editable_report(result):
    from temsim.detector.stem_signal import measure_sample_current
    from temsim.optics.relative_crossovers import branch_relative_crossover_report
    from temsim.physics.beam_statistics import branch_sample_statistics

    state, simulation = result.state_snapshot, result.simulation
    mode = condenser_mode_key(state)
    branch = simulation.incident
    column = branch_relative_crossover_report(state, branch)
    metrics = {}
    if (simulation.metrics.get("section_sample_reference_reached", True)
            and abs(branch.z[-1] - state.sample.upper_surface_z_mm) < 1.e-5):
        current = measure_sample_current(simulation, state)
        stats = branch_sample_statistics(branch)
        metrics = dict(sample_pA=current.current_pa, rms_radius_nm=stats.radius_rms_m*1.e9,
                       alpha95_mrad=stats.convergence_95_mrad, d95_nm=stats.radius_95_m*2.e9,
                       linear_focus=dict(rms_offset_nm=stats.waist_offset_m*1.e9))
    return mode, column, None, metrics


def fem_report(result):
    from temsim.fem.illumination import MODE_REPORT
    mode = result.get("illumination", {}).get("mode", "nano_probe")
    return (mode, result.get(MODE_REPORT[mode], {}), result.get("gun_crossovers"),
            result.get("geometric_probe", {}))


def _coordinated_targets(plan):
    """Show requested coordinates and the measured beam response separately."""
    fit = plan["coupled"]
    first = f"First image {fit['spot_mm']:.3f} mm"
    if fit.get("second_mm") is not None:
        other = f"second image {fit['second_mm']:.3f} mm"
    else:
        other = f"C2 foil gain {fit['foil_gain']:.4f} ×"
    currents = plan["lenses_A"]
    measured = fit.get("achieved_mm", ())
    feedback = ("Weighted beam waists   ·   " + "   ·   ".join(f"{z:.4f} mm" for z in measured)
                + "\n" if measured else "")
    return (f"Targets from the tip   ·   {first}   ·   {other}\n{feedback}"
            f"Installed windings   ·   C1 {currents['C1']:+.8g} A   ·   C2 {currents['C2']:+.8g} A   ·   "
            f"Field condition number {fit['condition_number']:.4g}")


class _Ready(QObject):
    result = Signal(object, str)


class _Readout(QRunnable):
    def __init__(self, result, fem):
        super().__init__()
        self.data, self.fem = result, fem
        self.ready = _Ready()

    def run(self):
        try:
            report = (fem_report if self.fem else editable_report)(self.data)
        except Exception as exc:
            self.ready.result.emit(None, str(exc))
        else:
            self.ready.result.emit(report, "")


class BeamReport(QDialog):
    """Only evaluate a completed result on demand. Large histories stay off the Qt thread."""

    def __init__(self, method, result, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Beam and crossovers")
        fem = method == "hard_edge_lens_fem"
        plan = result.get("illumination", {}) if fem and result else {}
        self.wave_summary = wave_probe_summary(result) if fem and result else ""
        self.screen_summary = geometric_screen_summary(result) if fem and result else ""
        self.resize(900, 565 if plan.get("coupled") else 500)
        layout = QVBoxLayout(self)
        self.title = QLabel(OPTICS_LABELS[method] + "   ·   Last completed trace")
        self.metrics = QLabel("Reading the weighted beam history…")
        self.metrics.setWordWrap(True)
        self.metrics.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Interval", "z range (mm)", "Expected", "Observed (mm)", "Status"])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.title)
        if plan.get("coupled"):
            targets = QLabel(_coordinated_targets(plan))
            targets.setToolTip("Large condition numbers indicate that the two axial fields have similar shapes. "
                               "Independent changes then rely on precise cancellation between the windings.")
            targets.setWordWrap(True)
            targets.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(targets)
            guidance = ("C1 and C2 share the original magnetic gap. Both currents are fitted together. "
                        "Feedback interpolates the current-weighted RMS minima. The table below uses "
                        "discrete observation planes and checks both transverse directions. ")
        elif plan.get("tem_b"):
            guidance = ("B dual-gap Microprobe uses the Mini lens for parallel TEM illumination. "
                        "The diameters describe the illuminated area and α95 is the angular spread at the specimen. ")
        else:
            guidance = ("C1 sets the source image and aperture transmission. C2 and C3 set convergence together. "
                        "C3, Mini and the objective affect focus. In the corrected column Mini also serves as TL11. ")
        layout.addWidget(self.metrics)
        layout.addWidget(self.table)
        note = QLabel(guidance + "Counts refer to the model’s geometric intervals. The specimen is an endpoint.")
        note.setWordWrap(True)
        layout.addWidget(note)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        if result is None or (not fem and editor_optics_mode(result.state_snapshot) != method):
            self.metrics.setText("No trace for this method. Select Update rays first.")
            return
        work = _Readout(result, fem)
        work.ready.result.connect(self.show_data, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(work)

    def show_data(self, report, error):
        if error:
            self.metrics.setText(error)
            return
        mode, column, gun, metrics = report
        self.title.setText(f"{self.title.text()}   ·   {MODES.get(mode, mode)}")
        geometric = bool(self.wave_summary) or "d50_nm" in metrics
        stats = [("Sample current", metrics.get("sample_pA"), "pA"),
                 ("α95", metrics.get("alpha95_mrad"), "mrad"),
                 ("RMS radius", metrics.get("rms_radius_nm"), "nm"),
                 ("Geometric D95" if geometric else "D95", metrics.get("d95_nm"), "nm"),
                 ("Tangent focus offset", (metrics.get("linear_focus") or {}).get("rms_offset_nm"), "nm")]
        if "d50_nm" in metrics:
            stats.insert(3, ("Geometric D50", metrics["d50_nm"], "nm"))
        details = "    ".join(f"{name}  {_value(value, unit)}" for name, value, unit in stats)
        if self.screen_summary:
            details += "\n" + self.screen_summary
        if self.wave_summary:
            details += "\n" + self.wave_summary
        self.metrics.setText(details + "\n" + column.get("message", "No interval history. Retrace to measure."))
        for group in (gun or {}, column):
            for label, row in group.get("intervals", {}).items():
                if "median_crossings" in row:
                    positions = [c["z_mm_p10_p50_p90"][1] for c in row.get("crossings", [])]
                    count = row["median_crossings"]
                else:
                    positions = row.get("waist_z_mm", [])
                    count = len(positions)
                a, b = row["bounds_mm"]
                observed = str(count) + ("   ·   " + ", ".join(f"{z:.3f}" for z in positions) if positions else "")
                i = self.table.rowCount()
                self.table.insertRow(i)
                name = label.replace("upstream_of_", "Before ").replace("condenser_lens_", "C")
                name = name.replace("probe_", "").replace("condenser_aperture_2", "C2 foil")
                name = name.replace("_to_", " → ").replace("_", " ")
                for token in ("c1", "c2", "c3", "adl", "tl22", "tl21", "tl12", "dp11", "dp22"):
                    name = name.replace(token, token.upper())
                for j, text in enumerate((name, f"{a:.2f} – {b:.2f}",
                                          str(row["expected_count"]), observed, row["status"])):
                    self.table.setItem(i, j, QTableWidgetItem(text))


class FEMIlluminationDialog(QDialog):
    def __init__(self, mode, profile, manifest, parent=None):
        from temsim.fem.coupled_condenser import coupled_defaults
        from temsim.fem.illumination import packs, read_lenses, split_defaults
        from temsim.fem.profiles import load_profile
        from temsim.paths import bundled_root
        super().__init__(parent)
        self.mode = mode
        self.installed_diameter = profile["c2_aperture_um"]
        spot, aperture, angle = split_defaults(mode)
        self.split_spot = spot
        self.split_diameter = min(self.installed_diameter, aperture or self.installed_diameter)
        self.targets = coupled_defaults(mode)
        self.setWindowTitle(f"FEM illumination   ·   {MODES[mode]}")
        self.setMinimumWidth(425)
        layout = QFormLayout(self)
        self.design = QComboBox()
        self.design.addItem(f"{TECNAI_LABEL} · Original currents", "installed")
        self.design.addItem(f"{TECNAI_LABEL} · Coordinated C1/C2", "coupled")
        if mode == "nano_probe_large_angle":
            for key, (_, _, _, label) in _FIXED_LARGE.items():
                prefix = "Experimental" if key in _OBJECTIVE_DESIGNS else "Installed"
                self.design.addItem(f"{prefix} · {label} · 200 µm C1", key)
            self._fixed_c2 = {"achromatic_large": "4 µm", "cc_large": "2.85 µm"}
            for key, folder in {"flux_large": "large_angle_flux", **_OBJECTIVE_DESIGNS}.items():
                try:
                    plan = load_profile(bundled_root() / "docs/nanoprobe/data" / folder / "proposal.json")
                    self._fixed_c2[key] = f"{plan['foil_diameter_um']:g} µm"
                except (OSError, ValueError, KeyError, TypeError):
                    # The worker validates the selected archive before launching any rays.
                    self._fixed_c2[key] = "preset"
        self.relay = None
        self.normal_relays = {}
        self._drive_sets = {}
        self._probe_presets = {}
        self._probe_edits = {}
        self._probe_defaults = {}
        self._probe_values = {}
        self._drive_set = None
        self.normal_default = mode == normal_default.MODE and normal_default.is_reference_profile(manifest)
        self.tem_b_available = mode == "micro_probe" and supports_tem_b(manifest, profile)
        if self.tem_b_available:
            self.design.addItem(TEM_B_LABEL, TEM_B)
            # The actual parallel currents depend on this launch's effective source.
            self._drive_sets[TEM_B] = [(False, None) for _ in normal_default.B_ILLUMINATION_LENSES]
        if mode == "nano_probe_large_angle":
            self._load_relay(profile, manifest)
        if self.normal_default:
            try:
                normal_default.configured_currents(profile)
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Keep the default unavailable until the user chooses another design.
            else:
                self.normal_relays[normal_default.DESIGN] = normal_default.relay_path()
                self.design.addItem(f"{TECNAI_LABEL} · Normal halo · 100 µm C2", normal_default.DESIGN)
                try:
                    configured = normal_default.dual_gap_drives(profile)
                    values = read_lenses(configured)
                    self._probe_presets[normal_default.DUAL_GAP] = _probe_drives(configured, values)
                except (OSError, ValueError, KeyError, TypeError):
                    pass  # The original cartridge remains selectable with a missing B config.
                else:
                    self._drive_sets[normal_default.DUAL_GAP] = [(False, values[k]) for k in normal_default.B_ILLUMINATION_LENSES]
                    self.design.addItem(f"Default · {DUAL_GAP_LABEL} · 100 µm C2", normal_default.DUAL_GAP)
                    try:
                        mg = normal_default.mg_relay(profile)["current_A"]
                        matched = read_lenses(mg)
                        self._probe_presets[normal_default.MG_RELAY] = _probe_drives(mg, matched)
                    except (OSError, ValueError, KeyError, TypeError):
                        pass  # Never substitute another gun or its preset.
                    else:
                        self._drive_sets[normal_default.MG_RELAY] = [(False, matched[k]) for k in normal_default.B_ILLUMINATION_LENSES]
                        self.design.addItem(f"Cold FEG (MG) · {DUAL_GAP_LABEL} · 100 µm C2", normal_default.MG_RELAY)
        self.design.addItem("Two-gap · Automatic zoom trial", "split")
        if self.normal_default:
            if normal_default.DUAL_GAP in self._drive_sets:
                self.design.setCurrentIndex(self.design.findData(normal_default.DUAL_GAP))
            else:
                self.design.addItem(f"Default unavailable · {DUAL_GAP_LABEL}", "unavailable")
                self.design.setCurrentIndex(self.design.findData("unavailable"))
        elif mode != "nano_probe":
            self.design.setCurrentIndex(self.design.findData(TEM_B if self.tem_b_available else "coupled"))
        layout.addRow("Optical design", self.design)
        if mode == normal_default.MODE:
            self.references = QPushButton("Load reference designs…")
            self.references.setAutoDefault(False)
            self.references.clicked.connect(lambda: self._load_references(profile, manifest))
            layout.addRow(self.references)
        self.count = QComboBox()
        self.count.addItems(["1024", "4096", "16384"])
        if mode == "nano_probe_large_angle":
            self.count.addItems(["32768", "65536"])
        self.count.addItem("100000")
        self.count.setCurrentText("4096")
        self._count_edited = False
        if self.normal_default or self.tem_b_available:
            self.count.currentIndexChanged.connect(self._remember_count_edit)
        self._fixed_counts = sorted({n for _, n, _, _ in _FIXED_LARGE.values() if self.count.findText(str(n)) < 0})
        self._count_before_fixed = None
        layout.addRow("Emitted rays", self.count)
        self.seed = WheelSafeSpinBox()
        self.seed.setRange(0, 2**31-1)
        if mode == "nano_probe" or self.tem_b_available:
            self.seed.setValue(normal_default.SEED)
        first_seed = ("Each additional launch batch uses the next seed. "
                      if self.normal_default or self.tem_b_available else "")
        self.seed.setToolTip(first_seed + "Use the same ray count and seed to compare fixed-current fits on the same launches.")
        layout.addRow("Launch seed", self.seed)

        def drive(lens):
            check, value = QCheckBox(f"Set {lens} current"), QDoubleSpinBox()
            value.setDecimals(13)
            value.setRange(-1.e6-1, 1.e6)
            value.setSpecialValueText("Auto")
            value.setSingleStep(.001)
            value.setToolTip("Override only this winding. Unchecked uses the selected illumination design.")
            value.setValue(profile["current_A"][packs(profile["current_A"], lens)[0]])
            value.setSuffix(" A")
            value.setAccessibleName(f"{lens} signed winding current")
            layout.addRow(check, value)
            return check, value

        self.override, self.c1 = drive("C1")
        self.c2_override, self.c2 = drive("C2")
        self.c3_override, self.c3 = drive("C3")
        self.mini_override, self.mini = drive("Mini")
        self.ol_override, self.ol = drive("OL")
        self.ol.setToolTip("One signed series current for both objective packs. "
                           "This changes the field on both sides of the specimen.")
        self._controls = ((self.override, self.c1), (self.c2_override, self.c2),
                          (self.c3_override, self.c3), (self.mini_override, self.mini),
                          (self.ol_override, self.ol))
        self.probe_trims = QPushButton("Probe relay and corrector…")
        self.probe_trims.setAutoDefault(False)
        self.probe_trims.clicked.connect(self._edit_probe)
        layout.addRow(self.probe_trims)
        self._drive_sets["installed"] = [(False, spin.value()) for _, spin in self._controls]
        self.spot = QDoubleSpinBox()
        self.spot.setDecimals(3)
        self.spot.setSingleStep(.1)
        self.spot.setSuffix(" mm from tip")
        self.spot.setToolTip("First source image. Coordinated control uses the current-weighted beam waist.")
        layout.addRow("First image target", self.spot)
        self.second = QDoubleSpinBox()
        self.second.setDecimals(3)
        self.second.setRange(*((655., 755.) if mode == "micro_probe" else (775., 825.)))
        self.second.setSingleStep(.1)
        self.second.setSuffix(" mm from tip")
        self.second.setToolTip("Second weighted waist before the C2 foil in Microprobe or beyond it in Large Angle.")
        layout.addRow("Second image target", self.second)
        self.gain = QDoubleSpinBox()
        self.gain.setDecimals(4)
        self.gain.setRange(.0001, 1000.)
        self.gain.setSingleStep(.01)
        self.gain.setSuffix(" ×")
        self.gain.setToolTip("Paraxial ray radius at the C2 foil divided by its radius at the field table entrance.")
        layout.addRow("C2 foil gain", self.gain)
        self.aperture = QDoubleSpinBox()
        self.aperture.setRange(1., profile["c2_aperture_um"])
        self.aperture.setValue(profile["c2_aperture_um"])
        self.aperture.setSuffix(" µm")
        self.aperture.setToolTip("An extra concentric stop within the solved C2 opening. Electrode fields stay fixed.")
        layout.addRow("C2 clear diameter", self.aperture)
        self.zoom = QCheckBox("C2/C3 edge target")
        self.angle = QDoubleSpinBox()
        self.angle.setRange(.01, 100.)
        self.angle.setValue(angle or 0.)
        self.angle.setSuffix(" mrad")
        layout.addRow(self.zoom, self.angle)
        self.large_correction = QCheckBox("Apply Large Angle aberration correction")
        self.large_correction.setChecked(True)
        self.large_correction.setToolTip(
            "Use calibrated multipole and relay currents. Clear to compare the original Large Angle relay.")
        layout.addRow(self.large_correction)
        self.focus = QComboBox()
        self.focus.addItem("Fixed currents", None)
        for name in ("C3", "Mini", "OL"):
            self.focus.addItem(name, name)
        self.focus.setEnabled(mode != "micro_probe")
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-10000., 10000.)
        self.offset.setSuffix(" nm")
        self.offset.setToolTip("Local RMS focus relative to the specimen. Positive is downstream.")
        layout.addRow("Refocus with", self.focus)
        layout.addRow("Target offset", self.offset)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addRow(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.trace = buttons.button(QDialogButtonBox.Ok)
        self.trace.setText("Trace")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.design.currentIndexChanged.connect(self._defaults)
        self.zoom.toggled.connect(self._update)
        self.large_correction.toggled.connect(self._update)
        for check, spin in self._controls:
            check.toggled.connect(self._update)
            spin.valueChanged.connect(self._update)
        self.focus.currentIndexChanged.connect(self._update)
        self._defaults()
        if self.design.currentData() == normal_default.DUAL_GAP:
            width = max(600, self.minimumSizeHint().width())
            self.resize(width, layout.heightForWidth(width))

    def _load_relay(self, profile, manifest):
        from temsim.fem.profiles import load_profile
        from temsim.fem.relay import trial_currents
        from temsim.paths import bundled_root
        for candidate in (bundled_root() / "docs/nanoprobe/data/relay_screen_trial.json",
                          manifest.with_name("relay-trial.json")):
            try:
                trial_currents(profile, load_profile(candidate))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            self.relay = candidate
            self.design.addItem("Reference geometry with relay trial", "relay")
            break

    def _load_references(self, profile, manifest):
        from temsim.fem.profiles import load_profile
        from temsim.fem.relay import NORMAL_GEOMETRY, trial_currents
        self.references.setEnabled(False)
        before = self.design.count()
        self._load_relay(profile, manifest)
        for key, (label, _) in _FIXED_NORMAL.items():
            if key == normal_default.DESIGN:
                continue
            candidate = _normal_relay(key)
            try:
                trial = load_profile(candidate)
                trial_currents(profile, trial)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if trial.get("normal_geometry") == NORMAL_GEOMETRY:
                self.normal_relays[key] = candidate
                prefix = "Previous" if self.normal_default and key == "normal_sixfold" else "Experimental"
                self.design.addItem(f"{prefix} · {label} · 100 µm C2", key)
        self.references.setText(f"{self.design.count()-before} compatible reference designs loaded")

    def _remember_count_edit(self):
        # Preserve a deliberately matched launch set when comparing designs.
        self._count_edited = True

    def _edit_probe(self):
        panel = QDialog(self)
        panel.setWindowTitle("Normal B · Probe relay and corrector")
        form = QFormLayout(panel)
        form.addRow(QLabel("Signed currents in A · Tune on the empty object plane.\n"
                           "Projector windings are independent. Apply mode retraces the beam."))
        controls = {}
        for key, name in B_PROBE_DRIVES.items():
            value = QDoubleSpinBox()
            value.setDecimals(13)
            value.setRange(-1.e6, 1.e6)
            value.setSingleStep(.000001 if key in ("qpolx", "qpoly") else .001)
            _set_drive(value, self._probe_values.get(key, self._probe_defaults[key]))
            value.setAccessibleName(name)
            controls[key] = value
            form.addRow(name, value)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(panel.accept)
        buttons.rejected.connect(panel.reject)
        def reset():
            for key, spin in controls.items():
                _set_drive(spin, self._probe_defaults[key])
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(reset)
        form.addRow(buttons)
        if panel.exec():
            self._probe_values = {key: _drive_value(spin) for key, spin in controls.items()
                                  if _drive_value(spin) != self._probe_defaults[key]}
            self._update()
        panel.deleteLater()

    def select_normal_trial(self, plan):
        """Restore the active insert and signed overrides when opening Apply mode again."""
        if self.tem_b_available and plan.get("mode") == "micro_probe":
            coupled = plan.get("coupled") or {}
            choice = (TEM_B if plan.get("tem_b") is True else "coupled" if coupled
                      else "split" if plan.get("geometry") == "split" else "installed")
            self.design.setCurrentIndex(self.design.findData(choice))
            if "count" in plan:
                self.count.setCurrentText(str(plan["count"]))
            if choice == TEM_B:
                self.seed.setValue(plan["seed"])
                trims = plan.get("condenser_overrides_A", {})
                for name, (check, spin) in zip(normal_default.B_ILLUMINATION_LENSES, self._controls):
                    current = plan.get("lenses_A", {}).get(name, spin.minimum())
                    _set_drive(spin, current)
                    check.setChecked(name in trims)
            elif choice == "coupled":
                self.spot.setValue(coupled.get("spot_mm", self.spot.value()))
                self.second.setValue(coupled.get("second_mm", self.second.value()))
            elif choice == "installed":
                for name, (check, spin) in zip(("C1", "C2"), self._controls):
                    current = plan.get("lenses_A", {}).get(name, spin.value())
                    check.setChecked(current != spin.value())
                    spin.setValue(current)
            if choice != TEM_B and "foil_diameter_um" in plan:
                self.aperture.setValue(plan["foil_diameter_um"])
            return
        if not self.normal_default or plan.get("mode") != normal_default.MODE:
            return
        if plan.get("geometry") == normal_default.DUAL_GAP and normal_default.DUAL_GAP in self._drive_sets:
            regulated = normal_default.MG_RELAY in (plan.get("relay_id"), plan.get("trimmed_from"))
            key = normal_default.MG_RELAY if regulated else normal_default.DUAL_GAP
            if key not in self._probe_presets:
                raise ValueError("Matched Cold FEG relay unavailable")
            self.design.setCurrentIndex(self.design.findData(key))
            settings = {**plan.get("current_A", {}), **plan["lenses_A"]}
            self._probe_values = {k: settings[k] for k, default in self._probe_defaults.items()
                                  if k in settings and settings[k] != default}
            for name, (check, spin), (_, default) in zip(normal_default.B_ILLUMINATION_LENSES, self._controls,
                                                          self._drive_sets[key]):
                current = plan["lenses_A"].get(name, default)
                _set_drive(spin, current)
                check.setChecked(current != default)
        elif plan.get("geometry") == "installed" and normal_default.DESIGN in self.normal_relays:
            self.design.setCurrentIndex(self.design.findData(normal_default.DESIGN))
        else:
            return
        if str(plan.get("count")) != self.count.currentText():
            self.count.setCurrentText(str(plan["count"]))
        self.seed.setValue(plan["seed"])
        self._update()

    def _defaults(self):
        choice = self.design.currentData()
        if choice in self._drive_sets or choice == "relay":
            key = "installed" if choice == "relay" else choice
            if self._drive_set != key:
                if self._drive_set in self._probe_presets:
                    self._probe_edits[self._drive_set] = self._probe_values
                self._probe_defaults = self._probe_presets.get(key, {})
                self._probe_values = self._probe_edits.get(key, {})
                if self._drive_set:
                    self._drive_sets[self._drive_set] = [(check.isChecked(), _drive_value(spin))
                                                         for check, spin in self._controls]
                for (check, spin), (checked, value) in zip(self._controls, self._drive_sets[key]):
                    with QSignalBlocker(check):
                        check.setChecked(checked)
                    with QSignalBlocker(spin):
                        _set_drive(spin, spin.minimum() if value is None else value)
                self._drive_set = key
        if (self.normal_default or self.tem_b_available) and not self._count_edited:
            with QSignalBlocker(self.count):
                preset = choice in (normal_default.DESIGN, TEM_B) or choice in self._probe_presets
                self.count.setCurrentText(str(normal_default.COUNT) if preset else "4096")
        if choice in _FIXED_LARGE:
            if self._count_before_fixed is None:
                self._count_before_fixed = self.count.currentText()
                self.count.addItems([str(n) for n in self._fixed_counts])
            _, count, seed, _ = _FIXED_LARGE[choice]
            self.count.setCurrentText(str(count))
            self.seed.setValue(seed)
        elif self._count_before_fixed is not None:
            self.count.setCurrentText(self._count_before_fixed)
            for n in self._fixed_counts:
                self.count.removeItem(self.count.findText(str(n)))
            self._count_before_fixed = None
        coupled, split = choice == "coupled", choice == "split"
        probe = self.mode != "micro_probe"
        spot, second, gain, aperture = self.targets
        if coupled:
            self.spot.setRange(*((580., 620.) if second is None else (545.001, 556.)))
            self.spot.setValue(spot)
            if second is not None:
                self.second.setValue(second)
            if gain is not None:
                self.gain.setValue(gain)
            self.aperture.setValue(min(self.installed_diameter, aperture or self.installed_diameter))
        else:
            self.spot.setRange(550., 620.)
            self.spot.setValue(self.split_spot)
            self.aperture.setValue(self.split_diameter if split else self.installed_diameter)
        self.zoom.setChecked(split and probe)
        lens = "C3" if (coupled or split) and probe else None
        if coupled and self.mode == "nano_probe_large_angle":
            lens = "OL"
        self.focus.setCurrentIndex(self.focus.findData(lens) if lens else 0)
        self._update()

    def _update(self):
        choice = self.design.currentData()
        self.trace.setEnabled(choice != "unavailable")
        coupled, split = choice == "coupled", choice == "split"
        dual = choice in self._probe_presets
        fixed = dual or choice == TEM_B or choice in _FIXED_LARGE or choice in self.normal_relays
        probe = self.mode != "micro_probe" and not fixed
        self.layout().setRowVisible(self.aperture, not fixed)
        self.layout().setRowVisible(self.probe_trims, dual)
        self.probe_trims.setText("Probe relay and corrector…" + (f"   ({len(self._probe_values)} edited)"
                                                            if self._probe_values else ""))
        for name, (check, value) in zip(normal_default.B_ILLUMINATION_LENSES, self._controls):
            direct = dual or choice == TEM_B or (name in ("C1", "C2") and choice in ("installed", "relay"))
            check.setEnabled(direct)
            value.setEnabled(direct and check.isChecked())
            self.layout().setRowVisible(value, direct)
            if (direct and check.isChecked() and
                    (value.value() == value.minimum() or (name == "OL" and value.value() == 0.))):
                self.trace.setEnabled(False)
        for widget, show in ((self.seed, fixed), (self.spot, coupled or split),
                             (self.second, coupled and self.targets[1] is not None),
                             (self.gain, coupled and self.targets[2] is not None),
                             (self.large_correction, coupled and self.mode == "nano_probe_large_angle"),
                             (self.angle, split and probe), (self.focus, probe), (self.offset, probe)):
            self.layout().setRowVisible(widget, show)
            widget.setEnabled(show)
        self.offset.setEnabled(bool(self.focus.currentData()))
        self.zoom.setEnabled(split and probe)
        self.angle.setEnabled(self.zoom.isEnabled() and self.zoom.isChecked())
        if choice == "unavailable":
            note = ("The default dual-gap settings or Normal relay are missing or incompatible with this FEM "
                    "reference. Restore the configuration or explicitly choose another design.")
        elif choice == TEM_B:
            note = ("Auto calculates the parallel TEM currents from the gun exit. "
                    "Check a winding to override its current in A. OL drives both sides of the specimen. "
                    "Check the actual specimen angular spread after tracing.")
        elif dual:
            note = ("Normal B relay · Adjust C1, C2, C3, Mini, OL, relay and probe corrector windings. "
                    "Use vacuum screen imaging for alignment. "
                    "Check α95 near 30 mrad and 4 column crossovers at 100 µm C2. "
                    "Includes magnetic coupling and full energy spread. No saturation, heating or automatic refocusing.")
        elif choice in self.normal_relays:
            note = ("Original C1, C2 and objective geometry. Fixed currents, 100 µm C2, full energy spread, "
                    "no phase plate. Check α95 near 30 mrad and 4 column crossovers. "
                    "This trace reports geometric diameters. The 128-channel wave calculation is separate.")
            if choice == "normal_focus":
                note += (" The saved objective current sets the focus. The trace ends at the fixed specimen plane. "
                         "The separate focus analysis covers ±100 nm around the new focus.")
            elif choice == "normal_halo":
                note += (" The fit targets higher-order geometric aberrations, distant sidelobes and integrated "
                         "current outside the probe core. Cc is a diagnostic only.")
            elif choice == "normal_sixfold":
                note += (" The saved currents include objective refocusing. The fit targets C50, sixfold geometric "
                         "error, the sixth intensity harmonic and both peak density and current beyond 1 nm radius.")
        elif fixed:
            _, count, seed, label = _FIXED_LARGE[choice]
            c2 = self._fixed_c2.get(choice, "13 µm")
            note = (f"Large Angle · {label} with a 200 µm C1 insert and {c2} C2 insert. "
                    f"No refocusing. Defaults are {count:,} launches and seed {seed}. "
                    "Check the full trace for α95 near 35 mrad and 5 column crossovers. "
                    "The model uses fixed permeability with no saturation or heating.")
            if choice in ("coil_large", "geometric_large", "outer_large"):
                note += " The objective uses the field solved for the experimental coil geometry."
            if choice in ("geometric_large", "outer_large"):
                if choice == "outer_large":
                    note += (" The fit targets C83, C90, threefold errors, distant sidelobes and integrated "
                             "outer current at fixed C2 diameter and beam current.")
                else:
                    note += " The fit targets higher-order geometric aberrations, threefold errors and outer sidelobes."
                note += (" Energy spread is retained. Cc is a diagnostic only. This trace uses 7 energy channels. "
                         "Use geometric_wave.py for the finer energy comparison.")
            elif choice in _OBJECTIVE_DESIGNS:
                note += (" This trace uses 7 energy channels. Use objective_wave.py to compare "
                         "the two designs with 32 and 64 energy channels.")
        elif coupled:
            note = ("Original shared gap, fixed permeability, no saturation or heating. "
                    "Beam feedback adjusts both currents together. Small target changes can require large "
                    "opposing currents. Some target pairs are unreachable.")
            if self.targets[2] is not None:
                note += " Gain is the paraxial radius ratio from the field table entrance to the C2 foil."
            if self.large_correction.isEnabled():
                if self.large_correction.isChecked():
                    note += " Correction uses high multipole currents in the linear model."
                else:
                    note += " Using the original Large Angle relay."
                note += " Check the full trace for α95 near 35 mrad and 5 column crossovers."
        elif split:
            note = "Two-gap axisymmetric C1/C2 trial. "
            if self.mode == "micro_probe":
                note += ("Round fields only. Parallel illumination uses a high Mini excitation. "
                         "Iron has fixed permeability at every drive, with no saturation or heating model.")
            else:
                note += ("Includes the relay trial. " if self.relay else "Original relay. ")
                note += "The geometric edge target differs from measured α95."
        else:
            note = ("C1 and C2 share a magnetic gap. Setting either current can shift both images. "
                    "Select coordinated C1/C2 to adjust two optical targets together.")
        self.note.setText(note + " Simulation only.")

    def arguments(self):
        choice = self.design.currentData()
        currents = {name: _drive_value(spin) for name, (check, spin) in zip(normal_default.B_ILLUMINATION_LENSES, self._controls)
                    if check.isChecked() and check.isEnabled()}
        if choice == TEM_B:
            if any(v == self.c1.minimum() for v in currents.values()):
                raise ValueError("Enter each selected current or uncheck it to use Auto")
            return tem_b_options(int(self.count.currentText()), self.seed.value(), currents)
        if choice == "unavailable":
            raise ValueError("Default Normal relay unavailable")
        if choice in self._probe_presets:
            return normal_b_options(int(self.count.currentText()), self.seed.value(), currents,
                                    self._probe_values, regulated=choice == normal_default.MG_RELAY)
        if choice == normal_default.DESIGN:
            return normal_default.options(count=int(self.count.currentText()), seed=self.seed.value())
        if choice in self.normal_relays:
            args = ["--mode", self.mode, "--count", self.count.currentText(),
                    "--aperture-um", str(self.installed_diameter), "--relay", str(self.normal_relays[choice])]
            if self.seed.value() != normal_default.SEED:
                args.extend(["--seed", str(self.seed.value())])
            return args
        if self.design.currentData() in _FIXED_LARGE:
            flag = _FIXED_LARGE[self.design.currentData()][0]
            return ["--mode", self.mode, flag, "--count", self.count.currentText(), "--seed", str(self.seed.value())]
        args = ["--mode", self.mode, "--count", self.count.currentText(),
                "--aperture-um", str(self.aperture.value())]
        if self.normal_default and choice == "installed":
            args.append("--reference")
        if self.design.currentData() == "split":
            args.extend(["--split", "--manual", "--spot-mm", str(self.spot.value())])
            if self.angle.isEnabled():
                args.extend(["--angle-mrad", str(self.angle.value())])
        elif self.design.currentData() == "coupled":
            args.extend(["--coupled", "--spot-mm", str(self.spot.value())])
            if self.mode == "nano_probe_large_angle" and not self.large_correction.isChecked():
                args.append("--baseline-large-angle")
            if self.targets[1] is not None:
                args.extend(["--second-mm", str(self.second.value())])
            else:
                args.extend(["--foil-gain", str(self.gain.value())])
        else:
            for name, control in (("C1", self.c1), ("C2", self.c2)):
                if control.isEnabled():
                    args.extend(["--current", f"{name}={control.value()}"])
        if self.relay and self.design.currentData() in ("split", "relay"):
            args.extend(["--relay", str(self.relay)])
        if self.focus.isEnabled() and self.focus.currentData():
            args.extend(["--focus-lens", self.focus.currentData(), "--focus-nm", str(self.offset.value())])
        return args
