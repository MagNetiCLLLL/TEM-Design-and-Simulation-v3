"""Run and review gun-to-EELS FEM experiments in vacuum or with Si [110]."""

from __future__ import annotations

from pathlib import Path
import sys
from uuid import uuid4
from zipfile import BadZipFile

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from temsim.branding import application_cache_root
from temsim.fem.eels_mesh import FIXED_METADATA, fixed_column, is_fixed
from temsim.fem.eels_vacuum import is_mono, is_vacuum
from temsim.gui.eels_column_views import ColumnRays, ColumnSpectrum, SpectrometerField
from temsim.gui.fem_eels import _text
from temsim.gui.input_policy import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from temsim.paths import bundled_root


# Survey limits approximate the detector half-width in eV. Guard gaps are in µm.
_ZERO_LOSS_SURVEYS = {1600.0: (9.0, 160), 4800.0: (3.05, 50), 12000.0: (1.1, 22)}
_SOURCE_SEED = 1249
_SCATTER_SEED = 91903
_SI_CENTRE_EV = 16.7
_SI_WIDTH_EV = 3.2


def column_button(parent):
    button = QPushButton("EELS · Column…", parent)
    button.setObjectName("eelsFEMColumn")
    button.setToolTip(
        "Test the full FEM beam path in vacuum or insert Si [110]. "
        "Trace electrons from the gun through the projector to the 3D EELS spectrometer."
    )

    def open_dialog():
        dialog = EELSColumnDialog(parent)
        dialog.exec()
        dialog.deleteLater()

    button.clicked.connect(open_dialog)
    return button


def _load(folder):
    from temsim.fem.eels_joint import load_result

    return load_result(folder)


def _load_survey(folder):
    from temsim.fem.eels_survey import load_survey

    return load_survey(folder)


def _mesh_summary(field):
    keys = ("transverse_nodes", "observation_planes", "subdivisions")
    if all(field.get(key) is not None for key in keys):
        return f"{field['transverse_nodes']} × {field['observation_planes']}  ·  {field['subdivisions']}/span"
    return f"{field['elements']:,} elements"


def _energy(label, lo, value):
    box = WheelSafeDoubleSpinBox()
    box.setAccessibleName(label)
    box.setDecimals(3)
    box.setSuffix(" eV")
    box.setRange(lo, 200.0)
    box.setValue(value)
    box.setSingleStep(0.25)
    box.setKeyboardTracking(False)
    return box


def _blade_trim(side):
    box = WheelSafeDoubleSpinBox()
    box.setAccessibleName(f"{side} blade trim")
    box.setToolTip(f"{side} blade displacement along the physical x axis from its nominal position.")
    box.setDecimals(2)
    box.setSuffix(" µm")
    box.setRange(-1.0, 1.0)
    box.setSingleStep(0.01)
    box.setKeyboardTracking(False)
    return box


class _Flow(QWidget):
    """Integer transport populations. Read noise is deliberately excluded."""

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(4)
        self.values = []
        for name in (
            "Gun emission",
            "Gun exit",
            "Through C2",
            "Object plane",
            "Projector exit",
            "Through EA",
            "Through slit",
            "EELS hits",
        ):
            if self.values:
                arrow = QLabel("→")
                arrow.setStyleSheet("color: #7890af; font-size: 16px;")
                row.addWidget(arrow)
            block = QVBoxLayout()
            block.setSpacing(1)
            label, value = QLabel(name), QLabel()
            if name == "Object plane":
                self.object_plane = label
            label.setAlignment(Qt.AlignCenter)
            value.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("color: #acc2dc;")
            colour = "#67e8f9" if name == "EELS hits" else "#e1ecff"
            value.setStyleSheet(f"font-size: 18px; font-weight: 600; color: {colour};")
            block.addWidget(label)
            block.addWidget(value)
            row.addLayout(block, 1)
            self.values.append(value)

    def display(self, report, arrays):
        column = report["column"]
        if is_mono(column):
            self.object_plane.setText("Mono at object plane")
        else:
            self.object_plane.setText("Vacuum plane" if is_vacuum(column) else "Si [110]")
        counts = [
            column[key] for key in ("emitted", "gun_exit", "C2_transmitted", "sample", "passed_projector")
        ]
        counts += [report["entered"], report["passed_slit"], report["detected"]]
        if (
            counts[4] != report["emitted"]
            or not counts[0]
            or any(n < 0 or int(n) != n for n in counts)
            or any(a < b for a, b in zip(counts, counts[1:]))
        ):
            raise ValueError("Population counts are inconsistent from gun to detector")
        currents = [
            column.get(key + "_pA")
            for key in ("emitted", "gun_exit", "C2_transmitted", "sample", "passed_projector")
        ]
        currents.extend([None, None, None])
        if "current_uA" in arrays:
            currents[-1] = 1.0e6 * arrays["current_uA"][arrays["pixel"] >= 0].sum()
        for value, n, current in zip(self.values, counts, currents):
            value.setText(f"{n:,}")
            tip = f"{n / counts[0]:.4%} of the simulated launches, unweighted"
            if current is not None:
                tip += f"\nWeighted current {current:,.6g} pA"
            value.setToolTip(tip)
        return currents[-1]


class EELSColumnDialog(QDialog):
    """Archived measurements are opened explicitly and never populate a new run."""

    def __init__(self, parent=None):
        from temsim.fem.eels_stable import BAND_TRIM_UM, CENTRE_LOSS_EV, GUARD_UM, HIGH_GAIN

        super().__init__(parent)
        self.setWindowTitle("EELS · Full column and 3D spectrometer")
        self.resize(1420, 850)
        self.destination = self.output = self.column = self.field = None
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(bundled_root()))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)

        layout = QVBoxLayout(self)
        layout.setSpacing(7)
        header = QHBoxLayout()
        title = QLabel("EELS")
        title.setStyleSheet("font-size: 19px; font-weight: 600;")
        header.addWidget(title)
        self.specimen = WheelSafeComboBox()
        self.specimen.setAccessibleName("Specimen and beam energy at the object plane")
        self.specimen.addItem("Si [110]", "si_110")
        self.specimen.addItem("Vacuum · no specimen", "vacuum")
        self.specimen.addItem("Vacuum · mono at object plane", "mono")
        self.specimen.setToolTip(
            "Vacuum retains the gun energy spread without specimen scattering.\n"
            "Mono sets the kinetic energy to the projector reference at the empty object plane.\n"
            "Positions, directions, weights and the detector response are preserved."
        )
        self.specimen.currentIndexChanged.connect(self._clear)
        header.addWidget(self.specimen)
        subtitle = _text("  Gun to detector   ·   3D magnetic FEM")
        subtitle.setStyleSheet("color: #b1cae6; font-size: 13px;")
        header.addWidget(subtitle, 1)
        self.mesh = _text()
        self.mesh.setAccessibleName("3D mesh and axial subdivisions")
        self.mesh.setAlignment(Qt.AlignCenter)
        self.mesh.setStyleSheet("color: #b1cae6;")
        header.addWidget(self.mesh, 1)

        def action(text, slot, row=header):
            button = QPushButton(text)
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            row.addWidget(button)
            return button

        self.emitted = WheelSafeComboBox()
        self.emitted.setAccessibleName("Gun emission")
        self.emitted.setToolTip(
            "Number of electrons launched from the gun. Larger samples take longer to trace.\n"
            "Only electrons reaching the active detector strip contribute to the spectrum."
        )
        for count in (100_000, 131_072, 200_000, 400_000, 524_288, 1_048_576, 1_179_648, 1_310_720):
            self.emitted.addItem(f"{count:,} electrons", count)
        self.emitted.currentIndexChanged.connect(self._clear)
        header.addWidget(self.emitted)
        self.run = action("Run from gun", self.start)
        self.run.setProperty("calculationAction", True)
        self.cancel = action("Cancel", self.cancel_run)
        self.browse = action("Open run…", self._browse)
        self.folder = action(
            "Open folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))
        )
        action("Close", self.reject)
        layout.addLayout(header)
        self.controls = QWidget()
        layout.addWidget(self.controls)
        settings = QVBoxLayout(self.controls)
        settings.setContentsMargins(0, 0, 0, 0)
        inputs = QHBoxLayout()
        settings.addLayout(inputs)
        self.slit = QCheckBox("Select band")
        self.slit.setToolTip(
            "Set an energy window and adjust the two blades independently.\n"
            "The detector energy range still depends on the chosen dispersion."
        )
        self.centre = _energy("Slit centre", 0.0, 0.0)
        self.width = _energy("Slit width", 0.05, 1.0)
        for widget in (self.slit, QLabel("Centre"), self.centre, QLabel("Width"), self.width):
            inputs.addWidget(widget)
        self.dispersion = WheelSafeComboBox()
        self.dispersion.setAccessibleName("Target detector dispersion")
        for value in (240.0, 65.0, 480.0, *_ZERO_LOSS_SURVEYS):
            self.dispersion.addItem(f"{value:g} µm/eV", value)
        self.paired_indices = {}
        for value in (480.0, 1600.0):
            self.paired_indices[value] = self.dispersion.count()
            self.dispersion.addItem(f"{value:g} µm/eV · fixed", value)
        self.high_gain = float(HIGH_GAIN)
        self.high_guard_um = GUARD_UM
        self.high_centre_ev = CENTRE_LOSS_EV
        self.band_trims = tuple(BAND_TRIM_UM)
        self.manual_band = None
        self.stable_indices = {}
        for value, label in ((self.high_gain, "zero loss"), (480.0, "Si survey")):
            self.stable_indices[value] = self.dispersion.count()
            self.dispersion.addItem(f"{value:g} µm/eV · retuned {label}", value)
        self.stable_band_index = self.dispersion.count()
        self.dispersion.addItem("480 µm/eV · retuned Si band", 480.0)
        zero_loss_hint = "".join(
            f"{value:g} µm/eV for zero loss, about ±{limit:g} eV ({gap} µm guard).\n"
            for value, (limit, gap) in _ZERO_LOSS_SURVEYS.items()
        )
        self.dispersion.setToolTip(
            "65 µm/eV for a wide spectrum, 240 for the overview.\n"
            "480 µm/eV for the low-loss survey (400 µm guard).\n"
            f"{zero_loss_hint}"
            "Fixed profiles use currents fitted on two meshes.\n"
            f"Retuned zero loss uses a {self.high_guard_um:g} µm guard "
            f"and centres {self.high_centre_ev:+g} eV on the detector strip.\n"
            "Retuned 16.7 eV band sets a 3.2 eV window and applies both blade trims."
        )
        inputs.addWidget(QLabel("Dispersion preset"))
        inputs.addWidget(self.dispersion)
        self.dispersion.currentIndexChanged.connect(self._preset_changed)
        self.slit.toggled.connect(self._clear)
        self.centre.valueChanged.connect(self._clear)
        self.width.valueChanged.connect(self._clear)
        inputs.addStretch()
        self.column_button = action("Reuse column…", self._column, inputs)
        self.field_button = action("Reuse 3D field…", self._field, inputs)
        self.reset = action("Clear reuse", lambda: self.set_inputs(), inputs)
        self.blades = QWidget()
        settings.addWidget(self.blades)
        trims = QHBoxLayout(self.blades)
        trims.setContentsMargins(0, 0, 0, 0)
        self.left_trim = _blade_trim("Left")
        self.right_trim = _blade_trim("Right")
        for side, box in (("Left", self.left_trim), ("Right", self.right_trim)):
            trims.addWidget(QLabel(f"{side} blade trim"))
            trims.addWidget(box)
            box.valueChanged.connect(self._clear)
        self.trim_reset = action("Reset trims", self._reset_trims, trims)
        hint = _text("Positive trim moves a blade toward +x. Higher losses disperse toward −x.")
        hint.setStyleSheet("color: #b1cae6;")
        trims.addWidget(hint, 1)
        status_row = QHBoxLayout()
        layout.addLayout(status_row)
        self.status = _text()
        status_row.addWidget(self.status, 1)
        self.seed_controls = QWidget()
        status_row.addWidget(self.seed_controls)
        seeds = QHBoxLayout(self.seed_controls)
        seeds.setContentsMargins(0, 0, 0, 0)
        self.cold_feg = QCheckBox("Cold FEG · Young")
        self.cold_feg.setToolTip(
            "Sample the Young total-energy distribution at the gun.\n"
            "For a mono calibration the energy is reset only at the empty object plane.\n"
            "Clear both source choices to use the original angular quadrature."
        )
        self.mg_feg = QCheckBox("Cold FEG · Murphy–Good")
        self.mg_feg.setToolTip(
            "Regulate the extractor to 15 µA on the installed cold field emitter.\n"
            "New traces use the matched Normal B illumination relay.\n"
            "Clear both source choices to use the original angular quadrature."
        )
        self.cold_feg.toggled.connect(lambda checked: self._source_changed(checked, self.mg_feg))
        self.mg_feg.toggled.connect(lambda checked: self._source_changed(checked, self.cold_feg))
        self.survey = QCheckBox("Extended survey")
        self.survey.setToolTip(
            "Acquire separate exposures for the high-loss tail.\n"
            "Choose vacuum with the Murphy–Good gun and the retuned zero-loss preset."
        )
        self.survey.toggled.connect(self._clear)
        for box in (self.cold_feg, self.mg_feg, self.survey):
            seeds.addWidget(box)
        self.source_seed = WheelSafeSpinBox()
        self.scattering_seed = WheelSafeSpinBox()
        for box, label, default in (
            (self.source_seed, "Emission Sobol seed", _SOURCE_SEED),
            (self.scattering_seed, "Si scattering seed", _SCATTER_SEED),
        ):
            box.setAccessibleName(label)
            box.setRange(0, 2**31 - 1)
            box.setValue(default)
            box.setKeyboardTracking(False)
            box.valueChanged.connect(self._clear)
            caption = QLabel(label)
            if box is self.scattering_seed:
                self.scattering_label = caption
            seeds.addWidget(caption)
            seeds.addWidget(box)
        self.seed_reset = action("Reset seeds", self._reset_seeds, seeds)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.intro = _text()
        self.intro.setAlignment(Qt.AlignCenter)
        self.intro.setStyleSheet("background: #080e1b; color: #b1c7e3; font-size: 15px;")
        self.pages.addWidget(self.intro)
        self.data = QWidget()
        self.pages.addWidget(self.data)
        body = QVBoxLayout(self.data)
        body.setContentsMargins(0, 0, 0, 0)
        self.flow = _Flow()
        body.addWidget(self.flow)
        self.tabs = QTabWidget()
        body.addWidget(self.tabs, 1)
        self.rays = ColumnRays()
        self.spectrum = ColumnSpectrum()
        self.field_view = SpectrometerField()
        self.tabs.addTab(self.rays, "Full ray diagram")
        self.tabs.addTab(self.spectrum, "EELS spectrum")
        self.tabs.addTab(self.field_view, "3D FEM field")
        self.metrics = _text()
        self.metrics.setStyleSheet("color: #b1cae6;")
        body.addWidget(self.metrics)
        self._busy(False)
        self.set_inputs()

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Open a completed EELS run", str(application_cache_root("fem_eels_joint"))
        )
        if folder:
            self.open_result(folder)

    def _column(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a completed column directory")
        if folder:
            self.set_inputs(folder, self.field)

    def _field(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a solved 3D field", "", "NumPy archives (*.npz)")
        if path:
            self.set_inputs(self.column, path)

    def set_inputs(self, column=None, field=None):
        if self.destination is not None:
            raise RuntimeError("A trace is active")
        self.column = Path(column).absolute() if column is not None else None
        self.field = Path(field).absolute() if field is not None else None
        for button, file, name in (
            (self.column_button, self.column, "column"),
            (self.field_button, self.field, "3D field"),
        ):
            button.setText(f"Change {name}…" if file else f"Reuse {name}…")
            button.setToolTip(str(file) if file else f"Use an explicitly selected {name} in the next run")
        self.field_button.setToolTip(
            self.field_button.toolTip() + "\nOnly fields solved on the fixed 3D mesh can be reused."
        )
        self.column_button.setToolTip(
            self.column_button.toolTip() + "\nThe selected column supplies the source, specimen, launch count and seeds. "
            "Clear reuse to edit the sampling settings."
        )
        self.reset.setEnabled(bool(self.column or self.field))
        self.specimen.setVisible(self.column is None)
        self.specimen.setEnabled(self.column is None)
        self.emitted.setVisible(self.column is None)
        self.emitted.setEnabled(self.column is None)
        self.seed_controls.setVisible(self.column is None)
        self.seed_controls.setEnabled(self.column is None)
        self.run.setText("Trace from entrance" if self.column else "Run from gun")
        self._clear()

    def _paired(self):
        return self.dispersion.currentIndex() in self.paired_indices.values()

    def _vacuum(self):
        return self.column is None and self.specimen.currentData() in ("vacuum", "mono")

    def _mono(self):
        return self.column is None and self.specimen.currentData() == "mono"

    def _source_changed(self, checked, other):
        if checked:
            with QSignalBlocker(other):
                other.setChecked(False)
        self._clear()

    def _source(self):
        if self._vacuum():
            return next((box for box in (self.cold_feg, self.mg_feg) if box.isChecked()), None)
        return None

    def _can_survey(self):
        return (
            self.column is None and self._source() is self.mg_feg and not self._mono() and not self.slit.isChecked()
            and self.dispersion.currentIndex() == self.stable_indices[self.high_gain]
        )

    def _strip_default(self):
        if self.column is None and self._source() is self.mg_feg and self._mono():
            return 0.0
        return self.high_centre_ev

    def _stable(self):
        index = self.dispersion.currentIndex()
        return index in self.stable_indices.values() or index == self.stable_band_index

    def _set_band(self, selected, centre, width, trims):
        with QSignalBlocker(self.slit), QSignalBlocker(self.width), QSignalBlocker(self.centre):
            self.slit.setChecked(selected)
            self.centre.setValue(centre)
            self.width.setValue(width)
        with QSignalBlocker(self.left_trim), QSignalBlocker(self.right_trim):
            self.left_trim.setValue(trims[0])
            self.right_trim.setValue(trims[1])

    def _preset_changed(self):
        if self._stable():
            if self.manual_band is None:
                self.manual_band = (
                    self.slit.isChecked(), self.centre.value(), self.width.value(),
                    (self.left_trim.value(), self.right_trim.value()),
                )
            if self.dispersion.currentIndex() == self.stable_band_index:
                self._set_band(True, _SI_CENTRE_EV, _SI_WIDTH_EV, self.band_trims)
            else:
                self._set_band(False, 0.0, 1.0, (0.0, 0.0))
        elif self.manual_band is not None:
            self._set_band(*self.manual_band)
            self.manual_band = None
        self._clear()

    def _reset_seeds(self):
        self.source_seed.setValue(_SOURCE_SEED)
        if not self._vacuum():
            self.scattering_seed.setValue(_SCATTER_SEED)

    def _reset_trims(self):
        left, right = self._default_trims()
        self.left_trim.setValue(left)
        self.right_trim.setValue(right)

    def _default_trims(self):
        return self.band_trims if self.dispersion.currentIndex() == self.stable_band_index else (0.0, 0.0)

    def _trims(self):
        if not self.slit.isChecked():
            return (0.0, 0.0)
        return self.left_trim.value(), self.right_trim.value()

    def arguments(self):
        args = []
        if self.column is None:
            for option, value, default in (
                ("--emitted", self.emitted.currentData(), 100_000),
                ("--source-seed", self.source_seed.value(), _SOURCE_SEED),
            ):
                if value != default:
                    args.extend([option, str(value)])
            if self._vacuum():
                args.append("--vacuum")
                if self._mono():
                    args.append("--mono")
                if self._source() is self.cold_feg:
                    args.append("--cold-feg")
                elif self._source() is self.mg_feg:
                    args.append("--mg-feg")
                    if self._can_survey() and self.survey.isChecked():
                        args.append("--survey")
            elif self.scattering_seed.value() != _SCATTER_SEED:
                args.extend(["--seed", str(self.scattering_seed.value())])
        if self.dispersion.currentData() != 240.0:
            args.extend(["--dispersion", str(self.dispersion.currentData())])
        if self._paired():
            args.append("--paired")
        if self._stable():
            args.append("--stable-focus")
        if self.slit.isChecked():
            args.extend(["--slit-ev", str(self.width.value()), "--centre-ev", str(self.centre.value())])
            left, right = self._trims()
            if left or right or self._stable():
                args.extend(["--blade-trim-um", str(left), str(right)])
        for flag, source in (("--column", self.column), ("--field", self.field)):
            if source is not None:
                args.extend((flag, str(source)))
        return args

    def _clear(self):
        self.pages.setCurrentWidget(self.intro)
        self.output = None
        self.mesh.setText("Fixed mesh  " + _mesh_summary(FIXED_METADATA))
        self.mesh.setToolTip(
            "EELS transverse nodes × observation planes and axial subdivisions per span.\n"
            "New runs also check the installed gun, condenser, projector and image-corrector meshes."
        )
        self.folder.setEnabled(False)
        self.slit.setEnabled(not self._stable())
        self.centre.setEnabled(self.slit.isChecked() and not self._stable())
        self.width.setEnabled(self.slit.isChecked() and not self._stable())
        self.blades.setVisible(self.slit.isChecked())
        self.blades.setEnabled(self.slit.isChecked())
        self.trim_reset.setText("Restore preset trims" if self._stable() else "Reset trims")
        self.trim_reset.setEnabled(self._trims() != self._default_trims())
        vacuum = self._vacuum()
        for box in (self.cold_feg, self.mg_feg):
            box.setVisible(vacuum)
            box.setEnabled(vacuum)
        self.survey.setVisible(self._source() is self.mg_feg and not self._mono())
        can_survey = self._can_survey()
        self.survey.setEnabled(can_survey)
        if not can_survey:
            with QSignalBlocker(self.survey):
                self.survey.setChecked(False)
        # An explicitly reused column owns its specimen identity.
        silicon = self.column is None and not vacuum
        self.dispersion.setItemText(
            self.stable_indices[480.0], "480 µm/eV · retuned " + ("Si survey" if silicon else "survey")
        )
        self.dispersion.setItemText(
            self.stable_band_index, "480 µm/eV · retuned " + ("Si band" if silicon else "16.7 eV band")
        )
        self.scattering_label.setVisible(not vacuum)
        self.scattering_seed.setVisible(not vacuum)
        self.scattering_seed.setEnabled(not vacuum)
        self.seed_reset.setEnabled(
            self.source_seed.value() != _SOURCE_SEED
            or (not vacuum and self.scattering_seed.value() != _SCATTER_SEED)
        )
        self.status.setStyleSheet("color: #acc2dc;")
        self.status.setToolTip("")
        self.status.setText(
            "   ·   ".join(
                (
                    f"Column: {self.column}" if self.column else f"New gun trace · {self.emitted.currentText()}",
                    f"Field: {self.field}" if self.field else "New spectrometer solve",
                )
            )
        )
        guide = ""
        if self._stable() and self.dispersion.currentData() == self.high_gain:
            guide = f"Retuned zero-loss survey with a {self.high_guard_um:g} µm guard gap.\n"
            if self.survey.isChecked():
                guide += "The central exposure uses an independently measured zero-loss reference.\n"
            else:
                guide += (
                    f"The magnets place {self._strip_default():+g} eV at strip centre. "
                    "Energy loss remains relative to the projector reference.\n"
                )
        elif self.dispersion.currentIndex() == self.stable_band_index:
            guide = "The retuned band uses a 3.2 eV window at 16.7 eV. Both blade trims are adjustable.\n"
            if vacuum:
                guide += "This window excludes the direct beam. Choose retuned zero loss to measure it.\n"
        elif self.dispersion.currentData() in _ZERO_LOSS_SURVEYS:
            limit, gap = _ZERO_LOSS_SURVEYS[self.dispersion.currentData()]
            guide = f"Zero-loss detail spans about ±{limit:g} eV.\n"
            if not self.slit.isChecked():
                guide += f"Survey mode uses a {gap} µm guard gap.\n"
        elif self.dispersion.currentData() == 480.0 and not self.slit.isChecked():
            guide = "The low-loss survey uses a 400 µm guard gap.\n"
        if self._paired():
            guide += "The fixed currents were fitted on two meshes. This trace uses the locked 3D mesh.\n"
        if self.column:
            sample = "The selected column supplies the specimen setting and incident electrons."
        elif vacuum:
            if self._mono():
                sample = (
                    "Vacuum calibration · The gun and illumination use the selected energy spread.\n"
                    "Each electron takes the projector reference energy at the empty object plane. "
                    "Its position, direction and current weight are unchanged."
                )
            else:
                sample = "Vacuum test · No specimen scattering. The beam retains its source energy spread."
            if self.cold_feg.isChecked():
                sample += "\nCold FEG · Young total-energy distribution at the gun."
            elif self.mg_feg.isChecked():
                sample += "\nCold FEG · Murphy–Good emission and matched Normal B illumination."
                if self.survey.isChecked():
                    sample += "\nSeparate shifted exposures extend the high-loss tail. Counts refer to the central exposure."
                elif not self._mono() and not self._can_survey():
                    sample += "\nChoose the retuned zero-loss preset to enable the extended survey."
            if self.dispersion.currentData() != self.high_gain and not self.slit.isChecked():
                guide += f"Use {self.high_gain:g} µm/eV · retuned zero loss for the highest dispersion.\n"
        else:
            sample = "Run a Si [110] exposure or open a completed run."
            if self.dispersion.currentData() >= 1600.0:
                guide += "Use 480 µm/eV for the Si 12–22 eV region.\n"
        self.intro.setText(
            f"{sample}\n\n{guide}"
            "The detector spectrum is measured from active-strip arrivals.\n"
            "Point spread and electronic noise are applied to a separate readout."
        )

    def open_result(self, directory, *, fresh=False):
        from temsim.physics.cold_feg_sampling import METHOD as young_method
        from temsim.physics.mg_emission import METHOD as mg_method

        if self.destination is not None:
            raise RuntimeError("A trace is active")
        self._clear()
        try:
            directory = Path(directory)
            report, arrays = _load(directory)
            slit = report["slit_ev"]
            strip_centre = report.get("strip_centre_loss_ev", 0.0)
            left, right = report.get("blade_trim_um") or (0.0, 0.0)
            field = report["field"]
            column = report["column"]
            vacuum = is_vacuum(column)
            mono = is_mono(column)
            sampling = column.get("source_sampling", {})
            if not isinstance(sampling, dict):
                raise ValueError("Invalid source sampling record.")
            source = {young_method: self.cold_feg, mg_method: self.mg_feg}.get(sampling.get("method"))
            if source is not None and not vacuum:
                raise ValueError("The selected cold field emitter requires a vacuum column.")
            survey = bool(report.get("survey"))
            if survey and (
                source is not self.mg_feg or mono or slit is not None or not report.get("stable_focus")
                or report.get("target_um_ev") != self.high_gain
            ):
                raise ValueError("The extended survey requires a Murphy–Good vacuum zero-loss exposure.")
            if survey and report["strip_centre_loss_ev"] != report["zero_calibration"]["zero_ev"]:
                raise ValueError("The central exposure differs from the measured zero-loss reference.")
            if mono and column["specimen"]["mono_ev"] != column["reference_ev"]:
                raise ValueError("Mono calibration energy differs from the projector reference.")
            source_seed = column.get("illumination_seed")
            scattering_seed = column.get("specimen", {}).get("seed")
            if fresh:
                if source is self.mg_feg and not column.get("mg_relay"):
                    raise ValueError("A new Murphy–Good run requires the matched Normal B relay.")
                if not is_fixed(field):
                    raise ValueError("The returned field does not match the fixed 3D mesh and subdivisions.")
                if not fixed_column(column):
                    raise ValueError(
                        "The returned column does not match the fixed illumination and projector meshes."
                    )
                width = self.width.value() if self.slit.isChecked() else None
                guard = None
                expected_centre = 0.0
                if width is None:
                    target = self.dispersion.currentData()
                    if self._stable() and target == self.high_gain:
                        guard = self.high_guard_um / 1000
                        expected_centre = report["zero_calibration"]["zero_ev"] if survey else self._strip_default()
                    elif target in _ZERO_LOSS_SURVEYS:
                        guard = _ZERO_LOSS_SURVEYS[target][1] / 1000
                    elif target == 480:
                        guard = 0.4
                if (
                    slit != width
                    or report.get("guard_gap_mm") != guard
                    or strip_centre != expected_centre
                    or (left, right) != self._trims()
                    or (width is not None and report["centre_ev"] != self.centre.value())
                    or report.get("target_um_ev", 240.0) != self.dispersion.currentData()
                    or report.get("paired", False) != self._paired()
                    or report.get("stable_focus", False) != self._stable()
                    or (
                        self.column is None
                        and (
                            column["emitted"] != self.emitted.currentData()
                            or source_seed != self.source_seed.value()
                            or vacuum != self._vacuum()
                            or mono != self._mono()
                            or source is not self._source()
                            or survey != self.survey.isChecked()
                            or (not vacuum and scattering_seed != self.scattering_seed.value())
                        )
                    )
                ):
                    raise ValueError("The result does not match the submitted exposure")
            current = self.flow.display(report, arrays)
            self.rays.display(report, arrays)
            self.spectrum.display(report, arrays, survey=_load_survey(directory) if survey else None)
            self.field_view.display(report, arrays)
            sensor = report["sensor"]
            sensor_note = "Slit retracted"
            if report.get("guard_gap_mm") is not None:
                sensor_note = f"Survey guard {report['slit_gap_um']:.5g} µm"
                if "strip_centre_loss_ev" in report:
                    sensor_note += f"   ·   Strip centre {strip_centre:+g} eV"
            if slit is not None:
                sensor_note = (
                    f"Slit {slit:g} eV at {report['centre_ev']:g} eV   ·   Gap {report['slit_gap_um']:.5g} µm"
                )
                if left or right:
                    sensor_note += f"   ·   Blade trims L {left:+.2f} µm / R {right:+.2f} µm"
                selection = sensor.get("selection") or {}
                for key, name in (("purity", "Kinetic-energy purity"), ("transmission", "Transmission")):
                    if selection.get(key) is not None:
                        sensor_note += f"   ·   {name} {selection[key]:.3%}"
            text = f"{field['elements']:,} elements   ·   {report['ev_per_pixel']:.5g} eV / channel"
            if current is not None:
                text += f"   ·   Weighted detector current {current:,.5g} pA"
            measurements = report.get("measurement", {})
            if mono:
                text += f"   ·   Mono at object plane {column['specimen']['mono_ev']:,.6f} eV"
            elif vacuum:
                text += "   ·   Vacuum · Gun energy spread"
            elif "inelastic_hits" in measurements:
                text += f"   ·   {measurements['inelastic_hits']:,} inelastic arrivals"
            self.metrics.setText(text + "   ·   " + sensor_note)
            if not fresh:
                self.set_inputs()
                with (
                    QSignalBlocker(self.specimen), QSignalBlocker(self.cold_feg),
                    QSignalBlocker(self.mg_feg), QSignalBlocker(self.survey),
                ):
                    medium = "mono" if mono else "vacuum" if vacuum else "si_110"
                    self.specimen.setCurrentIndex(self.specimen.findData(medium))
                    self.cold_feg.setChecked(source is self.cold_feg)
                    self.mg_feg.setChecked(source is self.mg_feg)
                    self.survey.setChecked(survey)
                self.manual_band = None
                self._set_band(slit is not None, report["centre_ev"], slit or 1.0, (left, right))
                with QSignalBlocker(self.source_seed), QSignalBlocker(self.scattering_seed):
                    self.source_seed.setValue(_SOURCE_SEED if source_seed is None else source_seed)
                    if not vacuum:
                        seed = _SCATTER_SEED if scattering_seed is None else scattering_seed
                        self.scattering_seed.setValue(seed)
                with QSignalBlocker(self.emitted), QSignalBlocker(self.dispersion):
                    count_index = self.emitted.findData(column["emitted"])
                    self.emitted.setCurrentIndex(max(count_index, 0))
                    target = report.get("target_um_ev", 240.0)
                    if report.get("stable_focus"):
                        self.manual_band = (False, 0.0, 1.0, (0.0, 0.0))
                        index = self.stable_band_index if slit is not None else self.stable_indices[target]
                    elif report.get("paired"):
                        index = self.paired_indices[target]
                    else:
                        index = self.dispersion.findData(target)
                    self.dispersion.setCurrentIndex(index)
                self._clear()
                if not is_fixed(field):
                    self.mesh.setText("Reference mesh  " + _mesh_summary(field))
                    self.mesh.setToolTip("Historical result. New traces use the fixed 3D mesh.")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            ArithmeticError,
            RuntimeError,
            BadZipFile,
        ) as exc:
            self._failed(str(exc))
            return False
        self.status.setStyleSheet("color: #67e8f9;")
        mode = "Completed trace" if fresh else "Opened reference"
        reused = ["Vacuum · mono at object plane" if mono else "Vacuum" if vacuum else "Si [110]"]
        if source is not None:
            reused.append(source.text())
        if source is self.mg_feg:
            reused.append("MG matched" if column.get("mg_relay") else "Original relay")
        if survey:
            reused.append("Central exposure shown · Multi-exposure spectrum")
        if fixed_column(column):
            reused.append("Fixed column mesh")
        elif is_fixed(field):
            reused.append("Historical column")
        if report.get("standard_focus"):
            reused.append("Standard blade focus control")
        if report.get("stable_focus"):
            reused.append("Retuned focus")
        if report.get("paired"):
            reused.append("Fixed currents · two-mesh fit")
        if fresh and self.column:
            reused.append("column reused")
            if source_seed is not None:
                reused.append(f"Sobol seed {source_seed}")
            if not vacuum and scattering_seed is not None:
                reused.append(f"Si scattering seed {scattering_seed}")
        if fresh and self.field:
            reused.append("field reused")
        if sensor.get("uncalibrated_hits"):
            reused.append(f"{sensor['uncalibrated_hits']:,} hits outside the calibration interval")
            self.status.setStyleSheet("color: #ffbd65;")
        if report.get("events", {}).get("field_domain"):
            reused.append(f"{report['events']['field_domain']:,} rays left the field domain")
            self.status.setStyleSheet("color: #ffbd65;")
        self.status.setText("   ·   ".join([mode, directory.name, *reused]))
        self.status.setToolTip(str(directory))
        self.pages.setCurrentWidget(self.data)
        self.output = directory
        self.folder.setEnabled(True)
        return True

    def _busy(self, active):
        self.controls.setEnabled(not active)
        self.specimen.setEnabled(not active and self.column is None)
        self.emitted.setEnabled(not active and self.column is None)
        self.seed_controls.setEnabled(not active and self.column is None)
        self.browse.setEnabled(not active)
        self.run.setEnabled(not active)
        self.cancel.setEnabled(active)

    def start(self):
        if self.destination is not None or self.process.state() != QProcess.NotRunning:
            return
        self._clear()
        self._busy(True)
        self.destination = application_cache_root("fem_eels_joint") / uuid4().hex
        self._log = ""
        source = "reused column" if self.column else (
            f"{self.specimen.currentText()}   ·   {self.emitted.currentText()} from gun"
        )
        self.status.setText(f"Starting EELS acquisition   ·   {source}")
        self.intro.setText("Preparing the column and spectrometer…")
        self.process.start(
            sys.executable,
            ["-u", "-m", "tools.nanoprobe_total_field.eels_joint", str(self.destination), *self.arguments()],
        )

    def _read(self):
        self._log = (self._log + bytes(self.process.readAllStandardOutput()).decode(errors="replace"))[-8000:]
        if self.destination is not None and self._log.strip():
            self.intro.setText(self._log.strip().splitlines()[-1][-400:])

    def _failed(self, detail):
        self.status.setStyleSheet("color: #ffbd65;")
        self.status.setText("No spectrum displayed.")
        self.intro.setText(detail)

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._finished(1, QProcess.CrashExit)

    def _finished(self, code, status):
        if self.destination is None:
            return
        self._read()
        output, self.destination = self.destination, None
        self._busy(False)
        if code or status != QProcess.NormalExit:
            self._failed(self._log.strip()[-1600:] or self.process.errorString())
            return
        self.open_result(output, fresh=True)

    def cancel_run(self):
        if self.destination is None:
            return
        if self.process.state() != QProcess.NotRunning:
            import psutil

            pid = self.process.processId()
            try:
                children = psutil.Process(pid).children(recursive=True) if pid else []
                for child in reversed(children):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            self.destination = None
            self.process.kill()
            self.process.waitForFinished(3000)
        self.destination = None
        self._busy(False)
        self._clear()
        self.status.setText("Trace cancelled.")

    def done(self, result):
        self.cancel_run()
        if self.process.state() == QProcess.NotRunning:
            super().done(result)
