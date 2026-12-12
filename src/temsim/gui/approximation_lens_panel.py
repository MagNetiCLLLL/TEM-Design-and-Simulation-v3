"""Operating controls for the two column approximations."""

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from temsim.gui.input_policy import WheelSafeComboBox as QComboBox
from temsim.gui.simulation_menu import OPTICS_LABELS, editor_optics_mode


def _readout():
    label = QLabel()
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class ApproximationLensPanel(QGroupBox):
    changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = None
        self.lens_key = None
        self.windings = []
        layout = QVBoxLayout(self)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)
        thin = QWidget()
        thin_form = QFormLayout(thin)
        self.plane = QLineEdit()
        self.field = QLineEdit()
        self.integrals = _readout()
        thin_form.addRow("Action plane z (mm)", self.plane)
        thin_form.addRow("Signed equivalent field (T)", self.field)
        thin_form.addRow("Integrated action", self.integrals)
        self.apply_thin = QPushButton("Apply plane and field")
        self.apply_thin.clicked.connect(self._apply_thin)
        thin_form.addRow(self.apply_thin)
        self.pages.addWidget(thin)

        coil = QWidget()
        coil_form = QFormLayout(coil)
        self.current = QLineEdit()
        self.coil_plane = _readout()
        self.current_source = _readout()
        self.field_result = _readout()
        self.ampere_turns = _readout()
        coil_form.addRow("Lens reference plane", self.coil_plane)
        coil_form.addRow("Current in each turn (A)", self.current)
        coil_form.addRow("Current source", self.current_source)
        self.apply_current = QPushButton("Apply current")
        self.apply_current.clicked.connect(self._apply_current)
        coil_form.addRow(self.apply_current)
        coil_form.addRow("Excitation (N × I)", self.ampere_turns)
        coil_form.addRow("Calculated axial field at reference plane", self.field_result)
        self.winding = QComboBox()
        self.turns = QLineEdit()
        self.inner = QLineEdit()
        self.outer = QLineEdit()
        self.intervals = QLineEdit()
        self.intervals.setPlaceholderText("start, end | start, end")
        self.intervals.setToolTip("Enter the paired axial limits in mm, using | between winding packs.")
        coil_form.addRow("Winding", self.winding)
        coil_form.addRow("Winding turns N", self.turns)
        coil_form.addRow("Inner envelope diameter (mm)", self.inner)
        coil_form.addRow("Outer envelope diameter (mm)", self.outer)
        coil_form.addRow("Axial intervals (mm)", self.intervals)
        self.apply_winding = QPushButton("Apply winding")
        self.apply_winding.clicked.connect(self._apply_winding)
        coil_form.addRow(self.apply_winding)
        self.winding.currentIndexChanged.connect(self._show_winding)
        self.pages.addWidget(coil)
        self.error = _readout()
        layout.addWidget(self.error)

    def set_lens(self, state, key):
        from temsim.editable_optics import lens_controls
        self.state, self.lens_key = state, key
        mode = editor_optics_mode(state) if state is not None else None
        self.setVisible(mode is not None and key is not None)
        if not mode or key is None:
            return
        self.setTitle(OPTICS_LABELS[mode])
        try:
            controls = lens_controls(state, key)
        except (KeyError, ValueError, TypeError) as exc:
            self.pages.hide()
            self.error.setText(str(exc))
            return
        self.pages.show()
        self.error.clear()
        self.pages.setCurrentIndex(0 if mode == "thin" else 1)
        if mode == "thin":
            # Apply submits the whole group, including untouched values.
            self.plane.setText(str(controls["z_mm"]))
            self.field.setText(str(controls["field_t"]))
            self.integrals.setText(f"∫B dz = {controls['field_integral_t_mm']:.8g} T·mm    "
                                   f"∫B² dz = {controls['focus_integral_t2_mm']:.8g} T²·mm")
        else:
            self.current.setText(str(controls["current_a"]))
            self.current_source.setText(controls.get("current_source", "Editable instrument"))
            self.coil_plane.setText(f"{controls['z_mm']:.8g} mm")
            self.field_result.setText(f"{controls['field_t']:.9g} T")
            self.ampere_turns.setText(f"{controls['ampere_turns']:.9g} A·turn")
            selected = self.winding.currentData()
            self.windings = controls["windings"]
            self.winding.blockSignals(True)
            self.winding.clear()
            for winding in self.windings:
                self.winding.addItem(winding["key"], winding["key"])
            self.winding.setCurrentIndex(max(0, self.winding.findData(selected)))
            self.winding.blockSignals(False)
            self._show_winding()

    def _show_winding(self, *_):
        idx = self.winding.currentIndex()
        self.apply_winding.setEnabled(idx >= 0)
        if idx < 0:
            return
        row = self.windings[idx]
        self.turns.setText(str(row["turns"]))
        self.inner.setText(str(row["inner_diameter_mm"]))
        self.outer.setText(str(row["outer_diameter_mm"]))
        self.intervals.setText(" | ".join(f"{a}, {b}" for a, b in row["axial_intervals_mm"]))

    def _apply(self, callback, parameter):
        try:
            callback()
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            self.error.setText(str(exc))
            return
        self.set_lens(self.state, self.lens_key)
        self.changed.emit(parameter)

    def _apply_thin(self):
        from temsim.editable_optics import set_thin_lens
        self._apply(lambda: set_thin_lens(self.state, self.lens_key, z_mm=float(self.plane.text()),
                                          field_t=float(self.field.text())), "thin_lens")

    def _apply_current(self):
        from temsim.editable_optics import set_coil_current
        self._apply(lambda: set_coil_current(self.state, self.lens_key, float(self.current.text())), "ideal_coil_current")

    def _apply_winding(self):
        from temsim.editable_optics import set_coil_winding

        def apply():
            intervals = []
            for pair in self.intervals.text().split("|"):
                start, end = (float(value) for value in pair.split(","))
                if not (math.isfinite(start) and math.isfinite(end) and start < end):
                    raise ValueError("Enter two finite, increasing axial limits for each winding interval.")
                intervals.append((start, end))
            set_coil_winding(self.state, self.lens_key, self.winding.currentData(),
                             turns=int(self.turns.text()), inner_diameter_mm=float(self.inner.text()),
                             outer_diameter_mm=float(self.outer.text()), axial_intervals_mm=intervals)

        self._apply(apply, "ideal_coil_winding")
