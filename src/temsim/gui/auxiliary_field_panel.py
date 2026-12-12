"""Station controls for ideal deflectors, stigmators and corrector multipoles."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton

from temsim.gui.input_policy import WheelSafeComboBox as QComboBox
from temsim.gui.simulation_menu import editor_optics_mode


class AuxiliaryFieldPanel(QGroupBox):
    changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__("Deflectors, stigmators and multipoles", parent)
        self.state = None
        self.form = QFormLayout(self)
        self.station = QComboBox()
        self.form.addRow("Station", self.station)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.form.addRow(self.note)
        self.z = QLineEdit()
        self.x = QLineEdit()
        self.y = QLineEdit()
        self.turns = QLineEdit()
        self.inner = QLineEdit()
        self.outer = QLineEdit()
        self.length = QLineEdit()
        self.form.addRow("Station plane z (mm)", self.z)
        self.form.addRow("X", self.x)
        self.form.addRow("Y", self.y)
        self.form.addRow("Turns per coil", self.turns)
        self.form.addRow("Inner envelope diameter (mm)", self.inner)
        self.form.addRow("Outer envelope diameter (mm)", self.outer)
        self.form.addRow("Axial length (mm)", self.length)
        self.field = QLabel()
        self.field.setWordWrap(True)
        self.field.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.form.addRow("Calculated B at x = 1 mm, y = 0", self.field)
        self.apply = QPushButton("Apply station settings")
        self.form.addRow(self.apply)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.form.addRow(self.error)
        self.apply.clicked.connect(self._apply)
        self.station.currentIndexChanged.connect(self.refresh)

    def set_state(self, state):
        from temsim.editable_auxiliary import auxiliary_channels
        self.state = state
        selected = self.station.currentData()
        channels = auxiliary_channels(state)
        self.station.blockSignals(True)
        self.station.clear()
        for key, label in channels.items():
            self.station.addItem(label, key)
        self.station.setCurrentIndex(max(0, self.station.findData(selected)))
        self.station.blockSignals(False)
        self.refresh()

    def refresh(self, *_):
        from temsim.editable_auxiliary import auxiliary_controls
        key = self.station.currentData()
        self.apply.setEnabled(False)
        self.error.clear()
        self.note.clear()
        self.field.clear()
        for widget in (self.z, self.x, self.y, self.turns, self.inner, self.outer, self.length):
            widget.clear()
        if not key:
            self.error.setText("The installed instrument has no supported transverse station.")
            return
        try:
            data = auxiliary_controls(self.state, key)
        except (KeyError, TypeError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        thin = editor_optics_mode(self.state) == "thin"
        note = ("Signed transverse field integrals at local x = 1 mm, y = 0."
                if thin else f"Signed winding currents. Source: {data.get('current_source', 'editable instrument')}.")
        self.note.setText(note)
        self.z.setReadOnly(not thin)
        # Applying a different input also writes these fields back to the model.
        # Keep the shortest full-precision text for every editable number.
        for widget, field in ((self.z, "z_mm"), (self.x, "x"), (self.y, "y")):
            widget.setText(str(float(data[field])))
        self.form.labelForField(self.x).setText("∫Bx dz (T·mm)" if thin else "X winding current (A)")
        self.form.labelForField(self.y).setText("∫By dz (T·mm)" if thin else "Y winding current (A)")
        self.form.setRowVisible(self.y, bool(data["has_y"]))
        for widget, name in ((self.turns, "turns"), (self.inner, "inner_diameter_mm"),
                             (self.outer, "outer_diameter_mm"), (self.length, "length_mm")):
            self.form.setRowVisible(widget, not thin)
            if not thin:
                widget.setText(str(data[name]) if widget is self.turns else str(float(data[name])))
        self.form.setRowVisible(self.field, not thin)
        if not thin:
            self.field.setText("   ".join(f"B{axis} = {data[f'field_{axis}_t']:.8g} T" for axis in "xyz"))
        self.apply.setEnabled(True)

    def _apply(self):
        from temsim.editable_auxiliary import set_auxiliary_strength
        try:
            kwargs = {"x": float(self.x.text()), "y": float(self.y.text())}
            if editor_optics_mode(self.state) == "thin":
                kwargs["z_mm"] = float(self.z.text())
            else:
                kwargs.update(turns=int(self.turns.text()), inner_diameter_mm=float(self.inner.text()),
                              outer_diameter_mm=float(self.outer.text()), length_mm=float(self.length.text()))
            set_auxiliary_strength(self.state, self.station.currentData(), **kwargs)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.error.setText(str(exc))
            return
        self.refresh()
        self.changed.emit("transverse_station")
