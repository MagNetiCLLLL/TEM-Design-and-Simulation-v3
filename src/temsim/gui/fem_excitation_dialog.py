"""Signed winding currents for a new FEM working point."""

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QHeaderView, QLabel, QLineEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from temsim.joint_fem import fem_aperture_openings, fem_gun_lens_voltage_kv, input_file, load_profile


class FEMExcitationDialog(QDialog):
    def __init__(self, profile, parent=None):
        super().__init__(parent)
        self.setWindowTitle("FEM excitation and apertures")
        self.resize(680, 620)
        self.settings = None
        layout = QVBoxLayout(self)
        self.electrodes = load_profile(input_file(profile, "electrodes"))["request"]
        self.openings = {}
        form = QFormLayout()
        for key, diameter in fem_aperture_openings(self.electrodes).items():
            edit = QLineEdit(repr(diameter))
            self.openings[key] = edit
            form.addRow(f"{key[:2].upper()} aperture diameter (µm)", edit)
        self.aperture = self.openings["c1_aperture_um"]
        excitation = load_profile(input_file(profile, "excitation"))
        self.gun_lens = QLineEdit(repr(fem_gun_lens_voltage_kv(excitation=excitation)))
        self.gun_lens.setToolTip("Electrostatic gun-lens voltage relative to the tip. FEM-own excitation; "
                                 "the thin-lens and ideal-coil methods keep their own.")
        form.addRow("Gun lens voltage (kV, from tip)", self.gun_lens)
        layout.addLayout(form)
        self.currents = QTableWidget(len(profile["current_A"]), 2)
        self.currents.setHorizontalHeaderLabels(["Winding", "Signed current (A)"])
        self.currents.verticalHeader().hide()
        self.currents.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for i, (key, value) in enumerate(profile["current_A"].items()):
            title = QTableWidgetItem(key)
            title.setFlags(title.flags() & ~Qt.ItemIsEditable)
            item = QTableWidgetItem(repr(value))
            if key.startswith(("entrance", "ac/")):
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip("The installed native solver implements these saddle windings at zero current.")
            self.currents.setItem(i, 0, title)
            self.currents.setItem(i, 1, item)
        layout.addWidget(self.currents)
        self.error = QLabel()
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        rebuild = QPushButton("Solve fields and trace")
        buttons.addButton(rebuild, QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        try:
            openings = fem_aperture_openings(self.electrodes,
                {key: float(edit.text()) for key, edit in self.openings.items()})
            currents = {self.currents.item(i, 0).text(): float(self.currents.item(i, 1).text())
                        for i in range(self.currents.rowCount())}
            if not all(math.isfinite(value) for value in currents.values()):
                raise ValueError("Each winding current must be finite.")
            gun_lens = fem_gun_lens_voltage_kv({"gun_lens_voltage_kv": float(self.gun_lens.text())})
            self.settings = {"current_A": currents, "gun_lens_voltage_kv": gun_lens, **openings}
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()
