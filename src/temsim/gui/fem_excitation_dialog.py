"""Signed winding currents for a new FEM working point."""

import math
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QHeaderView, QLabel, QLineEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from temsim.fem.relay import trial_currents
from temsim.fem.profiles import (default_fem_profile, fem_aperture_openings, fem_gun_lens_voltage_kv,
                                 input_file, load_profile, validate_active_fem_profile, validate_objective_currents)


class FEMExcitationDialog(QDialog):
    def __init__(self, profile, parent=None, *, profile_path=None):
        super().__init__(parent)
        self.setWindowTitle("FEM excitation and apertures")
        self.resize(680, 620)
        self.settings = None
        layout = QVBoxLayout(self)
        if profile is None:
            from temsim.fem import normal_default
            config = normal_default.settings()
            self.electrodes = normal_default.aperture_request(config)
            currents = config["current_A"]
            excitation = {}
        else:
            self.electrodes = load_profile(input_file(profile, "electrodes"))["request"]
            currents = profile["current_A"]
            excitation = load_profile(input_file(profile, "excitation"))
        self.openings = {}
        form = QFormLayout()
        for key, diameter in fem_aperture_openings(self.electrodes).items():
            edit = QLineEdit(repr(diameter))
            self.openings[key] = edit
            form.addRow(f"{key[:2].upper()} aperture diameter (µm)", edit)
        self.aperture = self.openings["c1_aperture_um"]
        self.gun_lens = QLineEdit(repr(fem_gun_lens_voltage_kv(excitation=excitation)))
        self._initial_electrodes = {edit: edit.text() for edit in (*self.openings.values(), self.gun_lens)}
        self.gun_lens.setToolTip("Gun-lens voltage relative to the tip. Thin-lens and ideal-coil "
                                 "settings are independent of this FEM working point.")
        form.addRow("Gun lens voltage (kV, from tip)", self.gun_lens)
        layout.addLayout(form)
        if profile is None:
            scope = QLabel("Rebuild uses the original shared-gap instrument and configured Normal halo currents. "
                           "It creates a separate instrument and traces its paired source. To solve the dual-gap "
                           "insert with the default sampling, cancel and use Retrace with B selected.")
        else:
            scope = QLabel("Particle tracking stops at the specimen. Currents in downstream lenses enter the "
                           "field solve, but fields confined beyond the specimen cannot affect the displayed probe.")
        scope.setWordWrap(True)
        layout.addWidget(scope)
        self.currents = QTableWidget(len(currents), 2)
        self.currents.setHorizontalHeaderLabels(["Winding", "Signed current (A)"])
        self.currents.verticalHeader().hide()
        self.currents.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for i, (key, value) in enumerate(currents.items()):
            title = QTableWidgetItem(key)
            title.setFlags(title.flags() & ~Qt.ItemIsEditable)
            item = QTableWidgetItem(repr(value))
            if key.startswith(("entrance", "ac/")):
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip("The installed native solver implements these saddle windings at zero current.")
            elif key.startswith("objective_lens/"):
                item.setToolTip("Both objective packs share one series supply. Enter the same signed current for each.")
            self.currents.setItem(i, 0, title)
            self.currents.setItem(i, 1, item)
        layout.addWidget(self.currents)
        self.error = QLabel()
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        manifest = default_fem_profile() if profile_path is None else Path(profile_path)
        trial_path = manifest.with_name("relay-trial.json")
        self.trial_button = QPushButton("Load relay trial")
        self.trial_button.setToolTip("No relay-trial.json was found beside this working point.")
        self.trial_button.setAutoDefault(False)
        self.trial_button.setEnabled(False)
        if profile is None:
            self.trial_button.setToolTip("Select the legacy reference before loading a different relay trial.")
        elif trial_path.is_file():
            try:
                updates = trial_currents(profile, load_profile(trial_path))
                validate_active_fem_profile(profile)
            except (OSError, TypeError, KeyError, ValueError) as exc:
                self.trial_button.setToolTip(str(exc))
            else:
                self.trial_button.setToolTip(f"Preview currents from {trial_path}. "
                                             "No field solve starts until you choose Solve fields and trace.")
                self.trial_button.setEnabled(True)
                self.trial_button.clicked.connect(lambda: self._preview_trial(profile, updates))
        buttons.addButton(self.trial_button, QDialogButtonBox.ActionRole)
        rebuild = QPushButton("Solve fields and trace")
        buttons.addButton(rebuild, QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _preview_trial(self, profile, updates):
        # Do not silently mix a candidate with another gun or overwrite edits.
        if (any(self.currents.item(i, 1).text() != repr(value)
                for i, value in enumerate(profile["current_A"].values()))
                or any(edit.text() != initial for edit, initial in self._initial_electrodes.items())):
            self.error.setText("Existing edits retained. Reopen the original working point to preview this trial.")
            return
        for i, key in enumerate(profile["current_A"]):
            if key in updates:
                self.currents.item(i, 1).setText(repr(updates[key]))
        self.trial_button.setEnabled(False)
        self.error.setText("Experimental linear FEM currents loaded. The original working point is unchanged. "
                           "A new solve uses a separate output directory.")

    def accept(self):
        try:
            openings = fem_aperture_openings(self.electrodes,
                {key: float(edit.text()) for key, edit in self.openings.items()})
            currents = {self.currents.item(i, 0).text(): float(self.currents.item(i, 1).text())
                        for i in range(self.currents.rowCount())}
            if not all(math.isfinite(value) for value in currents.values()):
                raise ValueError("Each winding current must be finite.")
            validate_objective_currents(currents)
            gun_lens = fem_gun_lens_voltage_kv({"gun_lens_voltage_kv": float(self.gun_lens.text())})
            self.settings = {"current_A": currents, "gun_lens_voltage_kv": gun_lens, **openings}
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()
