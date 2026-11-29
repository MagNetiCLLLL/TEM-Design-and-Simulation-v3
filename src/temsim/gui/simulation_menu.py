"""Calculation methods of the TEM simulator."""

from PySide6.QtCore import Signal
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import QMenu


OPTICS_LABELS = {
    "fem": "Finite element (material fields)",
    "thin": "Thin-lens approximation",
    "coil": "Ideal electromagnetic coils",
}


def editor_optics_mode(state):
    mode = getattr(state, "simulation_mode", None)
    if mode == "ideal_thin":
        return "thin"
    if mode == "unified" and state.round_lens_field_model == "copper_coil":
        return "coil"
    return None


def round_lens_owner(key, parts, lens_keys):
    """Resolve a selected magnetic body to its editable round lens."""
    if key in lens_keys:
        return key
    part = parts.get(key, {})
    profile = part.get("mechanical_profile", "")
    if not any(word in profile for word in ("magnetic", "winding", "coil", "pole", "yoke")):
        return None
    visited = set()
    while key and key not in visited:
        visited.add(key)
        part = parts.get(key, {})
        for field in ("field_source_key", "parent_key"):
            if part.get(field) in lens_keys:
                return part[field]
        key = part.get("parent_key")
    return None


class SimulationMenu(QMenu):
    mode_requested = Signal(str)
    configure_requested = Signal()

    def __init__(self, parent=None):
        super().__init__("Simulation", parent)
        self.setObjectName("simulationMenu")
        self.mode_group = QActionGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_actions = {}
        for key, label in OPTICS_LABELS.items():
            action = self.addAction(label)
            action.setObjectName(f"simulationMode_{key}")
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, k=key: self.mode_requested.emit(k))
            self.mode_group.addAction(action)
            self.mode_actions[key] = action
        self.addSeparator()
        self.single_electron_action = self.addAction("Single-electron emission…")
        self.single_electron_action.setObjectName("singleElectronEmission")
        self.single_electron_action.setCheckable(True)
        self.single_electron_action.setToolTip("Set the emission conditions and follow one electron in the Nanoprobe Normal FEM fields.")
        self.lens_scan_action = self.addAction("Lens current scan and aberrations…")
        self.lens_scan_action.setObjectName("lensCurrentScan")
        self.lens_scan_action.setCheckable(True)
        self.addAction("Configure lens models…", self.configure_requested.emit)
        self.cache_settings_action = self.addAction("Performance and cache…")

    def set_state(self, state, *, material_fields=False, single_electron=False, lens_scan=False):
        current = "fem" if material_fields else editor_optics_mode(state)
        for key, action in self.mode_actions.items():
            action.setChecked(not (single_electron or lens_scan) and key == current)
        self.single_electron_action.setChecked(single_electron)
        self.lens_scan_action.setChecked(lens_scan)
