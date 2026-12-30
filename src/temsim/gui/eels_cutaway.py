"""Interactive 3D inspection of the installed EELS hardware in branch coordinates."""

from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from temsim.assembly.part_model_3d import unplaced_part_meshes
from temsim.energy_filter_model_3d import energy_filter_render_values, supports_energy_filter_part
from temsim.gui.input_policy import WheelSafeComboBox
from temsim.gui.part_model_view import PartModelView


class SpectrometerAssembly(QDialog):
    """Read the assembled snapshot only on request, preserving the live slit position."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Energy filter • 3D assembly")
        self.resize(1060, 800)
        self.view = PartModelView(self)
        self.component = WheelSafeComboBox()
        self.component.addItem("Complete energy filter", "")
        self.section = QCheckBox("Half section")
        self.section.setChecked(True)
        self.shell = QCheckBox("Show housings")
        self.shell.setChecked(False)
        fit = QPushButton("Fit")
        home = QPushButton("Isometric")
        axial = QPushButton("End view")
        axial.setToolTip("Look along the prism exit axis. Clear Half section to see all twelve poles.")
        row = QHBoxLayout()
        row.addWidget(self.component, 1)
        for widget in (self.section, self.shell, home, axial, fit):
            row.addWidget(widget)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(36)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.status)
        note = QLabel(
            "Orange copper · Blue-grey magnet steel · Engineering dimensions · "
            "End turns and supports are included for mechanical inspection only."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        parts = {key: row.data for key, row in state._module_manifest_parts.items()}
        runtime = energy_filter_render_values(state)
        meshes = []
        self._regions = []
        self._names = {}
        for key, part in parts.items():
            if not supports_energy_filter_part(part):
                continue
            self._names[key] = part["name"]
            self.component.addItem(part["name"], key)
            branch, _ = unplaced_part_meshes(part, parts, 64, runtime=runtime.get(key))
            for mesh in branch:
                if not mesh.wireframe:
                    meshes.append(mesh)
                    self._regions.append((key, mesh.region))
        self.view.set_mesh_pool(meshes)
        self.view.set_section_enabled(True)
        self.view.selection_changed.connect(self._picked)
        self.component.currentIndexChanged.connect(self._refresh)
        self.shell.toggled.connect(self._refresh)
        self.section.toggled.connect(self.view.set_section_enabled)
        fit.clicked.connect(self.view.fit_all)
        home.clicked.connect(self.view.set_isometric_view)
        axial.clicked.connect(self.view.set_axial_view)
        self._refresh()

    def _refresh(self):
        part = self.component.currentData()
        indices = [
            i
            for i, (key, region) in enumerate(self._regions)
            if (not part or part == key) and (self.shell.isChecked() or region != "housing")
        ]
        self.view.set_selection(None)
        self.view.set_visible_mesh_indices(indices)
        self.view.set_view_labels(title=self.component.currentText())
        self._picked("", "")

    def _picked(self, key, region):
        if key:
            self.status.setText(f"{self._names[key]} · {region.replace('_', ' ')}")
        else:
            self.status.setText(
                "Select a component above to isolate it. Click a surface to identify the part."
            )
