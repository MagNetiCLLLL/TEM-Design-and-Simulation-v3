"""Edit the instrument geometry referenced by a saved FEM working point."""

from pathlib import Path

from PySide6.QtWidgets import QDialog, QLabel, QTabWidget, QVBoxLayout
from PySide6.QtCore import Qt, Signal

from temsim.assembly.catalog import AssemblyCatalog, AssemblySelection
from temsim.column.state_layout import layout_configuration_from_state
from temsim.gui.part_model_editor import PartModelEditorPage
from temsim.manifest_editor import ManifestEditor, ManifestTarget
from temsim.optics.column import default_state


class FEMGeometryEditor(QDialog):
    geometry_saved = Signal()

    def __init__(self, profile, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model Inspector · Finite element")
        self.resize(1150, 760)
        self.catalog = AssemblyCatalog()
        self.manifests = ManifestEditor()
        self.state = default_state()
        assets = profile["assets"]

        def installed(options, asset):
            filename = Path(assets[asset]["path"]).name
            matches = [option.name for option in options if Path(option.file).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Cannot identify the instrument module {filename} in the catalog.")
            return matches[0]

        self.selection = AssemblySelection(installed(self.catalog.guns, "gun_manifest"),
                                           installed(self.catalog.columns, "column_manifest"),
                                           installed(self.catalog.recording_systems, "recording_manifest"))
        self.assembly = self.catalog.apply(self.state, self.selection)
        self.page = PartModelEditorPage(fem_currents=profile["current_A"])
        from temsim.gui.pole_materials import PoleMaterialsPage
        self.materials = PoleMaterialsPage()
        self.materials.set_assembly(self.assembly)
        layout = QVBoxLayout(self)
        self.note = QLabel("Save geometry and material assignments here. Use Rebuild fields to set FEM currents "
                           "and aperture diameters. This solver uses a fixed emitting tip and archived launch population.")
        self.note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        tabs = QTabWidget()
        tabs.addTab(self.page, "Instrument geometry")
        tabs.addTab(self.materials, "Magnetic materials and B–H curves")
        layout.addWidget(tabs)
        self.page.set_project_context(self.manifests.root, self.assembly, self._save)
        path = dict(self.assembly.selected_module_paths)["column"]
        self.page.open_path(self.manifests.root / path)
        self.page.saved.connect(lambda _path: self.geometry_saved.emit())
        self.materials.save_requested.connect(self._save_materials)

    def _save_materials(self, target, updates):
        session = self.page.session
        same_document = session is not None and session.path == (self.manifests.root / target.module_path).resolve()
        if same_document and session.dirty:
            self.note.setText("Save or revert the open geometry draft before changing this file's material assignments.")
            return
        try:
            self._write_and_reload(target, updates)
            if same_document:
                self.page.open_path(session.path, selected_key=self.page._selected_key)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            self.note.setText(f"Unable to save magnetic material: {exc}")
            return
        self.note.setText("Magnetic materials saved. Rebuild the fields for the edited instrument.")
        self.geometry_saved.emit()

    def _save(self, path, updates):
        import os
        relative = Path(os.path.relpath(Path(path).resolve(), self.manifests.root)).as_posix()
        self._write_and_reload(ManifestTarget(relative, self.page._selected_key), updates)
        return True

    def _write_and_reload(self, target, updates):
        self.manifests.save(target, updates, layout_configuration_from_state(self.state))
        self.assembly = self.catalog.apply(self.state, self.selection)
        self.page.set_project_context(self.manifests.root, self.assembly, self._save)
        self.materials.set_assembly(self.assembly)
