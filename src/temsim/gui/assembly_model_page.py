"""Read-only whole-column 3D view of the resolved, saved assembly.

This page owns presentation state only. Meshes are built lazily and retained
across tab changes; camera, visibility and selection never request a solve.
"""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

from PySide6.QtCore import QSignalBlocker, QThreadPool, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from temsim.assembly_model_3d import assembly_model_fingerprint
from temsim.assembly_optical_visibility import OPTICAL_VISIBILITY_HELP, optical_mesh_visible
from temsim.component_representation import belongs_to_material_selection
from temsim.gui.assembly_geometry_cache import AssemblyGeometryCache, GeometryTask
from temsim.gui.part_model_view import PartModelView


def _prepare_assembly(base, cell, error, section, stop):
    from temsim.gui.part_model_view import prepare_mesh_pool
    model = replace(base, meshes=base.meshes + cell.meshes(),
                    errors=base.errors + ((error,) if error else ()))
    if not stop.is_set():
        return model, prepare_mesh_pool(model.meshes, section=section, keep_positive_y=False)


class AssemblyModelPage(QWidget):
    component_selected = Signal(str)
    edit_part_requested = Signal(str, float)

    def __init__(self, parent=None, *, geometry_cache=None):
        super().__init__(parent)
        self._geometry_cache = geometry_cache.assembly_display() if geometry_cache is not None else AssemblyGeometryCache(
            angular_segments=16, winding_packs=True, parent=self)
        self._geometry_cache.ready.connect(self._geometry_ready)
        self._geometry_cache.preview_ready.connect(self._show_overview)
        self._geometry_cache.progress.connect(self._show_progress)
        self.setObjectName("assemblyModelPage")
        self._assembly = None
        self._runtime_values = {}
        self._pending = False
        self._fingerprint = None
        self._model = None
        from temsim.cell_geometry import CellPhysicalContext
        self._cell_context = CellPhysicalContext()
        self._cell_error = None
        self._requested_geometry = None
        self._preparing = None
        self._prepared_result = None
        self._prepare_task = None
        self._overview_key = None
        self._parts = {}
        self._editable_keys = set()
        self._tree_items = {}
        self._hidden_keys = set()
        self._optical_mesh_indices = frozenset()
        self._selected_key = None
        self._has_fitted = False
        self.mesh_builds = 0
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self._flush)

        self.fit_all = QPushButton("Fit assembly")
        self.fit_selected = QPushButton("Fit selected")
        self.column_view = QPushButton("Side view")
        self.isometric = QPushButton("Isometric")
        self.edit_part = QPushButton("Open in 3D Parts")
        self.edit_part.setEnabled(False)
        self.section = QCheckBox("Section")
        self.optical_only = QCheckBox("Optical parts only")
        self.optical_only.setObjectName("assemblyOpticalPartsOnly")
        self.optical_only.setToolTip(OPTICAL_VISIBILITY_HELP)
        self.cell_only = QCheckBox("Cell only")
        self.cell_only.setEnabled(False)
        self.cell_only.setToolTip("Hide surrounding assembly solids for a close-up of the windows and Sample reference. Display only.")
        self.section.setToolTip("Hide the y > 0 half to expose internal surfaces from the default view. Display only.")
        self.envelopes = QCheckBox("Reconstructed / schematic surfaces")
        self.envelopes.setChecked(True)
        self.envelopes.setToolTip(
            "Include CAD surfaces with inferred dimensions and schematic envelopes. "
            "Inspect the component notes for the source of each shape."
        )
        self.view = PartModelView()
        self.view.setObjectName("assemblyModelView")
        self.view.set_view_labels(title="3D CAD assembly", empty_text="No visible assembly surfaces")
        self.view.set_column_view()
        self.tree = QTreeWidget()
        self.tree.setObjectName("assemblyModelTree")
        self.tree.setHeaderLabels(("Component / visibility",))
        self.tree.setMinimumWidth(140)
        self.tree.setIndentation(12)
        self.tree.setToolTip("Select a component; uncheck it to hide its surfaces. Display only.")
        self.selection_label = QLabel("Select a component")
        self.status = QLabel("Current saved CAD assembly")
        for label in (self.selection_label, self.status):
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.setToolTip(
            "Global column coordinates in mm, equal scale in X/Y/Z. +Z is downstream. "
            "The default side view places the source above the detectors. "
            "Unsaved 3D Parts drafts are not included. Viewing does not change optics or cached signals."
        )
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.addWidget(self.tree, 1)
        side_layout.addWidget(self.selection_label)
        side_layout.addWidget(self.edit_part)
        canvas = QWidget()
        canvas_layout = QVBoxLayout(canvas)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        for widget in (self.fit_all, self.fit_selected, self.column_view, self.isometric):
            actions.addWidget(widget)
        actions.addStretch(1)
        options = QHBoxLayout()
        options.addWidget(self.section)
        options.addWidget(self.optical_only)
        options.addWidget(self.cell_only)
        options.addWidget(self.envelopes)
        options.addStretch(1)
        canvas_layout.addLayout(actions)
        canvas_layout.addLayout(options)
        canvas_layout.addWidget(self.view, 1)
        self.splitter = QSplitter()
        self.splitter.setObjectName("assemblyModelSplitter")
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(side)
        self.splitter.addWidget(canvas)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([240, 1050])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.status)
        self.fit_all.clicked.connect(self.view.fit_all)
        self.fit_selected.clicked.connect(self.fit_current_selection)
        self.column_view.clicked.connect(self.view.set_column_view)
        self.isometric.clicked.connect(self.view.set_column_isometric_view)
        self.section.toggled.connect(lambda checked: self.view.set_section_enabled(checked, keep_positive_y=False))
        self.envelopes.toggled.connect(self._display_meshes)
        self.optical_only.toggled.connect(self._display_meshes)
        self.cell_only.toggled.connect(self._display_meshes)
        self.edit_part.clicked.connect(self._open_selected_part)
        self.tree.currentItemChanged.connect(self._tree_selected)
        self.tree.itemChanged.connect(self._visibility_changed)
        self.view.selection_changed.connect(self._surface_selected)

    def set_assembly(self, assembly, runtime_values=None):
        """Keep only the latest context while hidden or edits are arriving."""
        self._assembly = assembly
        self._runtime_values = deepcopy(runtime_values or {})
        self._pending = True
        if self.isVisible():
            self._refresh_timer.start(40)

    def set_runtime_values(self, runtime_values):
        self.set_assembly(self._assembly, runtime_values)

    def set_cell_context(self, context, error=None):
        self._cell_context, self._cell_error = context, error
        self.set_assembly(self._assembly, self._runtime_values)

    def showEvent(self, event):
        super().showEvent(event)
        if self._pending:
            self._refresh_timer.start(0)

    def _flush(self):
        if not self._pending or not self.isVisible() or self._assembly is None:
            return
        self._pending = False
        try:
            assembly_fingerprint = assembly_model_fingerprint(self._assembly, self._runtime_values)
            previous_request = self._requested_geometry
            self._requested_geometry = assembly_fingerprint
            fingerprint = (self._geometry_cache.angular_segments, assembly_fingerprint,
                           self._cell_context.signature(), self._cell_error)
            if self._prepare_task is not None and self._preparing != fingerprint:
                self._prepare_task.stop.set()
            if fingerprint == self._fingerprint:
                self._prepared_result = None
                if assembly_fingerprint != previous_request:
                    self._geometry_cache.stop()
                    self._display_meshes()
                return
            if self._prepared_result is not None:
                key, result, error = self._prepared_result
                self._prepared_result = None
                if key == fingerprint:
                    if error is not None:
                        self._show_error(error)
                    else:
                        self._publish(fingerprint, *result)
                    return
            base = self._geometry_cache.request(assembly_fingerprint, self._assembly, self._runtime_values)
            if base is None:
                self.status.setText("Building saved CAD assembly…" if self._model is None
                                    else "Previous assembly shown | building updated CAD geometry…")
                if self._geometry_cache.preview is not None:
                    self._show_overview(*self._geometry_cache.preview)
            elif self._prepare_task is None:
                self.status.setText("Preparing complete CAD assembly surfaces…")
                self._preparing = fingerprint
                cell, error = self._cell_context, self._cell_error
                section = self.section.isChecked()
                self._prepare_task = GeometryTask(lambda stop, signals: _prepare_assembly(base, cell, error, section, stop),
                                                  self._prepared)
                self.destroyed.connect(self._prepare_task.stop.set)
                QThreadPool.globalInstance().start(self._prepare_task)
        except Exception as exc:
            self._show_error(str(exc))

    @Slot(object, object)
    def _show_overview(self, key, meshes):
        if (self.isVisible() and self._model is None and key == self._requested_geometry
                and self._overview_key != key):
            self.view.set_meshes(meshes, preserve_view=self._has_fitted)
            self._overview_key = key
            self._has_fitted = True
            self.status.setText("Vacuum liners shown | building the remaining components…")

    @Slot(object, int, int, str)
    def _show_progress(self, key, number, total, name):
        if key == self._requested_geometry and self.isVisible():
            if self._model is not None:
                status = "Previous assembly shown"
            elif self._overview_key == key:
                status = "Vacuum liners shown"
            else:
                status = "Building CAD assembly"
            self.status.setText(f"{status} | component {number}/{total}: {name}")

    def _show_error(self, error):
        # Never label an old assembly as the new input after a build error.
        self._fingerprint = self._model = None
        self._overview_key = None
        self._parts = {}
        self._editable_keys.clear()
        self._tree_items.clear()
        self._optical_mesh_indices = frozenset()
        self.tree.clear()
        self.view.set_meshes((), preserve_view=True)
        self.status.setText(f"Assembly view unavailable: {error}")
        self.selection_label.setText("Select a component")
        self.edit_part.setEnabled(False)

    @Slot(object, object)
    def _geometry_ready(self, key, error):
        if key != self._requested_geometry:
            return
        if error is not None and not self._pending:
            self._show_error(error)
            return
        self._pending = True
        if self.isVisible():
            self._refresh_timer.start(0)

    @Slot(object, object)
    def _prepared(self, result, error):
        task, self._prepare_task = self._prepare_task, None
        self.destroyed.disconnect(task.stop.set)
        if not task.stop.is_set():
            self._prepared_result = self._preparing, result, error
        self._pending = True
        if self.isVisible():
            self._refresh_timer.start(0)

    def _publish(self, fingerprint, model, pool):
        self._fingerprint, self._model = fingerprint, model
        self.mesh_builds += 1
        self._parts = {part.key: part for part in self._assembly.parts}
        self._editable_keys = set(self._parts)
        self._parts.update({part.key: part for part in self._cell_context.parts()})
        self._editable_keys.update(r.key for r in self._cell_context.layers)
        from temsim.cad_stage_holder import physical_liner_rows
        for liner in physical_liner_rows(self._assembly):
            self._parts.setdefault(liner["key"], SimpleNamespace(
                key=liner["key"], name=liner["name"],
                center_z_mm=liner["local_center_z_mm"], data={},
            ))
        self._hidden_keys.intersection_update(self._parts)
        self._optical_mesh_indices = frozenset(
            index for index, mesh in enumerate(model.meshes)
            if optical_mesh_visible(mesh, self._parts.get(mesh.key), parts_by_key=self._parts)
        )
        # One detached renderer snapshot per changed assembly. Visibility
        # changes reuse it rather than revalidating/copying every CAD surface.
        self.view.set_prepared_mesh_pool(pool)
        with QSignalBlocker(self.tree):
            self.tree.clear()
            self._tree_items = {}
            modeled = {mesh.key for mesh in model.meshes}
            approximate = {mesh.key for mesh in model.meshes if not mesh.is_exact}
            for part in sorted(self._parts.values(), key=lambda p: (p.center_z_mm, p.key)):
                item = QTreeWidgetItem((model.component_label(part.key, part.name),))
                item.setData(0, Qt.ItemDataRole.UserRole, part.key)
                if part.key in modeled:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(0, Qt.CheckState.Unchecked if part.key in self._hidden_keys else Qt.CheckState.Checked)
                kind = "Includes reconstructed or schematic surfaces" if part.key in approximate else "Configured geometry"
                if model.insertion_states.get(part.key) is False:
                    kind = "Retracted from the beam. Parking position unspecified."
                elif part.key not in modeled:
                    kind = "No solid surface (reference / assembly parent / unavailable)"
                if part.data.get("cell_context"):
                    kind = "Applied cell geometry; material/size in Physical Layout, medium in Vacuum map"
                elif part.key not in self._editable_keys:
                    kind += "; module-defined liner (read-only)"
                item.setToolTip(0, f"{part.name}\nZ {part.center_z_mm:.6g} mm\n{kind}")
                self.tree.addTopLevelItem(item)
                self._tree_items[part.key] = item
        self._display_meshes()
        self.focus_component(self._selected_key)

    def _display_meshes(self, *_):
        if self._model is None:
            return
        has_cell = bool(self._cell_context.layers)
        cell_keys = {part.key for part in self._cell_context.parts()}
        self.cell_only.setEnabled(has_cell)
        optical_only = self.optical_only.isChecked()
        optical_keys = {self._model.meshes[index].key for index in self._optical_mesh_indices}
        optical_keys.update(self._model.insertion_states)
        for key, item in self._tree_items.items():
            item.setHidden((has_cell and self.cell_only.isChecked() and key not in cell_keys)
                           or (optical_only and key not in optical_keys))
        visible_indices = tuple(index for index, mesh in enumerate(self._model.meshes)
                       if mesh.key not in self._hidden_keys
                       and (not optical_only or index in self._optical_mesh_indices)
                       and (not (has_cell and self.cell_only.isChecked())
                            or mesh.key in cell_keys)
                       and (self.envelopes.isChecked() or mesh.is_exact))
        meshes = tuple(self._model.meshes[index] for index in visible_indices)
        self.view.set_visible_mesh_indices(visible_indices, preserve_view=self._has_fitted)
        self._has_fitted |= bool(meshes)
        self._sync_selection()
        approximation_count = len({mesh.key for mesh in meshes if not mesh.is_exact})
        error_text = f" | {len(self._model.errors)} unavailable" if self._model.errors else ""
        self.status.setText(
            f"Saved CAD assembly | {len({mesh.key for mesh in meshes})} visible parts | winding packs | "
            f"{approximation_count} with reconstructed / schematic surfaces | "
            f"{'Optical parts only | ' if optical_only else ''}mm | +Z downstream{error_text}"
        )
        details = ["Configured geometry is not a claim of OEM CAD accuracy.",
                   "At column scale, copper and internal insulation are shown as a winding pack. "
                   "Open a component in 3D Parts to inspect individual turns.",
                   "Unsaved 3D Parts drafts are excluded. Display changes do not alter calculations.",
                   *self._model.notes, *self._model.errors]
        self.status.setToolTip("\n".join(details))

    def _visibility_changed(self, item, _column):
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if item.checkState(0) == Qt.CheckState.Checked:
            self._hidden_keys.discard(key)
        else:
            self._hidden_keys.add(key)
        self._display_meshes()

    def _related_keys(self, key):
        if not key:
            return set()
        keys = {key}
        while True:
            more = {part.key for part in self._parts.values()
                    if belongs_to_material_selection(part.data, keys)}
            if more <= keys:
                return keys
            keys.update(more)

    def _sync_selection(self):
        self.view.set_selection(self._selected_key, related_keys=self._related_keys(self._selected_key))

    def focus_component(self, part):
        key = getattr(part, "key", part)
        self._selected_key = key
        with QSignalBlocker(self.tree):
            item = self._tree_items.get(key)
            self.tree.setCurrentItem(item)
            if item is not None:
                self.tree.scrollToItem(item)
        self._sync_selection()
        selected = self._parts.get(key)
        self.edit_part.setEnabled(key in self._editable_keys)
        self.edit_part.setText("Edit cell / windows" if selected and selected.data.get("cell_context") else "Open in 3D Parts")
        self.selection_label.setText(
            f"{self._model.component_label(key, selected.name)} | Z {selected.center_z_mm:.6g} mm"
            if selected is not None else "Select a component"
        )

    def _tree_selected(self, item, _previous):
        if item is not None:
            self._surface_selected(item.data(0, Qt.ItemDataRole.UserRole), "")

    def _surface_selected(self, key, _region):
        self.focus_component(key)
        if key in self._editable_keys:
            self.component_selected.emit(key)

    def _open_selected_part(self):
        part = self._parts.get(self._selected_key)
        if part is not None and part.key in self._editable_keys:
            self.edit_part_requested.emit(part.key, float(part.center_z_mm))

    def fit_current_selection(self):
        self._flush()
        fitted = self.view.fit_selection()
        if not fitted and self._model is not None and self._model.insertion_states.get(self._selected_key) is False:
            self.selection_label.setText("Retracted from the beam. Parking position unspecified.")
        elif not fitted:
            self.selection_label.setText("No visible solid for this selection; enable its surfaces or open 3D Parts.")
        return fitted
