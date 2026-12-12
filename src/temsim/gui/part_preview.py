"""Build an editable part preview from detached document and operating values."""

from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event

from PySide6.QtCore import QCoreApplication, QObject, QRunnable, Signal, Slot
from shiboken6 import isValid

from temsim.cad.mesh import isolate_winding_meshes
from temsim.cad.winding_display import can_display_winding_pack, winding_pack_display
from temsim.component_representation import non_material_role, representation_note
from temsim.gui.part_model_view import prepare_mesh_pool
from temsim.part_materials import REGIONS, configured_region_colour
from temsim.assembly.part_model_3d import _part_meshes, material_selection_keys
from temsim.tip_emission_view import analytic_emission, emission_display_meshes, emission_note


class _PreviewSignals(QObject):
    partial = Signal(object, object, str)
    finished = Signal(object, object, str)

    def __init__(self, cancelled):
        super().__init__()
        self.cancelled = cancelled
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.cancel)

    @Slot()
    def cancel(self):
        self.cancelled.set()

    def publish(self, signal, *args):
        if not self.cancelled.is_set():
            try:
                signal.emit(self.cancelled, *args)
            except RuntimeError:
                if isValid(self):
                    raise
                self.cancelled.set()


class PartPreviewJob(QRunnable):
    def __init__(self, document, key, runtime, aperture, scope, tip_display, section):
        super().__init__()
        self.document, self.key, self.runtime = document, key, runtime
        self.aperture, self.scope, self.tip_display = aperture, scope, tip_display
        self.section = section
        self.cancelled = Event()
        self.signals = _PreviewSignals(self.cancelled)

    def run(self):
        if self.cancelled.is_set():
            return
        try:
            with isolate_winding_meshes(self.cancelled):
                preview, error = self.build(), ""
        except Exception as exc:
            preview, error = None, str(exc)
        self.signals.publish(self.signals.finished, preview, error)

    def build(self):
        parts = {part["key"]: part for part in self.document["parts"]}
        selected = parts[self.key]
        analytic = analytic_emission(selected, self.runtime.get(self.key)) is not None
        family = material_selection_keys(parts, self.key)
        keys = [key for key in parts if key in family]
        if self.scope == "module":
            keys = list(parts)
        elif self.scope == "context" and selected.get("parent_key"):
            keys.extend(key for key, part in parts.items()
                        if key not in family and part.get("parent_key") == selected["parent_key"])

        # A lens pole has real selectable material and is independent of the
        # expensive winding. Generate it first and reuse it in the final model.
        first = next((key for key in keys if parts[key].get("parent_key") == self.key
                      and parts[key].get("mechanical_profile") == "magnetic_pole_piece"), self.key)
        order = (first, *(key for key in keys if key != first))
        pieces = {}
        partial_shown = False
        segments = 16 if self.scope == "module" else 32
        for key in order:
            if self.cancelled.is_set():
                raise CancelledError()
            part = parts[key]
            pack_allowed = can_display_winding_pack(part)
            if key == self.key and pack_allowed and any(name.endswith(("winding_turn_count", "turn_count_per_coil"))
                                                        for name in part):
                with winding_pack_display():
                    initial, _ = _part_meshes(part, parts, 16, self.aperture, self.runtime.get(key))
                if any(mesh.region.startswith("winding_pack_") for mesh in initial):
                    self._publish_partial(initial, parts, f"Showing {part.get('name', key)} winding pack. Preparing individual CAD turns.")
                    partial_shown = True
                del initial
            with winding_pack_display(key != self.key and pack_allowed):
                items, messages = _part_meshes(part, parts, segments, self.aperture if key == self.key else 0,
                                              self.runtime.get(key))
            pieces[key] = items, messages
            reference_only = key == self.key and analytic and self.tip_display != "reference"
            if len(keys) > 1 and not partial_shown and not non_material_role(part) and not reference_only:
                material = [mesh for mesh in items if not mesh.wireframe and len(mesh.faces)]
                if material and not (part.get("mechanical_profile") == "magnetic_lens_assembly" and not part.get("model_3d")):
                    self._publish_partial(material, parts, f"Showing {part.get('name', key)}. Preparing the remaining CAD parts.")
                    partial_shown = True
        meshes = [mesh for key in keys for mesh in pieces[key][0]]
        notes = tuple(note for key in keys if key in family for note in pieces[key][1])
        if any(mesh.region.startswith("winding_pack_") for mesh in meshes):
            notes = ("Winding packs show their occupied CAD volume. Select a winding to inspect its individual turns.", *notes)
        regions = {mesh.region: mesh for mesh in pieces[self.key][0] if mesh.key == self.key}

        title = "3D CAD model"
        empty = representation_note(selected) if non_material_role(selected) else "Select a part to view its 3D CAD model"
        if analytic:
            title = {"emission": "Active emitting surface · equal XYZ scale", "reference": "Reference tip body",
                     "both": "Emission + reference outline"}[self.tip_display]
            if self.tip_display == "reference":
                active_note = emission_note(selected, self.runtime.get(self.key))
                notes = tuple(note for note in notes if note != active_note)
            else:
                empty = "Point emission: zero projected source size; no finite surface to display."
                if self.tip_display == "emission" and self.scope == "part":
                    meshes = [m for m in meshes if m.key != self.key]
                else:
                    meshes = [replace(m, wireframe=True) if m.key == self.key else m for m in meshes]
                meshes.extend(emission_display_meshes(selected, self.runtime.get(self.key)))

        records = self._records(meshes, parts)
        pool = prepare_mesh_pool(records, section=self.section)
        from temsim.cad.catalog import is_reconstruction_region
        read_only = {name for name in REGIONS.intersection({"body", *regions})
                     if is_reconstruction_region(selected, name)}
        return records, pool, regions, read_only, notes, analytic, title, empty

    def _publish_partial(self, meshes, parts, message):
        pool = prepare_mesh_pool(self._records(meshes, parts), section=self.section)
        self.signals.publish(self.signals.partial, pool, message)
        if self.cancelled.is_set():
            raise CancelledError()

    def _records(self, meshes, parts):
        records, seen = [], set()
        for mesh in meshes:
            if self.cancelled.is_set():
                raise CancelledError()
            part = parts[mesh.key]
            if part.get("mechanical_profile") == "magnetic_lens_assembly" and not part.get("model_3d") and len(meshes) > 1:
                continue
            signature = (mesh.key, mesh.region, mesh.description)
            if signature in seen:
                continue
            seen.add(signature)
            imported = part.get("model_3d", {}).get("base", {}).get("kind") == "step" and mesh.region.startswith("step_")
            native_colour = (not part.get("material_regions") or imported
                             or mesh.region.startswith(("winding_pack_", "winding_turn_", "winding_insulation_"))
                             or mesh.region in {"emitting_cap", "emission_normals"})
            colour = (mesh.color if native_colour
                      else configured_region_colour(part, mesh.region, mesh.color))
            records.append(dict(vertices=mesh.vertices, faces=mesh.faces, key=mesh.key, region=mesh.region,
                                color=colour, face_groups=mesh.face_groups, surfaces=mesh.surfaces,
                                edges=mesh.edges, wireframe=mesh.wireframe))
        return tuple(records)
