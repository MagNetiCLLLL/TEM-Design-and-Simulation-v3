"""Background CAD surface preparation for the saved-assembly presentation pages."""

from contextlib import nullcontext
from threading import Event

from PySide6.QtCore import QCoreApplication, QObject, QRunnable, QThreadPool, Qt, Signal, Slot

from temsim.assembly_model_3d import (
    assembly_model_fingerprint, assembly_model_from_assembly,
)


class _Completion(QObject):
    finished = Signal(object, object)
    overview = Signal(object)
    progress = Signal(int, int, str)

    def __init__(self, stop):
        super().__init__()
        self.stop = stop
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.cancel)

    @Slot()
    def cancel(self):
        self.stop.set()


class GeometryTask(QRunnable):
    """Build CPU data only; the receiver owns any Qt or OpenGL publication."""

    def __init__(self, build, finished):
        super().__init__()
        self.build = build
        self.stop = Event()
        self.completion = _Completion(self.stop)
        self.completion.finished.connect(finished, Qt.ConnectionType.QueuedConnection)

    def run(self):
        from temsim.cad_mesh import isolate_winding_meshes
        result = error = None
        try:
            if not self.stop.is_set():
                with isolate_winding_meshes(self.stop):
                    result = self.build(self.stop, self.completion)
        except Exception as exc:
            error = str(exc)
        try:
            self.completion.finished.emit(result, error)
        except RuntimeError:
            # Qt can destroy the signal owner at shutdown while a native
            # surface operation is still returning on a worker thread.
            from shiboken6 import isValid
            if isValid(self.completion):
                raise


class AssemblyGeometryCache(QObject):
    """Build on demand; view angles never participate in geometry identity.

    Each winding detail level retains its latest geometry. Cell context is
    composed by each page, so changes to a window do not rebuild hardware.
    """

    ready = Signal(object, object)
    preview_ready = Signal(object, object)
    progress = Signal(object, int, int, str)

    def __init__(self, *, angular_segments=32, winding_packs=False, parent=None):
        super().__init__(parent)
        self.angular_segments = angular_segments
        self.winding_packs = winding_packs
        self._pack_cache = None
        self._fingerprint = None
        self._model = None
        self.mesh_builds = 0
        self._task = None
        self._building = None
        self._next_request = None
        self.preview = None
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)

    def assembly_display(self):
        """The cutaway uses individual turns; its cache cannot satisfy the whole-column display."""
        if self.winding_packs:
            return self
        if self._pack_cache is None:
            self._pack_cache = AssemblyGeometryCache(angular_segments=self.angular_segments,
                                                     winding_packs=True, parent=self)
        return self._pack_cache

    def model_for(self, assembly, runtime_values=None):
        """Keep direct, synchronous access available outside the interactive views."""
        key = self.angular_segments, assembly_model_fingerprint(assembly, runtime_values)
        if key != self._fingerprint:
            from temsim.cad_winding_display import winding_pack_display
            with winding_pack_display() if self.winding_packs else nullcontext():
                model = assembly_model_from_assembly(
                    assembly, runtime_values=runtime_values, angular_segments=self.angular_segments)
            self._model, self._fingerprint = model, key
            self.mesh_builds += 1
        return self._model

    def request(self, fingerprint, assembly, runtime_values):
        """Return a retained model or notify both views when the latest one is ready."""
        key = self.angular_segments, fingerprint
        if self._task is not None and (key != self._building or self._task.stop.is_set()):
            self._task.stop.set()
            self._next_request = (fingerprint, assembly, runtime_values) if key != self._fingerprint else None
        if key == self._fingerprint:
            return self._model
        if self._task is None:
            self._building = key
            self.preview = None
            segments = self.angular_segments
            packs = self.winding_packs

            def build(stop, signals):
                def publish_liners(meshes):
                    from temsim.gui.part_model_view import warm_mesh_renderer
                    warm_mesh_renderer()
                    if not stop.is_set():
                        signals.overview.emit(meshes)

                from temsim.cad_winding_display import winding_pack_display
                with winding_pack_display() if packs else nullcontext():
                    return assembly_model_from_assembly(
                        assembly, runtime_values=runtime_values, angular_segments=segments, cancel=stop,
                        overview=publish_liners if packs else None, progress=signals.progress.emit)

            self._task = GeometryTask(build, self._finished)
            self._task.completion.overview.connect(self._show_preview, Qt.ConnectionType.QueuedConnection)
            self._task.completion.progress.connect(self._show_progress, Qt.ConnectionType.QueuedConnection)
            self.destroyed.connect(self._task.stop.set)
            QThreadPool.globalInstance().start(self._task)
        return None

    @Slot(object)
    def _show_preview(self, meshes):
        if self._task is not None and not self._task.stop.is_set():
            self.preview = self._building[1], meshes
            self.preview_ready.emit(*self.preview)

    @Slot(int, int, str)
    def _show_progress(self, completed, total, name):
        if self._task is not None and not self._task.stop.is_set():
            self.progress.emit(self._building[1], completed, total, name)

    @Slot(object, object)
    def _finished(self, result, error):
        task, fingerprint = self._task, self._building
        self.destroyed.disconnect(task.stop.set)
        self._task = self._building = None
        if not task.stop.is_set():
            if error is None:
                self._model, self._fingerprint = result, fingerprint
                self.mesh_builds += 1
            self.ready.emit(fingerprint[1], error)
        request, self._next_request = self._next_request, None
        if request is not None:
            self.request(*request)

    @Slot()
    def stop(self):
        self._next_request = None
        if self._task is not None:
            self._task.stop.set()
