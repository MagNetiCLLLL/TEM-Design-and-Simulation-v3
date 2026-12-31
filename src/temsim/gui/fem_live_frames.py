"""Bounded replay of previously verified FEM results from one live capture."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile

from PySide6.QtCore import QObject, QRunnable, Signal

from temsim.calculation_manifest import solver_source_identity
from temsim.fem import illumination_mesh, projector_mesh
from temsim.fem.profiles import input_file, load_profile
from temsim.fem.projection_state import freeze_projection
from temsim.fem import projection_state
from temsim.gui.fem_live_drives import live_illumination_currents, live_illumination_options
from temsim.gui.fem_live_projection import live_projector_currents
from temsim.paths import project_root


_INVALID = (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, EOFError, BadZipFile)


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).digest()


def _file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _implementation():
    """Include execution code and the installed operating, mesh and insert definitions."""
    root = project_root()
    physics = root / "configs/physics"
    files = [*physics.glob("*.json"), *physics.glob("*.toml"), *physics.joinpath("fem_inputs").glob("*.*"),
             *root.joinpath("tools/nanoprobe_total_field").glob("*.py")]
    return solver_source_identity(), tuple((path, _file(path)) for path in sorted(files))


def _key(page, mode, args, held):
    return (page.total_field_manifest, mode, tuple(args), page.projector._controls(), _digest(held))


def _active(page):
    bar = page.projector
    if (not page._active or page._trial is not None or page._load_token is not None
            or not page.retrace.isEnabled() or bar.worker is not None or not bar.isEnabled()
            or not page.projection or not bar.output or not page.output or not bar.inputs
            or bar.inputs[2] is not page.result or bar.inputs[4] != page.output
            or not live_projector_currents(bar) or not live_illumination_currents(page)):
        return None
    data = page.projection[0]
    if (data.get("preview_only") or not page.result.get("landings_sha256")
            or page.result["landings_sha256"] != data.get("incident_landings_sha256")
            or page.result["field_sha256"] != data["incident_sha256"]
            or data["specimen_rays"] != page.result["sample"]
            or bar._held[1] != freeze_projection(data)):
        return None
    return bar._held[1]


@dataclass(frozen=True)
class _Frame:
    trial: Path
    projection: Path
    incident: bytes
    projected: bytes

    def verify(self, page, side, held):
        if load_profile(page.total_field_manifest) != page.profile:
            return False
        # A projector-only edit keeps the current incident directory, even
        # when an identical launch was computed in a different directory.
        trial = page.output if side == "Projection" else self.trial
        report = load_profile(trial / "result.json")
        data = load_profile(self.projection / "projection.json")
        if (_digest(report) != self.incident or _digest(data) != self.projected
                or report["illumination"] != load_profile(trial / "proposal.json")
                or freeze_projection(data) != held
                or (side == "Projection" and _digest(page.result) != self.incident)):
            return False
        # Verify the same launcher, physical assets and mesh locks as fresh
        # transport. A path match alone is never evidence of unchanged bytes.
        mesh = illumination_mesh.verify_inputs(page.profile)
        input_file(page.profile, "winding_basis")
        projector_mesh.verify_receipt(data)
        return (mesh == report["illumination"]["mesh_lock"]
                and _file(trial / "landings.npz") == report["landings_sha256"]
                and _file(trial / "paths.npz") == report["paths_sha256"]
                and _file(self.projection / "paths.npz") == data["path_sha256"])


class _Verified(QObject):
    finished = Signal(object, bool)


class FrameCheck(QRunnable):
    """Hash files and inspect the mesh away from Qt. Never touch a widget here."""

    def __init__(self, page, key, source, frame, side, held):
        super().__init__()
        self.signals = _Verified()
        self.key, self.source, self.frame = key, source, frame
        self.side, self.held = side, held
        self.inputs = SimpleNamespace(total_field_manifest=page.total_field_manifest,
                                      profile=page.profile, output=page.output, result=page.result)

    def verify(self):
        try:
            return self.source == _implementation() and self.frame.verify(self.inputs, self.side, self.held)
        except _INVALID:
            return False

    def run(self):
        try:
            ok = self.verify()
        except Exception:
            # Optional reuse must never strand a pending command.
            ok = False
        self.signals.finished.emit(self, ok)


class LiveFrames:
    """An eight-entry LRU of paths and receipt checksums, never sample or scan state."""

    def __init__(self, page):
        self.page = page
        self.clear()

    def clear(self):
        self._frames = OrderedDict()
        self._captured = None
        self._source = None
        self.restored_calibration = False

    def remember(self):
        page = self.page
        try:
            held = _active(page)
            if not held:
                return
            key = _key(page, *page._trial_options, held)
            source = _implementation()
            if self._source is None:
                self._source = source
                self._captured = key
            elif self._source != source:
                self._frames.clear()
                return
            self._frames[key] = _Frame(page.output, page.projector.output,
                                       _digest(page.result), _digest(page.projection[0]))
            self._frames.move_to_end(key)
            if len(self._frames) > 8:
                self._frames.popitem(last=False)
        except _INVALID:
            return

    def lookup(self, side, edits):
        """Find a candidate without reading the large field assets."""
        self.restored_calibration = False
        page = self.page
        bar = page.projector
        if not self._frames or not edits:
            return False
        try:
            held = _active(page)
            if not held:
                return False
            if side == "Illumination":
                mode, args = live_illumination_options(page, edits)
                if "OL" in edits:
                    held = projection_state.edit_drives(held, {"OL": edits["OL"]})
            elif side == "Projection" and edits.keys() <= live_projector_currents(bar).keys():
                mode, args = page._trial_options
                held = projection_state.edit_drives(held, edits)
            else:
                return False
            if side == "Projection" or "OL" in edits:
                # An exact return to the captured, certified setting can
                # restore that receipt. Never upgrade a different manual edit.
                calibrated = {k: v for k, v in held.items() if k != "manual_projector"}
                if _key(page, mode, args, calibrated) == self._captured and self._captured in self._frames:
                    held = calibrated
            key = _key(page, mode, args, held)
            frame = self._frames.get(key)
            if frame is None:
                return False
            return FrameCheck(page, key, self._source, frame, side, held)
        except _INVALID:
            return False

    def restore(self, side, edits, *, checked=None):
        """Install only if the beam, projection and command still match the completed check."""
        candidate = self.lookup(side, edits)
        if not candidate:
            return False
        page = self.page
        bar = page.projector
        if checked is None:
            if not candidate.verify():
                self._frames.pop(candidate.key, None)
                return False
        elif (candidate.key != checked.key or candidate.frame is not checked.frame
              or candidate.source != checked.source or page.result is not checked.inputs.result
              or page.profile is not checked.inputs.profile or page.output != checked.inputs.output):
            return False
        key, held, frame = candidate.key, candidate.held, candidate.frame
        _, mode, args, _, _ = key

        # Installation is a real edit. During this synchronous operation
        # the live controller owns the signals and restores the selected Z.
        if side == "Illumination":
            page._show_illumination(frame.trial, mode, list(args), projection=frame.projection)
            page._set_status(page.status.text().replace("Retraced", "Rechecked session result", 1))
            page._set_job_controls(True)
        else:
            bar._display(frame.projection, reuse=True, expected=held)
            if held.get("manual_projector"):
                bar._camera_outputs.pop(bar._camera_key(), None)
            self.restored_calibration = not held.get("manual_projector", False)
        self._frames.move_to_end(key)
        return True
