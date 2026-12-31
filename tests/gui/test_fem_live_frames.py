"""Only a previously validated, identical physical projection can be installed."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from temsim.gui import fem_live_frames as live


class LiveFrameTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        manifest = root / "profile.json"
        manifest.write_text("{}", encoding="utf8")
        self.controls = ("linear", "wide", ("diffraction", "flu_screen"), 50., None)
        self.bar = bar = SimpleNamespace(
            worker=None, _camera_key=lambda: "camera", _camera_outputs={}, _controls=lambda: self.controls, _display=Mock(), isEnabled=lambda: True)
        self.p = SimpleNamespace(total_field_manifest=manifest, profile={}, projector=bar,
                                 _trial=None, _active=True, _load_token=None,
                                 retrace=SimpleNamespace(isEnabled=lambda: True),
                                 _show_illumination=Mock(), _set_status=Mock(), _set_job_controls=Mock(),
                                 status=SimpleNamespace(text=lambda: "Retraced"))
        self.frames = live.LiveFrames(self.p)
        self.mesh = {"mesh_id": "fixed"}
        self.enterContext(patch.object(live, "live_projector_currents", return_value={"P2": 4.}))
        self.enterContext(patch.object(live, "live_illumination_currents", return_value={"C2": -1.}))
        self.enterContext(patch.object(live, "live_illumination_options",
                                       side_effect=lambda page, edits: self.options(edits["C2"])))
        self.code = self.enterContext(patch.object(live, "_implementation", return_value="current"))
        self.verify = self.enterContext(patch.object(live.illumination_mesh, "verify_inputs", return_value=self.mesh))
        self.enterContext(patch.object(live, "input_file"))
        self.enterContext(patch.object(live.projector_mesh, "verify_receipt"))
        self.bind()
        self.frames.remember()

    @staticmethod
    def options(c2):
        return "micro_probe", ["--tem-b", "--count", "100000", "--current", f"C2={c2}"]

    def bind(self, c2=-1., p2=4., manual=False):
        p, bar = self.p, self.bar
        p.output = p.total_field_manifest.parent / f"beam-{c2}"
        bar.output = p.total_field_manifest.parent / f"projection-{c2}-{p2}"
        p.output.mkdir(exist_ok=True)
        bar.output.mkdir(exist_ok=True)
        p._trial_options = self.options(c2)
        raw = str(c2).encode()
        for file in (p.output / "paths.npz", p.output / "landings.npz", bar.output / "paths.npz"):
            file.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        p.result = dict(sample=90000, field_sha256="field", illumination=dict(mesh_lock=self.mesh),
                        landings_sha256=digest, paths_sha256=digest)
        data = dict(projection_family="wide", held_projector=True, manual_projector=manual,
                    field=dict(material_model="linear"), geometry=dict(detector="flu_screen"),
                    validation=dict(status="MEASURED" if manual else "PASS"), incident_sha256="field",
                    incident_landings_sha256=digest, path_sha256=digest, specimen_rays=90000, detector_rays=89999,
                    calibration=dict(mode="diffraction", detector="flu_screen", target=50., energy_ev=300000.,
                                     branch="normal-b-projection-v3", physical_objective=True,
                                     validation=dict(status="MEASURED" if manual else "PASS"),
                                     currents_a=dict(OL=-11., DL=-3., IL=1., P1=-2., P2=p2)))
        p.projection = data, object()
        bar.inputs = p.total_field_manifest, p.profile, p.result, object(), p.output
        bar._held = self.controls, live.freeze_projection(data)
        for path, value in ((p.output / "result.json", p.result),
                            (p.output / "proposal.json", p.result["illumination"]),
                            (bar.output / "projection.json", data)):
            path.write_text(json.dumps(value), encoding="utf8")

    def test_exact_illumination_hit_only_at_same_projector(self):
        p = self.p
        original = p.output, p._trial_options, self.bar.output
        self.bind(c2=-2.)
        self.assertFalse(self.frames.restore("Illumination", {"C2": -1.00000000000001}))
        self.verify.assert_not_called()
        self.assertTrue(self.frames.restore("Illumination", {"C2": -1.}))
        p._show_illumination.assert_called_once_with(original[0], *original[1], projection=original[2])
        self.bar._display.assert_not_called()
        self.bind(c2=-2., p2=3., manual=True)
        self.assertFalse(self.frames.restore("Illumination", {"C2": -1.}))
        p._show_illumination.assert_called_once()

    def test_shared_ol_can_restore_only_the_same_incident_and_projector(self):
        original = self.p.output, self.p._trial_options, self.bar.output
        self.bind(c2=-2., manual=True)
        data = self.p.projection[0]
        data["calibration"]["currents_a"]["OL"] = -10.75
        self.bar._held = self.controls, live.freeze_projection(data)
        with patch.object(live, "live_illumination_options", return_value=original[1]):
            self.assertFalse(self.frames.restore("Illumination", {"OL": -10.99}))
            self.assertTrue(self.frames.restore("Illumination", {"OL": -11.}))
            self.p._show_illumination.assert_called_once_with(original[0], *original[1], projection=original[2])
            data["calibration"]["currents_a"]["P1"] = -2.25
            self.bar._held = self.controls, live.freeze_projection(data)
            self.assertFalse(self.frames.restore("Illumination", {"OL": -11.}))

    def test_calibration_requires_original_drive_geometry_and_beam(self):
        target, expected = self.bar.output, self.bar._held[1]
        self.bind(p2=4.1, manual=True)
        self.frames.remember()
        self.assertTrue(self.frames.restore("Projection", {"P2": 4.}))
        self.assertTrue(self.frames.restored_calibration)
        self.bar._display.assert_called_once_with(target, reuse=True, expected=expected)
        self.bind()
        self.bar._camera_outputs["camera"] = target
        self.assertTrue(self.frames.restore("Projection", {"P2": 4.1}))
        self.assertFalse(self.bar._camera_outputs)
        self.assertFalse(self.frames.restored_calibration)
        self.p._show_illumination.assert_not_called()
        self.controls = (*self.controls[:-1], 100.)
        self.assertFalse(self.frames.restore("Projection", {"P2": 4.1}))

    def test_stale_solver_mesh_outputs_and_pending_jobs_cannot_install(self):
        for reason in ("solver", "mesh", "paths", "landings", "projection", "report", "worker", "profile"):
            with self.subTest(reason=reason):
                self.code.return_value = "current"
                self.verify.return_value = self.mesh
                self.bar.worker = None
                self.p.profile = {}
                self.bind()
                source, projection = self.p.output, self.bar.output
                self.frames.clear()
                self.frames.remember()
                self.bind(c2=-2.)
                if reason == "solver":
                    self.code.return_value = "changed"
                elif reason == "mesh":
                    self.verify.return_value = {"mesh_id": "changed"}
                elif reason == "worker":
                    self.bar.worker = object()
                elif reason == "profile":
                    self.p.profile = {"voltage": 1}
                else:
                    file = {"paths": source / "paths.npz", "landings": source / "landings.npz",
                            "projection": projection / "paths.npz", "report": source / "result.json"}[reason]
                    file.write_bytes(b"bad")
                self.assertFalse(self.frames.restore("Illumination", {"C2": -1.}))
                self.p._show_illumination.assert_not_called()
                self.bar._display.assert_not_called()

    def test_delayed_verification_cannot_replace_a_new_beam_or_capture(self):
        self.bind(c2=-2.)
        edits = {"C2": -1.}
        job = self.frames.lookup("Illumination", edits)
        self.assertTrue(job.verify())
        self.bind(c2=-3.)
        self.assertFalse(self.frames.restore("Illumination", edits, checked=job))
        job = self.frames.lookup("Illumination", edits)
        self.assertTrue(job.verify())
        self.frames.clear()
        self.assertFalse(self.frames.restore("Illumination", edits, checked=job))
        self.p._show_illumination.assert_not_called()
        self.bar._display.assert_not_called()

    def test_evicts_oldest_and_clear_forgets_everything(self):
        for j in range(2, 10):
            self.bind(c2=-float(j))
            self.frames.remember()
        self.assertFalse(self.frames.restore("Illumination", {"C2": -1.}))
        self.assertTrue(self.frames.restore("Illumination", {"C2": -2.}))
        self.frames.clear()
        self.assertFalse(self.frames.restore("Illumination", {"C2": -2.}))
