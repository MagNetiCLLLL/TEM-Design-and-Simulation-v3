"""The asymmetric, linear objective must have one field on both sides of the sample."""
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import objective_coil as coil, projector
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_field import ProjectorField
from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.relay import reference


class ProjectorCoilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.spec = coil.specification(-60., [-31000., -22000., -24000., 115000., 82000., -60000., -52000.])
        cls.spectrum = coil.read_basis() @ np.r_[cls.spec["main_A"], cls.spec["coil_at"]]
        cls.start = cls.profile["specimen_upper_surface_z_mm"]
        cls.stop = 2.*coil.CENTER_MM-coil.START_MM
        cls.names = ("OL", "DL", "IL", "P1", "P2")

    def field(self, step=.025):
        z = np.linspace(self.start, self.start+12., int(round(12./step))+1)
        r = np.arange(41)*.25
        basis = np.zeros((len(z), len(r), 5))
        basis[z < self.stop, :, 0] = .2
        basis[-1, :, 1:] = [1., 2., 3., 4.]
        meta = dict(material_model="linear", ol_centre_mm=coil.CENTER_MM,
                    objective_bore_mm=2.88, windows_mm={"OL": [coil.START_MM, self.stop]},
                    peak_z_mm={"OL": self.start}, peak_t_per_a={"OL": .2}, ol_overlap_mm=1.8)
        return ProjectorField(z, self.names, basis[:, 0].copy(), np.ones(5), meta, r, basis)

    def test_signed_asymmetric_field_and_unchanged_other_lenses(self):
        base = self.field()
        for a in (base.currents_a, base.bz_t_per_a, base.bz_t_per_a_r):
            a.setflags(write=False)
        original = deepcopy(base.meta)
        field = projector._coil_post_field(base, self.spec, self.spectrum)
        self.assertEqual(base.meta, original)
        self.assertEqual(field.currents_a[0], self.spec["main_A"])
        self.assertEqual(base.currents_a[0], 1.)
        np.testing.assert_array_equal(field.bz_t_per_a[:, 1:], base.bz_t_per_a[:, 1:])
        np.testing.assert_array_equal(field.bz_t_per_a_r[:, :, 1:], base.bz_t_per_a_r[:, :, 1:])
        np.testing.assert_array_equal(field.bz_t_per_a, field.bz_t_per_a_r[:, 0])
        actual = field.bz_t_per_a_r[:, :, 0]*self.spec["main_A"]
        radii = np.minimum(field.radii_mm, 2.88)
        z = field.z_mm
        # The taper equals the incident taper reflected around the gap center.
        # Evaluate the signed field at the original physical positions.
        raw = coil.response(z, radii, self.spectrum)[1]
        opposite = 2.*coil.CENTER_MM-z
        reflected = coil.response(opposite, radii, self.spectrum)[1]
        mirror = coil.component(.001*opposite, np.zeros(1), 1, self.spectrum)[:, 0, 0, 2]
        factor = mirror/reflected[:, 0]
        np.testing.assert_allclose(actual, raw*factor[:, None], atol=1.e-9)
        self.assertGreater(np.max(abs(actual[:, 0]-mirror)), 1.)
        self.assertFalse(actual[z >= self.stop].any())
        sample = coil.component(z[:1]*.001, radii*.001, 1, self.spectrum)
        np.testing.assert_allclose(actual[0], sample[0, :, 0, 2], atol=1.e-10)
        self.assertEqual(field.meta["objective_field"], self.spec)
        self.assertNotIn("ol_overlap_mm", field.meta)
        self.assertEqual(field.meta["basis_sha256"], hashlib.sha256(field.bz_t_per_a).hexdigest())
        self.assertEqual(field.meta["radial_basis_sha256"], hashlib.sha256(field.bz_t_per_a_r).hexdigest())
        self.assertEqual(field.meta["peak_z_mm"]["OL"], z[np.argmax(abs(actual[:, 0]))])
        json.dumps(field.meta, allow_nan=False)

    def report(self, spec):
        currents = {k: self.spec["main_A"] for k in self.profile["current_A"] if k.startswith("objective_lens/")}
        plan = dict(reference=reference(self.profile), field_sha256="trial", current_A=currents,
                    mode="nano_probe_large_angle", objective_field=spec)
        return dict(illumination=plan, field_sha256="trial")

    def test_reject_nonlinear_and_wrong_support(self):
        with patch.object(projector, "projector_field") as build:
            with self.assertRaisesRegex(ValueError, "linear projector"):
                projector.solve_projector(self.profile, self.report(self.spec), "diffraction", "camera",
                                          nonlinear=True)
            build.assert_not_called()
        wrong = self.field()
        wrong.meta["windows_mm"]["OL"][1] += .1
        with self.assertRaisesRegex(ValueError, "same powered linear"):
            projector._coil_post_field(wrong, self.spec, self.spectrum)

    def test_verified_incident_handoff_and_stale_auxiliary_drive(self):
        # Rebuild the archived incident spectrum, with a 12 mm downstream
        # fixture instead of a camera calibration.
        plan = load_profile(coil.BASIS.with_name("proposal.json"))
        report = dict(illumination=plan, field_sha256=plan["field_sha256"])
        spec = plan["objective_field"]
        self.enterContext(patch.object(projector, "projector_geometry"))
        build = self.enterContext(patch.object(projector, "projector_field", return_value=self.field()))
        calibrate = self.enterContext(patch.object(projector, "calibrate", side_effect=StopIteration))
        with self.assertRaises(StopIteration):
            projector.solve_projector(self.profile, report, "diffraction", "haadf")
        field = calibrate.call_args.args[0]
        spectrum = coil.read_basis() @ np.r_[spec["main_A"], spec["coil_at"]]
        expected = coil.component(np.array([self.start])*.001, np.zeros(1), 1, spectrum)
        self.assertAlmostEqual(field.meta["ol_sample_bz_t"], expected[0, 0, 0, 2], places=9)
        spec["coil_at"][0] += .1
        with self.assertRaisesRegex(ValueError, "Reconstructed field"):
            projector.solve_projector(self.profile, report, "diffraction", "haadf")
        self.assertEqual(build.call_count, 1)

    def test_refinement_is_local_and_repeatable(self):
        from temsim.fem.projector_calibration import transport
        initial = self.field()
        selected = projector._coil_post_field(initial, self.spec, self.spectrum)
        repeat = projector._coil_post_field(initial, self.spec, self.spectrum)
        self.assertEqual(repeat.meta, selected.meta)
        geometry = ProjectorGeometry(self.start, "synthetic", self.start+12., 0., 2.88, None,
                                     ((self.start, self.start+12., 2.88, "liner"),), ())
        amps = dict(zip(selected.names, selected.currents_a))
        amps.update(DL=0., IL=0., P1=0., P2=0.)
        with self.assertRaisesRegex(ValueError, "frozen"):
            projector.ProjectorTransport(selected, geometry, dict(amps, OL=amps["OL"]+.1))
        transfer = transport(selected, geometry, amps)
        pencil = 1.e-8*np.eye(4)
        expected = transfer.xy(pencil[:, :2], pencil[:, 2:]*1.e3, canonical=True)
        for split in (1, 2):
            original = projector.ProjectorTransport(initial, geometry, amps, subdivide=split)
            tracer = projector.ProjectorTransport(selected, geometry, amps, subdivide=split)
            self.assertAlmostEqual(tracer.sample_bz_t, selected.meta["ol_sample_bz_t"])
            self.assertLessEqual(np.diff(tracer.z[tracer.z < self.stop]).max(), .025/8+1.e-10)
            end = self.stop+.05
            np.testing.assert_array_equal(tracer.z[tracer.z > end], original.z[original.z > end])
            result = tracer.trace(pencil, 300000., canonical=True, keep=0)
            self.assertTrue(result.hit.all())
            np.testing.assert_allclose(result.final_mm/1.e-8, expected/1.e-8, rtol=0., atol=2.e-6)

    def test_only_coil_preset_replaces_ol_and_reduces_pitch(self):
        # Stop at the calibration boundary. No camera or downstream optics are fitted here.
        base = self.field()
        self.enterContext(patch.object(projector, "projector_geometry"))
        build = self.enterContext(patch.object(projector, "projector_field", return_value=base))
        trial = self.enterContext(patch("temsim.fem.symmetry.trial_fields",
                                        return_value=({"coil_spectrum": self.spectrum}, None)))
        calibrate = self.enterContext(patch.object(projector, "calibrate", side_effect=StopIteration))
        for spec, pitch, actual in ((None, .05, .05), ({"schema": "objective-gap-wall-v2"}, .05, .05),
                                    (self.spec, .05, .025), (self.spec, .01, .01)):
            report = self.report(spec)
            if spec is None:
                del report["illumination"]["objective_field"]
            trial.reset_mock()
            with self.assertRaises(StopIteration):
                projector.solve_projector(self.profile, report, "diffraction", "camera", step_mm=pitch)
            self.assertEqual(build.call_args.kwargs["step_mm"], actual)
            field = calibrate.call_args.args[0]
            if spec is self.spec:
                trial.assert_called_once_with(self.profile, report["illumination"])
                self.assertIsNot(field, base)
                self.assertEqual(field.meta["objective_field"], self.spec)
                self.assertEqual(calibrate.call_args.kwargs["objective_a"], self.spec["main_A"])
            else:
                trial.assert_not_called()
                self.assertIs(field, base)
