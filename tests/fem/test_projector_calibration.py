"""Physical receiver and conjugacy checks for the downstream FEM calibration."""

from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import verify_projector
from temsim.fem.projector_calibration import ProjectorTransfer, calibrate, transport
from temsim.fem.projector_field import projector_field
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_transport import ProjectorTransport
from tools.nanoprobe_total_field.projector_planes import trace_pencils


class SolenoidalTransferTests(unittest.TestCase):
    """In a constant solenoid the laboratory mechanical orbit is a helix."""

    def test_intermediate_conjugates_exclude_specimen_and_calibrated_receiver(self):
        # A=cos(z), B=sin(z). Include one exact interior node and put the
        # final image just inside the detector's last integration step.
        z = np.unique(np.r_[np.linspace(0., 3*np.pi+1.e-7, 500), np.pi])
        a, b = np.cos(z), np.sin(z)
        b[z == np.pi] = 0.
        t = ProjectorTransfer(z, a, b, -b, a, z, 1., {}, 300000., 10., "bore", "camera")
        self.assertEqual(len(t.intermediate_planes()["images"]), 3)
        planes = replace(t, mode="imaging", validation={"status": "PASS"}).report()["intermediate_planes"]
        np.testing.assert_allclose([p["z_mm"] for p in planes["images"]], np.pi*np.arange(1, 3), rtol=1.e-9)
        np.testing.assert_allclose([p["a"] for p in planes["images"]], [-1., 1.], rtol=1.e-9)
        np.testing.assert_allclose([p["z_mm"] for p in planes["diffraction"]],
                                   np.pi*(np.arange(3)+.5), rtol=1.e-9)
        np.testing.assert_allclose([p["b_mm"] for p in planes["diffraction"]], [1., -1., 1.], rtol=1.e-9)

    def test_receiver_pencils_separate_object_magnification_and_angular_displacement(self):
        def trace(states, energy_ev, *, canonical, keep):
            self.assertTrue(canonical)
            self.assertEqual(energy_ev, 300000.)
            self.assertAlmostEqual(states[0, 0], 1.e-7, places=14)
            # Apply both blocks, a rotation and a constant origin offset.
            xy = (100000.*states[:, :2]+50.*states[:, 2:]) @ [[0., -1.], [1., 0.]]+.2
            return SimpleNamespace(hit=np.ones(len(states), bool), final_mm=xy)

        cal = dict(mode="imaging", target=100000., energy_ev=300000.)
        tracer = SimpleNamespace(trace=trace)
        rows = trace_pencils(tracer, cal)
        self.assertEqual([row["canonical_mrad"] for row in rows], [0., 1., 10., 30.])
        self.assertAlmostEqual(rows[-1]["object_scale_x"], 100000.)
        self.assertAlmostEqual(rows[-1]["object_scale_y"], 100000.)
        self.assertAlmostEqual(rows[-1]["equivalent_object_radius_nm"], 15.)
        diff = trace_pencils(tracer, dict(cal, mode="diffraction", target=50.))
        self.assertNotIn("effective_length_mm", diff[0])
        self.assertAlmostEqual(diff[-1]["effective_length_mm"], 50.)

    def test_canonical_basis_handoff_rotation_and_units(self):
        z = np.linspace(0., 5., 101)
        basis = np.zeros((len(z), 5))
        basis[:, 0] = 1.
        field = SimpleNamespace(names=("OL", "DL", "IL", "P1", "P2"), z_mm=z, bz_t_per_a=basis)
        geometry = SimpleNamespace(sample_z_mm=0., detector_z_mm=5., detector="camera",
                                   boundaries_mm=np.array([0., 1.23, 5.]),
                                   radii_mm=lambda z: np.full(len(z)-1, 1.),
                                   stops=((0., 5., 1., "bore"),))
        currents = dict.fromkeys(field.names, 0.)
        x = np.array([[.01, -.04], [-.01, .04]])
        t = np.array([[2., 3.], [-2., -3.]])
        drift = transport(field, geometry, currents)
        np.testing.assert_allclose(drift.xy(x, t), x+.005*t)
        self.assertIn(1.23, drift.z_mm)
        for sign in (-1, 1):
            solenoid = transport(field, geometry, currents | {"OL": sign})
            k, z = solenoid.k0_per_mm, solenoid.z_mm
            self.assertGreater(sign*k, 0.)
            xy = solenoid.xy(x, t, index=slice(None))
            r0 = x[:, 0]+1j*x[:, 1]
            theta = .001*(t[:, 0]+1j*t[:, 1])
            orbit = r0[:, None]+theta[:, None]*np.expm1(2j*k*z)/(2j*k)
            np.testing.assert_allclose(xy[..., 0]+1j*xy[..., 1], orbit, atol=1.e-13)
            canonical = t-1000*k*np.column_stack((-x[:, 1], x[:, 0]))
            np.testing.assert_allclose(solenoid.xy(x, canonical, canonical=True), xy[:, -1], atol=1.e-13)


class ProjectorCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        profile = load_profile(default_fem_profile())
        cls.camera = projector_geometry(profile, "camera")
        cls.haadf = projector_geometry(profile, "haadf")
        cls.camera_field = projector_field(profile, cls.camera.detector_z_mm)
        cls.haadf_field = projector_field(profile, cls.haadf.detector_z_mm)

    def test_receiver_specific_diffraction_and_bore_limit(self):
        solutions = []
        for field, g in ((self.camera_field, self.camera), (self.haadf_field, self.haadf)):
            transfer = calibrate(field, g, "diffraction")
            self.assertLess(abs(transfer.a[-1]), 1.e-3)
            self.assertLess(abs(transfer.validation["a"]), 1.e-3)
            self.assertAlmostEqual(abs(transfer.validation["b_mm"]), 50., places=3)
            self.assertTrue(np.isin(g.boundaries_mm, transfer.z_mm).all())
            self.assertGreaterEqual(transfer.cutoff_mrad, 120.)
            solutions.append(transfer.currents_a)
            # Both points have the same canonical momentum and therefore
            # arrive together despite their different specimen positions.
            xy = transfer.xy([[.0001, .0002], [0., 0.]], [60., 0.], canonical=True)
            np.testing.assert_allclose(xy[0], xy[1], atol=1.e-7)
            self.assertAlmostEqual(np.linalg.norm(xy[0]), 3., places=5)
            self.assertTrue(g.active(*xy[0]))
            json.dumps(transfer.report(), allow_nan=False)
        self.assertNotEqual(*solutions)
        self.assertEqual(transfer.limiting_bore, "projection_chamber_dpa_aperture")
        radius = self.haadf.radii_mm(transfer.z_mm)
        # Follow opposite limiting angles through the DPA rather than using
        # a hard-coded angular cutoff at the specimen.
        rays = transfer.xy([0., 0.], [[120., 0.], [140., 0.]], canonical=True, index=slice(None))
        r = np.linalg.norm(rays, axis=-1)
        transmitted = (np.maximum(r[:, 1:], r[:, :-1]) < radius).all(axis=1)
        np.testing.assert_array_equal(transmitted, [True, False])

    def test_image_fixes_incident_objective_and_focuses_same_point(self):
        field, g = self.camera_field, self.camera
        original = field.currents_a.copy()
        objective = -11.713839804107067
        transfer = calibrate(field, g, "imaging", objective_a=objective)
        self.assertEqual(transfer.currents_a["OL"], objective)
        np.testing.assert_array_equal(field.currents_a, original)
        self.assertAlmostEqual(abs(transfer.a[-1]), 100000., places=2)
        self.assertLess(abs(transfer.b_mm[-1]), .02)
        self.assertLess(abs(transfer.validation["b_mm"]), .02)
        xy = transfer.xy([1.e-5, 0.], [[12., 0.], [-12., 0.]])
        self.assertAlmostEqual(np.linalg.norm(xy[0]), 1., places=4)
        np.testing.assert_allclose(xy[0], xy[1], atol=1.e-6)
        chromatic = transport(field, g, transfer.currents_a, energy_ev=300001.)
        self.assertEqual(chromatic.currents_a, transfer.currents_a)
        self.assertGreater(abs(chromatic.b_mm[-1]-transfer.b_mm[-1]), 1.e-4)

    def test_camera_high_magnification_with_physical_objective_aperture(self):
        profile = load_profile(default_fem_profile())
        camera = projector_geometry(profile, "camera", objective_um=30.)
        field = self.camera_field
        original = field.currents_a.copy()
        transfer = calibrate(field, camera, "imaging", target=400000.)
        np.testing.assert_array_equal(field.currents_a, original)
        self.assertEqual(transfer.currents_a["OL"], original[0])
        self.assertEqual(transfer.limiting_bore, "objective_aperture")
        self.assertLess(10.25, transfer.cutoff_mrad)
        self.assertLess(transfer.cutoff_mrad, 11.)
        tracer = ProjectorTransport(field, camera, transfer.currents_a, subdivide=2)
        verification = verify_projector(tracer, transfer)
        self.assertAlmostEqual(verification["a_norm"], 400000., delta=1.)
        self.assertLess(verification["b_norm_mm"], .02)
        # A Si 220 spatial frequency passes on axis and across the specimen
        # field. A slightly larger angle reaches the wall of the insert.
        states = np.zeros((6, 4))
        states[:, 0] = np.tile([-3.e-6, 0., 3.e-6], 2)
        states[:, 2] = np.repeat([.01025, .011], 3)
        rays = tracer.trace(states, transfer.energy_ev, canonical=True, keep=0)
        np.testing.assert_array_equal(rays.hit, [True]*3+[False]*3)
        for owner in rays.stop_index[3:]:
            self.assertGreaterEqual(owner, 0)
            self.assertEqual(camera.stops[owner][3], "objective_aperture")

    def test_rejects_mismatched_receiver_incomplete_excitations_and_invalid_requests(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            calibrate(self.camera_field, self.haadf, "diffraction")
        with self.assertRaisesRegex(ValueError, "currents"):
            transport(self.camera_field, self.camera, {"OL": -11.})
        with self.assertRaisesRegex(ValueError, "target"):
            calibrate(self.camera_field, self.camera, "imaging", target=np.nan)
        with self.assertRaisesRegex(ValueError, "diffraction"):
            calibrate(self.camera_field, self.camera, "other")
