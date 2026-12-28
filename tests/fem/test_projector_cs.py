"""The effective multipole element must act in the physical beam path."""
from dataclasses import replace
import unittest

import numpy as np

from temsim.fem import normal_default, projector as pj
from temsim.fem.post_objective import apply_trim
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_transport import ProjectorTransport, _multipole_map
from temsim.paths import project_root
from temsim.physics.fei_tip_transport import REST_EV
from tools.nanoprobe_total_field.projector_cs_audit import energy_quadrature
from .test_projector_transport import uniform_field


class MultipoleTests(unittest.TestCase):
    def test_canonical_shear(self):
        x = np.array([.06, -.03, .002, -.005])
        def kick(y):
            return np.asarray(_multipole_map(tuple(y), 2., (2., .112, .4, 3.)))
        step = 1.e-6
        jac = np.stack([(kick(x+d)-kick(x-d))/(2*step) for d in np.eye(4)*step], axis=1)
        form = np.roll(np.diag([1., 1., -1., -1.]), 2, axis=1)
        np.testing.assert_allclose(jac.T @ form @ jac, form, atol=1.e-10)
        after = kick(x)
        self.assertAlmostEqual(x[0]*x[3]-x[1]*x[2], after[0]*after[3]-after[1]*after[2])

    def test_rigidity_and_downstream_interception(self):
        profile = load_profile(default_fem_profile())
        geom = replace(pj.projector_geometry(profile, "camera"), sample_z_mm=0., detector_z_mm=10.,
                       stops=((0., 10., 2., "liner"),))
        f = uniform_field(geom)
        f.meta["windows_mm"] = {"OL": (0., 3.), "DL": (8., 10.)}
        spec = dict(z_mm=4., energy_ev=300000., strengths=[.1, 0., 0.])
        trace = ProjectorTransport(f, geom, {"OL": 1.}, corrector=spec)
        energies = np.array([300000., 200000.])
        states = [[.1, 0., 0., 0.]]*2
        out = trace.trace(states, energies, canonical=True)
        angular = 1.e-4*energies[0]*(energies[0]+2*REST_EV)/(energies*(energies+2*REST_EV))
        np.testing.assert_allclose(out.final_mm[:, 0], .1+6.*angular/np.sqrt(1.-angular**2))
        np.testing.assert_allclose(out.xy_mm[:, out.z_mm <= 4., 0], .1)
        trace.set_corrector(300000., [400., 0., 0.])
        self.assertTrue((trace.trace(states, 300000.).stop_index == 0).all())
        with self.assertRaises(ValueError):
            trace.set_corrector(300000., [1., np.nan, 1.])
        with self.assertRaises(ValueError):
            ProjectorTransport(f, geom, {"OL": 1.}, corrector=dict(spec, z_mm=1.))

    def test_measured_energy_moment(self):
        rays = dict(energy_eV=np.array([300000.7, 299999., 300000.2, 300000.8, 300001.]),
                    current_uA=np.array([1., 1., 4., 9., 1.]))
        e, w = energy_quadrature(rays, 3)
        self.assertAlmostEqual(w.sum(), 1.)
        self.assertAlmostEqual(e @ w, np.average(rays["energy_eV"], weights=rays["current_uA"]))

    def test_real_field_keeps_illumination_and_image_planes(self):
        profile = load_profile(default_fem_profile())
        config = load_profile(project_root()/"configs/physics/normal_projector_cs.json")
        ol = normal_default.dual_gap_drives(profile)["objective_lens/physical-pack-4"]
        g = pj.projector_geometry(profile, "camera")
        original = pj.projector_field(profile, g.detector_z_mm)
        field = apply_trim(original, ol)
        np.testing.assert_array_equal(original.bz_t_per_a_r[0], field.bz_t_per_a_r[0])
        setting = pj.calibrate(field, g, "imaging", objective_a=ol, drives=config["branches"][0]["drives_A"])
        self.assertEqual(len(setting.intermediate_planes()["images"]), 4)
        tracer = ProjectorTransport(field, g, setting.currents_a, subdivide=2, corrector=config["cs_corrector"])
        self.assertEqual(pj.verify_projector(tracer, setting)["status"], "PASS")
        states = np.zeros((64, 4))
        states[:, 2] = np.linspace(.001, np.sin(.03), len(states))
        corrected = tracer.trace(states, 300000., canonical=True)
        tracer.set_corrector(300000., [0., 0., 0.])
        trimmed = tracer.trace(states, 300000., canonical=True)
        self.assertTrue(corrected.hit.all() and trimmed.hit.all())
        np.testing.assert_array_equal(corrected.xy_mm[:, corrected.z_mm <= 1615.],
                                      trimmed.xy_mm[:, trimmed.z_mm <= 1615.])
        self.assertGreater(np.linalg.norm(trimmed.final_mm[-1]), 3.)
        self.assertLess(np.max(np.linalg.norm(corrected.final_mm, axis=1)), .0001)
