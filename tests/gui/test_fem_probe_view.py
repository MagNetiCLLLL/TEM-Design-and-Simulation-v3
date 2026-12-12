"""Exercise the read-only diffraction viewer with a small asymmetric map."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_c1_fem_profile, default_fem_profile, load_profile
from temsim.fem.relay import reference
from temsim.gui.fem_probe_view import FEMProbeView
from temsim.gui.joint_fem_page import JointFEMPage


class FEMProbeViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.profile = load_profile(default_fem_profile())

    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "probe.npz"
        self.meta = dict(
            schema="temsim-fem-probe-v1", reference=reference(self.profile), case="check",
            current_A=dict(self.profile["current_A"]), field_sha256=self.profile["solution_sha256"],
            geometric_probe=dict(rms_radius_nm=.063, d95_nm=.126, alpha95_mrad=29.4, sample_pA=4.),
            wave=dict(fwhm_nm=.036, d50_nm=.047, d80_nm=.103, d95_nm=.24, alpha95_mrad=28.3,
                      pupil_edge_mrad=None, sampled_edge_mrad=30., sample_pA=4.,
                      warnings=["Provisional aperture"], reliable=False),
            beam_selection=dict(width_eV=.2))
        x = (np.arange(16) - 8)*.01
        current = np.zeros((16, 16))
        current[9, 6] = 4.e-6
        self.maps = dict(x_nm=x, q_inv_nm=x*50, intensity=current, far_field=current.T)

    def write(self):
        np.savez_compressed(self.path, metadata_json=json.dumps(self.meta), **self.maps)

    def viewer(self):
        view = FEMProbeView(self.profile, self.path)
        self.addCleanup(view.close)
        return view

    def test_snapshot_maps_and_mode_phase(self):
        profile = deepcopy(self.profile)
        self.write()
        view = self.viewer()
        view.show()
        self.app.processEvents()
        self.assertIn("Selected working point excitation", view.status.text())
        self.assertIn("D95 0.126 nm", view.numbers.text())
        self.assertIn("D95 0.24 nm", view.numbers.text())
        self.assertIn("Sampled edge estimate 30 mrad", view.numbers.text())
        self.assertIn("width eV", view.note.text())
        self.assertIn("Provisional aperture", view.note.text())
        self.assertFalse(view.phase.isEnabled())
        self.assertEqual(view.real.image.image[9, 6], 0.)
        self.assertEqual(view.far.image.image[6, 9], 1.)
        view.log_diffraction.click()
        self.assertEqual(view.far.image.image[6, 9], 0.)
        view.log_diffraction.click()
        view.log_scale.click()
        self.assertEqual(view.real.image.image[9, 6], 1.)
        self.assertEqual(view.far.image.image[6, 9], 1.)
        from PySide6.QtCore import QPointF
        centre = view.real.image.mapToParent(QPointF(6.5, 9.5))
        self.assertAlmostEqual(centre.x(), -.02)
        self.assertAlmostEqual(centre.y(), .01)
        self.meta["current_A"]["probe_tl12_lens"] += .02
        self.meta["field_sha256"] = "1"*64
        self.meta["beam_selection"] = dict(description="Independent study", passband_eV=[300000.324, 300000.376],
                                           phase_order=6, position_mm=765.)
        self.maps["representative_amplitude"] = 1j * np.sqrt(self.maps["intensity"])
        self.maps["pupil"] = -1j * np.sqrt(self.maps["far_field"])
        self.write()
        self.assertTrue(view.load_snapshot(self.path))
        self.assertIn("Trial excitation", view.status.text())
        self.assertIn("Independent study", view.note.text())
        self.assertIn("300000.324–300000.376 eV", view.note.text())
        self.assertIn("C2 phase plate of order 6 at 765 mm", view.note.text())
        view.phase.click()
        self.assertAlmostEqual(view.real.image.image[9, 6], np.pi/2)
        self.assertAlmostEqual(view.far.image.image[6, 9], -np.pi/2)
        self.assertFalse(view.log_scale.isEnabled() or view.log_diffraction.isEnabled())
        self.assertTrue(np.isnan(view.real.image.image[0, 0]))
        view.full.click()
        view.fit.click()
        self.assertEqual(profile, self.profile)

    def test_frozen_design_metadata_must_agree_with_the_displayed_case(self):
        self.meta["design"] = dict(schema="temsim-c2-plate-design-v1", reference=self.meta["reference"],
                                   field_sha256=self.meta["field_sha256"], plate=dict(order=6, z_m=.7651),
                                   excitation=dict(static_currents_A=self.meta["current_A"]),
                                   passband_eV=[300000.3, 300000.5])
        self.meta["variant"] = "slit"
        self.meta["beam_selection"] = dict(passband_eV=[300000.3, 300000.5], phase_order=None, position_mm=None)
        self.write()
        view = self.viewer()
        self.assertIsNotNone(view.snapshot)
        self.meta["variant"] = "both"
        self.write()
        self.assertFalse(view.load_snapshot(self.path))
        self.assertIn("phase plate differs", view.status.text())
        self.meta["beam_selection"].update(phase_order=6, position_mm=765.1)
        self.write()
        self.assertTrue(view.load_snapshot(self.path))
        self.meta["sample_z_mm"] = self.profile["specimen_upper_surface_z_mm"] - 1.e-4
        self.write()
        self.assertFalse(view.load_snapshot(self.path))
        self.assertIn("specimen plane", view.status.text())

    def test_reject_mismatched_or_malformed_snapshot_without_stale_maps(self):
        view = self.viewer()
        self.assertFalse(view.installed.isEnabled())
        self.write()
        self.assertTrue(view.load_snapshot(self.path))
        self.meta["reference"] = reference(load_profile(default_c1_fem_profile()))
        self.write()
        self.assertFalse(view.load_snapshot(self.path))
        self.assertIn("different FEM working point", view.status.text())
        self.assertIsNone(view.snapshot)
        self.assertTrue(view.tabs.isHidden())
        self.meta["reference"] = reference(self.profile)
        for key, bad in (("far_field", np.full((16, 16), np.nan)), ("intensity", np.ones((16, 16))),
                         ("x_nm", np.zeros(16)), ("q_inv_nm", np.arange(15)),
                         ("amplitude", np.array(["cannot unpickle"], dtype=object))):
            with self.subTest(key=key), patch.dict(self.maps, {key: bad}):
                self.write()
                self.assertFalse(view.load_snapshot(self.path))
                self.assertIsNone(view.snapshot)

    def test_profile_change_and_geometry_save_close_the_viewer(self):
        self.write()
        page = JointFEMPage()
        self.addCleanup(page.close)
        self.assertFalse(page.view_probe.isEnabled())
        for invalidate in (page._clear_rays, page._geometry_saved):
            page.profile = self.profile
            page.total_field_manifest = self.path.with_name("working-point.json")
            page.result = {}
            page._set_job_controls(True)
            page.view_probe.click()
            self.assertIsNotNone(page.probe_viewer.snapshot)
            invalidate()
            self.assertIsNone(page.probe_viewer)
            self.assertFalse(page.view_probe.isEnabled())
        page._set_job_controls(True)
        self.assertFalse(page.view_probe.isEnabled())
