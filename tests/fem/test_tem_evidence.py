"""Material-independent detector evidence for parallel TEM."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from temsim.fem.tem_camera import digest
from temsim.fem.tem_evidence import camera_evidence, evidence_summary


class MicroprobeEvidenceTests(unittest.TestCase):
    def test_spot_counts_and_background_determine_status_independently_of_incident_angle(self):
        frame = np.ones((64, 64), np.int64)
        frame[32, 44] += 100
        row = dict(predicted_px=[12.5, .5], transmitted=True, roi_radius_px=1.)
        meta = dict(mode="diffraction", counts=dict(detected=4196), reflections=[row],
                    source_density=dict(rms_slope_mrad=.01))
        for alpha in (None, .499, .5, .8):
            check = camera_evidence(frame, meta, alpha_mrad=alpha)
            self.assertEqual(check["status"], "PASS")
            self.assertEqual(check["angle_status"], "UNRESOLVED" if alpha is None else "MEASURED")
            self.assertEqual(check["spots"], 1)
            self.assertEqual(check["rows"][0]["electrons"], 105)
            self.assertAlmostEqual(check["rows"][0]["background"], 5.)
            self.assertAlmostEqual(check["rows"][0]["rms_px"], np.sqrt(4/105))
            self.assertIn("1/1", evidence_summary(check))
        legacy = dict(status="FAIL", alpha_max_mrad=.57, alpha95_mrad=.41, limit_mrad=.5,
                      outside_current_fraction=.01)
        meta["projection"] = dict(incident_cone=legacy)
        check = camera_evidence(frame, meta)
        self.assertEqual(check["status"], "PASS")
        self.assertEqual(check["incident_cone"]["status"], "MEASURED")
        self.assertEqual(legacy["status"], "FAIL")
        self.assertIn("reference 0.5 mrad", evidence_summary(check))
        self.assertIn("1.000% of current", evidence_summary(check))
        self.assertNotIn("limit", evidence_summary(check))
        row["electrons"] = 106
        with self.assertRaisesRegex(ValueError, "Reflection count"):
            camera_evidence(frame, meta)

    def test_camera_total_alone_cannot_identify_spots(self):
        frame = np.full((64, 64), 20)
        row = dict(predicted_px=[12.5, .5], transmitted=True, roi_radius_px=1.)
        meta = dict(mode="diffraction", counts=dict(detected=int(frame.sum())))
        for angle in (.3, .5, .8):
            self.assertEqual(camera_evidence(frame, meta, alpha_mrad=angle)["status"], "UNRESOLVED")
            weak = camera_evidence(frame, dict(meta, reflections=[row]), alpha_mrad=angle)
            self.assertEqual(weak["status"], "FAIL")
        for rows, result in (([row], "weak"), ([dict(row, transmitted=False)], "blocked"),
                             ([row, row], "overlapping disks"),
                             ([dict(row, predicted_px=[31.5, 1.])], "clipped"),
                             ([dict(row, predicted_px=[0., 1.])], "overlaps direct beam")):
            check = camera_evidence(frame, dict(meta, reflections=rows), alpha_mrad=.3)
            self.assertNotEqual(check["status"], "PASS")
            self.assertEqual(check["rows"][0]["condition"], result)

    def test_known_frequency_and_weak_phase_transfer_including_pixel_integration(self):
        n, pitch, wavelength = 64, .05, .002
        spatial = 5/(n*pitch)
        frame = np.tile(np.rint(10000+2500*np.cos(2*np.pi*np.arange(n)*5/n)), (n, 1)).astype(np.int64)
        meta = dict(mode="imaging", counts=dict(detected=int(frame.sum())),
                    transfer=dict(object_pixel_nm=pitch, bandwidth_nm_inv=8.),
                    specimen=dict(flat_radius_nm=3., wavelength_nm=wavelength),
                    projection=dict(calibration=dict(rotation_rad=0., a=100000.)),
                    underfocus_nm=1/(2*wavelength*spatial**2))
        with tempfile.TemporaryDirectory() as out:
            path = Path(out)/"transfer.npz"
            u = np.linspace(0., 8*wavelength, 61)
            np.savez(path, u_rad=u, x_mm=0.*u, y_mm=0.*u)
            meta["files"] = {path.name: digest(path)}
            check = camera_evidence(frame, meta, alpha_mrad=20., directory=out)
            self.assertEqual(check["nyquist_nm_inv"], 10.)
            self.assertEqual(check["status"], "UNRESOLVED")
            self.assertNotIn("angle_status", check)
            self.assertIn("|CTF|", evidence_summary(check))
            peak = check["rows"][0]
            self.assertAlmostEqual(peak["frequency_nm_inv"], spatial)
            self.assertAlmostEqual(peak["modulation"], .25, places=4)
            self.assertAlmostEqual(peak["weak_phase_abs"], np.sinc(spatial*pitch))
            meta["underfocus_nm"] = 0.
            self.assertEqual(camera_evidence(frame, meta, directory=out)["rows"][0]["weak_phase_abs"], 0.)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "pupil changed"):
                camera_evidence(frame, meta, directory=out)

    def test_missing_bandwidth_flat_fields_and_few_pixels_do_not_prove_resolution(self):
        frame = np.full((64, 64), 1000)
        meta = dict(mode="imaging", counts=dict(detected=int(frame.sum())), specimen=dict(flat_radius_nm=4.))
        self.assertEqual(camera_evidence(frame, meta)["status"], "UNRESOLVED")
        meta["transfer"] = dict(object_pixel_nm=.1, bandwidth_nm_inv=8.)
        report = camera_evidence(frame, meta)
        self.assertIn("alias risk", evidence_summary(report))
        self.assertEqual(report["condition"], "no significant modulation")
        meta["transfer"]["object_pixel_nm"] = 1.
        self.assertEqual(camera_evidence(frame, meta)["condition"], "insufficient sampled field")
        with self.assertRaises(ValueError):
            camera_evidence(frame.astype(float), meta)
        with self.assertRaises(ValueError):
            camera_evidence(frame, dict(meta, convergent=True))
        with self.assertRaises(ValueError):
            camera_evidence(frame, dict(meta, counts=dict(detected=10)))


class HRTEMTransferTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        self.receipt = dict(illumination_mode="micro_probe", validation=dict(status="PASS"),
                            geometry=dict(pitch_um=28.), calibration=dict(
                                mode="imaging", detector="camera", a=-100000., rotation_rad=.1,
                                energy_ev=300000., cutoff_mrad=10.))
        self.limit, self.shift = 1., 0.

        def trace(states, energies, *, canonical, keep, check_turns):
            self.assertTrue(canonical and check_turns)
            self.assertEqual(keep, 0)
            self.assertEqual(energies.shape, (len(states),))
            self.assertFalse(states[:, :2].any())
            # Constant vector displacement changes the odd phase and translates
            # the image. A modulus-only single-energy CTF is invariant to this.
            final = np.zeros_like(states[:, :2])
            final[:, 0] += self.shift
            hit = np.linalg.norm(states[:, 2:], axis=1) < self.limit
            final[~hit] = np.nan
            return SimpleNamespace(final_mm=final, hit=hit)
        self.tracer = SimpleNamespace(
            geometry=SimpleNamespace(summary=lambda: self.receipt["geometry"]), trace=trace)

    def test_opposite_pencils_and_analytical_defocus_ctf(self):
        from temsim.fem.tem_evidence import hrtem_transfer, transfer_summary
        from temsim.fem.diffraction import wavelength_nm
        nominal = hrtem_transfer(self.tracer, self.receipt)
        self.assertAlmostEqual(nominal["object_pixel_nm"], .28)
        self.assertAlmostEqual(nominal["nyquist_nm_inv"], .5/.28)
        self.assertEqual(nominal["peak_ctf"], 0.)
        self.shift = .1
        focus = .5/(wavelength_nm(300000.)*nominal["nyquist_nm_inv"]**2)
        measured = hrtem_transfer(self.tracer, self.receipt, underfocus_nm=focus)
        phase = np.pi/2 * np.linspace(0, 1, 49)**2
        np.testing.assert_allclose(measured["ctf_mean"], np.sin(phase)*measured["pixel_mean"], atol=1.e-12)
        self.assertIn("Nyquist", transfer_summary(measured))

    def test_projector_pupil_and_energy_weights(self):
        from temsim.fem.tem_evidence import hrtem_transfer
        self.receipt["geometry"]["pitch_um"] = 2.5
        self.limit = .006
        e = np.linspace(299998., 300000., 31)
        w = np.arange(31.)
        measured = hrtem_transfer(self.tracer, self.receipt, energy_eV=e, current_uA=w)
        self.assertEqual(measured["nyquist_nm_inv"], 20.)
        self.assertLess(measured["hits"], measured["rays"])
        self.assertLess(measured["bandwidth_nm_inv"], measured["paraxial_pupil_nm_inv"])
        self.assertAlmostEqual(np.dot(measured["current_fractions"], measured["energies_eV"]),
                               np.average(e, weights=w))
        with self.assertRaises(ValueError):
            hrtem_transfer(self.tracer, self.receipt, energy_eV=e, current_uA=-w)
        with self.assertRaises(ValueError):
            hrtem_transfer(self.tracer, dict(self.receipt, illumination_mode="nano_probe"))
