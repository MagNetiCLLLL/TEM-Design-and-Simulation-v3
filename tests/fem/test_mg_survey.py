"""Checks independent of the stored vacuum traces."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from temsim.physics import mg_emission as mg
from temsim.fem import eels_survey as survey
from temsim.fem.profiles import default_fem_profile, load_profile, input_file, gun_inputs
from temsim.fem.lens_scan_fields import load_bore_table
from tools.nanoprobe_total_field.mg_controller import deposit


class RegulatedSource(TestCase):
    def test_normal_supply_matches_direct_barrier_integral(self):
        for field in (3.1, 4.28, 8.6):
            phi = mg.young.PHI_EV
            def action(work):
                low, high = (1+np.array([-1., 1.])*np.sqrt(1.-1.439965*field/work**2))/2
                v = 1.5*quad(lambda t: np.sqrt((t-low)*(high-t)/t), low, high,
                             epsabs=1.e-12, epsrel=1.e-12)[0]
                return 6.83089*work**1.5*v/field
            delta = 1.e-4
            d = 2*delta/(action(phi+delta)-action(phi-delta))
            t = 2*field/(3*6.83089*np.sqrt(phi)*d)
            j = 1.541434e12*field**2/(phi*t*t)*np.exp(-action(phi))/np.sinc(mg.young.KT/d)
            np.testing.assert_allclose(mg.supply(field), [j, d], rtol=2.e-9, atol=0)
        for field in (0., np.nan, 15., .02):
            with self.assertRaises(ValueError):
                mg.supply(field)

    def test_gun_current_closes_without_changing_mesh_or_acceleration(self):
        p = load_profile(default_fem_profile())
        geometry = load_profile(input_file(p, "electrodes"))["request"]["cathode_geometry"]
        with np.load(input_file(p, "electric_fem")) as f:
            base = dict(f)
        old = base["voltage"].copy()
        state = mg.gun_field(p, base)
        np.testing.assert_array_equal(base["voltage"], old)
        np.testing.assert_array_equal(state["voltage"][:, state["z"] >= .0365], old[:, base["z"] >= .0365])
        for k in ("r", "z", "inverse", "origin", "lookup"):
            np.testing.assert_array_equal(state[k], base[k])
        ef, _, _ = gun_inputs(load_profile(input_file(p, "source_profile")), state, load_bore_table(p, "gun"))
        table, d = mg.table(ef, geometry)
        self.assertTrue(np.all(d > mg.young.KT))
        self.assertAlmostEqual(table[-1].sum(), p["source_current_uA"], places=8)
        self.assertEqual(mg.receipt()["sites"], len(d))
        self.assertLess(mg.receipt()["independent_delta_V"], 2.e-5)
        with self.assertRaises(ValueError):
            mg.gun_field(dict(p, source_current_uA=10.), base)

    def test_p1_uses_negative_current_times_dwell(self):
        q = np.zeros(3)
        history = np.array([[[.5, .25, .75], [0., 0., 0.]]])
        unit = np.array([0., 1.])
        args = (unit, unit, np.array([[0], [-1]]), np.zeros((1, 2)),
                np.array([[[1., -1.], [0., 1.]]]), np.array([[0, 1, 2]]))
        deposit(history, np.array([2.]), q, *args)
        np.testing.assert_array_equal(q, [-.75, -.375, -.375])
        history[0, 0, 1] = .9
        with self.assertRaisesRegex(ValueError, "conductor"):
            deposit(history, np.array([2.]), q, *args)


class SurveyTests(TestCase):
    def test_fitted_peak_is_mode_not_mean(self):
        x = np.linspace(-1.3, 1., 2048)
        y = 76.*np.exp((.54-x)/.2)*expit((x-.54)/.03)
        self.assertAlmostEqual(survey.peak(x, y), .54+.03*np.log(.85/.15), places=9)
        with self.assertRaises(ValueError):
            survey.peak(x, np.zeros_like(x))

    def frames(self):
        energies = np.array([-.4, 0., .79, .798, 1., 1.5, 2.1, 2.36, 2.5, 3.2, 3.7, 6.])
        currents = np.linspace(1., 3., len(energies))/1.e6
        frames = []
        for i, centre in enumerate(survey.OFFSETS):
            axis = centre + .003*np.arange(-350, 351)
            p = np.rint((energies-axis[0])/.003).astype(int)
            hit = (p >= 0) & (p < len(axis))
            p[~hit] = -1
            counts = np.bincount(p[hit], minlength=len(axis))
            weighted = np.bincount(p[hit], weights=currents[hit], minlength=len(axis))
            frames.append(dict(loss_axis_ev=axis, counts=counts, pixel=p, current_uA=currents,
                               detector_x_mm=(p+.5-len(axis)/2)*.014, detector_y_mm=np.zeros_like(energies),
                               noise_e=np.full_like(axis, -.1*(i+1)),
                               weighted_counts=weighted, psf_e=counts*.9, readout_e=counts-.1*(i+1)))
        return frames

    def stitch(self, frames, origin):
        return survey.stitch(frames, origin, pitch_um=14., height_mm=1., psf_fwhm_px=2.52)

    def test_keep_native_pixels_once_including_negative_noise(self):
        frames = self.frames()
        data, audit = self.stitch(frames, 0.)
        self.assertEqual(audit["distinct_hits"], 11)
        self.assertEqual(audit["retained_hits"], 11)
        self.assertEqual(data["counts"].sum(), 11)
        self.assertAlmostEqual(data["current_pA"].sum(), frames[0]["current_uA"][:-1].sum()*1.e6)
        self.assertTrue((data["readout_e"] < 0.).any())
        self.assertTrue(np.all(np.diff(data["relative_ev"]) > 0))
        with self.assertRaises(ValueError):
            self.stitch(frames[:-1], 0.)
        with self.assertRaises(ValueError):
            self.stitch(frames[::-1], 0.)

    def test_current_psf_includes_each_measured_hit_once_without_read_noise(self):
        frames = self.frames()
        opts = dict(pitch_um=14., height_mm=1., psf_fwhm_px=2.52, current_response=True)
        data, audit = survey.stitch(frames, 0., **opts)
        self.assertAlmostEqual(data["psf_pA"].sum(), audit["distinct_pA"], places=8)
        self.assertLess(data["psf_pA"].max(), data["current_pA"].max())
        for frame in frames:
            frame["noise_e"] += 1.
            frame["current_uA"] = frame["current_uA"] * 2.
            frame["weighted_counts"] *= 2.
        doubled, _ = survey.stitch(frames, 0., **opts)
        np.testing.assert_allclose(doubled["psf_pA"], 2. * data["psf_pA"])
        np.testing.assert_array_equal(doubled["counts"], data["counts"])
        self.assertNotIn("psf_pA", self.stitch(frames, 0.)[0])

    def test_seam_assigns_whole_events_even_with_crossed_calibrations(self):
        frames = self.frames()
        # Make the same ID land above the cut on window 0 and below it
        # on window 1. A simple pair of channel slices would lose the ID.
        for i, change in enumerate((2, -1)):
            a = frames[i]
            a["pixel"][3] += change
            a["detector_x_mm"][3] += change*.014
        data, audit = self.stitch(frames, 0.)
        self.assertEqual(audit["retained_hits"], 11)
        self.assertEqual(data["counts"].sum(), 11)
        self.assertEqual(sum(w["remapped"] for w in audit["segments"]), 1)
        self.assertLessEqual(data["psf_e"].sum(), 11.+1.e-10)

    def test_sidecar_cannot_be_relabelled_or_modified(self):
        data, audit = self.stitch(self.frames(), 0.)
        audit.update(schema=survey.SCHEMA, zero_calibration=dict(zero_ev=0.))
        audit["segments"][0]["sha256"] = "abc"
        r = dict(strip_centre_loss_ev=0., sha256="abc")
        with TemporaryDirectory() as folder, mock.patch.object(survey, "assemble", return_value=(r, data, audit)):
            path = Path(folder)
            survey.publish([path], path)
            np.testing.assert_array_equal(survey.load_survey(path)["counts"], data["counts"])
            file = path/"survey.npz"
            file.write_bytes(file.read_bytes()+b"x")
            with self.assertRaises(ValueError):
                survey.load_survey(path)
            r["survey"]["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
            r["strip_centre_loss_ev"] = .2
            (path/"result.json").write_text(json.dumps(r), encoding="utf8")
            with self.assertRaises(ValueError):
                survey.load_survey(path)
