"""Signed transverse aberration checks for the measured camera transfer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.nanoprobe_total_field import coil_spherical as cs


def synthetic(gain, *, nonround=0., c7=0.):
    """An inverted, rotated relay with an anisotropic position response."""
    position = gain*np.array([[-.6, .8], [-.8, -.6]]) @ np.diag([1., .97])
    trials = [dict(radius_nm=1., camera_hits=4, xy_transfer=position.tolist(),
                   position_gain=np.linalg.norm(position)/np.sqrt(2.), max_center_shift_mm=0.)]
    for tilt in cs.TILTS_MRAD:
        angle = tilt*.001
        radial = angle*(.003+angle**2*(120.+angle**2*(-675.+c7*angle**2)))
        tangent = angle**3*(.1+angle**2*30.)
        cross = nonround*angle**3
        sensor = position @ [[radial+cross, -tangent], [tangent, radial-cross]]
        matrix = sensor/np.tan(angle)
        trials.append(dict(tilt_mrad=tilt, camera_hits=4, xy_transfer=matrix.tolist(),
                           angular_gain_mm=np.linalg.norm(matrix)/np.sqrt(2.), max_center_shift_mm=0.,
                           rms_offset_mm=np.linalg.norm(sensor)/np.sqrt(2.)))
    near = dict(tilts_mrad=[.001, .01], angular_gain_at_camera_mm=trials[0]["position_gain"]*.003)
    pairs = dict(energy_ev=300000., camera_z_mm=2986.65, pair_order=["+X", "-X", "+Y", "-Y"],
                 projection_trials=trials, angular_response=near)
    return dict(imaging=dict(projection="imaging", paraxial=dict(z_mm=[1599.2, 2986.65]), finite_pairs=pairs))


class SphericalTests(unittest.TestCase):
    def test_signed_object_response_includes_parity_and_defocus(self):
        report = cs.measure(synthetic(1700.))
        main = report["fit_through_20_mrad"]
        self.assertAlmostEqual(main["radial_mm"]["C1"], .003)
        self.assertAlmostEqual(main["radial_mm"]["C3"], 120.)
        self.assertAlmostEqual(main["radial_mm"]["C5"], -675., places=5)
        self.assertAlmostEqual(main["tangential_mm"]["C3"], .1)
        self.assertAlmostEqual(main["tangential_mm"]["C5"], 30., places=5)
        edge = report["tilts"][-1]
        self.assertAlmostEqual(edge["radial_um"], 1000.*(.003*.03+120.*.03**3-675.*.03**5))
        self.assertAlmostEqual(edge["tangential_um"], 1000.*(.1*.03**3+30.*.03**5))
        self.assertAlmostEqual(edge["non_rotational_rms_um"], 0.)
        self.assertAlmostEqual(edge["rms_um"], np.hypot(edge["radial_um"], edge["tangential_um"]))
        self.assertLess(main["residual_at_30_mrad_nm"], 1.e-6)

    def test_non_rotational_error_retained_in_census(self):
        result = cs.measure(synthetic(900., nonround=20.))
        edge = result["tilts"][-1]
        self.assertAlmostEqual(edge["non_rotational_rms_um"], 20.*.03**3*1000.)
        self.assertAlmostEqual(edge["rms_um"]**2, edge["radial_um"]**2 + edge["tangential_um"]**2 +
                               edge["non_rotational_rms_um"]**2)

    def test_measured_edge_is_independent_of_fifth_order_fit(self):
        before = cs.measure(synthetic(1200., c7=2.e6))
        after = cs.measure(synthetic(2400.))
        self.assertGreater(before["fit_through_20_mrad"]["residual_at_30_mrad_nm"], 1.)
        high = before["sensitivity_through_30_mrad"]
        self.assertAlmostEqual(high["radial_mm"]["C7"], 2.e6, places=2)
        self.assertLess(high["residual_at_30_mrad_nm"], 1.e-6)
        comparison = cs.compare(before, after)
        self.assertAlmostEqual(comparison["gain_ratio"], 2.)
        self.assertAlmostEqual(comparison["reduction_30_mrad_um"],
                               before["tilts"][-1]["rms_um"] - after["tilts"][-1]["rms_um"])

    def test_fail_closed_on_lost_ray_bad_transfer_and_wrong_imaging_mode(self):
        for index in (0, 1, -1):
            data = synthetic(1000.)
            data["imaging"]["finite_pairs"]["projection_trials"][index]["camera_hits"] = 3
            with self.assertRaisesRegex(ValueError, "four camera arrivals"):
                cs.measure(data)
        data = synthetic(1000.)
        data["imaging"]["finite_pairs"]["projection_trials"][-1]["xy_transfer"][0][1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite 2x2"):
            cs.measure(data)
        data = synthetic(1000.)
        data["imaging"]["projection"] = "diffraction"
        with self.assertRaisesRegex(ValueError, "imaging calibration"):
            cs.measure(data)
        with self.assertRaisesRegex(ValueError, "Singular"):
            cs.measure(synthetic(0.))

    def test_preserve_source_identity_and_finite_json(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"projection.json"
            path.write_text(json.dumps(synthetic(1800.)), encoding="utf8")
            first = cs.load(path)
            path.write_text(json.dumps(synthetic(1900.)), encoding="utf8")
            second = cs.load(path)
            self.assertNotEqual(first["projection_sha256"], second["projection_sha256"])
            json.dumps(second, allow_nan=False)


class RoundFieldTests(unittest.TestCase):
    def test_uniform_solenoid_has_a_known_first_image_and_spherical_integral(self):
        from tools.nanoprobe_total_field.coil_spherical_field import spherical_integral

        z = np.linspace(0., 120., 1201)
        k = np.pi/z[-1]
        for sign in (-1., 1.):
            r, slope, c3 = spherical_integral(z, np.full_like(z, sign*k))
            np.testing.assert_allclose(r, np.sin(k*z)/k, atol=1.e-9)
            np.testing.assert_allclose(slope, np.cos(k*z), atol=1.e-9)
            np.testing.assert_allclose(c3, z/2., atol=1.e-8)

    def test_integral_preserves_signed_fields_before_squaring(self):
        from tools.nanoprobe_total_field.coil_spherical_field import spherical_integral

        z = np.linspace(0., 135., 2701)
        k = .032*np.cos(z/22.)+.02
        _, _, a = spherical_integral(z, k)
        _, _, b = spherical_integral(z, -k)
        _, _, coarse = spherical_integral(z[::2], k[::2])
        np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(a[-1], coarse[-1], delta=.001)
        for bad in (k[::2], k*np.nan):
            with self.assertRaises(ValueError):
                spherical_integral(z, bad)


class FringeTests(unittest.TestCase):
    def test_specimen_diameter_and_tangent_waist_use_chief_relative_coordinates(self):
        from tools.nanoprobe_total_field.coil_projector_fringe import spot

        phase = np.zeros((4, 6))
        phase[:, 0] = 4.e-6
        phase[:, 2] = np.array([1., 1., -1., -1.])*2.e-6
        phase[:, 3] = .001-phase[:, 2]/.0001
        result = spot(phase, np.array([1., 3., 3., 1.]))
        self.assertAlmostEqual(result["d50_um"], 4.)
        self.assertAlmostEqual(result["d95_um"], 4.)
        self.assertAlmostEqual(result["waist_offset_um"], 100.)


class ShootingTests(unittest.TestCase):
    def test_segmented_shooting_reconstructs_one_continuous_ray(self):
        from tools.nanoprobe_total_field.search_coil_spherical import intervals, observables

        # Match segment angles and compare the amplitude factors and
        # fourth-order action with a single unbroken solenoid.
        cuts = np.array([0, 250, 410, 560, 860, 1000])
        step = np.full(1000, .71)
        k = np.full_like(step, .021)
        dd = np.zeros_like(k)
        reference = intervals(k, dd, step, cuts[[0, -1]], np.zeros(1))
        theta = np.zeros(len(cuts)-1)
        for j in range(len(theta)-1):
            theta[j+1] = intervals(k, dd, step, cuts, theta)[j, 0]
        rows = intervals(k, dd, step, cuts, theta)
        full, peak, gain = observables(rows)
        self.assertAlmostEqual(rows[-1, 0], reference[0, 0], places=11)
        self.assertAlmostEqual(full, reference[0, 4], places=8)
        self.assertAlmostEqual(gain, np.exp(-reference[0, 1]), places=11)
        self.assertAlmostEqual(max(peak), reference[0, 2], places=10)
        self.assertGreater(gain, 0.)
