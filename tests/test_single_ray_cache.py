"""State isolation and physical vetoes for the single-ray preview."""
import unittest

import numpy as np

from temsim.single_ray_cache import SingleRayCache, _bore_margin, _receiver_gap


def launch(x, **kw):
    fields = dict(x_nm=x, y_nm=0., energy_ev=.3, polar_deg=.01, azimuth_deg=0.)
    return {**fields, **kw}


def trace(x, **kw):
    # Identical physical planes but different intermediate gun knots.
    z = np.array([0., .1+x, .9, 1., 2.])
    xyz = np.column_stack((x*1.e-6*(1.-z), z*x*.01, z))
    meta = dict(landmarks=[["OL / specimen", 1.]], sample="vacuum", sample_reached=True,
                specimen_z_mm=1., component="bf", detector="bf", outcome="detected",
                emission=launch(x), final_energy_ev=300000.3, initial_energy_ev=.3,
                clearance_mm=.05, receiver_margins_mm=[[2., .05]], request_sha256="source")
    return xyz, {**meta, **kw}


def prepared(**middle):
    cache = SingleRayCache()
    for x in (.11, .12, .13):
        cache.put("nano", launch(x), *trace(x, **(middle if x == .12 else {})))
    return cache


class SingleRayCacheTests(unittest.TestCase):
    def test_paths_and_metadata_are_owned_and_lru_is_by_access(self):
        cache = SingleRayCache(max_entries=2)
        a, info = trace(.11)
        cache.put("nano", launch(.11), a, info)
        cache.put("nano", launch(.12), *trace(.12))
        a[:] = 0
        info["landmarks"][0][0] = "changed"
        path, saved = cache.get("nano", launch(.11))
        self.assertEqual(saved["cache_kind"], "exact")
        self.assertEqual(saved["landmarks"][0][0], "OL / specimen")
        np.testing.assert_array_equal(path, trace(.11)[0])
        path[:] = 42
        saved["landmarks"].clear()
        cache.put("nano", launch(.13), *trace(.13))
        self.assertIsNone(cache.get("nano", launch(.12)))
        np.testing.assert_array_equal(cache.get("nano", launch(.11))[0], trace(.11)[0])
        self.assertEqual(cache.get("nano", launch(.11))[1]["landmarks"], trace(.11)[1]["landmarks"])
        cache.clear()
        self.assertIsNone(cache.get("nano", launch(.11)))

    def test_budget_and_integrity(self):
        cache = SingleRayCache(max_bytes=trace(.11)[0].nbytes)
        cache.put("nano", launch(.11), *trace(.11))
        cache.put("nano", launch(.12), *trace(.12))
        self.assertIsNone(cache.get("nano", launch(.11)))
        with self.assertRaises(ValueError):
            cache.put("nano", launch(.1), *trace(.111))
        with self.assertRaises(ValueError):
            cache.put("nano", launch(.1), np.full((2, 3), np.nan), trace(.1)[1])

    def test_aligns_in_z_and_never_stores_an_interpolant_as_exact(self):
        cache = prepared()
        for target in (.115, .125):
            path, info = cache.get("nano", launch(target))
            self.assertEqual(info["cache_kind"], "interpolated")
            self.assertTrue(info["preview_only"])
            self.assertNotIn("request_sha256", info)
            self.assertNotIn("clearance_mm", info)
            self.assertLess(info["validation_mm"], 1.e-12)
            self.assertLess(info["validation_sample_mm"], 1.e-12)
            np.testing.assert_allclose(path[:, 1], path[:, 2]*target*.01, atol=1.e-15)
            cache.put("nano", launch(target), path, info)
            self.assertIsNone(cache.get("nano", launch(target), allow_interpolation=False))

    def test_no_extrapolation_or_mixed_controls(self):
        cache = prepared()
        self.assertIsNone(cache.get("micro", launch(.12)))
        self.assertIsNone(cache.get("nano", launch(.115, y_nm=.000001)))
        self.assertIsNone(cache.get("nano", launch(.131)))
        self.assertIsNone(cache.get("nano", launch(.109)))
        cache = SingleRayCache()
        for x in (0., .2, .4):
            cache.put("nano", launch(x), *trace(x))
        self.assertIsNone(cache.get("nano", launch(.1)))

    def test_all_five_controls_independently(self):
        for field, width in zip(launch(0.), (.02, .02, .02, .02, .1)):
            cache = SingleRayCache()
            values = launch(.11)
            for step in (0, 1, 2):
                item = {**values, field: values[field]+step*width}
                cache.put("key", item, *trace(.11, emission=item))
            request = {**values, field: values[field]+.5*width}
            self.assertEqual(cache.get("key", request)[1]["interpolation_axis"], field)

    def test_invalid_or_hazardous_stencils_always_fall_through(self):
        for veto in (dict(outcome="intercepted"), dict(detector="df"), dict(sample="carbon"),
                     dict(energy_loss_ev=10.), dict(scattering="elastic"), dict(component="df"),
                     dict(clearance_mm=None), dict(clearance_mm=.00199), dict(clearance_mm=np.nan),
                     dict(sample_reached=False), dict(field_sha256="new"), dict(landmarks=[])):
            with self.subTest(veto=veto):
                cache = prepared(**veto)
                self.assertIsNone(cache.get("nano", launch(.115)))
                self.assertEqual(cache.get("nano", launch(.12))[1]["cache_kind"], "exact")

    def test_receiver_crossing_guard_and_known_intermediate_loss(self):
        cache = prepared()
        for x in (.11, .12, .13):
            path, info = trace(x, receiver_margins_mm=[[2., .02]])
            path[-1, 0] = (x-.12)*10.
            cache.put("nano", launch(x), path, info)
        self.assertIsNone(cache.get("nano", launch(.115)))
        cache = prepared()
        cache.put("nano", launch(.119), *trace(.119, outcome="intercepted"))
        self.assertIsNone(cache.get("nano", launch(.115)))

    def test_midpoint_error_checked_at_specimen_and_along_path(self):
        for row, error in ((-1, .001), (-2, .000001)):
            cache = prepared()
            path, info = trace(.12)
            path[row, 0] += error
            cache.put("nano", launch(.12), path, info)
            self.assertIsNone(cache.get("nano", launch(.115)))

    def test_slab_and_detector_margins(self):
        ray = np.array([[.1, 0., 0.], [.2, 0., 1.], [.19, 0., 2.]])
        self.assertAlmostEqual(_bore_margin(ray, .1, .5, .16), .01)
        self.assertAlmostEqual(_bore_margin(ray, .5, 1.5, .2, (.001, 0.)), .001)
        self.assertAlmostEqual(_receiver_gap(np.array([.11, 0.]), "annulus", .1, .25), .01)
        self.assertAlmostEqual(_receiver_gap(np.array([.19, .19]), "square", 0., .2), .01)


if __name__ == "__main__":
    unittest.main()
