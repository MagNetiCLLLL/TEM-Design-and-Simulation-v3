"""Dose, integer address records and independent camera recounts."""

import copy
import io
import json
import unittest

import numpy as np
from scipy.constants import elementary_charge

from temsim.fem.camera_counts import audit_camera, count_camera


class CameraCountTests(unittest.TestCase):
    def simulate(self, p, **overrides):
        args = dict(current_pa=44.725, exposure_ms=3.5, seed=126, unresolved=.02, blocked=.08, missed=.1)
        return count_camera(p, **(args | overrides))

    def test_absolute_dose_precedes_losses_and_pixel_assignment(self):
        p = np.array([[0., .12], [0., .68]])
        image, events, stats = self.simulate(p)
        mean = 44.725 * 3.5 * 1.e-15 / elementary_charge
        rng = np.random.default_rng(126)
        incident = int(rng.poisson(mean))
        losses = rng.multinomial(incident, [.02, .08, .1, .8])
        expected = rng.multinomial(losses[-1], [0., .15, 0., .85]).reshape(2, 2)
        self.assertAlmostEqual(stats["expected"]["incident"], mean)
        self.assertAlmostEqual(stats["expected"]["detected"], mean*.8)
        self.assertEqual(stats["counts"]["incident"], incident)
        np.testing.assert_array_equal(events["losses"], losses[:3])
        np.testing.assert_array_equal(events["pixel_id"], [1, 3])
        np.testing.assert_array_equal(events["multiplicity"], expected[:, 1])
        np.testing.assert_array_equal(image, expected)
        self.assertEqual(stats["counts"]["detected"], image.sum())
        self.assertEqual(image.sum() + events["losses"].sum(), incident)
        self.assertEqual(audit_camera(image, events, stats)["occupied_pixels"], 2)

    def test_same_incident_draw_can_all_miss_or_be_blocked(self):
        p = np.zeros((4, 4))
        open_beam = self.simulate(p + 1./16., unresolved=0., blocked=0., missed=0.)
        for key in ("unresolved", "blocked", "missed"):
            args = dict(unresolved=0., blocked=0., missed=0.)
            args[key] = 1.
            image, events, stats = self.simulate(p, **args)
            self.assertEqual(stats["counts"][key], open_beam[0].sum())
            self.assertFalse(image.any())
            self.assertEqual(events["pixel_id"].size, 0)
            self.assertEqual(audit_camera(image, events, stats)["counts"]["detected"], 0)

    def test_large_dose_on_one_address_stays_sparse_without_residual_edge_hits(self):
        p = np.zeros((64, 64))
        p[8, 9] = 1.
        image, events, stats = self.simulate(p, unresolved=0., blocked=0., missed=0., exposure_ms=10000.)
        self.assertGreater(image[8, 9], 2**31)
        self.assertEqual(stats["counts"]["incident"], image[8, 9])
        np.testing.assert_array_equal(events["pixel_id"], [8*64 + 9])
        self.assertEqual(audit_camera(image, events, stats)["occupied_pixels"], 1)

    def test_seed_replay_and_npz_round_trip_preserve_all_landings(self):
        p = np.arange(25.).reshape(5, 5)[:, ::-1] * (.8 / 300.)
        saved = p.copy()
        image, events, stats = self.simulate(p)
        np.testing.assert_array_equal(p, saved)
        np.testing.assert_array_equal(self.simulate(p)[0], image)
        self.assertFalse(np.array_equal(self.simulate(p, seed=913)[0], image))
        with io.BytesIO() as buffer:
            np.savez_compressed(buffer, **events)
            buffer.seek(0)
            with np.load(buffer, allow_pickle=False) as records:
                result = audit_camera(image, records, json.loads(json.dumps(stats, allow_nan=False)))
        self.assertEqual(result, dict(status="PASS", pixels=25, occupied_pixels=24, counts=stats["counts"]))

    def test_invalid_source_or_probability_budget_fails_closed(self):
        p = np.full((2, 2), .2)
        for bad in (np.array([]), np.empty((0, 0)), np.ones((1, 2))*.4, p*1.1, p*.99,
                    p*np.nan, p*np.inf, p.astype(complex), [[-.01, .01], [.4, .4]]):
            with self.assertRaises(ValueError):
                self.simulate(bad)
        for invalid in (dict(seed=-1), dict(seed=1.5), dict(exposure_ms=0.), dict(current_pa=-1.),
                        dict(exposure_ms=np.inf), dict(current_pa=1.e35), dict(unresolved=float("nan")),
                        dict(missed=-.1, blocked=.28)):
            with self.assertRaises(ValueError):
                self.simulate(p, **invalid)

    def test_recount_detects_swaps_even_if_the_frame_total_is_unchanged(self):
        image, events, stats = self.simulate(np.array([[.1, .7], [0., 0.]]))
        for bad in (image[::-1], image[:, ::-1], -image, image.astype(float),
                    image.astype(np.uint64) + np.uint64(2**63)):
            with self.assertRaises(ValueError):
                audit_camera(bad, events, stats)
        for changes in (dict(pixel_id=[1, 0]), dict(pixel_id=[1, 1]), dict(pixel_id=[1, 4]),
                        dict(pixel_id=[-1, 0]), dict(pixel_id=[0., 1.]), dict(multiplicity=[1]),
                        dict(multiplicity=[0, 1]), dict(multiplicity=events["multiplicity"][::-1]),
                        dict(multiplicity=np.full(2, 2**62, dtype=np.int64)),
                        dict(losses=[1, 1, 1]), dict(losses=[0, 0]), dict(losses=[0., 0., 0.])):
            with self.assertRaises(ValueError):
                audit_camera(image, events | changes, stats)

    def test_recount_refuses_inconsistent_receipts(self):
        image, events, stats = self.simulate(np.ones((2, 2))*.2)
        for change in (dict(shape=[1, 4]), dict(current_pa=3.), dict(seed=True), dict(schema="foreign")):
            with self.assertRaises(ValueError):
                audit_camera(image, events, stats | change)
        for key in ("counts", "expected", "probability"):
            altered = copy.deepcopy(stats)
            altered[key]["blocked"] += 1
            with self.assertRaises(ValueError):
                audit_camera(image, events, altered)
            del altered[key]
            with self.assertRaises(ValueError):
                audit_camera(image, events, altered)
