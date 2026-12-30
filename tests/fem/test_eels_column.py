"""Physical handoff, loss energy accounting and label-free identity checks."""

from __future__ import annotations

from unittest import TestCase

import numpy as np

from temsim.fem import eels_relay as relay, eels_silicon as si
from temsim.fem.ray_paths import FEMRayPaths
from tools.nanoprobe_total_field.eels_column import _join, validate


class EELSSiliconTests(TestCase):
    def test_material_anchor(self):
        material, low, core = si.loss_lengths(200000.0)
        self.assertAlmostEqual(low, 168.0)
        self.assertAlmostEqual(1.0 / (1.0 / low + 1.0 / core), 145.0)
        self.assertEqual(material.plasmon_energy_ev, 16.7)

    def test_empty_and_finite_silicon(self):
        n = 60000
        energy = np.full(n, 300000.0)
        state = np.zeros((n, 2))
        for t in (0.0, 10.0):
            a, stats = si.inelastic(energy, state, t, np.random.default_rng(17))
            self.assertEqual(stats["zero"] + stats["lost_energy"], n)
            empty = (a["plasmon"] + a["ionisation"]) == 0
            self.assertTrue(np.array_equal(a["loss_ev"] == 0.0, empty))
            self.assertTrue(np.all(a["kick"][empty] == 0.0))
            self.assertTrue(np.all(a["loss_ev"][a["ionisation"] > 0] >= 99.2))
            mu = t * (1.0 / stats["plasmon_mfp_nm"] + 1.0 / stats["ionisation_mfp_nm"])
            self.assertAlmostEqual(empty.mean(), np.exp(-mu), delta=0.003)
            if not t:
                self.assertTrue(empty.all())
            else:
                single = (a["plasmon"] == 1) & (a["ionisation"] == 0)
                hist, edges = np.histogram(a["loss_ev"][single], np.arange(10.0, 25.0, 0.5))
                self.assertAlmostEqual(edges[np.argmax(hist)] + 0.25, 16.7, delta=0.9)
                self.assertGreater(stats["plural_plasmon"], 0)

    def test_bragg_sampling_and_seed(self):
        angles, offsets, cdf, info = si.elastic_orders(300000.0, bins=5)
        self.assertEqual(info["normal"], "[110]")
        self.assertAlmostEqual(info["thickness_nm"], 10.0, delta=0.05)
        self.assertTrue(np.all(np.diff(cdf, axis=1) >= -1.0e-12))
        self.assertTrue(np.all(cdf[:, -1] == 1.0))
        self.assertTrue(np.all(offsets[0] == 0.0))
        self.assertGreater(cdf[0, 0], cdf[len(angles) ** 2 // 2, 0])
        self.assertLess(info["max_flux_error"], 1.0e-5)
        end = np.zeros((400, 4))
        e = np.full(len(end), 300000.0)
        state, events, model = si.scatter(end, e)
        repeat = si.scatter(end, e)
        np.testing.assert_array_equal(state, repeat[0])
        np.testing.assert_array_equal(events["loss_ev"], repeat[1]["loss_ev"])
        self.assertGreater(model["diffracted"], 0)
        self.assertGreater(model["lost_energy"], 0)
        self.assertTrue(np.all(end == 0.0))


class EELSRelayTests(TestCase):
    def test_outlet_and_direction_cosines(self):
        length, radius = relay.branch()
        self.assertEqual((length, radius), (39.25, 10.0))
        end = np.array([[0.0, 1.0, 0.3, -0.4]])
        x = relay._drift(end, length)
        np.testing.assert_allclose(x[:, 2:], end[:, 2:] / np.sqrt(0.75))
        np.testing.assert_allclose(x[:, :2], end[:, :2] + length * x[:, 2:])
        with self.assertRaises(ValueError):
            relay._drift(np.array([[0.0, 1.0, 0.6, 0.8]]), length)

    def test_id_order_and_reversal(self):
        paths = FEMRayPaths(np.array([0.0, 1.0]), np.zeros((2, 2, 2)), np.array([1, 6]), np.array([0, 3]))
        joined = _join(
            paths,
            [0],
            np.array([6]),
            np.array([-1]),
            np.array([1.0, 2.0]),
            np.array([[[0.0, 0.0], [3.0, 4.0]]]),
        )
        self.assertEqual(joined["groups"].tolist(), [0, 4])
        with self.assertRaises(ValueError):
            _join(
                paths,
                [0],
                np.array([5]),
                np.array([-1]),
                np.array([1.0, 2.0]),
                np.array([[[0.0, 0.0], [3.0, 4.0]]]),
            )
        d = dict(
            entrance=np.array([[-3.0, 4.0, 0.0, 0.0]]),
            source_ids=np.array([6]),
            incident_ev=np.array([300000.0]),
            energy_ev=np.array([299983.0]),
            current_uA=np.array([0.001]),
            loss_ev=np.array([17.0]),
            specimen_ids=np.array([6]),
            specimen_current_uA=np.array([0.001]),
            specimen_loss_ev=np.array([17.0]),
            specimen_incident_ev=np.array([300000.0]),
            projector_stop=np.array([-1]),
            **joined,
        )
        r = dict(sample=1, passed_projector=1, blocked={}, passed_projector_pA=1000.0)
        validate(r, d)
        for wrong in (
            dict(entrance=-d["entrance"]),
            dict(loss_ev=np.array([0.0])),
            dict(source_ids=np.array([7])),
            dict(energy_ev=np.array([300000.0])),
        ):
            with self.assertRaises(ValueError):
                validate(r, dict(d, **wrong))
