import unittest

import numpy as np

from temsim.physics.uniform_accelerator import (accelerator_mode, apply_uniform_accelerator,
                                                hold_accelerator_at_anode, uniform_potential, uniform_window)


def request():
    return dict(high_tension_v=300e3, grounded_liner=[dict(start_m=0.37)],
                rings=[dict(key="exit_anode", role="exit_anode", stop_m=0.0365, potential_rise_v=4e3),
                       dict(key="outer_ring_2", role="voltage_ring", potential_rise_v=53e3),
                       dict(key="magnetic_sleeve_2", role="divider_tube", potential_rise_v=53e3),
                       dict(key="electrostatic_lens", potential_rise_v=800.0)])


class UniformAcceleratorTest(unittest.TestCase):
    def test_window_spans_anode_face_to_grounded_outlet(self):
        w = uniform_window(request())
        self.assertEqual((w["start_m"], w["stop_m"], w["start_potential_v"], w["stop_potential_v"]),
                         (0.0365, 0.37, 4e3, 300e3))
        self.assertAlmostEqual(w["gradient_v_per_m"], 296e3 / 0.3335)

    def test_accelerator_electrodes_are_held_at_the_anode(self):
        q = request()
        self.assertEqual(hold_accelerator_at_anode(q), ["outer_ring_2", "magnetic_sleeve_2"])
        self.assertEqual([r["potential_rise_v"] for r in q["rings"]], [4e3, 4e3, 4e3, 800.0])

    def test_downstream_potential_is_radius_independent_and_linear(self):
        w = uniform_window(request())
        z = np.array([0.0, 0.02, 0.0365, 0.2, 0.37, 0.45])
        fem = np.random.default_rng(1).normal(size=(4, len(z)))
        out = apply_uniform_accelerator(z, fem, w)
        np.testing.assert_array_equal(out[:, :2], fem[:, :2])
        np.testing.assert_allclose(out[:, 2:], np.broadcast_to(uniform_potential(z[2:], w), (4, 4)))
        self.assertAlmostEqual(out[0, 2], 4e3)
        self.assertAlmostEqual(out[0, 4], 300e3)
        self.assertAlmostEqual(out[0, 5], 300e3)

    def test_unknown_mode_is_rejected(self):
        self.assertEqual(accelerator_mode({}), "fem")
        self.assertEqual(accelerator_mode({"accelerator_field": "uniform"}), "uniform")
        with self.assertRaises(ValueError):
            accelerator_mode({"accelerator_field": "smooth"})


if __name__ == "__main__":
    unittest.main()
