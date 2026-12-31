"""Physical prefix reuse and supersession on the actual projector integrator."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.projector_transport import ProjectorTransport
from tests.fem.test_projector_transport import uniform_field
from tools.nanoprobe_total_field.live_projector import DisplayRelay, segment


class LiveProjectorTests(unittest.TestCase):
    def setUp(self):
        g = ProjectorGeometry(0., "flu_screen", 8., 0., 3., None, ((0., 8., 2., "bore"),), ())
        self.tracer = t = ProjectorTransport(uniform_field(g, .03), g, {"OL": 1.}, subdivide=4)
        t.hexes = np.zeros((2*len(t.z)-1, 11))
        self.states = np.random.default_rng(125).normal(size=(16, 4))*.003
        self.energy = np.linspace(299999., 300001., 16)
        ref = t.trace(self.states, self.energy)
        start = self.states.copy()
        start[:, :2] /= 1000.
        self.initial = start, self.energy, None
        self.paths = dict(hit=ref.hit, xy_mm=ref.xy_mm)
        self.relay = DisplayRelay(t, self.initial, self.paths)
        self.assertTrue(self.relay.cuts)

    def test_reuse_only_before_the_earliest_changed_half_step(self):
        t = self.tracer
        i = 2*t.obs[self.relay.cuts[5][0]]
        t.coeff[i:, :, 3] *= 1.3
        terms = [[], [("DL", 1., [(slice(i, None), None)])], []]
        full = t.trace(self.states, self.energy)
        with patch("tools.nanoprobe_total_field.live_projector.segment", wraps=segment) as trace:
            xy, hit = self.relay.trace(self.states, self.energy, terms, True, None)
            self.assertEqual(trace.call_args.args[3], self.relay.cuts[4][0])
            self.assertEqual(xy.tobytes(), full.xy_mm.tobytes())
            np.testing.assert_array_equal(hit, full.hit)
            states = self.states*1.2
            xy, _ = self.relay.trace(states, self.energy, terms, False, lambda: False)
            self.assertEqual(trace.call_args_list[1].args[3], 0)
            self.assertEqual(xy.tobytes(), t.trace(states, self.energy).xy_mm.tobytes())

    def test_direct_check_verifies_both_fields_through_boundary(self):
        t = self.tracer
        cut = self.relay.cuts[5][0]
        node = 2*t.obs[cut]
        direct = t, t.coeff.copy(), t.hexes.copy()
        terms = [[], [("DL", 1., [(slice(node+1, None), None)])], []]
        t.coeff[node+1:, :, 3] *= 1.3
        with patch("tools.nanoprobe_total_field.live_projector.segment", wraps=segment) as trace:
            for changed in (None, "coeff", "hexes"):
                with self.subTest(changed=changed):
                    t.coeff[node] = direct[1][node]
                    t.hexes[node] = direct[2][node]
                    if changed == "coeff":
                        t.coeff[node, 0, 3] += .01
                    elif changed == "hexes":
                        t.hexes[node, -1] = -.0
                    xy, hit = self.relay.trace(self.states, self.energy, terms, True, None, direct=direct)
                    self.assertEqual(trace.call_args.args[3], cut if changed is None else 0)
                    full = t.trace(self.states, self.energy)
                    self.assertEqual(xy.tobytes(), full.xy_mm.tobytes())
                    np.testing.assert_array_equal(hit, full.hit)

    def test_cancel_or_clip_before_midpoint(self):
        with self.assertRaises(InterruptedError):
            self.relay.trace(self.states, self.energy, [[], [], []], False, lambda: True)
        self.tracer.radii[15] = .002
        full = self.tracer.trace(self.states, self.energy)
        xy, hit = self.relay.trace(self.states, self.energy, [[], [], []], False, lambda: False)
        self.assertFalse(hit.all())
        np.testing.assert_array_equal(hit, full.hit)
        np.testing.assert_array_equal(xy, full.xy_mm)

    def test_invalid_reference_disables_reuse(self):
        self.paths["xy_mm"][1, 1, 1] = 70.
        self.assertFalse(DisplayRelay(self.tracer, self.initial, self.paths).cuts)
