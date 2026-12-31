"""Proof that open-beam suffix transport preserves all states and weighted moments."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import projector_prefix as prefix
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_crossovers import trace_with_crossovers
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_session import local_basis
from temsim.fem.projector_transport import ProjectorTransport
from tests.fem.test_projector_transport import uniform_field


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(local_basis(self.folder))
        self.enterContext(patch("temsim.calculation_manifest.solver_source_identity", return_value="fixed"))
        g = projector_geometry(load_profile(default_fem_profile()), "haadf")
        g = replace(g, sample_z_mm=0., detector_z_mm=8., inner_mm=0.,
                    stops=((0., 8., 4., "bore"),))
        self.tracer = t = ProjectorTransport(uniform_field(g, .42), g, {"OL": 1.})
        t.hexes = np.zeros((2*len(t.z)-1, 11))
        # Dense native spacing lets synthetic windows place cuts at 3 and 5 mm.
        x, r, b = t.field_samples
        t.field_samples = np.linspace(0., 8., 8001), r, np.repeat(b[:1], 8001, axis=0)
        self.windows = {"P1": [3.6, 4.2], "P2": [5.6, 6.2]}
        self.ids = np.arange(205)
        self.states = np.random.default_rng(775).normal(size=(len(self.ids), 4))*.004
        self.energy = np.linspace(299999., 300001., len(self.ids))
        self.weights = np.linspace(1.e-12, 1.e-6, len(self.ids))

    def solve(self, reuse):
        return trace_with_crossovers(self.tracer, self.states, self.energy, self.weights,
                                     {"energy_ev": 300000.}, keep=64, batch=103,
                                     ids=self.ids, windows=self.windows if reuse else None)

    def compare(self):
        direct, reference = self.solve(False)
        with patch.object(prefix, "segment", wraps=prefix.segment) as segment:
            resumed, measured = self.solve(True)
        self.assertEqual(reference, measured)
        for name in ("xy_mm", "final_mm", "hit", "stop_index", "stop_z_mm"):
            self.assertEqual(getattr(direct, name).tobytes(), getattr(resumed, name).tobytes(), name)
        return segment.call_args_list[0].args[3]

    def test_initial_flux_falls_back_when_the_host_order_differs(self):
        from temsim.fem.live_relay import initial_flux, _store_flux
        from temsim.fem.projector_transport import _flux_coefficients

        r = np.linspace(0., 20., 41)
        samples = np.random.default_rng(994).normal(size=(1071, len(r)))
        expected = _flux_coefficients(r, samples)
        got, _ = initial_flux(r, samples)
        self.assertEqual(got.tobytes(), expected.tobytes())

        def altered(coeff, *args):
            _store_flux(coeff, *args)
            coeff[0, 0, 0] += 1.

        with patch("temsim.fem.live_relay._store_flux", altered):
            got, fast = initial_flux(r, samples)
        self.assertFalse(fast)
        self.assertEqual(got.tobytes(), expected.tobytes())

    def test_live_grid_reuses_one_axial_spline_and_matches_full_coefficients(self):
        from temsim.fem.live_relay import LiveRelay

        g = self.tracer.geometry
        field = uniform_field(g, .05)
        amps = {"OL": 1.}
        tracer = ProjectorTransport(field, g, amps, live_grid=True)
        reference = ProjectorTransport(field, g, amps)
        tracer.linear_basis = field, 1
        tracer.hexes = np.zeros((2*len(tracer.z)-1, 11))
        with patch("temsim.fem.live_relay.CubicSpline", side_effect=AssertionError):
            live = LiveRelay(tracer, amps)
        self.assertFalse(hasattr(tracer, "_live_grid"))
        self.assertEqual(live.tracer.coeff.tobytes(), reference.coeff.tobytes())

    def test_live_relay_uses_the_same_spline_and_resumes_only_identical_steps(self):
        from temsim.fem.live_relay import LiveRelay

        g = self.tracer.geometry
        field = uniform_field(g, .05)
        z = np.linspace(0., 8., 4001)
        b = np.column_stack((np.full(len(z), .05), abs(z-3.5) < .1, abs(z-6.6) < .11))
        radial = b[:, None, :]*(1.+.002*field.radii_mm[None, :, None]**2)
        windows = {name: [x, x+.2] for name, x in zip(("DL", "IL", "P1", "P2"), (2., 3., 4.5, 6.3))}
        field = replace(field, z_mm=z, names=("OL", "P1", "P2"), bz_t_per_a=b, bz_t_per_a_r=radial,
                        meta={"windows_mm": windows})

        def build(amps):
            t = ProjectorTransport(field, g, amps)
            t.hexes = np.zeros((2*len(t.z)-1, 11))
            t.linear_basis = field, 1
            return t

        amps = {"OL": 1., "P1": .02, "P2": .03}
        live = LiveRelay(build(amps), amps)
        for i, edits in enumerate(({}, {"P2": .035}, {"P2": .028}, {"P1": .031}, {})):
            setting = amps | edits
            direct = build(setting)
            states = self.states[:64].copy()
            if i == 4:
                states[2, 1] += .005
            energy = self.energy[:64]
            with patch("temsim.fem.live_relay.segment", wraps=prefix.segment) as segment:
                zz, xy, hit = live.trace(states, energy, setting)
            self.assertEqual(segment.call_args_list[0].args[3] > 0, i in (1, 2, 3))
            expected = direct.trace(states, energy, keep=len(states))
            self.assertEqual(live.tracer.coeff.tobytes(), direct.coeff.tobytes())
            for x, y in zip((zz, xy, hit), (expected.z_mm, expected.xy_mm, expected.hit)):
                self.assertEqual(x.tobytes(), y.tobytes())
        # A release can supersede either a field rebuild or a transport.
        # No partial frame or checkpoint may be reused for the next edit.
        for checks in ((True,), (False, True)):
            with self.assertRaises(InterruptedError):
                live.trace(states, energy, amps | {"P1": .034}, iter(checks).__next__)
            _, xy, hit = live.trace(states, energy, amps)
            expected = build(amps).trace(states, energy, keep=len(states))
            self.assertEqual(xy.tobytes(), expected.xy_mm.tobytes())
            self.assertEqual(hit.tobytes(), expected.hit.tobytes())
        with self.assertRaises(ValueError):
            live.update(amps | {"OL": 1.001})

    def test_late_edit_and_loss_recovery(self):
        self.assertEqual(self.compare(), 0)
        self.tracer.coeff[-25:, 0, 3] += .005
        self.assertGreater(self.compare(), 0)
        self.tracer.geometry = replace(self.tracer.geometry, outer_mm=.02)
        with patch.object(self.tracer, "trace", wraps=self.tracer.trace) as trace:
            self.compare()
            self.assertGreater(trace.call_count, 2)

    def test_source_grid_field_and_file_changes_force_fresh_transport(self):
        self.compare()
        self.ids[0] = -1
        self.assertEqual(self.compare(), 0)
        self.weights[2] += 1.e-17
        self.assertEqual(self.compare(), 0)
        self.tracer.radii[1] -= .001
        self.assertEqual(self.compare(), 0)
        self.tracer.hexes[1, 7] = 1.e-12
        self.assertEqual(self.compare(), 0)
        for file in self.folder.glob("states-*.npz"):
            file.write_bytes(b"damaged")
        self.assertEqual(self.compare(), 0)
