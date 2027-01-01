"""Verify the actual-stage copper executor against the retained winding law."""

import os
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from temsim.physics.compiled_copper_instrument import njit


@skipUnless(njit, "Numba not installed")
class CopperTransportTests(TestCase):
    def test_full_harmonic_grid_and_time_dependence(self):
        from temsim.physics.single_coil_grid import _accumulate, _convert, _factors, dynamic_field
        from temsim.physics.single_coil_harmonics import _evaluate, _expand

        rng = np.random.default_rng(432)
        nodes = rng.uniform(-.002, .002, (512, 3))+[.016, .0, .5]
        sums = np.array([[_expand(nodes, rng.normal(0., 1.e-6, nodes.shape), .5, .014)]
                         for _ in range(2)])
        indices, factors = _factors()
        drive = np.array([.005, .009])
        derivative = np.array([1.2, -.8])
        scales = np.array([.014])
        coeff = _convert(sums, scales, drive, derivative, indices, factors)
        q = np.array([.49965, .5, .5003])
        out = np.zeros((len(q), len(indices), 9))
        bound = np.ones(len(q))
        _accumulate(q, np.zeros(len(q), dtype=np.int64), np.array([.5]), scales,
                    coeff, indices, bound, out)
        for j, z in enumerate(q):
            for x, y in ((0., 0.), (.00064, -.00051), (.00004, .00007)):
                self.assertLess(x*x+y*y, bound[j])
                values = np.array([_evaluate(np.array([x, y, z]), .5, .014, a[0]) for a in sums])
                for t in (0., .00071, .013):
                    b = (drive+t*derivative) @ values[:, 3:]
                    a_dot = derivative @ values[:, :3]
                    np.testing.assert_allclose(dynamic_field(x, y, t, out[j]),
                                               np.r_[b, a_dot], rtol=1.e-12, atol=5.e-18)

    def test_one_sided_stage_grid(self):
        from temsim.physics.single_coil_transport import _planes

        z = np.array([450., 450.05, np.nextafter(450.05, np.inf), 450.1])
        reference = []
        for left, right in zip(z[:-1]*.001, z[1:]*.001):
            for q in (left, left+(right-left)/2, right):
                reference.append(np.nextafter(q, right if q == left else left)
                                 if q in (left, right) else q)
        np.testing.assert_array_equal(_planes(z), reference)

    def test_idle_pack_guard_is_local_and_keeps_tighter_limits(self):
        from temsim.physics.single_coil_transport import _guard_unpowered

        idle = [SimpleNamespace(native_support_mm=(600., 610.), radial_support_m=.0031),
                SimpleNamespace(native_support_mm=(605., 615.), radial_support_m=.005)]
        planes = np.array([599., 600., 604., 607., 610., 612., 615., 616.])*.001
        bounds = np.full(len(planes), .01**2)
        bounds[2] = .002**2
        _guard_unpowered(planes, bounds, idle)
        # Pack faces and overlapping windings retain a conservative guard.
        np.testing.assert_array_equal(bounds[[0, 2, 7]], [.01**2, .002**2, .01**2])
        for ids, bore in (([1, 3, 4], .0031), ([5, 6], .005)):
            self.assertTrue(np.all(bounds[ids] < bore**2))
            self.assertTrue(np.all(bounds[ids] > (bore-1.e-9)**2))

    @classmethod
    def _column(cls, *, stationary=False):
        from temsim.column.state_layout import apply_physical_layout_to_state
        from temsim.editable_optics import select_optics_mode
        from temsim.optics.column import default_state
        from temsim.physics.unified_field_particle import build_unified_plan

        s = default_state()
        select_optics_mode(s, "coil")
        s.ac_deflector.scan_enabled = s.descan_deflector.scan_enabled = not stationary
        apply_physical_layout_to_state(s)
        s.step_mm = .05
        plan = build_unified_plan(s, 764.5, 765.5, checkpoint_z_mm=(764.75, 765., 765.25))
        return s, plan

    @staticmethod
    def _run(s, plan, x):
        from temsim.physics.unified_field_particle import execute_unified_plan
        values = np.atleast_1d(x)
        zero = np.zeros(len(values))
        energy = []
        rows = execute_unified_plan(s, plan, values, zero, zero, zero,
                                    initial_time_s=np.full(len(values), 2.e-9),
                                    return_flight_times=True, energy_output=energy)
        return (*rows[1:-1], energy[0]), rows[-1].unified_state

    def test_stationary_unified_reference_and_wide_incident_rays(self):
        from temsim.physics import single_coil_transport

        state, plan = self._column(stationary=True)
        # The outer rays exceed the former global 0.775 mm limit but are
        # already far from that idle deflector and must hit the C2 foil.
        values = np.array([2.e-6, 1.2e-3, -1.2e-3])
        advance = single_coil_transport.advance
        backends = []

        def capture(*args, **kwargs):
            backends.append(advance(*args, **kwargs))
            return backends[-1]

        with patch.dict(os.environ, {"TEMSIM_COIL_BATCH_CUDA": "0"}):
            with patch.object(single_coil_transport, "advance", capture):
                actual, result = self._run(state, plan, values)
            self.assertEqual(backends, ["CPU"])
            with patch.object(single_coil_transport, "advance", return_value=False):
                reference, original = self._run(state, plan, values)
        np.testing.assert_array_equal(result.active[-1], [True, False, False])
        np.testing.assert_allclose(result.blocked_z_mm[1:], 764.9, rtol=0., atol=1.e-9)
        np.testing.assert_array_equal(result.induction_work_ev, 0.)
        for a, b in zip(actual, reference, strict=True):
            np.testing.assert_allclose(a, b, rtol=2.e-11, atol=1.e-17)
        np.testing.assert_array_equal(result.active, original.active)
        self.assertEqual(result.blocked_key, original.blocked_key)

    def test_scalar_and_group_contacts_and_retained_coordinates(self):
        from temsim.physics import single_coil_transport
        s, plan = self._column()
        with patch.dict(os.environ, {"TEMSIM_COIL_BATCH_CUDA": "0"}):
            values = np.resize([2.e-6, 70.e-6], 16)
            actual, result = self._run(s, plan, values)
            self.assertTrue(result.active[-1, 0])
            self.assertFalse(result.active[-1, 1])
            self.assertAlmostEqual(result.blocked_z_mm[1], 764.9)  # Upstream face of the C2 foil.
            with patch.object(single_coil_transport, "advance", return_value=False):
                for i, value in enumerate(values[:2]):
                    reference, original = self._run(s, plan, value)
                    for full, one in zip(actual, reference, strict=True):
                        np.testing.assert_allclose(full[:, i], one[:, 0], rtol=2.e-11, atol=1.e-17)
                    np.testing.assert_array_equal(result.active[:, i], original.active[:, 0])
                    self.assertEqual(result.blocked_key[i], original.blocked_key[0])

    @skipUnless(os.environ.get("TEMSIM_COIL_BATCH_CUDA") == "required",
                "Enable the optional CUDA copper batch check explicitly")
    def test_gpu_reproduces_particle_clocks_stops_and_checkpoints(self):
        for stationary in (False, True):
            with self.subTest(stationary=stationary):
                self._check_gpu(stationary)

    def _check_gpu(self, stationary):
        from temsim.physics.single_coil_cuda import gpu_statistics

        s, plan = self._column(stationary=stationary)
        values = np.resize([1.e-6, -1.e-5, 70.e-6, -60.e-6, 1.2e-3], 131)
        with patch.dict(os.environ, {"TEMSIM_COIL_BATCH_CUDA": "0"}):
            reference, original = self._run(s, plan, values)
        before = gpu_statistics()
        actual, result = self._run(s, plan, values)
        self.assertEqual(gpu_statistics()["rays"]-before["rays"], len(values))
        for a, b in zip(actual, reference, strict=True):
            np.testing.assert_allclose(a, b, rtol=2.e-13, atol=1.e-18)
        np.testing.assert_array_equal(result.active, original.active)
        np.testing.assert_allclose(result.induction_work_ev, original.induction_work_ev,
                                   rtol=2.e-13, atol=1.e-18)
        np.testing.assert_array_equal(result.blocked_z_mm, original.blocked_z_mm)
        self.assertEqual(result.blocked_key, original.blocked_key)
