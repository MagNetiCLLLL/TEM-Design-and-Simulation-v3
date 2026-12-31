"""Verify the accelerated warm display against the full radial solver."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.symmetry import single_order
from temsim.physics.bore_interpolation import CYLINDER_STENCIL, column_samples, inner_coefficients
from temsim.physics.joint_fem_column import RoundFlux
from tools.nanoprobe_total_field import live_column, live_paths


class LiveColumnTests(unittest.TestCase):
    def test_source_snapshot_is_local_and_rechecks_content_before_publication(self):
        from contextvars import copy_context
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from temsim import calculation_manifest as manifest

        with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            code = Path(tmp) / "module.py"
            code.write_bytes(b"scale=1")
            with patch.object(manifest, "_solver_sources", return_value=[(code.name, code)]):
                identify = manifest.solver_source_identity
                first = identify()
                with self.assertRaisesRegex(ValueError, "Solver source changed"):
                    with manifest.solver_source_snapshot():
                        code.write_bytes(b"scale=2")
                        self.assertEqual(identify(), first)
                        self.assertEqual(pool.submit(copy_context().run, identify).result(), first)
                        self.assertNotEqual(pool.submit(identify).result(), first)
                self.assertNotEqual(identify(), first)
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    with manifest.solver_source_snapshot():
                        code.write_bytes(b"scale=1")
                        raise RuntimeError("interrupted")
                self.assertEqual(identify(), first)

    def test_live_continuation_retains_every_axial_ring_and_four_transverse_rings(self):
        z = np.linspace(.45, .55, 21)
        r = np.linspace(0., .002, 21)
        raw = np.random.default_rng(12).standard_normal((len(z), len(r), 32, 3))
        raw[:, 0] = raw[:, 0, :1]
        table = dict(polar_field_T=raw, z_m=z, radii_m=r, cylinder_stencil=CYLINDER_STENCIL)
        full, _ = live_column.polar_samples(table, z)
        live, _ = live_column.polar_samples(table, z, transverse_rings=4)
        np.testing.assert_array_equal(full[:, :4].view(np.uint64), live[:, :4].view(np.uint64))
        np.testing.assert_array_equal(full[..., 2].view(np.uint64), live[..., 2].view(np.uint64))
        np.testing.assert_array_equal(live[:, 4:, :, :2], raw[:, 4:, :, :2])
        self.assertFalse(np.array_equal(full[:, 4:, :, :2], raw[:, 4:, :, :2]))

    def test_uniform_launch_checks_every_electric_cell_without_expanding_zero_coefficients(self):
        exits = np.array([[2.e-8, -3.e-8, 0., -.001, .002, 1.234]])
        mesh = dict(electric_r=np.linspace(0., .006, 25),
                    electric_v=np.full((25, 11), 300000.),
                    electric_index=np.array([1, 1, 3, 4, 8, 8]),
                    electric_dz=np.full(6, .01), electric_fraction=np.linspace(0., 1., 6),
                    reference_factor=.37)
        # An upstream electrode outside the transported slab is immaterial.
        mesh["electric_v"][:, 0] = 0.
        initial, energy, ep, r2, factor = live_column.column_launch(mesh, exits)
        launch = live_column._magnetic_launch(mesh, exits)
        self.assertEqual(launch[2].shape[0], 1)
        self.assertEqual(len(mesh["electric_index"]), 6)
        for ref, fast in zip((initial, energy, ep, r2, factor), launch, strict=True):
            np.testing.assert_array_equal(ref, np.broadcast_to(fast, np.shape(ref)))
        # Even a single nonzero entry at the final right endpoint must
        # reach the ordinary electric check and disable magnetic-only RK.
        mesh["electric_v"][3, 9] += 1.e-8
        expected = live_column.column_launch(mesh, exits)[2]
        actual = live_column._magnetic_launch(mesh, exits)[2]
        self.assertTrue(np.any(expected))
        np.testing.assert_array_equal(actual, expected)

    def test_changed_beam_uses_full_projection_unless_a_projector_drive_changes(self):
        worker = object.__new__(live_paths.LivePaths)
        worker.ids = np.array([3, 8])
        worker.plan = {"current_A": {"C2": -1.}}
        worker.original = (np.zeros((2, 4)), np.ones(2), np.zeros((2, 2, 2)))
        worker.last = worker.plan["current_A"], worker.original
        worker.bundle = object()
        worker.column = Mock(return_value=(np.ones((2, 4)), *worker.original[1:]))
        amps = {"P2": 1.}
        worker.relay = Mock(currents=amps)
        worker.base = Mock()
        path = SimpleNamespace(z_mm=np.arange(2), xy_mm=worker.original[2], hit=np.ones(2, bool))
        worker.base.trace.return_value = path
        worker.relay.trace.return_value = path.z_mm, path.xy_mm, path.hit
        edit = {"C2": -1.01}
        packet = worker.trace(edit, amps)
        worker.base.trace.assert_called_once()
        worker.relay.trace.assert_not_called()
        self.assertEqual(worker.base.trace.call_args.kwargs, {"keep": 2, "check_turns": True})
        np.testing.assert_array_equal(packet["source_ids"], worker.ids)
        worker.trace(edit, {"P2": 1.03})
        worker.relay.trace.assert_called_once()
        worker.column.assert_called_once()
        # After the column finishes, a superseded command cannot start a
        # second projection or publish the old display packet.
        with self.assertRaises(InterruptedError):
            worker.trace({"C2": -1.02}, amps, Mock(side_effect=[False, True]))
        worker.base.trace.assert_called_once()

    def test_shared_objective_overlaps_fields_and_discards_old_checkpoints(self):
        from concurrent.futures import ThreadPoolExecutor

        worker = object.__new__(live_paths.LivePaths)
        initial = {"objective_lens/upper": -11., "objective_lens/lower": -11.}
        worker.ids = np.array([3])
        worker.plan = {"current_A": initial}
        worker.original = (np.zeros((1, 4)), np.ones(1), np.zeros((1, 2, 2)))
        worker.last = initial, worker.original
        worker.bundle = SimpleNamespace(pool=self.enterContext(ThreadPoolExecutor(1)))
        worker.column = Mock(return_value=(np.ones((1, 4)), *worker.original[1:]))
        worker.relay = Mock(currents={"OL": -11.}, parts=[object()])
        worker.base = Mock()
        worker.base.trace.return_value = SimpleNamespace(z_mm=np.arange(2), xy_mm=worker.original[2],
                                                         hit=np.ones(1, bool))
        currents = dict.fromkeys(initial, -10.95)
        amps = {"OL": -10.95}
        worker.relay.update.side_effect = lambda values, _: worker.relay.currents.update(values)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            worker.trace(currents, {"OL": -11.})
        with self.assertRaisesRegex(ValueError, "series winding"):
            worker.trace({**currents, "objective_lens/upper": -11.}, amps)
        worker.column.assert_not_called()
        worker.trace(currents, amps)
        self.assertEqual(worker.relay.parts, [])
        worker.relay.update.assert_called_once_with(amps, None)
        worker.base.trace.assert_called_once()
        worker.relay.trace.assert_not_called()

    def test_round_and_arbitrary_windings_match_reference(self):
        rng = np.random.default_rng(9128)
        a, b = rng.standard_normal((2, 37, 8, 32, 3))
        angle = np.arange(32)*(2*np.pi/32)
        direction = np.column_stack((np.cos(angle), np.sin(angle)))
        for x, y in [(-7.184928108717162, -.22), (0., .4), (.32, -1.013)]:
            merged = x*a+y*b
            for project in [False, True]:
                expected = single_order(merged, 0) if project else merged
                actual = live_column._combine(a, b, x, y, direction, project)
                np.testing.assert_array_equal(expected.view(np.uint64), actual.view(np.uint64))

    def test_warm_pair_preserves_axial_and_direct_rings_across_the_gun_boundary(self):
        rng = np.random.default_rng(502)
        z = np.linspace(.453, .69, 137)
        r = np.arange(21)*.00012
        table = dict(z_m=z, radii_m=r, cylinder_stencil=CYLINDER_STENCIL)
        angles = np.arange(32)*(2*np.pi/32)
        direction = np.column_stack((np.cos(angles), np.sin(angles)))
        field = rng.normal(size=(len(z), len(r), 32, 3))
        for rounded in (False, True):
            raw = single_order(field, 0) if rounded else field
            expected = column_samples(table, raw, transverse_rings=4)
            actual = raw.copy()
            for part in (slice(None, 68), slice(68, None)):
                live_column._continue(dict(table, z_m=z[part]), actual[part], direction)
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    def test_downstream_overlap_replays_all_windings_in_the_original_order(self):
        rng = np.random.default_rng(491)
        z = np.linspace(1.499, 1.60, 80)
        r = np.arange(9)*.0001
        angles = np.arange(32)*(2*np.pi/32)
        worker = object.__new__(live_column.LiveColumn)
        worker.z = z
        worker.direction = np.column_stack((np.cos(angles), np.sin(angles)))
        worker.pair_table = dict(radii_m=r, cylinder_stencil=CYLINDER_STENCIL)
        # Two OL packs and overlapping multipole and relay supports.
        sections = {"HP": slice(3, 54), "relay": slice(12, 58),
                    "OL/1": slice(37, 80), "OL/2": slice(37, 80)}
        worker.windows = {
            name: (s, -2.13, rng.normal(size=(len(z[s]), len(r), 32, 3))) for name, s in sections.items()
        }
        for rounded in (False, True):
            worker.round_only = rounded
            currents = {"HP": 0. if rounded else 3.7, "relay": -101.25, "OL/1": -11.9, "OL/2": -11.9}
            whole = np.zeros((len(z), len(r), 32, 3))
            for name, (s, reference, field) in worker.windows.items():
                if currents[name]:
                    whole[s] += field * (currents[name]/reference)
            if rounded:
                whole = single_order(whole, 0)
            expected = column_samples(dict(worker.pair_table, z_m=z), whole, transverse_rings=4)
            for part in (sections["relay"], sections["OL/1"]):
                block = np.empty_like(expected[part])
                worker._downstream(part, currents, block)
                np.testing.assert_array_equal(block.view(np.uint64), expected[part].view(np.uint64))

    def test_disjoint_windows_preserve_adjacent_cubics_and_isolated_flux_changes(self):
        sections = live_column._sections([slice(201, 238), slice(3, 19), slice(8, 23), slice(23, 24)])
        self.assertEqual(sections, [slice(3, 24), slice(201, 238)])
        intervals = np.repeat(np.arange(240), 10)
        delta = np.zeros((len(intervals), 4))
        previous = delta.copy()
        delta[1001, 0] = -0.
        delta[1040, 2] = 1.e-150
        spans = live_column._node_spans(intervals, sections, delta, previous)
        self.assertEqual(spans, [(20, 240), (1001, 1041), (2000, 2380)])

    def test_disjoint_field_edits_and_interruption_match_all_radial_coefficients(self):
        rng = np.random.default_rng(927)
        z = np.linspace(.45, 1.60, 602)
        mesh = dict(z=np.linspace(z[0], z[-1], 2050), radius=np.ones(2049))
        field = rng.normal(size=(len(z), 9, 32, 3))
        field[:, 0] = field[:, 0, :1]
        radii = np.arange(9)*.0001
        data = dict(polar_field_T=field, radii_m=radii, z_m=z, cylinder_stencil=CYLINDER_STENCIL)
        worker = live_column.LiveColumn(mesh, np.ones((1, 6)), np.array([0, 2049]),
                                        None, SimpleNamespace(span=slice(4, 68), units=[]), False)
        launch = np.zeros((1, 4)), np.array([300000.]), np.zeros(3), np.array([0., 1.]), 1.
        with patch.object(live_column, "column_launch", return_value=launch):
            samples = worker._start(data)
        worker._update(samples, True)
        for attempt in range(3):
            worker.sections = [slice(4, 68), slice(501, 583)]
            worker.dirty = live_column._span(worker.sections)
            for part in worker.sections:
                samples[part, 1:, :, :] *= 1.000345
            if not attempt and worker.direct:
                original = worker.inner.copy()
                with self.assertRaises(InterruptedError):
                    worker._update(samples, False, lambda: True)
                self.assertEqual(original.tobytes(), worker.inner.tobytes())
                continue
            with patch.object(worker, "_install", wraps=worker._install) as install:
                worker._update(samples, False)
                if worker.direct and worker.local.active:
                    self.assertEqual(install.call_count, 2)
            reference = inner_coefficients(worker._reference(samples))
            self.assertEqual(reference.tobytes(), worker.inner.tobytes())

    def test_local_spline_resumes_exact_tails_after_interrupted_and_boundary_edits(self):
        rng = np.random.default_rng(176)
        z = np.linspace(.45, 1.6, 4609)
        values = np.zeros((len(z), 16))
        values[1200:3100] = rng.normal(size=(1900, 16))
        spline = live_column.LiveSpline(z)
        slopes = spline.slopes(values)
        local = live_column._WindowSlopes(spline, slopes)
        if not local.active:
            self.skipTest("Host requires the general pivoted spline solver")
        for i, span in enumerate((slice(1740, 1820), slice(2000, 2015), slice(0, 2),
                                  slice(len(z)-2, len(z)), slice(345, 421), slice(4468, 4471))):
            values[span] += rng.normal(size=values[span].shape)
            updated = local.update(values, span)
            expected = live_column.LiveSpline(z).slopes(values)
            np.testing.assert_array_equal(updated.view(np.uint64), expected.view(np.uint64))
            left, stop = local.pending
            for section in (slice(0, left), slice(stop, None)):
                self.assertEqual(updated[section].tobytes(), slopes[section].tobytes())
            if i % 2:
                # Every other change was superseded before its RK tables committed.
                slopes = updated.copy()
                local.pending = None

    def test_checkpoint_uses_exact_state_and_is_invalidated_by_spline_tails(self):
        rng = np.random.default_rng(232)
        z = np.linspace(.8, .804, 106)
        mesh = dict(z=np.linspace(z[0], z[-1], 212), radius=np.full(211, .002))
        obs = np.r_[np.arange(0, 210), 211]
        worker = live_column.LiveColumn(mesh, np.ones((18, 6)), obs,
                                        None, SimpleNamespace(span=slice(78, 84), units=[]), False)
        launch = (rng.normal(size=(18, 4))*[1e-5, 1e-5, 1e-4, 1e-4],
                  np.full(18, 300000.), np.zeros(3), np.array([0., 1.]), -299792458.)
        samples = rng.normal(size=(len(z), 9, 32, 3))*.001
        samples[:, 0] = samples[:, 0, :1]
        data = dict(z_m=z, radii_m=np.arange(9)*.00012, polar_field_T=samples)
        with patch.object(live_column, "column_launch", return_value=launch):
            worker._start(data)
        worker._update(samples, True)
        expected = worker._transport(0)
        with self.assertRaises(InterruptedError):
            worker._transport(0, superseded=lambda: True)
        for a, b in zip(expected, worker._transport(0, superseded=lambda: False), strict=True):
            self.assertEqual(a.tobytes(), b.tobytes())
        for _ in range(2):
            actual = worker._transport(352)
            self.assertIsNotNone(worker.prefix)
            for a, b in zip(expected, actual, strict=True):
                self.assertEqual(a.tobytes(), b.tobytes())
        worker.dirty = slice(4, 20)
        samples[worker.dirty] *= 1.01
        worker._update(samples, False)
        self.assertIsNone(worker.prefix)

    def test_live_hermite_and_flux_keep_all_knots_and_nonlocal_tails(self):
        rng = np.random.default_rng(843)
        z = .46 + np.cumsum(rng.uniform(.0001, .0005, 207))
        mesh = dict(z=np.linspace(z[0], z[-1], 1552), radius=np.ones(1551))
        r = np.arange(9)*.0001
        field = rng.normal(size=(len(z), len(r), 32, 3))
        field[:, 0] = field[:, 0, :1]
        data = dict(polar_field_T=field, radii_m=r, z_m=z, cylinder_stencil=CYLINDER_STENCIL)
        span = slice(64, 106)
        worker = live_column.LiveColumn(mesh, np.ones((1, 6)), np.array([0, 1551]),
                                        None, SimpleNamespace(span=span, units=[]), False)
        launch = np.zeros((1, 4)), np.array([300000.]), np.zeros(3), np.array([0., 1.]), 1.
        with patch.object(live_column, "column_launch", return_value=launch):
            samples = worker._start(data)
        for attempt in range(4):
            first = attempt == 0
            if not first:
                field[span, 1:] *= -1.00023
                # Changing the direct outer ring also changes the interior flux.
                field[span, -1, :, 2] += 0.03
                reduced = column_samples(dict(data, z_m=z[span]), field[span], transverse_rings=4)
                samples[span] = reduced
            if attempt == 1 and worker.direct:
                # A released current interrupts the intermediate spline solve.
                # The next edit must still match all reference coefficients.
                before = worker.inner.copy()
                with self.assertRaises(InterruptedError):
                    worker._update(samples, first, superseded=lambda: True)
                np.testing.assert_array_equal(before, worker.inner)
                continue
            worker._update(samples, first)
            full = column_samples(data)
            raw = CubicSpline(z, full)(worker.nodes)
            expected = inner_coefficients(RoundFlux(z, r, full).apply(worker.nodes, raw))
            np.testing.assert_array_equal(expected.view(np.uint64), worker.inner.view(np.uint64))
