"""Single-particle editor dispatch, physical stops and specimen response."""

import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from temsim.editable_optics import select_optics_mode
from temsim.editor_single_ray import _emission, _path, _scatter, trace_editor
from temsim.optics.column import default_state
from temsim.optics.electron_gun.base import GunExitBundle
from temsim.physics.ray_identity import emission_reference


LAUNCH = dict(x_nm=0., y_nm=0., energy_ev=.3, polar_deg=0., azimuth_deg=0.)


def _axial_gun(state, launch):
    """Supply an on-axis exit to exercise the real downstream solvers in isolation."""
    zeros = np.zeros(1)
    bundle = _emission(state.electron_gun, launch)
    return SimpleNamespace(
        equal_time_history=SimpleNamespace(
            x_m=zeros.reshape(1, 1).repeat(2, axis=0),
            y_m=zeros.reshape(1, 1).repeat(2, axis=0),
            z_mm=np.array([[0.], [state.electron_gun.exit_plane_z_mm]])),
        exit_bundle=GunExitBundle(zeros, zeros, zeros, zeros, np.array([launch["energy_ev"]]),
                                  bundle.weight, bundle.ray_id, np.array([True]), np.array([5e-9])),
        emission_reference=emission_reference(bundle),
        blocked_z_mm=np.array([np.nan]), blocked_key=("",),
    )


class SingleEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = default_state()
        select_optics_mode(state, "thin")
        cls.reference = state

    def setUp(self):
        ref = self.reference
        self.state = type(ref).from_dict(ref.to_dict(), resolved_assembly=ref._resolved_assembly)

    def test_gun_phase_space_is_explicit_and_has_no_source_current(self):
        gun = self.state.electron_gun
        launch = dict(LAUNCH, x_nm=.2, y_nm=-.4, polar_deg=30., azimuth_deg=90., energy_ev=.75)
        ray = _emission(gun, launch)
        self.assertAlmostEqual(ray.x_m[0] * 1e9, .2)
        self.assertAlmostEqual(ray.y_m[0] * 1e9, -.4)
        self.assertAlmostEqual(ray.tx_rad[0], 0.)
        self.assertAlmostEqual(ray.ty_rad[0], math.tan(math.pi / 6.))
        self.assertAlmostEqual(ray.energy_offset_ev[0] + gun.emitter.emission_energy_ev, .75)
        self.assertEqual(ray.weight[0], 0.)
        for bad in (dict(polar_deg=90.), dict(energy_ev=0.), dict(x_nm=np.nan)):
            with self.assertRaises(ValueError):
                _emission(gun, dict(launch, **bad))

    def test_true_contact_is_retained_between_display_nodes(self):
        x = np.array([[0.], [.002], [.004]])
        xyz = _path(x, -x, np.array([10., 11., 12.]), 10.75)
        np.testing.assert_allclose(xyz, [[0., 0., 10.], [1.5, -1.5, 10.75]])

    @patch("temsim.editor_single_ray._gun_trace", _axial_gun)
    def test_insertion_changes_first_hit_and_retraction_does_not_fake_detection(self):
        state = self.state
        for receiver in (state.fluorescent_screen, state.camera, None):
            for plane in state.recording_planes:
                plane.inserted = plane is receiver
            xyz, meta = trace_editor(state, LAUNCH)
            self.assertTrue(meta["sample_reached"])
            self.assertIn(state.sample.z_mm, xyz[:, 2])
            self.assertTrue(np.all(np.diff(xyz[:, 2]) > 0.))
            if receiver is None:
                self.assertEqual(meta["outcome"], "exited")
                self.assertEqual(meta["detector"], "")
            else:
                self.assertEqual(meta["outcome"], "detected")
                self.assertEqual(meta["detector"], receiver.key)
                self.assertAlmostEqual(xyz[-1, 2], receiver.z_mm)

    @patch("temsim.editor_single_ray._gun_trace", _axial_gun)
    def test_c2_interception_never_reinjects_a_particle(self):
        c2 = self.state.condenser_aperture_2
        c2.enabled = True
        c2.offset_x_mm = 1.
        xyz, meta = trace_editor(self.state, LAUNCH)
        self.assertEqual(meta["outcome"], "intercepted")
        self.assertEqual(meta["component"], c2.key)
        self.assertFalse(meta["sample_reached"])
        self.assertAlmostEqual(xyz[-1, 2], c2.z_mm)

    def test_cif_footprint_and_real_absorption_control_are_used(self):
        sample = self.state.sample
        sample.specimen_mode = "atomic"
        sample.inserted = True
        sample.cif_path = str(Path(__file__).resolve().parents[2] / "configs/specimens/Si.cif")
        sample.real_inelastic_enabled = True
        sample.real_absorption_mean_free_path_nm = .001
        phase = (np.zeros(1),) * 5
        meta = {}
        self.assertIsNone(_scatter(self.state, phase, 300000., LAUNCH, meta))
        self.assertEqual(meta["sample_outcome"], "absorbed")
        self.assertAlmostEqual(meta["material_path_nm"], sample.thickness_nm)
        off_axis = (np.array([1e-4]), *phase[1:])
        self.assertIs(_scatter(self.state, off_axis, 300000., LAUNCH, meta), off_axis)
        self.assertEqual(meta["material_path_nm"], 0.)

    def test_other_unified_models_cannot_claim_this_column(self):
        self.state.simulation_mode = "unified"
        self.state.round_lens_field_model = "gaussian"
        with self.assertRaisesRegex(ValueError, "Thin Lens or Ideal Coil"):
            trace_editor(self.state, LAUNCH)

    def test_single_coil_sampler_preserves_physical_fields_and_fallback(self):
        from temsim.physics.compiled_copper_instrument import njit
        from temsim.physics.single_coil_fields import fast_static_sampler, single_coil_fields
        from temsim.physics.unified_field_runtime import get_unified_field_runtime
        from temsim.physics.unified_potential_sampler import compile_unified_potential_sampler

        if njit is None:
            self.skipTest("No compiled kernels available")
        state = self.state
        select_optics_mode(state, "coil")
        snapshot = get_unified_field_runtime(state).snapshot
        native = compile_unified_potential_sampler(snapshot, prefer_plane=True)
        fast = single_coil_fields(native)
        self.assertIsNotNone(fast)
        static = fast_static_sampler(native.static_snapshot)
        self.assertIsNotNone(static)
        dynamic = bool(getattr(snapshot, "dynamic_coils", ()))
        for x, y, z, t in ((0., 0., .450, 4.5e-9), (2e-6, -3e-6, .650, 6e-9),
                            (-2e-6, 1e-6, 1.599, 9e-9), (3e-6, 1e-6, 2.42, 12e-9)):
            point = np.array([[x, y, z]])
            args = (point, np.array([t])) if dynamic else (point,)
            expected = native.sample_fields(*args)
            actual = fast(*args)
            for key in ("phi_v", "E_v_per_m", "B_t", "dA_dt_t_m_per_s"):
                if key == "dA_dt_t_m_per_s" and not dynamic:
                    continue
                np.testing.assert_allclose(actual[key], expected[key], rtol=5e-13, atol=1e-14)

        # The copper kernel declines the far radial branch and non-singleton batches.
        # Both must still evaluate the original fields and reject winding material.
        winding = next(row.potential.coils[0] for row in native.static_snapshot.contributions
                       if row.potential.source_id == "condenser_lens_1")
        z = winding.center_z_m
        point = np.array([[.02 * winding.inner_radius_m, 0., z]])
        for query in (point, np.repeat(point, 2, axis=0)):
            reference = native.static_snapshot.sample(query)
            for key, values in static(query).items():
                np.testing.assert_array_equal(values, reference[key])
        inside = np.array([[(winding.inner_radius_m + winding.outer_radius_m) / 2., 0., z]])
        with self.assertRaises(ValueError):
            static(inside)


if __name__ == "__main__":
    unittest.main()
