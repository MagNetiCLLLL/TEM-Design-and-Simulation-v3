"""Local RK4 subdivision for the objective coil FEM trace and its energy pencil."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.objective_grid import refine_mesh, refined_z
from temsim.optics import relative_crossovers
from tools.nanoprobe_total_field import illumination, population_trace


class ObjectiveGridTests(unittest.TestCase):
    def test_wave_grid_must_fit_the_outer_cut_and_respect_fft_bounds(self):
        from tools.nanoprobe_total_field.objective_grid import inspect
        for pixels, field in [(2304, 2.), (4097, 9.216), (1536, np.nan), (1, 6.144)]:
            with self.assertRaises(ValueError):
                inspect(None, None, pixels=pixels, field_nm=field)

    def setUp(self):
        self.spec = {"schema": "objective-coil-fem-v1", "rk_substeps": 4}
        self.z = np.array([.45, .71, .72, 1.591, 1.592, 1.59371, 1.5992])
        self.mesh = dict(z=self.z, radius=np.array([.002, 1.425e-6, .002, .001, .002, .0025]),
                         observations=np.array([0, 2, 4, 6]),
                         electric_z=np.array([.4, .45, 1.591, 1.592, 1.593, 1.596, 1.59919995, 1.6]))

    def test_population_and_single_electron_knots_match_and_keep_all_stops(self):
        fine = refine_mesh(self.mesh, self.spec)
        z = fine["z"]
        np.testing.assert_array_equal(z, refined_z(self.z, self.spec))
        np.testing.assert_array_equal(z[:4], self.z[:4])
        np.testing.assert_array_equal(z[3::4], self.z[3:])
        np.testing.assert_array_equal(z[fine["observations"]], self.z[self.mesh["observations"]])
        np.testing.assert_array_equal(fine["radius"], np.repeat(self.mesh["radius"], [1, 1, 1, 4, 4, 4]))
        self.assertEqual(len(z), 16)
        self.assertIs(refine_mesh(fine, self.spec), fine)
        with self.assertRaises(ValueError):
            refine_mesh(fine, {"rk_substeps": 8})
        self.assertNotIn("objective_base_z", self.mesh)
        self.assertIs(fine["objective_base_z"], self.z)

    def test_electric_samples_include_all_rk_midpoints_and_use_the_next_cell_at_a_boundary(self):
        fine = refine_mesh(self.mesh, self.spec)
        z, ez = fine["z"], self.mesh["electric_z"]
        nodes = np.sort(np.r_[z, .5*(z[:-1]+z[1:])])
        index = fine["electric_index"]
        np.testing.assert_array_equal(index, np.searchsorted(ez, nodes, side="right")-1)
        np.testing.assert_array_equal(fine["electric_dz"], np.diff(ez)[index])
        np.testing.assert_allclose(ez[index]+fine["electric_fraction"]*fine["electric_dz"],
                                   nodes, atol=2.e-16, rtol=0.)
        with self.assertRaises(ValueError):
            refine_mesh(dict(self.mesh, electric_z=ez[:-1]), self.spec)

    def test_legacy_mesh_and_nonobjective_modes_are_unchanged(self):
        legacy = {"z": self.z}
        for spec in (None, {}, {"schema": "objective-gap-wall-v2"}, {"rk_substeps": 1}):
            self.assertIs(refine_mesh(legacy, spec), legacy)
            self.assertIs(refined_z(self.z, spec), self.z)
        for invalid in (0, -1, False, 4.5):
            with self.assertRaises(ValueError):
                refined_z(self.z, {"rk_substeps": invalid})

    def test_full_history_keeps_the_same_observation_planes(self):
        profile = dict(specimen_upper_surface_z_mm=1000*self.z[-1], source_current_uA=2.,
                       solution_sha256="field", source_phase_current_sha256="source",
                       electrode_request_sha256="electric")
        c2 = dict(key="condenser_aperture_2", start_m=.71, stop_m=.72)
        request = dict(domain=dict(gun_exit_m=self.z[0]), rings=[c2])
        exits = np.zeros((2, 10))
        exits[:, 2] = self.z[0]
        rays = exits, np.arange(2), np.ones(2), np.zeros(2, int)

        def column(mesh, table, exits, observations, **kwargs):
            return np.zeros((2, 4)), np.full(2, -1), np.zeros((2, len(observations), 2))

        for mesh in (self.mesh, refine_mesh(self.mesh, self.spec)):
            with (tempfile.TemporaryDirectory() as out, patch.object(illumination, "_column", column),
                  patch.object(population_trace, "input_file", return_value=None),
                  patch.object(population_trace, "load_profile", side_effect=[dict(request=request), {}]),
                  patch.object(population_trace, "fem_relative_crossover_report", return_value={}),
                  patch.object(relative_crossovers, "fem_microprobe_regions", side_effect=ValueError)):
                report = illumination.trace(profile, mesh, dict(field_sha="field"), rays, c2, Path(out))
                self.assertEqual(report["column_grid_nodes"], len(mesh["z"]))
                self.assertEqual(report["observation_planes"], len(self.z))
                with np.load(Path(out)/"paths.npz") as paths:
                    np.testing.assert_array_equal(paths["z_mm"], self.z*1000.)
