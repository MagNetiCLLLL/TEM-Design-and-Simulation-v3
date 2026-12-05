import math
import unittest

import numpy as np

from temsim.physics.corrector_conjugacy import (
    component_plane_mm, coma_free_planes, images_of_plane, load_definitions, radial_coma)


class ThinColumn:
    """Analytic tracer: drifts and thin round lenses (power, Larmor rotation, spherical term)."""

    def __init__(self, lenses, specimen_mm, step_mm=0.05):
        self.lenses = sorted(lenses)           # (z_mm, focal_mm, rotation_rad, spherical_per_mm2)
        self.specimen_mm = specimen_mm
        self.step_mm = step_mm

    def __call__(self, z_start_mm, initial):
        z = np.unique(np.r_[z_start_mm, np.arange(z_start_mm, self.specimen_mm, self.step_mm), self.specimen_mm])
        state = np.array(initial, float)
        u = (state[:, 0] + 1j * state[:, 1]) * 1e3   # mm
        w = state[:, 2] + 1j * state[:, 3]
        xy = np.empty((len(state), len(z), 2))
        here = z_start_mm
        events = [lens for lens in self.lenses if z_start_mm <= lens[0] < self.specimen_mm]
        for k, plane in enumerate(z):
            while events and events[0][0] <= plane:
                at, focal, rotation, spherical = events.pop(0)
                u = u + w * (at - here)
                here = at
                w = w - u / focal - spherical * u * abs(u) ** 2
                u, w = u * np.exp(1j * rotation), w * np.exp(1j * rotation)
            u = u + w * (plane - here)
            here = plane
            xy[:, k] = np.column_stack((u.real, u.imag)) * 1e-3
        end = np.column_stack((u.real * 1e-3, u.imag * 1e-3, w.real, w.imag))
        return z, xy, end


class ConjugacyAlgorithmTests(unittest.TestCase):
    def test_inverting_relay_has_unit_magnification(self):
        f = 30.0
        column = ThinColumn([(100.0 + 2 * f, f, 0.0, 0.0)], specimen_mm=400.0)
        images = images_of_plane(column, 100.0, 400.0)
        self.assertEqual(len(images), 1)
        self.assertAlmostEqual(images[0]["z_mm"], 100.0 + 4 * f, delta=1e-3)
        self.assertAlmostEqual(images[0]["magnification_magnitude"], 1.0, places=4)
        self.assertAlmostEqual(abs(images[0]["rotation_rad"]), math.pi, places=4)

    def test_rotation_is_reported(self):
        column = ThinColumn([(160.0, 30.0, 0.3, 0.0)], specimen_mm=400.0)
        image, = images_of_plane(column, 100.0, 400.0)
        self.assertAlmostEqual(image["rotation_rad"], 0.3 - math.pi, places=4)

    def test_stop_shift_coma_of_a_thin_lens(self):
        # One thin lens with spherical aberration: coma grows linearly with the
        # pivot distance in front of the lens and vanishes at the lens plane.
        lens_mm = 380.0
        column = ThinColumn([(lens_mm, 20.0, 0.0, 2e-3)], specimen_mm=400.0)
        near = radial_coma(column, lens_mm - 10.0, 0.02, 1e-3)["radial_m_per_rad3"]
        far = radial_coma(column, lens_mm - 20.0, 0.02, 1e-3)["radial_m_per_rad3"]
        at = radial_coma(column, lens_mm, 0.02, 1e-3)["radial_m_per_rad3"]
        self.assertNotEqual(near, 0.0)
        self.assertAlmostEqual(far / near, 2.0, places=3)
        self.assertLess(abs(at), 1e-9 * abs(near))

    def test_coma_free_plane_between_opposite_spherical_terms(self):
        # Positive and negative spherical terms give a pivot where their coma cancels.
        column = ThinColumn([(370.0, 25.0, 0.0, 2e-3), (385.0, 15.0, 0.0, -4e-3)], specimen_mm=400.0)
        zeros, scan = coma_free_planes(column, 150.0, 369.0, 0.02, 1e-3, step_mm=10.0)
        self.assertEqual(len(zeros), 1, zeros)
        scale = max(abs(row["radial_m_per_rad3"]) for row in scan)
        self.assertLess(abs(radial_coma(column, zeros[0], 0.02, 1e-3)["radial_m_per_rad3"]), 1e-6 * scale)

    def test_definitions_resolve_installed_planes(self):
        definitions = load_definitions()
        hp2 = component_plane_mm(definitions["hp2_to_hp1"]["source_component"])
        hp1 = component_plane_mm(definitions["hp2_to_hp1"]["target_component"])
        self.assertAlmostEqual(hp2, 1144.5, places=6)
        self.assertAlmostEqual(hp1, 1300.85, places=6)


if __name__ == "__main__":
    unittest.main()
