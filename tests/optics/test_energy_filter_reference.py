"""Check the scalar sector calibration against the general relativistic tracer."""

import math
import unittest

import numpy as np

from temsim.optics.energy_filter import EnergyFilterSystem
from temsim.optics.energy_filter_sector import (
    SectorMagnetElement,
    _reference_exit_angle,
    _reference_field_y_t,
    _soft_edge_reference_scale,
    sector_plateau_field_t,
)
from temsim.optics.energy_filter_m12 import magnetic_rigidity_t_m
from temsim.physics.relativistic_lorentz import (
    RelativisticPhaseSpace,
    boris_step,
    momentum_from_kinetic_energy_ev,
    velocity_from_momentum_m_per_s,
)


def sector_at(radius, angle, fringe, index, scale):
    return SectorMagnetElement(
        entrance_point_m=np.zeros(3),
        radius_m=radius,
        bend_angle_rad=angle,
        plateau_field_t=magnetic_rigidity_t_m(300.0) / radius * scale,
        fringe_length_m=fringe,
        pole_gap_m=max(0.03, radius),
        radial_aperture_m=max(0.03, 0.25 * radius),
        radial_field_index=index,
        soft_edges_enabled=True,
    )


class EnergyFilterReferenceTests(unittest.TestCase):
    def test_full_match_uses_same_boris_orbit_and_bisection(self):
        ef = EnergyFilterSystem()
        geometry = tuple(round(value, 12) for value in (
            ef.prism_radius_mm * 1e-3, math.radians(ef.bend_angle_deg),
            ef.prism_fringe_mm * 1e-3, ef.prism_radial_field_index,
        ))
        radius, angle, fringe, _ = geometry
        p = momentum_from_kinetic_energy_ev(np.array([300000.]), np.array([[1., 0., 0.]]))
        step = max(0.00002, min(0.00025, fringe / 40.))
        dt = step / float(np.linalg.norm(velocity_from_momentum_m_per_s(p)[0]))
        steps = math.ceil((radius * angle + 4 * fringe) / step)

        def error(scale):
            sector = sector_at(*geometry, scale)
            phase = RelativisticPhaseSpace(np.zeros((1, 3)), p)
            for _ in range(steps):
                phase = boris_step(phase, dt, sector)
            v = velocity_from_momentum_m_per_s(phase.momentum_kg_m_per_s)[0]
            expected = math.atan2(-v[2], v[0])
            self.assertAlmostEqual(
                _reference_exit_angle(sector, p[0, 0], dt, steps), expected, delta=2e-13)
            return expected - angle

        lower, upper = .75, 1.35
        low_error = error(lower)
        self.assertLessEqual(low_error * error(upper), 0.)
        for _ in range(36):
            midpoint = (lower + upper) * .5
            diff = error(midpoint)
            if low_error * diff <= 0.:
                upper = midpoint
            else:
                lower, low_error = midpoint, diff
        scale = (lower + upper) * .5
        self.assertEqual(_soft_edge_reference_scale(*geometry), scale)
        for voltage in (80., 200., 300.):
            self.assertEqual(sector_plateau_field_t(voltage, *geometry),
                             magnetic_rigidity_t_m(voltage) / radius * scale)

    def test_soft_edges_and_radial_cutoffs_match_full_provider(self):
        radius, angle, fringe = 0.135, math.pi / 2., 0.02
        for index in (-.04, 0., .08):
            sector = sector_at(radius, angle, fringe, index, 1.)
            coefficients = tuple(map(float, sector._envelope._transition_coefficients()[::-1]))
            limit = 1.5 * sector.radial_aperture_m
            for r in (0., radius - limit - 1e-10, radius - limit, radius,
                      radius + limit, radius + limit + 1e-10):
                for a in (-.01, 0., fringe / (2 * radius), fringe / radius, angle / 2,
                          angle - fringe / radius, angle - fringe / (2 * radius), angle, angle + .01):
                    x, z = r * math.sin(a), r * math.cos(a) - radius
                    expected = sector.field_at_global_positions_t(np.array([[x, 0., z]]))[0, 1]
                    self.assertAlmostEqual(_reference_field_y_t(sector, x, z, coefficients),
                                           expected, delta=1e-15)

    def test_invalid_geometry_is_still_rejected(self):
        for angle, fringe in ((float("inf"), .02), (-.1, .02), (.3, .03), (.8, 0.)):
            with self.assertRaises(ValueError):
                sector_plateau_field_t(300., .135, angle, fringe)
