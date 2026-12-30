"""Transfer stability at fixed current, with and without subsequent focus tuning."""

from dataclasses import replace
import math
import unittest

import numpy as np
from scipy.constants import c, e, m_e
from scipy.integrate import solve_ivp

from temsim.fem.eels_transport import build, parts


def _at_currents(beam, supplies, prism_ratio=1.0):
    """Drive this mesh directly from the specified signed currents."""
    p, q = beam.magnets
    current = dict(prism_a=supplies["prism_a"] * prism_ratio, quad_a=list(supplies["quad_a"]))
    # M12 has inward X. The prism uses radial X outward.
    quad = q.coeff_t_per_a.copy()
    quad[1::2] *= -1
    coeff = np.vstack((p.coeff_t_per_a * current["prism_a"], np.outer(current["quad_a"], quad)))
    return replace(beam, coefficients=coeff, currents=current)


def _cartesian_exit(beam):
    """Independent on-axis Lorentz orbit through the prism and its fringes.

    Integrate in fixed laboratory X,Z and actual distance travelled. Neither
    the moving-frame RHS, its steps nor its entrance/exit field tables are
    used. The nominal bend centre is at (0,0). Entry is along +X at Z=R.
    """
    part = parts()["tapered_prism"]
    radius, fringe = part["prism_radius_mm"], part["fringe_length_mm"]
    arc = radius * math.pi / 2
    gamma = 1.0 + beam.energy_ev * e / (m_e * c**2)
    rigidity = 1000 * m_e * c * math.sqrt(gamma**2 - 1) / e
    coeff = beam.magnets[0].coeff_t_per_a * beam.currents["prism_a"]

    def rhs(distance, state):
        x, z, angle = state
        if x < 0.0:
            s, radial = x, z - radius
        elif z < 0.0:
            s, radial = arc - z, x - radius
        else:
            s, radial = radius * math.atan2(x, z), math.hypot(x, z) - radius
        phase = min(1.0, max(0.0, 0.5 + min(s, arc - s) / fringe))
        by = np.polynomial.polynomial.polyval(radial, coeff) * math.sin(math.pi * phase / 2) ** 2
        return math.cos(angle), -math.sin(angle), by / rigidity

    def outlet(distance, state):
        return state[1] + fringe / 2

    outlet.terminal = True
    result = solve_ivp(
        rhs,
        (0.0, arc + 2 * fringe),
        [-fringe / 2, radius, 0.0],
        events=outlet,
        method="DOP853",
        max_step=1.0,
        atol=1.0e-12,
        rtol=1.0e-12,
    )
    if not result.success or result.status != 1:
        raise RuntimeError("The lab-frame orbit did not reach the prism exit")
    return result.y_events[0][0, 0] - radius


class EELSConvergenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = build(300.0)
        cls.refined = build(300.0, refine=True)
        cls.fixed = _at_currents(cls.refined, cls.base.currents)

    def test_detector_stability_with_and_without_retuning(self):
        # 100 nm offsets in two axes, ±0.2 and ±0.1 mrad paraxial slopes.
        phases = (
            np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, -1.0, 2.0, 1.0],
                    [-1.0, 1.0, -2.0, -1.0],
                    [1.0, 1.0, -2.0, 1.0],
                    [-1.0, -1.0, 2.0, -1.0],
                ]
            )
            * 1.0e-4
        )
        states = np.tile(phases, (21, 1))
        energies = 300000.0 - np.repeat(np.arange(21), len(phases))
        g = self.base.geometry
        self.assertLess(max(self.refined.geometry.steps[:, 0]), max(g.steps[:, 0]))
        self.assertEqual(self.fixed.currents, self.base.currents)
        coarse, fixed, tuned = (b.trace(states, energies)[0] for b in (self.base, self.fixed, self.refined))
        for hits in (coarse, fixed, tuned):
            self.assertTrue(np.all(hits[:, 0] == 0))
            self.assertTrue(np.all(abs(hits[:, 5]) < g.height_mm / 2))
            self.assertTrue(np.all(abs(hits[:, 4]) < g.pixels * g.pitch_mm / 2))
            x = hits[:, 4].reshape(21, len(phases))
            self.assertTrue(np.all(x[1:].min(axis=1) - x[:-1].max(axis=1) > 3 * g.pitch_mm))
        self.assertLess(np.max(abs(coarse[:, 3] - fixed[:, 3])), 0.0002)  # slit, mm
        self.assertLess(np.max(abs(coarse[:, 4] - fixed[:, 4])), 0.25 * g.pitch_mm)
        self.assertLess(np.max(abs(coarse[:, 4] - tuned[:, 4])), 0.002 * g.pitch_mm)

    def test_changed_prism_current_against_independent_cartesian_orbit(self):
        for mesh in (self.base, self.refined):
            exit_offsets, detector = [], []
            for ratio in (0.99999, 1.0, 1.00001):
                beam = _at_currents(mesh, self.base.currents, ratio)
                hits, paths = beam.trace(np.zeros((1, 4)), beam.energy_ev, keep=1)
                self.assertEqual(hits[0, 0], 0)
                offset = paths[0, beam.geometry.prism_end, 0]
                self.assertAlmostEqual(offset, _cartesian_exit(beam), delta=1.0e-7)
                exit_offsets.append(offset)
                detector.append(hits[0, 4])
            self.assertTrue(np.all(np.diff(exit_offsets) < -0.001))
            self.assertTrue(np.all(np.diff(detector) > 10 * mesh.geometry.pitch_mm))
