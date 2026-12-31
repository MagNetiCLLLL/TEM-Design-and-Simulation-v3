"""Independent analytic specimen gradients for the FEM probe readout."""
import unittest

import numpy as np

from temsim.fem.object_aberrations import measure, summary


def pupil(amplitudes, *, cc_mm=0., spread=False):
    """Finite differences of a scalar phase independent of the fitted design matrix."""
    rings = np.sqrt((np.arange(14)+.5)/14.)
    phi = np.arange(40)*(2*np.pi/40)
    alpha = (.03*rings[:, None]*np.exp(1j*phi)).ravel()
    energy = np.array([300000.])
    if spread:
        energy = energy + np.array([-.2, 0., .2])
    energy, alpha = np.broadcast_arrays(energy[:, None], alpha)
    energy, alpha = energy.ravel(), alpha.ravel()
    slopes = alpha / np.sqrt(1.-abs(alpha)**2)

    def phase(z):
        radius, theta = abs(z), np.angle(z)
        value = -cc_mm*1.e6*(energy-300000.)/300000.*radius**2/2.
        for (n, m), amplitude in amplitudes.items():
            orientation = np.angle(amplitude)
            value += abs(amplitude)*np.cos(m*theta-orientation)*radius**(n+1)/(n+1)
        return value

    d = 1.e-7
    xy = (phase(alpha+d)-phase(alpha-d)+1j*(phase(alpha+1j*d)-phase(alpha-1j*d)))/(2*d)
    end = np.column_stack((xy.real*1.e-9, xy.imag*1.e-9, slopes.real, slopes.imag))
    return dict(end=end, energy_eV=energy, current_uA=np.ones(len(energy)),
                parent_ids=np.arange(len(energy))//2, axial_field_T=0.)


class ObjectAberrations(unittest.TestCase):
    def test_translation_chromatic_shift_rotation_and_sign(self):
        true = {(0, 1): .05-.08j, (1, 0): -2.3, (2, 3): 36.+48.j,
                (3, 0): -1500., (5, 6): 2.e6+3.e6j, (8, 3): -3.e10j,
                (9, 0): -1.e12, (9, 10): 4.e11}
        rays = pupil(true, cc_mm=4.2, spread=True)
        result = measure(rays)
        self.assertAlmostEqual(result["cc_mm"], 4.2, places=6)
        self.assertLess(result["residual_rms_nm"], 1.e-8)
        np.testing.assert_allclose(result["translation_nm"], [.05, -.08], atol=1.e-8)
        self.assertEqual(len(result["terms"]), 34)
        for (n, m), amplitude in true.items():
            if not n:
                continue
            row = result["terms"][f"C{n}{m}"]
            expected = amplitude*.03**n*1.e3
            recovered = complex(row["cosine_nm"], row["sine_nm"])*.03**n*1.e3
            self.assertLess(abs(expected-recovered), .001)
        self.assertAlmostEqual(result["terms"]["C23"]["azimuth_deg"], np.degrees(np.arctan2(48, 36))/3)
        self.assertIn("C90", summary(result))

    def test_all_allowed_orders_in_an_axial_field(self):
        from scipy.constants import c, e, h, m_e

        terms = {(n, m): .001*(.4+.8j if m else -1.)/.03**n
                 for n in range(1, 10) for m in range((n+1) % 2, n+2, 2)}
        rays = pupil(terms)
        end = rays["end"]
        slope = end[:, 2]+1j*end[:, 3]
        canonical = slope/np.sqrt(1+abs(slope)**2)
        rays["axial_field_T"] = 2.5
        lam = h*c/e/np.sqrt(300000.*(300000.+2*m_e*c*c/e))
        kinetic = canonical+.5j*e/h*lam*rays["axial_field_T"]*(end[:, 0]+1j*end[:, 1])
        slope = kinetic/np.sqrt(1-abs(kinetic)**2)
        end[:, 2], end[:, 3] = slope.real, slope.imag
        result = measure(rays)
        for (n, m), amplitude in terms.items():
            row = result["terms"][f"C{n}{m}"]
            actual = complex(row["cosine_nm"], row["sine_nm"])
            self.assertLess(abs((actual-amplitude)*.03**n), 1.e-8)

    def test_orthogonal_orders_and_scale(self):
        rays = pupil({(2, 3): 2.+3.j, (3, 0): 8.e3, (9, 10): -1.e12j})
        a, b = measure(rays), measure(rays, reference_mrad=35.)
        self.assertIsNone(a["cc_mm"])
        self.assertAlmostEqual(a["terms"]["C30"]["value_nm"], b["terms"]["C30"]["value_nm"], places=4)
        at_plane = rays["end"][:, :2]*1.e12
        variance = np.var(at_plane, axis=0).sum()
        energy = np.sum(np.square(list(a["order_rms_pm"].values())))+(1000*a["residual_rms_nm"])**2
        self.assertAlmostEqual(variance, energy, places=5)

    def test_reject_partial_or_degenerate_illumination(self):
        rays = pupil({(1, 0): 3.}, spread=True)
        with self.assertRaisesRegex(ValueError, "monoenergetic"):
            measure(rays, mono=True)
        rays["end"][:, 2:] = 0.
        with self.assertRaisesRegex(ValueError, "angular"):
            measure(rays)
        rays["current_uA"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            measure(rays)
