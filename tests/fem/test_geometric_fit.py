"""Mean-energy geometric objectives, symmetry quadrature and dose guards."""
import unittest

import numpy as np

from tools.nanoprobe_total_field.flux_wave import _harmonic_cells, _image_cost
from tools.nanoprobe_total_field.geometric_fit import GeometricResidual
from tools.nanoprobe_total_field.geometric_wave import geometry, split_harmonic


class GeometryObjectiveTests(unittest.TestCase):
    def test_order_and_symmetry_weights_ignore_linear_energy_response(self):
        r, weights = np.polynomial.legendre.leggauss(10)
        angles = np.exp(2j*np.pi*np.arange(32)/32.)
        z = np.repeat((np.sqrt(.5*(1.+r[:, None]))*angles).ravel(), 2)
        w = np.repeat(weights/128., 64)
        inc = np.column_stack((z.real, z.imag))*1.e-4
        inc = np.column_stack((inc*.04, inc))
        de = np.tile([-.4, .4], len(z)//2)
        energy = 300000.+de
        merit = GeometricResidual(inc, energy, w)
        pos = .015*z*abs(z)**4 + (.01-.003j)*np.conj(z)**2
        xy = np.column_stack([pos.real, pos.imag])
        slopes = .035*np.column_stack([z.real, z.imag])
        reference = geometry(dict(energy_eV=energy, entrance=inc, current_uA=w, axial_field_T=0.,
                                  end=np.column_stack([xy*1.e-9, slopes])))
        jac = np.stack([xy, de[:, None]*slopes], axis=-1)
        for rows, key in zip(merit.terms(xy, jac), ("mean_energy_rms_nm", "high_order_rms_nm", "threefold_rms_nm")):
            self.assertAlmostEqual(np.linalg.norm(rows[:, 0]), reference[key], places=11)
            np.testing.assert_allclose(rows[:, 1], rows[:, 0], atol=1.e-12)
            np.testing.assert_allclose(rows[:, 2], 0., atol=1.e-12)

    def test_split_harmonic_at_central_pixel_and_across_ring_boundary(self):
        axis = np.arange(-12, 13)*.007
        image = np.zeros((25, 25))
        image[12, 12] = 1.
        self.assertLess(split_harmonic(axis, image, (0., 0.)), 1.e-14)
        image[8, 10] = .4
        image[13, 15] = .6
        centroid = (.001, -.001)
        sub = (np.arange(4)-1.5)*.007/4
        v = np.ravel(axis[:, None]+sub)
        z = (v-centroid[0])[None, :]+1j*(v-centroid[1])[:, None]
        angles = np.exp(3j*np.angle(z))
        bins = np.floor(abs(z)/.025).astype(int)
        direct = np.repeat(np.repeat(image, 4, axis=0), 4, axis=1)*angles
        expected = sum(abs(direct[bins == k].sum()) for k in range(bins.max()+1))/(16.*image.sum())
        self.assertAlmostEqual(split_harmonic(axis, image, centroid), expected, places=13)
        with self.assertRaises(ValueError):
            _harmonic_cells(.04*np.arange(16), 4)

    def test_image_adjoint_with_split_annular_pixels(self):
        axis = .01*np.arange(-128, 128)
        cost = _image_cost(axis, [2., 3., 4., 8., 1., 2., 4., 6., .2, .4], angular_subcells=4)
        rng = np.random.default_rng(22)
        image = rng.uniform(1., 3., size=(256, 256))
        image /= image.sum()
        direction = rng.standard_normal(image.shape)/image.size
        h = 1.e-5
        diff = (cost(image+h*direction)[0]-cost(image-h*direction)[0])/(2.*h)
        self.assertAlmostEqual(diff, np.sum(direction*cost(image)[1]), places=7)
