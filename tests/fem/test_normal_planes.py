"""Independent near-focus checks for the installed Normal column."""
import unittest

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline

from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.joint_fem_column import RoundFlux
from tools.nanoprobe_total_field import normal_planes as planes, normal_wave


def field(bz, gradient=0.):
    """Small axisymmetric table with independent axial derivatives."""
    z = 1.5+np.arange(-3, 4)*1.e-4
    r = np.arange(6)*.0001
    samples = np.zeros((len(z), len(r), 16, 3))
    samples[..., 2] = (bz+gradient*(z-1.5))[:, None, None]
    table = dict(polar_field_T=samples, z_m=z, radii_m=r, field_sha="fixture")
    return planes._local_field(1.5, table), table


def beam(bz):
    rng = np.random.default_rng(511)
    theta = rng.uniform(0., 2.*np.pi, size=432)
    xy = np.sqrt(rng.uniform(size=432))[:, None]*np.column_stack((np.cos(theta), np.sin(theta)))
    u = np.vstack((xy, -xy))
    alpha = .030*u
    slopes = alpha/np.sqrt(1.-np.sum(alpha**2, axis=1))[:, None]
    return dict(entrance=np.column_stack((u*0., u*.0002)), end=np.column_stack((u*0., slopes)),
                energy_eV=300000.+rng.normal(0., .34, size=len(u)), current_uA=np.full(len(u), 1.e-7),
                parent_ids=np.tile(np.arange(len(theta)), 2), axial_field_T=bz)


def coefficient(geometry, key):
    return geometry["polar"]["fits"]["9"]["terms"][key]["value_nm"]


class NormalPlaneTests(unittest.TestCase):
    def test_both_signs_match_relativistic_helix_and_conserve_weights(self):
        state, _ = field(-2.51)
        rays = beam(-2.51)
        slopes = rays["end"][:, 2]+1j*rays["end"][:, 3]
        energy = rays["energy_eV"]
        momentum = np.sqrt(energy*(energy+2.*REST_EV))
        omega = c*rays["axial_field_T"]*np.sqrt(1.+abs(slopes)**2)/momentum
        for dz in (-250., -100., 0., 100., 250.):
            with self.subTest(dz=dz):
                observed = planes.propagate(state, rays, dz)
                endpoint = observed["end"]
                position = slopes*np.expm1(1j*omega*dz*1.e-9)/(1j*omega)
                direction = slopes*np.exp(1j*omega*dz*1.e-9)
                np.testing.assert_allclose(endpoint[:, 0]+1j*endpoint[:, 1], position, rtol=0., atol=1.e-22)
                np.testing.assert_allclose(endpoint[:, 2]+1j*endpoint[:, 3], direction, rtol=0., atol=1.e-16)
                for k in ("energy_eV", "parent_ids", "current_uA", "entrance"):
                    self.assertIs(observed[k], rays[k])
        self.assertTrue(np.all(rays["end"][:, :2] == 0.))
        for row in planes.audit(state, rays)["tests"]:
            self.assertLess(row["refinement_pm"], 1.e-9)
            self.assertLess(row["roundtrip_pm"], 1.e-9)
            self.assertGreater(row["drift_difference_pm"], .1)

    def test_off_axis_flux_at_actual_rk_nodes_matches_full_column_interpolation(self):
        state, table = field(-2.3, 125.)
        offsets = np.array([0., 100., 200., -50., -100.])
        z = state.z_m+offsets*1.e-9
        raw = table["polar_field_T"]
        samples = CubicSpline(table["z_m"], raw, axis=0)(z)
        RoundFlux(table["z_m"], table["radii_m"], raw).apply(z, samples)
        # The cubic and fifth-degree projection commute up to roundoff in
        # nominally zero, high-degree monomial coefficients.
        np.testing.assert_allclose(state.nodes(offsets), inner_coefficients(samples), rtol=0., atol=1.e-12)
        # For a linear axial gradient, the solenoidal continuation is Br=-r*Bz'/2.
        np.testing.assert_allclose(state.nodes(offsets)[:, 2, 0], -state.cell_m*125., atol=1.e-12)
        result = planes.propagate(state, beam(-2.3), -100.)
        self.assertAlmostEqual(result["axial_field_T"], -2.3-125.e-7, places=13)

    def test_drift_defocus_is_signed_and_reduced_qr_matches_independent_fit(self):
        state, _ = field(0.)
        rays = beam(0.)
        rows = planes.scan(state, rays, [100., -100., 0.])
        self.assertEqual([r["dz_nm"] for r in rows], [100., -100., 0.])
        for row in rows:
            dz, result = row["dz_nm"], row["aberrations"]
            self.assertAlmostEqual(coefficient(result, "C10"), dz, places=7)
            # t = alpha / sqrt(1-alpha^2), so a pure drift also changes the
            # canonical projection by C30 = dz/2 and C50 = 3 dz/8.
            self.assertAlmostEqual(coefficient(result, "C30"), .5*dz, places=5)
            self.assertAlmostEqual(coefficient(result, "C50"), .375*dz, delta=.01)
            self.assertEqual(row["ray"]["sample"], len(rays["end"]))
        state, _ = field(-2.51, 220.)
        rays = beam(-2.51)
        rays["end"][:, :2] = np.random.default_rng(11).normal(0., 1.e-10, (len(rays["end"]), 2))
        rays["current_uA"] *= np.linspace(.4, 1.6, len(rays["end"]))
        target = planes.propagate(state, rays, -85.)
        direct = normal_wave.geometry(target)
        reduced = planes._Projection(rays, rays["energy_eV"], block=170)
        check = reduced.fit(target["end"], target["axial_field_T"])
        for k in ("C10", "C50", "C56", "C63", "C83", "C90"):
            np.testing.assert_allclose(coefficient(check, k), coefficient(direct, k), rtol=1.e-8)
        for k in ("unexplained_rms_nm", "high_order_rms_nm", "threefold_rms_nm", "sixfold_rms_nm"):
            self.assertAlmostEqual(check[k], direct[k], places=11)
        self.assertNotIn("ray", planes.scan(state, rays, [-85.], spots=False)[0])

    def test_invalid_surface_and_mismatched_excitation_rejected(self):
        state, _ = field(-2.51)
        rays = beam(-2.51)
        for dz in (np.nan, -251., np.inf, 250.001):
            with self.subTest(dz=dz), self.assertRaises(ValueError):
                planes.propagate(state, rays, dz)
        for bad in (dict(axial_field_T=-1.), dict(energy_eV=-rays["energy_eV"]),
                    dict(end=np.ones_like(rays["end"]))):
            with self.assertRaises(ValueError):
                planes.propagate(state, rays | bad, 1.)
        with self.assertRaises(ValueError):
            planes.scan(state, rays, [])
