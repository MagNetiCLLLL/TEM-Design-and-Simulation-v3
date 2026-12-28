"""Exact geometric modes and current-conserving Large Angle wave comparisons."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import load_profile
from temsim.fem.threefold import ThreefoldMerit
from temsim.physics.fem_source_sampling import landing_metrics
from tools.nanoprobe_total_field import geometric_wave as gw
from tools.nanoprobe_total_field.geometric_orders import components


def _rays():
    # A tensor pupil makes angular modes and all polynomial moments exact.
    r, area = np.polynomial.legendre.leggauss(12)
    phase = np.exp(2j*np.pi*np.arange(32)/32.)
    z = np.repeat((np.sqrt((r[:, None]+1.)/2.)*phase).ravel(), 2)
    angle = .035*z
    slope = angle/np.sqrt(1.-abs(angle)**2)
    de = np.tile([-.25, .25], len(z)//2)
    image = -.020*abs(z)**4*z + (.003+.004j)*np.conj(z)**2 + .04*de*z
    end = np.column_stack((image.real*1.e-9, image.imag*1.e-9, slope.real, slope.imag))
    incident = np.column_stack((z.real, z.imag))*.0001
    ids = np.arange(len(z))
    return dict(entrance=np.column_stack((0.*incident, incident)), end=end,
                energy_eV=300000.+de, current_uA=.00025*np.repeat(area/128., 64),
                axial_field_T=0., entrance_z_m=.860, ray_ids=ids, parent_ids=ids//2)


def _population(path, rays, field, base=None):
    path.mkdir()
    np.savez_compressed(path/"landings.npz", **rays)
    np.savez(path/"paths.npz", z=[1.])
    count = len(rays["ray_ids"])
    plan = dict(mode="nano_probe_large_angle", geometry="installed", split=None, round_only=False,
                c1_diameter_um=200., foil_diameter_um=2.85, reference=dict(source_sha256="test"),
                current_A={}, lenses_A=dict(C1=-1., C2=2.), count=count, fixed_current_source=field,
                field_sha256=field, geometric_correction=dict(baseline_field_sha256=base))
    stop = dict(clear_diameter_um=200., stops_sha256="stops", source_launches_sha256="launch")
    fixed = dict(current_A={}, c1_stop=stop, c2_diameter_um=2.85, count=count, training_seed=90,
                 proposal_sha256=field)
    gun = dict(status="PASS", intervals=dict(tip_to_gun_exit=dict(median_crossings=1)))
    column = dict(status="PASS", intervals=dict(full=dict(waist_z_mm=list(range(5)), status="PASS",
                                                         expected_count=5)))
    geo = landing_metrics(rays["end"], rays["current_uA"], rays["parent_ids"])
    report = dict(illumination=plan, field_sha256=field, fixed_current_validation=fixed, source_sha256="test",
                  gun_crossovers=gun, large_angle_crossovers=column, C2_transmitted=count, sample=count,
                  sample_nA=.25, C2_transmitted_nA=.25, sample_z_mm=1599.2, emitted=count, gun_exit=count,
                  source_sampling=dict(runs=[dict(seed=2, emitted=count)]), geometric_probe=geo,
                  paths_sha256=gw._sha(path/"paths.npz"), landings_sha256=gw._sha(path/"landings.npz"))
    gw._write(path/"result.json", report)
    gw._write(path/"proposal.json", plan)


class GeometricWaveTests(unittest.TestCase):
    def test_mapped_displacements_separate_radial_and_tangential_terms(self):
        rays = _rays()
        field, _ = gw._mean_map(rays)
        edge = np.linalg.norm(rays["entrance"][:, 2:], axis=1).max()/.0001
        r = np.linspace(0., 1., 9)
        theta = np.arange(48)*np.pi/24
        high, third = components(field, r, theta)
        fifth = -.002*edge**5*(10*r**5-12*r**3+3*r)
        expected = (.003+.004j)*edge**2*r[:, None]**2*np.exp(-3j*theta)
        np.testing.assert_allclose(high, np.broadcast_to(abs(fifth[:, None]), high.shape), atol=1.e-12)
        np.testing.assert_allclose(third, expected, atol=1.e-12)

    def test_mean_energy_orthogonal_orders_and_signed_polar_terms(self):
        rays = _rays()
        metrics = gw.geometry(rays)
        # R5^1 = 10 r^5 - 12 r^3 + 3 r and uniform-disk norm 1/sqrt(6).
        # Reconstruct normalizes the incident disk by its largest sampled
        # radius, which lies just inside the nominal aperture for Gauss nodes.
        edge = np.linalg.norm(rays["entrance"][:, 2:], axis=1).max()/.0001
        self.assertAlmostEqual(metrics["high_order_rms_nm"], .020*edge**5/(10*np.sqrt(6)), places=11)
        self.assertAlmostEqual(metrics["order_rms_nm"]["5"], metrics["high_order_rms_nm"])
        self.assertAlmostEqual(metrics["threefold_rms_nm"], .005*edge**2/np.sqrt(3), places=11)
        merit = ThreefoldMerit(rays["entrance"], rays["energy_eV"], rays["current_uA"])
        self.assertAlmostEqual(metrics["threefold_rms_nm"], merit.measure(rays["end"])["threefold_rms_nm"])
        self.assertLess(metrics["unexplained_rms_nm"], 1.e-11)
        for fit in metrics["polar"]["fits"].values():
            self.assertLess(fit["residual_rms_nm"], 1.e-11)
            terms = fit["terms"]
            self.assertAlmostEqual(terms["C50"]["radial_at_35_mrad_pm"], -20.)
            self.assertAlmostEqual(terms["C23"]["cosine_at_35_mrad_pm"], 3.)
            self.assertAlmostEqual(terms["C23"]["sine_at_35_mrad_pm"], 4.)

    def test_wave_archives_preserve_charge_and_identity(self):
        with (TemporaryDirectory() as tmp, patch.object(gw, "trial_fields"),
              patch.object(gw, "load_profile", side_effect=lambda p: (
                  dict(specimen_upper_surface_z_mm=1599.2) if p == "mock" else load_profile(p))),
              patch.object(gw, "default_fem_profile", return_value="mock"),
              patch("temsim.fem.projector.reference", return_value=dict(source_sha256="test")),
              patch("builtins.print")):
            root = Path(tmp)
            sample = _rays()
            _population(root/"a", sample, "one")
            reversed_rows = {k: v[::-1] if isinstance(v, np.ndarray) else v for k, v in sample.items()}
            _population(root/"b", reversed_rows, "two", base="one")
            a = gw.solve(root/"a", root/"a-wave", pixels=384, pitch_nm=.007, bins=2)
            b = gw.solve(root/"b", root/"b-wave", pixels=384, pitch_nm=.007, bins=2)
            self.assertEqual(a["wave"]["modes"], 2)
            self.assertAlmostEqual(a["wave"]["sample_pA"], 250.)
            self.assertEqual(a["wave"]["rays"], len(sample["end"]))
            with patch.object(gw, "draw"):
                gw.compare(root/"a-wave", root/"b-wave", root/"comparison")
            self.assertTrue((root/"comparison/comparison.json").exists())
            modified = deepcopy(b)
            modified["source"]["matched_sha256"]["entrance"] = "mismatch"
            with self.assertRaisesRegex(ValueError, "identical source"):
                gw._paired(a, modified)
            modified = deepcopy(b)
            modified["wave"]["channels"][0]["energy_eV"] += .001
            with self.assertRaisesRegex(ValueError, "energy bins"):
                gw._paired(a, modified)
            (root/"b-wave/wave.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "archive changed"):
                gw._read_wave(root/"b-wave")
