"""Non-axisymmetric pupil transfer, auditable gradient error and angle checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.tem_angular import (
    BRANCH, angular_table, evaluate, gradient_fit, object_vectors, pupil_kernel, wave_surface,
)
from temsim.fem.tem_camera import INSERT_REVISION, exposure, load_camera
from temsim.fem.tem_transfer import transfer_wave, wide_image_map
from tools.nanoprobe_total_field.normal_camera_audit import _branch, _energy_error, _fifth_order, _harmonics


def synthetic_column(*, swirl=0., clip=False, field_dependence=0.):
    """Independent radial, threefold and sixfold ray formula at signed scale A."""
    cal = dict(mode="imaging", a=-1.e5, rotation_rad=-1.25, branch=BRANCH)
    geom = dict(stops=[dict(key="objective_aperture")], pitch_um=28.)
    projection = dict(calibration=cal, geometry=geom)
    spec = dict(energy_eV=300000., illumination_radius_nm=1.536, wavelength_nm=.002)
    u = np.linspace(0., .04, 129)

    def trace(states, energy, *, canonical, keep):
        if energy != spec["energy_eV"] or keep != 0 or not canonical:
            raise AssertionError("The angular audit changed tracing conventions")
        a = states[:, 2]+1j*states[:, 3]
        z = states[:, 0]+1j*states[:, 1]
        r = abs(a)/u[-1]
        phi = np.angle(a)
        # Object displacement = gradient of 0.5 t^4 + 0.3 t^3 cos(3φ)
        # - 0.1 t^6 sin(6φ), plus an optional non-gradient component.
        dr = 2.*r**3 + .9*r**2*np.cos(3.*phi) - .6*r**5*np.sin(6.*phi)
        dt = -.9*r**2*np.sin(3.*phi) - .6*r**5*np.cos(6.*phi) + swirl*r
        local = (dr+1j*dt)*np.exp(1j*phi)*1.e-6
        hits = cal["a"]*np.exp(1j*cal["rotation_rad"])*(local+z*(1.+field_dependence))
        blocked = (r > 1.+1.e-12) | (clip & (a.imag > .03))
        return SimpleNamespace(final_mm=np.stack([hits.real, hits.imag], axis=-1),
                               stop_index=np.where(blocked, 0, -1))

    pencil = trace(np.stack([0.*u, 0.*u, u, 0.*u], axis=-1), spec["energy_eV"], canonical=True, keep=0)
    radial = dict(u_rad=u, first_stop=0, edge_field_error_mm=0.,
                  x_mm=pencil.final_mm[:, 0], y_mm=pencil.final_mm[:, 1])
    radial.update(angular_table(SimpleNamespace(trace=trace), projection, spec, radial))
    return cal, spec, radial


class AngularTransferTests(unittest.TestCase):
    def test_full_azimuth_gradient_and_independent_holdout(self):
        cal, spec, radial = synthetic_column()
        edge = radial["u_rad"][-1]
        focus = 30.
        coeff, diag = wave_surface(radial, cal, spec["wavelength_nm"], focus)
        unit = 2*np.pi*edge/spec["wavelength_nm"]
        self.assertAlmostEqual(coeff[3, 0]/unit, .3)
        self.assertAlmostEqual(coeff[6, 0]/unit, .1j)
        self.assertAlmostEqual(coeff[0, 2]/unit, .5)
        self.assertAlmostEqual(coeff[0, 1]/unit, -.5*edge*focus)
        self.assertLess(diag["held_max_nm"], 1.e-9)
        self.assertLess(diag["gradient_max_nm"], 1.e-9)
        self.assertLess(diag["max_ring_phase_mismatch_rad"], 1.e-9)
        self.assertEqual(diag["held_pencils"], 36*9)
        self.assertGreater(diag["max_tangential_nm"], .9)
        self.assertIn(np.sin(.030), radial["held_u_rad"])
        axis = np.arange(-5, 6)/4.
        kernel = pupil_kernel(axis, coeff)
        z = axis[None, :]+1j*axis[:, None]
        phase = unit*(.5*abs(z)**4+.3*(z**3).real-.1*(z**6).imag-.5*edge*focus*abs(z)**2)
        expected = np.where(abs(z) <= 1., np.exp(-1j*phase), 0.)
        np.testing.assert_allclose(kernel, expected, atol=1.e-6)

    def test_non_integrable_part_is_measured_not_removed_from_audit(self):
        cal, spec, radial = synthetic_column(swirl=.01)
        _, diag = wave_surface(radial, cal, spec["wavelength_nm"], 0.)
        self.assertAlmostEqual(diag["gradient_max_nm"], .01)
        self.assertGreater(diag["held_rms_nm"], .005)
        self.assertAlmostEqual(diag["max_ring_phase_mismatch_rad"], (2*np.pi)**2*.04*.01/.002)

    def test_fit_does_not_impose_threefold_symmetry(self):
        t = np.linspace(0., 1., 33)
        phi = np.arange(36)*np.pi/18
        vector = (.2-.6j)*np.exp(-1j*phi)[None, :]+t[:, None]**4*np.exp(-5j*phi)[None, :]
        coeff = gradient_fit(t, vector)
        np.testing.assert_allclose(evaluate(coeff, t, phi)[1], vector, atol=1.e-10)
        with self.assertRaisesRegex(ValueError, "angular rays"):
            gradient_fit(t, vector[:, :12])

    def test_vignetted_or_missing_angular_table_never_uses_round_fallback(self):
        with self.assertRaisesRegex(ValueError, "pupil"):
            synthetic_column(clip=True)
        with self.assertRaisesRegex(ValueError, "field"):
            synthetic_column(field_dependence=.2)
        with self.assertRaisesRegex(ValueError, "angular"):
            wide_image_map(dict(u_rad=np.linspace(0., .04, 4)), dict(branch=BRANCH),
                           dict(pitch_nm=.004, wavelength_nm=.002), 0.)
        cal, spec, radial = synthetic_column()
        radial["field_edge_stop_index"][0, 7, 1] = 0
        with self.assertRaisesRegex(ValueError, "field position"):
            wave_surface(radial, cal, spec["wavelength_nm"], 0.)

    def test_asymmetric_transfer_is_integrated_on_a_fixed_lab_sensor(self):
        cal, spec, radial = synthetic_column()
        spec.update(pixels=128, pitch_nm=.02, illumination_radius_nm=1.28,
                    transmitted_fraction=1., wavelength_nm=.008)
        geometry = dict(detector="camera", active_shape="square", pixels=64, pitch_um=28.,
                        detector_z_mm=3000., outer_mm=.896,
                        stops=[dict(key="objective_aperture", end_mm=1700., radius_mm=.05),
                               dict(key="liner", end_mm=3000., radius_mm=10.)])
        projection = dict(calibration=cal, geometry=geometry)
        wave = np.zeros((128, 128), complex)
        wave[64, 64] = 1.
        with self.assertRaisesRegex(ValueError, "radial"):
            transfer_wave(wave, spec, projection, radial)
        mapping = wide_image_map(radial, cal, spec, 0.)
        frame, losses, details = transfer_wave(wave, spec, projection, radial, image_map=mapping)
        self.assertAlmostEqual(frame.sum()+sum(losses.values()), 1.)
        self.assertGreater(losses["blocked"], .9)
        self.assertGreater(np.abs(frame-frame[::-1, ::-1]).sum(), .01*frame.sum())
        self.assertAlmostEqual(details["object_pixel_nm"], .28)
        self.assertEqual(details["held_pencils"], 324)
        with self.assertRaisesRegex(ValueError, "half a pixel"):
            mapping[2].update(held_max_nm=.15)
            transfer_wave(wave, spec, projection, radial, image_map=mapping)

    def test_energy_error_has_fixed_x_and_independent_angular_statistics(self):
        cal, _, radial = synthetic_column()
        meta = dict(mode="imaging", baseline=False, projection=dict(calibration=cal),
                    transfer=dict(channels=[dict(fraction=1., energy_eV=300000.)]))
        metrics = _energy_error(meta, {"group_0_"+key: val for key, val in radial.items()})
        self.assertEqual(_branch(meta), 3)
        self.assertEqual(metrics["samples"][0]["azimuth_count"], 36)
        r = np.sin(.03)/.04
        rms = np.sqrt(4.*r**6+.81*r**4+.36*r**10)
        self.assertAlmostEqual(metrics["current_azimuth_weighted_rms"], rms)
        self.assertGreater(metrics["azimuth_max"], rms)
        self.assertGreater(metrics["current_weighted_rms"], rms)
        # The fixed-x endpoint is rotated back with the *signed* magnification.
        xy = radial["polar_xy_mm"][-1]
        vector = object_vectors(xy, radial["polar_phi_rad"], cal)
        self.assertAlmostEqual(vector[0], 2.9-.6j)
        meta.update(equivalent=True)
        with self.assertRaisesRegex(ValueError, "branch"):
            _branch(meta)
        with self.assertRaisesRegex(ValueError, "either"):
            exposure({}, "imaging", previous=True, equivalent=True)

    def test_original_and_new_inserts_are_distinct_within_the_same_schema(self):
        cal, _, _ = synthetic_column()
        meta = dict(baseline=False, projection=dict(calibration=cal))
        self.assertEqual(_branch(meta), 3)
        meta.update(original_insert=True)
        self.assertEqual(_branch(meta), 3)
        cal.update(image_corrector=dict(revision=INSERT_REVISION))
        with self.assertRaisesRegex(ValueError, "branch"):
            _branch(meta)
        meta.update(original_insert=False)
        self.assertEqual(_branch(meta), 4)
        with self.assertRaisesRegex(ValueError, "either"):
            exposure({}, "imaging", original_insert=True, equivalent=True)
        trial = dict(illumination=dict(mode="nano_probe", geometry="split_return"))
        with patch("temsim.fem.projector.trial_trace", return_value=(trial, {})), \
             patch("temsim.fem.tem_camera.camera_axes", return_value={}), \
             patch("temsim.fem.projector.solve_projector", return_value=(None, meta["projection"])) as solve:
            with self.assertRaisesRegex(ValueError, "original Normal B"):
                exposure({}, "imaging", illumination="trial", original_insert=True)
            self.assertTrue(solve.call_args.kwargs["original_insert"])

    def test_observed_harmonics_are_separate_from_fifth_order_coefficients(self):
        cal, _, radial = synthetic_column()
        meta = dict(mode="imaging", projection=dict(calibration=cal),
                    transfer=dict(channels=[dict(energy_eV=300000., fraction=1.)]))
        row = _energy_error(meta, {"group_0_"+k: v for k, v in radial.items()}, decompose=True)
        r = np.sin(.03)/.04
        self.assertAlmostEqual(row["current_weighted_harmonic_rms_nm"]["3"], .9*r**2)
        self.assertAlmostEqual(row["current_weighted_harmonic_rms_nm"]["6"], .6*r**5)
        ring = np.array(row["ring"]["current_weighted_rms_nm"])
        self.assertAlmostEqual(np.sqrt(np.mean(ring**2)), row["current_azimuth_weighted_rms"])
        # Add a known signed round fifth-order term at fixed magnification and rotation.
        phi = radial["polar_phi_rad"]
        u = radial["polar_u_rad"]
        hit = (-2.5*u[:, None]**5*cal["a"])*np.exp(1j*(phi+cal["rotation_rad"]))
        radial["polar_xy_mm"] += np.stack((hit.real, hit.imag), axis=-1)
        for fit in _fifth_order(cal, radial, ""):
            self.assertAlmostEqual(fit["c50_mm"], -2.5, places=5)
            self.assertAlmostEqual(fit["c56_abs_mm"], .6e-6/.04**5, places=5)
        with self.assertRaisesRegex(ValueError, "Incomplete ring"):
            _harmonics(np.ones(12))

    def test_camera_rejects_missing_or_active_diffraction_dodecapole(self):
        with TemporaryDirectory() as root:
            for dp in (None, 1.):
                currents = dict(HP1=0., HP2=0.)
                if dp is not None:
                    currents["DP"] = dp
                insert = dict(revision=INSERT_REVISION, currents_a=currents,
                              rotation_rad=dict(DP=.1), dodecapole=dict(inner=4., outer=7.))
                projection = dict(calibration=dict(branch=BRANCH, image_corrector=insert),
                                  field=dict(image_insert=insert), geometry=dict(pitch_um=28.))
                meta = dict(mode="diffraction", projection=projection, convergent=True, original_insert=False)
                (Path(root)/"camera.json").write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "distributed corrector"):
                    load_camera(root, {})
