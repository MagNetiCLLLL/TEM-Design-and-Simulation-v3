"""Coherent transfer, loss accounting and validation of the paired TEM exposures."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.tem_camera import bundled_illumination, exposure, illumination_density, load_camera
from temsim.fem.tem_transfer import _fourier_patch, _integrate_pixels, image_pupil, transfer_wave


class CameraTransferTests(unittest.TestCase):
    def test_parallel_camera_plot_keeps_far_hits_and_never_marks_empty_spots(self):
        from matplotlib.figure import Figure
        from tools.nanoprobe_total_field.tem_camera import _panel, _window
        frame = np.zeros((128,128), dtype=np.uint32)
        row = dict(predicted_px=[1.5, 2.5], roi_radius_px=.9, electrons=1)
        meta = dict(tem_b=True, mode="diffraction", reflections=[row, {}, {}])
        for location, labels in ((None, 0), ((127,24), 0), ((66,65), 1)):
            frame.fill(0)
            if location:
                frame[location] = 1
            half = _window(meta,frame)
            self.assertEqual(half, 8 if labels else 64)
            ax = Figure().subplots()
            pixels = _panel(ax,frame,meta,half,labels=True,scale=False)
            self.assertEqual(len(ax.patches), labels)
            self.assertEqual(pixels.get_array().filled(0).sum(), frame.sum())

    def test_integrate_angular_shift_into_rotated_physical_pixel(self):
        # +x maps to +y. A ray beyond the bore and beyond the active face
        # must be assigned to its first terminal condition only.
        power = np.zeros((16,16))
        power[8,9:13] = [.43,.11,.27,.19]
        p,blocked,missed = _integrate_pixels(power,1.,.2+1j,1.,6,1,3.5)
        self.assertEqual(p[4,3],.43)
        self.assertEqual(p[5,3],.11)
        self.assertAlmostEqual(missed,.27)
        self.assertAlmostEqual(blocked,.19)
        self.assertAlmostEqual(p.sum()+blocked+missed,1.)

    def test_zoom_keeps_absolute_amplitude_and_phase(self):
        rng = np.random.default_rng(2)
        wave = rng.normal(size=(32,32))+1j*rng.normal(size=(32,32))
        reference = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(np.pad(wave,64)),norm="ortho"))
        np.testing.assert_allclose(_fourier_patch(wave,160,12),reference[68:93,68:93],atol=1.e-12)

    def test_aberration_gradient_sign_units_and_underfocus(self):
        # An exact cubic transverse aberration integrates to a quartic phase.
        u = np.linspace(0.,.012,121)
        cs, df, wavelength = 1.25,60.,.002
        cal = dict(a=-250000.,rotation_rad=1.3)
        endpoint = cs*u**3*cal["a"]*np.exp(1j*cal["rotation_rad"])
        curve, diag = image_pupil(dict(u_rad=u,x_mm=endpoint.real,y_mm=endpoint.imag),
                                  cal,wavelength,df)
        expected = 2*np.pi/wavelength*(cs*1.e6*u**4/4-df*u**2/2)
        np.testing.assert_allclose(curve(u),expected,atol=1.e-12)
        self.assertAlmostEqual(diag["cs_mm"],cs)
        self.assertLess(diag["max_tangential_nm"],1.e-12)

    def test_phase_changes_image_and_leaves_diffraction_invariant_under_translation(self):
        # Translation changes the Fourier phase while preserving Fourier power.
        n = 64
        x,y = np.meshgrid(np.arange(n)-n//2,np.arange(n)-n//2)
        wave = np.exp(-(x*x+y*y)/16.).astype(complex)
        wave *= np.sqrt(.98)/np.linalg.norm(wave)
        shifted = np.roll(wave,7,axis=1)
        si = dict(pixels=n,pitch_nm=.02,wavelength_nm=.002,transmitted_fraction=.98,
                  illumination_radius_nm=.3)
        geom = dict(detector="camera",active_shape="square",pixels=128,pitch_um=10.,
                    outer_mm=.64,detector_z_mm=2.,
                    stops=[dict(key="objective_aperture",end_mm=2.,radius_mm=.6)])
        u = np.linspace(0,.025,61)
        radial = dict(u_rad=u,first_stop=0,edge_field_error_mm=0.,x_mm=u*0.,y_mm=u*0.)
        cal = dict(mode="imaging",a=250000.,rotation_rad=0.)
        pr = dict(calibration=cal,geometry=geom)
        def project(w):
            p,loss,details = transfer_wave(w,si,pr,radial,subdivisions=3)
            self.assertAlmostEqual(loss["unresolved"],.02)
            self.assertAlmostEqual(details["balance"],1.)
            return p
        p,q = project(wave), project(shifted)
        self.assertGreater(np.abs(p-q).sum(),1.)
        cal.update(mode="diffraction")
        radial["x_mm"] = u*20.
        np.testing.assert_allclose(project(wave),project(shifted),atol=1.e-13)
        with self.assertRaises(ValueError):
            transfer_wave(wave,si,pr,radial,underfocus_nm=20.)

    def test_density_uses_central_weight_and_rejects_convergent_illumination(self):
        n = 64
        state = np.zeros((n,4))
        state[n//2:,0] = 2.e-7
        rays = dict(end=state,current_uA=np.arange(1,n+1)*1.e-6)
        report = dict(illumination=dict(mode="micro_probe"))
        density = illumination_density(rays,report)
        self.assertAlmostEqual(density["central_pA"],sum(range(1,33)))
        self.assertAlmostEqual(density["density_pA_nm2"],sum(range(1,33))/(np.pi*1.e4))
        state[:,2] = .01
        with self.assertRaises(ValueError):
            illumination_density(rays,report)
        with self.assertRaises(ValueError):
            illumination_density(rays,dict(illumination=dict(mode="nano_probe")))

    def test_tem_b_uses_parallel_density_and_camera_presets(self):
        profile = load_profile(default_fem_profile())
        report = dict(illumination=dict(mode="micro_probe", geometry="split", tem_b=True))
        rays = dict(end=np.zeros((16,4)),current_uA=np.full(16,1.e-6))
        with (patch("temsim.fem.projector.trial_trace", return_value=(report, rays)),
              patch("temsim.fem.normal_default.matches_tem_b", return_value=True) as valid,
              patch("temsim.fem.projector.solve_projector", side_effect=RuntimeError("stop")) as solve):
            for mode, target, opening in (("imaging", 10000, 30.), ("diffraction", 50., 100.)):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    exposure(profile, mode, illumination="test")
                self.assertEqual(solve.call_args.kwargs["target"], target)
                self.assertEqual(solve.call_args.kwargs["objective_um"], opening)
            rays["end"][9:,0] = 2.e-7
            with self.assertRaisesRegex(ValueError, "sparsely"):
                exposure(profile, "imaging", illumination="test")
            valid.return_value = False
            with self.assertRaisesRegex(ValueError, "Inconsistent B Microprobe"):
                exposure(profile, "imaging", illumination="test")
            self.assertEqual(solve.call_count, 2)


class CameraExampleTests(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile(default_fem_profile())
        self.data = bundled_illumination().parent

    def test_reproduce_every_camera_pixel_and_match_the_two_optics(self):
        report,rays = trial_trace(bundled_illumination(),self.profile)
        density = illumination_density(rays,report)
        exposures = []
        for mode in ("imaging","diffraction"):
            frame,m = load_camera(self.data/("tem_"+mode),self.profile,repeat_draw=True)
            self.assertEqual(frame.shape,(2048,2048))
            self.assertGreater(frame.sum(),0)
            self.assertEqual(frame.sum(),m["counts"]["detected"])
            self.assertEqual(m["mode"],mode)
            self.assertEqual(m["projection"]["incident_sha256"],report["field_sha256"])
            self.assertAlmostEqual(density["density_pA_nm2"]*m["specimen"]["effective_area_nm2"],
                                   m["current_pa"])
            exposures.append(m)
        a,b = exposures
        self.assertEqual(a["exit_wave_sha256"],b["exit_wave_sha256"])
        self.assertEqual(a["counts"]["incident"],b["counts"]["incident"])
        self.assertAlmostEqual(a["transfer"]["object_pixel_nm"],.07,places=6)
        self.assertGreater(a["transfer"]["cs_mm"],0.)
        self.assertLess(a["counts"]["detected"],b["counts"]["detected"])
        self.assertEqual(len(b["reflections"]),3)
        for row in b["reflections"]:
            self.assertGreater(row["electrons"],10000)
            self.assertLess(row["error_px"],.3)

    def test_cannot_substitute_other_plots_or_modes(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp)/"copy"
            shutil.copytree(self.data/"tem_imaging",dest)
            original = (dest/"camera.json").read_bytes()
            report = json.loads(original)
            report["mode"] = "diffraction"
            (dest/"camera.json").write_text(json.dumps(report),encoding="utf-8")
            with self.assertRaises(ValueError):
                load_camera(dest,self.profile)
            (dest/"camera.json").write_bytes(original)
            shutil.copyfile(self.data/"tem_diffraction"/"camera.png",dest/"camera.png")
            with self.assertRaises(ValueError):
                load_camera(dest,self.profile)
