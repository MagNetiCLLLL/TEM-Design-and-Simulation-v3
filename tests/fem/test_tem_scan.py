"""Controls for translated crystal propagation and the native shot ledger."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from temsim.fem import tem_scan as sc, tem_scan_calibration as cal, tem_scan_transfer as tr
from temsim.fem.diffraction import calculate_probe
from temsim.fem.tem_transfer import _diffraction_pixels, _fourier_patch


class StageScanTests(unittest.TestCase):
    def test_camera_128_energy_path_preserves_ordinary_limit_and_current(self):
        k = np.arange(128)
        z = .03*np.sqrt((k+.5)/len(k))*np.exp(1j*k*np.pi*(np.sqrt(5.)-1.))
        rays = np.tile(np.column_stack((np.zeros((len(k),2)),z.real,z.imag)),(128,1))
        energy = 300000.+np.repeat(np.linspace(.1,1.7,128),len(k))
        current = np.full(len(rays),1.e-4/len(rays))
        config = dict(pixels=128,pitch_nm=.008,energy_bins=128,phase_order=6)
        with self.assertRaisesRegex(ValueError,"64 energy bands"):
            calculate_probe(rays,current,energy,**config)
        probe = calculate_probe(rays,current,energy,tem_scan=True,**config)
        self.assertEqual(probe.metrics["modes"],128)
        self.assertAlmostEqual(probe.intensity.sum(),current.sum(),places=12)

    def test_signed_lab_translation(self):
        setting = dict(a=-100000.,rotation_rad=1.27)
        x,y = sc.shifts(setting,2.5).T
        lab = (x+1j*y)*setting["a"]*np.exp(1j*setting["rotation_rad"])/2500.
        np.testing.assert_allclose(lab,[complex(i,j) for i,j in sc.GRID],atol=1.e-14)
        self.assertEqual(lab[len(lab)//2],0.)

    def test_translate_the_crystal_and_restore_the_exit_axis(self):
        n = 32
        rng = np.random.default_rng(1)
        spectrum = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        q = np.fft.fftfreq(n)
        t = np.exp(1j*rng.uniform(-1.,1.,size=(2,n,n)))
        f = np.ones_like(spectrum)
        d = np.array([3.,-2.])
        initial = np.fft.ifft2(spectrum,norm="ortho")
        for vacuum in (True,False):
            measured = tr.translated_wave(np,spectrum,q,np.zeros(2),d,t,f,vacuum=vacuum)
            signal = initial.copy()
            if not vacuum:
                for a in t:
                    signal *= np.roll(a,(-2,3),axis=(0,1))**2
            np.testing.assert_allclose(measured,np.fft.fftshift(signal),atol=2.e-13)

    def test_zoom_phase_and_scale(self):
        rng = np.random.default_rng(57)
        wave = rng.normal(size=(20,20))+1j*rng.normal(size=(20,20))
        np.testing.assert_allclose(tr.fourier_patch(np,wave,72,13),
                                   _fourier_patch(wave,72,13),atol=2.e-13)

    def test_rotated_diffraction_quadrants_preserve_asymmetric_signal(self):
        xp,ndi = tr.backend(False)
        rng = np.random.default_rng(155)
        wave = rng.normal(size=(32,32))+1j*rng.normal(size=(32,32))
        wave /= np.linalg.norm(wave)
        u = np.linspace(0.,.034,59)
        hit = 50.*u*(1.+u*u)*np.exp(1j*(.37+u**2))
        table = dict(u_rad=u,x_mm=hit.real,y_mm=hit.imag)
        geom = dict(pitch_um=280.,outer_mm=8.,detector_z_mm=2.,
                    stops=[dict(end_mm=2.,radius_mm=7.)])
        setup = tr.diffraction_map(xp,table,dict(geometry=geom),
                                   dict(pitch_nm=.01,wavelength_nm=.002),128)
        measured = tr.diffract(xp,ndi,wave,setup)
        expected,_ = _diffraction_pixels(wave,table,.002/(128*.01),128,.28,len(measured),5,7.)
        self.assertGreater(np.linalg.norm(expected-expected[::-1]),1.e-4)
        np.testing.assert_allclose(measured,expected,rtol=1.e-10,atol=1.e-14)

    def test_energy_interpolates_trajectories(self):
        tables = [dict(energy_eV=e,x_mm=np.array([(e-300000.)**2])) for e in cal.KNOTS]
        sample = 300000.534
        pred = cal.interpolate(tables,sample)
        self.assertAlmostEqual(pred["x_mm"][0],(sample-300000.)**2)
        with self.assertRaises(ValueError):
            cal.interpolate(tables,299999.)

    def test_extreme_group_checks_use_current_weighted_centres(self):
        rays = dict(current_uA=np.array([1.,1.,3.,3.]),energy_eV=np.array([3.,4.,1.,5.]))
        low,high = cal.endpoint_groups(rays,2)
        self.assertEqual(low["ray_range_eV"],[1.,3.])
        self.assertEqual(low["energy_eV"],1.5)
        self.assertEqual(high["energy_eV"],4.75)
        with self.assertRaisesRegex(ValueError,"empty groups"):
            cal.endpoint_groups(rays,8)

    @patch.object(sc,"SIDE",16)
    @patch.object(sc,"BINS",2)
    def test_heterogeneous_counts_replay_both_energies(self):
        p = np.zeros((4,4))
        p[1,3] = .7
        counter = sc.Counter(np.zeros((len(sc.GRID),2)),1000,1.)
        for k in range(2):
            for _ in counter.ordered:
                counter.add(k,.04*(1+k),p,.99)
        events,rows = counter.finish()
        frames = sc.recount(events,sc.frame_table(rows))
        self.assertTrue(np.all(frames[:,7,9]>0))
        self.assertEqual(int(frames.sum()),int(events["counts"][:,:,-1].sum()))
        self.assertGreater(events["counts"][:,:,2].sum(),0)
        events["multiplicity"][0] += 1
        with self.assertRaisesRegex(ValueError,"events"):
            sc.recount(events,sc.frame_table(rows))

    @patch.object(sc,"SIDE",16)
    @patch.object(sc,"BINS",2)
    def test_native_scan_recount_and_hash(self):
        optics = dict(a=-1.e5,rotation_rad=.2,intermediate_planes=dict(images=[{}]*4))
        counter = sc.Counter(sc.shifts(optics,2.5),50,1.)
        metadata = dict(projection=dict(imaging=dict(calibration=optics,geometry=dict(pitch_um=2.5)),
                                        diffraction=dict(calibration=dict(b_mm=-50.))),
                        channels=[dict(current_uA=1.e-6,energy_eV=300000.+i,rays=52) for i in range(2)],
                        representative_group=1,specimen_rays=104,current_pa=2.,exposure_ms=1.)
        table = dict(energy_eV=300001.,u_rad=[0.,.02],x_mm=[0.,-.001],y_mm=[0.,.003])
        for k in range(2):
            for _ in counter.ordered:
                counter.add(k,1.,np.full((4,4),.9/16),.99)
        with TemporaryDirectory() as folder:
            output = Path(folder)/"exposure"
            sc.save_scan(output,metadata,counter,table)
            meta,arrays = sc.verify_scan(output)
            self.assertEqual(arrays["si"].shape,(25,16,16))
            self.assertEqual(meta["vacuum"][3]["counts"]["detected"],arrays["vacuum"][3].sum())
            with (output/"events.npz").open("ab") as stream:
                stream.write(b"!")
            with self.assertRaisesRegex(ValueError,"incomplete"):
                sc.verify_scan(output)
