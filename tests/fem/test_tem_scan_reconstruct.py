"""Count conservation, signed registration and blind tests of the TEM reconstruction."""
import unittest

import numpy as np

from temsim.fem.tem_exit import silicon_110_unit
from tools.nanoprobe_total_field import tem_scan_reconstruct as scan


class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, half_A = silicon_110_unit(30.72)
        cls.half = half_A*100.
        cls.moves = np.array([(x, y) for y in range(-4, 5, 2) for x in range(-4, 5, 2)])
        # Negative magnification turns the projected [001] axis toward +Y.
        cls.meta = dict(
            projection=dict(imaging=dict(geometry=dict(pitch_um=2.5),
                                         calibration=dict(a=-1.e5, rotation_rad=-np.pi/2))),
            object_pixel_nm=.025,
            specimen=dict(pixels=768, pitch_nm=.004, lattice_nm=.008*cls.half,
                          column_separation_nm=.002*cls.half, axis_x="[001]", axis_y="[1,-1,0]"),
            frames=[dict(shift_px=[dx, dy], shift_nm=[dy*.025, -dx*.025]) for dx, dy in cls.moves],
            vacuum=[dict(shift_px=move.tolist()) for move in cls.moves])

    def setup_scan(self, sign, *, single=False, stationary=False):
        # An arbitrary stationary illumination with a smooth gradient.
        q = (np.arange(64)+.5-32)*25.
        xy = q[None, :]+1j*q[:, None]
        flux = 2000.+18000.*np.exp(-(abs(xy-20.)/140.)**2)
        sample = []
        moves, settings = scan.displacements(self.meta)
        for dx, dy in moves:
            q = (xy-(0 if stationary else 25.*complex(dx, dy)))*-1j
            left = np.exp(-.5*(abs(q+self.half)/20.)**2)
            right = np.exp(-.5*(abs(q-self.half)/20.)**2)
            sample.append(flux*(1.+sign*.65*(left+(0. if single else right))))
        si = np.rint(sample).astype(np.uint32)
        blank = np.broadcast_to(np.rint(flux).astype(np.uint32), si.shape)
        return scan.reconstruct(si, blank, moves, settings)

    def test_count_conservation_and_no_wrap_at_edges(self):
        frames = np.zeros((3, 8, 8), np.uint32)
        frames[0, 0, 0] = 22
        frames[1, -1, -1] = 1
        frames[2, 4, 5] = 42
        accumulated, coverage = scan.register(frames, [[2, 2], [-2, -2], [1, 0]])
        self.assertEqual(accumulated.shape, (12, 12))
        self.assertEqual(accumulated[0, 0], 22)
        self.assertEqual(accumulated[-1, -1], 1)
        self.assertEqual(accumulated[6, 6], 42)
        self.assertEqual(accumulated.sum(), 65)
        self.assertEqual(coverage[6, 6], 3)
        self.assertEqual(coverage[0, 0], 1)
        self.assertEqual(coverage[-1, 0], 0)

    def test_reconstruction_and_thinning(self):
        for sign, polarity in ((1, "bright"), (-1, "dark")):
            report, arrays = self.setup_scan(sign)
            self.assertEqual(report["status"], "RESOLVED")
            self.assertEqual(report["registered"]["matched"], polarity)
            self.assertEqual(report["blank_split"]["matched"], "none")
            self.assertEqual(report["registered"][polarity]["positions_pm"], [-62.5, 62.5])
            self.assertEqual(report["registered"][polarity]["midpoint_pm"], 0.)
            positions = report["position_split"]
            self.assertTrue(positions["consistent"])
            self.assertEqual(positions["even"]["indices"], list(range(0,25,2)))
            self.assertEqual(positions["odd"]["indices"], list(range(1,25,2)))
            for name in ("si", "vacuum"):
                self.assertEqual(sum(positions[k][name+"_hits"] for k in ("even","odd")),
                                 report[name+"_hits"])
                self.assertEqual(sum(report[name+"_split_hits"]), report[name+"_hits"])
                self.assertEqual(arrays[name].sum(), report[name+"_hits"])
                self.assertTrue(np.all(arrays[name] >= arrays[name+"_a"]))
                self.assertAlmostEqual(report["matched_dose"][name]/report[name+"_hits"],
                                       1./len(self.moves), delta=.001)

    def test_stationary_artifact_one_column_and_null_rejected(self):
        for scenario in (dict(sign=0), dict(sign=1, single=True), dict(sign=1, stationary=True)):
            report, _ = self.setup_scan(**scenario)
            self.assertEqual(report["status"], "NOT DEMONSTRATED")
            self.assertFalse(report["position_split"]["consistent"])

    def test_rotation_and_moves(self):
        motion, settings = scan.displacements(self.meta)
        self.assertAlmostEqual(settings["transfer"]["axis_rotation_rad"], np.pi/2)
        np.testing.assert_array_equal(motion, self.moves)
        wrong = dict(self.meta["frames"][0], shift_nm=[.1, -.1])
        with self.assertRaisesRegex(ValueError, "motion"):
            scan.displacements(dict(self.meta, frames=[wrong, *self.meta["frames"][1:]]))
        with self.assertRaisesRegex(ValueError, "sampling"):
            scan.displacements(dict(self.meta, object_pixel_nm=.05))

    def test_do_not_interpolate_or_invent_blank_pixels(self):
        frame = np.zeros((1, 8, 8), dtype=np.int64)
        with self.assertRaises(ValueError):
            scan.register(frame.astype(float), [[0, 0]])
        with self.assertRaises(ValueError):
            scan.register(frame, [[.5, 1.]])
        self.assertTrue(np.isnan(scan.flat_field(frame, frame)).all())

    def test_nonunique_positions_rejected(self):
        frames = np.zeros((3, 8, 8), dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "distinct"):
            scan.reconstruct(frames, frames, np.array([[0, 0], [1, 1], [1, 1]]), {})

    def test_tilted_projection_discrete_peak_locations(self):
        angle = -1.123
        pitch = 25.
        grid = (np.arange(64)+.5-32)*pitch
        z = (grid[None, :]+1j*grid[:, None])*np.exp(-1j*angle)
        settings = dict(projection=dict(geometry=dict(pitch_um=2.5),
                                         calibration=dict(a=-1.e5, rotation_rad=angle-np.pi)),
                        transfer=dict(axis_rotation_rad=angle, object_pixel_nm=pitch/1000.),
                        specimen=self.meta["specimen"])
        vacuum = np.full(z.shape, 4000)
        si = vacuum+np.rint(5000.*np.exp(-((abs(z.real)-self.half)**2+z.imag**2)/400.)).astype(int)
        result = scan.measure(si, vacuum, settings)
        self.assertEqual(result["matched"], "bright")
        self.assertLess(abs(result["bright"]["separation_pm"]-2.*self.half), pitch)
        self.assertNotEqual(result["bright"]["separation_pm"], 2.*self.half)


if __name__ == "__main__":
    unittest.main()
