import unittest

import numpy as np

from temsim.fem.lens_scan_analysis import analyse_working_point, make_ray_plan


class LensScanAnalysisTests(unittest.TestCase):
    source = dict(x_nm=0., y_nm=0., energy_ev=.3, polar_deg=0., azimuth_deg=0.)

    def test_focus_fan_matches_outer_ring_even_for_tilted_emission(self):
        source = dict(self.source, polar_deg=8., azimuth_deg=40.)
        basic = make_ray_plan(source, 1., "focus")
        full = make_ray_plan(source, 1., "aberrations", .05)
        focus_fan = [p["emission"] for p in full if p["energy_group"] == "nominal"
                     and p["role"] in {"focus", "center"}]
        self.assertEqual(focus_fan, [p["emission"] for p in basic])
        self.assertEqual(full[0]["emission"], source)
        self.assertEqual(len(full), 99)

    def rays(self, plan):
        traces = []
        z = np.linspace(90., 100., 31)
        for item in plan:
            launch = item["emission"]
            polar, az = np.deg2rad([launch["polar_deg"], launch["azimuth_deg"]])
            delta_ev = launch["energy_ev"]-.3
            # A rotated and demagnified exit pupil; its chief also walks with energy.
            q = .53*np.sin(polar)*np.array([np.cos(az+.6), np.sin(az+.6)])
            q += np.array([.001, -.0015])*delta_ev
            slopes = q / np.sqrt(1-q@q)
            c1 = 1.4 + 15.*delta_ev/300000.3
            # Direct geometric map in mm, independently of the fitted polynomial basis.
            xy = -(c1+22.*(q@q))*q - np.array([.08, -.08])*q
            xy += [.01, -.02]
            path = np.column_stack((xy+(z[:, None]-z[-1])*slopes, z))
            meta = dict(emission=launch, outcome="reached_specimen", component="sample",
                        specimen_slope_xy=slopes, final_energy_ev=300000.+launch["energy_ev"])
            traces.append((path, meta))
        return traces

    def test_measured_pupil_and_common_energy_pupil(self):
        plan = make_ray_plan(self.source, 1., "aberrations", .05)
        result = analyse_working_point(plan, self.rays(plan))
        fit = result["aberrations"]
        self.assertEqual(fit["status"], "ok")
        self.assertEqual(fit["validation_rays"], 8)
        self.assertAlmostEqual(fit["pupil_mrad"], 1000.*np.arcsin(.53*np.sin(np.deg2rad(1.))))
        self.assertAlmostEqual(fit["cs_mm"], 22., places=7)
        self.assertAlmostEqual(fit["defocus_mm"], 1.4)
        self.assertAlmostEqual(fit["a1_mm"], .08)
        self.assertAlmostEqual(result["chromatic"]["cc_mm"], 15., places=6)
        self.assertEqual(result["focus"]["waist_location"], "specimen")

    def test_constrained_focus_interpolation_and_clipping(self):
        plan = make_ray_plan(self.source, 1.)
        traces = self.rays(plan)
        for path, meta in traces:
            path[:, :2] = (path[:, 2, None]-95.25)*meta["specimen_slope_xy"]
        fit = analyse_working_point(plan, traces)["focus"]
        self.assertEqual(fit["waist_location"], "interior")
        self.assertAlmostEqual(fit["waist_z_mm"], 95.25)
        self.assertAlmostEqual(fit["waist_rms_um"], 0.)
        for path, meta in traces:
            path[:, :2] = (path[:, 2, None]-88.)*meta["specimen_slope_xy"]
        fit = analyse_working_point(plan, traces)["focus"]
        self.assertEqual(fit["waist_location"], "upstream limit")
        self.assertEqual(fit["waist_z_mm"], 90.)
        traces[1][1].update(outcome="intercepted", component="C2")
        result = analyse_working_point(plan, traces)
        self.assertEqual(result["loss_counts"], {"C2": 1})
        self.assertEqual(result["reached"], 4)
        self.assertIsNone(result["focus"]["sample_rms_um"])

    def test_clipped_pupil_does_not_publish_a_spherical_coefficient(self):
        plan = make_ray_plan(self.source, 1., "aberrations")
        traces = self.rays(plan)
        holdout = next(i for i, row in enumerate(plan) if row["role"] == "holdout")
        traces[holdout][1].update(outcome="intercepted", component="C2")
        result = analyse_working_point(plan, traces)
        self.assertEqual(result["focus"]["status"], "ok")
        self.assertEqual(result["aberrations"]["status"], "unavailable")
        self.assertIsNone(result["aberrations"]["cs_mm"])


if __name__ == "__main__":
    unittest.main()
