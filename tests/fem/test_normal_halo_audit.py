"""Checks for matched Normal replay, angular orders and halo integration."""
from copy import deepcopy
from math import comb
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import normal_halo_audit as audit


class NormalHaloAuditTests(TestCase):
    def test_degree_and_sign_of_harmonic_displacements(self):
        # z^n has polar order n-1 and conjugate(z)^n has polar order -n-1.
        # Both are orthogonal to all lower degrees for a circular pupil.
        mapping = np.zeros((10, 10, 4))
        for n, sign in ((2, -1), (4, 1), (5, -1), (7, 1)):
            for j in range(n+1):
                coefficient = comb(n, j)*(1j*sign)**j
                mapping[n-j, j, 2:] = (coefficient.real, coefficient.imag)
        modes = audit._degree_modes(mapping)
        expected = {(2, -3), (4, 3), (5, -6), (7, 6)}
        for n, row in modes.items():
            for m, value in row.items():
                target = 1./np.sqrt(int(n)+1) if (int(n), int(m)) in expected else 0.
                self.assertAlmostEqual(value, target, places=11, msg=(n, m))

    def test_polar_ninth_and_twelfth_amplitudes_include_remote_power(self):
        # A narrow ring centered beyond 1 nm has known Fourier coefficients.
        x = np.arange(-160, 160)*.01
        center = (.017, -.013)
        z = x-center[0]+1j*(x[:, None]-center[1])
        angle = np.angle(z)
        image = np.exp(-.5*((abs(z)-1.25)/.04)**2)*(
            1.+.2*np.cos(9*angle)+.3*np.sin(12*angle))
        polar = audit.integrate(x, image, center, angles=256, higher=True)
        for region in (polar, polar["outside_1nm"]):
            for key, expected in (("power", 1.), ("third", 0.), ("sixth", 0.),
                                  ("ninth", .1), ("twelfth", .15)):
                self.assertAlmostEqual(region[key+"_fraction"], expected, places=7)

    def test_archived_trace_preserves_current_and_rejects_unpaired_inputs(self):
        trace, match, rays = audit._trace(audit.BASELINE/"default_100k")
        self.assertEqual(match["emitted"], 100_000)
        self.assertEqual(len(trace["crossovers_mm"]), 4)
        self.assertAlmostEqual(trace["ray"]["sample_pA"], rays["current_uA"].sum()*1.e6)
        for key in audit.nw.MATCH:
            altered = deepcopy(match)
            altered["matched_arrays_sha256"][key] = "changed"
            with self.subTest(key=key), patch.object(audit, "_trace", side_effect=[
                    (trace, match, rays), (trace, altered, rays)]), self.assertRaisesRegex(ValueError, "Unpaired"):
                audit.audit(None, None, None, None)

    def test_difference_has_fixed_direction_and_excludes_periodic_angles(self):
        before = dict(peak=dict(interpolated_pA_nm2=.58, angle_deg=179.), outer={"1.00": dict(current_pA=.93)})
        after = dict(peak=dict(interpolated_pA_nm2=.39, angle_deg=-178.), outer={"1.00": dict(current_pA=.81)})
        delta = audit._changes(before, after)
        self.assertNotIn("angle_deg", delta["peak"])
        self.assertAlmostEqual(delta["peak"]["interpolated_pA_nm2"], -.19)
        self.assertAlmostEqual(delta["outer"]["1.00"]["current_pA"], -.12)

    def test_archive_improves_matched_high_orders_diameters_and_remote_current(self):
        folder = audit.BASELINE.parent/"normal_halo"
        paired = audit.load_profile(folder/"check_100k/halo.json")
        before, after = paired["before"], paired["after"]
        for root, row in ((audit.BASELINE, before), (folder, after)):
            trace, match, _ = audit._trace(root/"default_100k")
            self.assertEqual(row["field_sha256"], trace["field_sha256"])
            self.assertEqual(row["landings_sha256"], trace["landings_sha256"])
            self.assertEqual(paired["matching"], match)
        for source in ("ray", "wave"):
            for key in ("d50_nm", "d95_nm"):
                self.assertLess(after[source][key], before[source][key])
        self.assertLess(after["geometry"]["high_order_rms_nm"], before["geometry"]["high_order_rms_nm"])
        for radius, value in before["wave"]["outer"].items():
            self.assertLess(after["wave"]["outer"][radius]["current_pA"], value["current_pA"])
        self.assertLess(after["wave"]["peak_outside_1nm"]["interpolated_pA_nm2"],
                        before["wave"]["peak_outside_1nm"]["interpolated_pA_nm2"])

    def test_independent_wave_files_share_the_same_population_and_groups(self):
        root = audit.BASELINE.parent/"normal_halo"
        original = audit.load_profile(audit.BASELINE/"wave_after/report.json")
        updated = audit.load_profile(root/"wave_after/report.json")
        audit.nw.paired(original, updated)
        result = audit.load_profile(root/"independent.json")
        self.assertEqual(result["source"], updated["source"])
        self.assertGreater(updated["source"]["sample"], 2_000_000)
        self.assertEqual(updated["wave"]["modes"], 128)
        self.assertEqual(updated["wave_sha256"], audit.nw._sha(root/"wave_after/wave.npz"))
        self.assertEqual(updated["relay_sha256"], audit.nw._sha(root/"relay.json"))
        for key in ("d50_nm", "d95_nm", "alpha95_mrad"):
            self.assertEqual(result["after"]["wave"][key], updated["wave"][key])
