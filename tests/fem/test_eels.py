"""Entrance-to-strip EELS acceptance, including unresolved and unlabelled beams."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from temsim.fem import eels


class EnergySelectorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.hits = eels.run(count=6000, spacing_ev=1.0)

    def test_counts_formed_before_assignment(self):
        r, a = self.report, self.hits
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(len(r["peaks"]), 3)
        self.assertGreaterEqual(r["separation_px"], 3)
        self.assertLess(max(r["valley_ratios"]), 0.2)
        self.assertGreater(min(row["purity"] for row in r["lines"]), 0.95)
        self.assertEqual(r["detected"], 6000)
        np.testing.assert_array_equal(a["counts"], np.bincount(a["pixel"], minlength=2048))
        self.assertAlmostEqual(r["ev_per_pixel"], 14.0 / r["dispersion_um_ev"])
        self.assertTrue(np.all(np.diff(a["reference_x_mm"]) > 0))
        # Shuffling the population keys must not move a single measured peak.
        wrong = eels.assess(r, dict(a, source_line=(a["source_line"] + 1) % 3))
        self.assertEqual(wrong["peaks"], r["peaks"])
        self.assertEqual(wrong["status"], "FAIL")

    def test_overlapping_sources_do_not_resolve(self):
        r, _ = eels.run(count=6000, spacing_ev=0.1)
        self.assertEqual(r["status"], "FAIL")
        self.assertEqual(len(r["peaks"]), 1)
        self.assertEqual(r["detected"], r["emitted"])

    def test_blades_block_but_do_not_change_positions(self):
        r, a = eels.run(count=6000, spacing_ev=1.0, centre_ev=1.0, slit_ev=0.9)
        self.assertEqual(r["status"], "SELECTED")
        self.assertEqual(r["events"]["slit"] + r["detected"], r["emitted"])
        mask = a["pixel"] >= 0
        np.testing.assert_array_equal(a["energy_ev"], self.hits["energy_ev"])
        np.testing.assert_array_equal(a["pixel"][mask], self.hits["pixel"][mask])
        for name in ("slit_x_mm", "slit_mid_mm"):
            self.assertTrue(np.all(abs(a[name][mask] - r["slit_centre_mm"]) <= 0.0005 * r["slit_gap_um"]))
        self.assertTrue(np.all(np.isnan(a["detector_x_mm"][~mask])))
        self.assertGreater(r["lines"][1]["detected"], 1800)
        self.assertLess(r["lines"][0]["passed_slit"] + r["lines"][2]["passed_slit"], 40)

    def test_sensor_finite_area_and_missing_positions(self):
        pixels, counts = eels.channels(
            [-2.0, -1.0, 0.0, 1.0, 2.0, np.nan, 0.5, -0.5],
            [0.0, 0.0, 0.5, -0.5, 0.0, 0.0, 0.501, -1.0],
            1.0,
            4,
            1.0,
        )
        np.testing.assert_array_equal(pixels, [0, 1, 2, 3, -1, -1, -1, -1])
        np.testing.assert_array_equal(counts, [1, 1, 1, 1])

    def test_unlabelled_input_and_mechanical_stop(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "beam.npz"
            states = np.zeros((4, 4))
            states[-1, 0] = self.report["aperture_mm"]
            energy = 300000.0 - np.array([0.0, 2.0, 4.0, 4.0])
            np.savez(path, entrance=states, energy_ev=energy, pixel=[999] * 4, source_line=[8] * 4)
            r, a = eels.measure(path)
            self.assertEqual(r["status"], "MEASURED")
            self.assertEqual(r["lines"], [])
            self.assertTrue(np.all(np.diff(a["pixel"][:3]) > 3))
            self.assertEqual(a["pixel"][3], -1)
            self.assertEqual(r["events"]["entrance"], 1)
            self.assertEqual(r["detected"], 3)
            saved = Path(folder) / "readout"
            eels.save_result(saved, r, a)
            verified, packet = eels.load_result(saved)
            self.assertEqual(verified["entrance_sha256"], r["entrance_sha256"])
            np.testing.assert_array_equal(packet["energy_ev"], energy)
            np.savez(path, entrance=states[-1:], energy_ev=energy[-1:])
            self.assertEqual(eels.measure(path)[0]["status"], "INCOMPLETE")

    def test_invalid_inputs(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.npz"
            for energies in ([1.0, 2.0], [np.nan], [0.0], [1j]):
                np.savez(path, entrance=np.zeros((1, 4)), energy_ev=energies)
                with self.assertRaises(ValueError):
                    eels.measure(path)
        for kwargs in (dict(count=-1), dict(voltage_kv=0.0), dict(slit_ev=-0.1), dict(angle_mrad=4.0)):
            with self.assertRaises(ValueError):
                eels.run(**kwargs)

    def test_archive_recounts_and_rejects_changed_inputs(self):
        with TemporaryDirectory() as folder:
            saved = Path(folder) / "measurement"
            eels.save_result(saved, self.report, self.hits)
            r, _ = eels.load_result(saved)
            meta = saved / "result.json"
            for changes in (dict(refine=True), dict(detected=0), dict(status="FAIL"), dict(sha256="0")):
                meta.write_text(json.dumps(dict(r, **changes)), encoding="utf8")
                with self.assertRaises(ValueError):
                    eels.load_result(saved)
            r["magnets"][0]["inputs_sha256"] = "stale"
            meta.write_text(json.dumps(r), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "assembly inputs"):
                eels.load_result(saved)
