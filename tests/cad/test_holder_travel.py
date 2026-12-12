"""Real column sweeps, folded poses and faults in the side-entry path."""
import json
import math
import unittest

from temsim.cad.assembly_step import find_overlaps
from temsim.cad.catalog import posed_solids
from temsim.cad.geometry import SolidSpec, box
from temsim.cad.holder_travel import _sweep_check, travel_checks
from temsim.module_manifest import read_document
from temsim.paths import INSTRUMENT_CONFIG_ROOT


def column(path):
    return {p["key"]: p for p in read_document(path)["parts"]}


class HolderTravelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = INSTRUMENT_CONFIG_ROOT / "column"
        cls.rows = column(cls.root / "C3_ProbeCorrector.toml")
        cls.holder = cls.rows["sample_holder"]
        cls.parts = {s.region: s for s in posed_solids(cls.holder, cls.rows)}

    def test_real_columns_include_the_installed_fixed_hardware(self):
        paths = sorted(self.root.glob("*.toml"))
        self.assertEqual(len(paths), 7)
        for path in paths:
            with self.subTest(variant=path.stem):
                rows = column(path)
                sweep, alpha = travel_checks(rows)
                json.dumps([sweep, alpha], allow_nan=False)
                self.assertEqual(sweep["check"], "holder_retraction_sweep")
                self.assertEqual(sweep["status"], "pass", sweep)
                self.assertEqual(sweep["retraction_mm"], [0., 400.])
                self.assertEqual(sweep["overlaps"], [])
                self.assertIn("eds_detector_system", sweep["fixed_keys"])
                self.assertIn("objective_aperture", sweep["fixed_keys"])
                bridge = path.stem == "C3_ProbeCorrector"
                self.assertEqual("objective_yoke_bridge" in sweep["fixed_keys"], bridge)
                self.assertEqual(sweep["fixed_solid_count"], 34 if bridge else 33)
                self.assertEqual(alpha["check"], "holder_alpha_trial")
                self.assertEqual(alpha["status"], "review")
                self.assertAlmostEqual(alpha["value_mm"], .8)
                angle = math.radians(alpha["envelope_contact_deg"])
                self.assertAlmostEqual(.6*math.cos(angle) + 2.5*math.sin(angle), 1.4)
                self.assertEqual([t["alpha_deg"] for t in alpha["trials"]], [-30., 30.])
                for trial in alpha["trials"]:
                    self.assertAlmostEqual(trial["volume_mm3"], .538501111, places=6)

    def test_midstroke_obstacle_is_missed_by_both_endpoints(self):
        z = self.holder["local_center_z_mm"]
        obstacle = SolidSpec("fixture", "body", "insulator", box((350., 0., z), (1., 1., 1.)))
        for x in (0., 400.):
            holder = dict(self.holder, holder_retraction_mm=x)
            self.assertEqual(find_overlaps(posed_solids(holder, self.rows), against=[obstacle]), [])
        result = _sweep_check(self.holder, self.parts, 400., {"fixture": [obstacle]})
        self.assertEqual(result["status"], "error")
        regions = {o["pair"][0] for o in result["overlaps"]}
        self.assertEqual(regions, {"sample_holder/tip_envelope", "sample_holder/shaft", "sample_holder/handle"})

    def test_tip_box_corner_is_an_unconfirmed_collision(self):
        z = self.holder["local_center_z_mm"]
        corner = SolidSpec("fixture", "body", "insulator", box((-2., 2., z), (.1, .1, .1)))
        self.assertEqual(find_overlaps(self.parts.values(), against=[corner]), [])
        result = _sweep_check(self.holder, self.parts, 400., {"fixture": [corner]})
        self.assertEqual(result["status"], "review")
        self.assertEqual(len(result["overlaps"]), 1)

    def test_narrowed_port_is_detected_even_with_saved_slider_retracted(self):
        holder = dict(self.holder, holder_retraction_mm=400.)
        stage = dict(self.rows["sample_stage"], stage_port_inner_diameter_mm=6.8)
        sweep, alpha = travel_checks(dict(self.rows, sample_holder=holder, sample_stage=stage))
        self.assertEqual(holder["holder_retraction_mm"], 400.)
        self.assertEqual(sweep["status"], "error")
        self.assertIn(["sample_holder/shaft", "sample_stage/port"], [o["pair"] for o in sweep["overlaps"]])
        self.assertGreater(alpha["trials"][0]["volume_mm3"], 0.)

    def test_bad_axis_or_travel_cannot_produce_a_pass(self):
        for changes in (dict(holder_insertion_direction=1), dict(holder_maximum_retraction_mm=-1.),
                        dict(holder_maximum_retraction_mm=float("nan"))):
            with self.assertRaises(ValueError):
                travel_checks(dict(self.rows, sample_holder=dict(self.holder, **changes)))
