"""Live tuning must not alias payload branches between product signatures."""
from copy import deepcopy
import unittest

import numpy as np

from temsim.calculation_cache import _calculation_signatures_from_payload, _drop_runtime_solver_state
from temsim.immutable_json import canonical_json_bytes, freeze_json


class LiveCacheScopeTests(unittest.TestCase):
    def test_wave_and_scan_branches_are_private(self):
        data = {
            "sample": {"wave_objective_aperture_strategy": "A"},
            "vacuum_map": {"pumping": {"speed": 5}},
            "corrector_elements": [{"key": "ac_deflector", "scan_enabled": False, "scan_frame_period_s": 1.}],
        }
        original = deepcopy(data)
        view = _drop_runtime_solver_state(data)
        self.assertNotIn("pumping", view["vacuum_map"])
        first = _calculation_signatures_from_payload(view)
        self.assertEqual(first, _calculation_signatures_from_payload(view))
        self.assertEqual(data, original)
        self.assertEqual(view["corrector_elements"], original["corrector_elements"])
        self.assertEqual(view["sample"], original["sample"])
        view["sample"]["wave_objective_aperture_strategy"] = "B"
        other = _calculation_signatures_from_payload(view)
        self.assertEqual(first["wave_source"], other["wave_source"])
        self.assertNotEqual(first["wave"], other["wave"])
        view["corrector_elements"][0]["scan_frame_period_s"] = 2.
        changed = _calculation_signatures_from_payload(view)
        self.assertEqual(other["column"], changed["column"])
        self.assertNotEqual(other["scan_ray_paths"], changed["scan_ray_paths"])

    def test_fast_scalars_preserve_canonical_payload_and_validation(self):
        data = {"b": (-0., np.int64(4), True, None), "a": np.float64(.25)}
        encoding = b'{"a":0.25,"b":[-0.0,4,true,null]}'
        self.assertEqual(canonical_json_bytes(data), encoding)
        self.assertEqual(canonical_json_bytes(freeze_json(data)), encoding)
        for value in (float("inf"), float("-inf"), float("nan"), np.float32("nan")):
            with self.assertRaises(ValueError):
                canonical_json_bytes({"float": value})
        with self.assertRaises(ValueError):
            canonical_json_bytes({1: "one", "1": "ambiguous"})
