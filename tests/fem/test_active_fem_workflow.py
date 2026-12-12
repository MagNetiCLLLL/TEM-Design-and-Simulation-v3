"""Regressions for method isolation and current FEM working points."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from temsim.editable_optics import select_optics_mode
from temsim.fem.profiles import validate_active_fem_profile
from temsim.fem.lens_scan_fields import retune_table
from temsim.optics.column import default_state
from temsim.optics.model import State
from temsim.physics.fem_column_geometry import column_grid


class ActiveFEMWorkflowTests(unittest.TestCase):
    def test_ideal_coils_ignore_imported_fem_currents(self):
        state = default_state()
        state.ideal_coil_inputs = {
            "_fem_excitation": {"current_A": {"objective_lens/lower": -8.0}},
            "objective_lens": {"current_a": -8.0, "pack_currents_a": [-8.0, -9.0],
                               "current_source": "FEM winding", "windings": {}},
            "condenser_lens_1": {"current_a": 2.0, "current_source": "User"},
        }
        with patch("temsim.fem.profiles.load_profile", side_effect=AssertionError("FEM profile read")):
            select_optics_mode(state, "coil")
        self.assertEqual(state.ideal_coil_inputs, {
            "objective_lens": {"windings": {}},
            "condenser_lens_1": {"current_a": 2.0, "current_source": "User"},
        })
        legacy = state.to_dict()
        legacy["ideal_coil_inputs"]["objective_lens"].update(current_a=-8., current_source="FEM winding")
        self.assertEqual(State.from_dict(legacy).ideal_coil_inputs, state.ideal_coil_inputs)

    def test_legacy_fem_receipt_cannot_start_current_transport(self):
        profile = {"solution_sha256": "test", "assets": {}}
        with (patch("temsim.fem.profiles.input_file"),
              patch("temsim.fem.profiles.load_profile", return_value={"solution_sha256": "test"})):
            with self.assertRaisesRegex(ValueError, "Rebuild FEM fields"):
                validate_active_fem_profile(profile)

    def test_column_refinement_preserves_interfaces_and_resolves_field_samples(self):
        reference = np.array([0.45, 0.5, 0.50007, 0.502])
        knots = np.array([0.499 + i * .00025 for i in range(15)])
        # Choose an axial range after the additional diagnostic planes.
        shift = .7
        reference += shift
        knots += shift
        grid = column_grid(reference, 0.45 + shift, magnetic_z_m=knots)
        np.testing.assert_array_equal(grid[np.searchsorted(grid, reference)], reference)
        local = grid[(grid >= reference[1]) & (grid <= reference[-1])]
        self.assertLessEqual(np.diff(local).max(), .000125 + 1e-10)
        self.assertGreater(np.diff(local).min(), 1e-10)

    def test_scan_only_rescales_the_windings_and_planes_of_selected_lens(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "windings.npz"
            # Two objective packs overlap at plane 1. The other lens stays unchanged.
            def field(values):
                return np.asarray(values, dtype=float)[:, None, None, None]

            np.savez_compressed(path, lower=field([1., 2.]), upper=field([3., 4.]))
            table = {"field_sha": np.array("nominal"), "polar_field_T": field([1., 15., 4., 13.])}
            drives = {"objective/lower": 2., "objective/upper": 2., "condenser/coil": 3.}
            rows = {
                "objective/lower": {"current_a": 2., "column": {"key": "lower", "start": 0, "stop": 2}},
                "objective/upper": {"current_a": 2., "column": {"key": "upper", "start": 1, "stop": 3}},
                "condenser/coil": {"current_a": 3.},
            }
            with (patch("temsim.fem.lens_scan_fields.input_file", return_value=path),
                  patch("temsim.fem.lens_scan_fields.load_bore_table", return_value=table),
                  patch("temsim.fem.lens_scan_fields.load_profile",
                        return_value={"hard_edge_lens": {"contributions": rows}})):
                result = retune_table({"current_A": drives}, {
                    "lens": "objective", "current_a": 4., "baseline_a": 2., "solution_sha256": "adjusted",
                }, "column")
            np.testing.assert_array_equal(result["polar_field_T"], field([2., 20., 8., 13.]))
            self.assertEqual(str(result["field_sha"]), "adjusted")
