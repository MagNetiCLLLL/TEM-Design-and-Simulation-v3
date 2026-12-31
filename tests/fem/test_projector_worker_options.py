"""Check the material option from each FEM worker up to its projector entry point."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from temsim.fem import projector
from temsim.fem.projector_options import check_projector_model, plot_suffix
from tools.nanoprobe_total_field import projector_trace, si110_image, tem_camera


class ProjectorWorkerOptionTests(unittest.TestCase):
    def test_each_worker_requests_the_selected_model_without_fallback(self):
        # Stop at the projector and let its failure propagate. No multislice or
        # trajectory results should be saved under a different material model.
        def parallel_beam(directory, profile):
            return {"illumination": {"mode": "micro_probe"}}, {"end": [[0.] * 4] * 16, "current_uA": [1.e-9] * 16}

        self.enterContext(patch.object(projector, "trial_trace", parallel_beam))
        self.enterContext(patch.object(si110_image, "trial_trace",
                                       return_value=({"illumination": {"mode": "nano_probe"}}, {})))
        workers = (
            (projector_trace, projector_trace, "project_bundle", ["--reference"]),
            (si110_image, si110_image, "solve_projector", ["--illumination", "trial"]),
            (tem_camera, projector, "solve_projector", ["--mode", "diffraction", "--illumination", "trial"]),
            (tem_camera, projector, "solve_projector", ["--mode", "imaging", "--illumination", "trial"]),
        )
        for worker, module, name, args in workers:
            for enabled, compact in ((False, False), (False, True), (True, False), (True, True)):
                with (self.subTest(worker=worker.__name__, args=args, nonlinear=enabled, compact=compact),
                      redirect_stdout(StringIO()),
                      TemporaryDirectory() as root, patch.object(worker, "limit_worker"),
                      patch.object(worker, "validate_active_fem_profile"),
                      patch.object(module, name, side_effect=ValueError("Test projector failure")) as solve):
                    argv = [str(Path(root) / "run"), *args]
                    if enabled:
                        argv.append("--nonlinear-projector")
                    if compact:
                        argv.append("--compact-projector")
                    with self.assertRaisesRegex(ValueError, "Test projector failure"):
                        worker.main(argv)
                    solve.assert_called_once()
                    self.assertIs(solve.call_args.kwargs["nonlinear"], enabled)
                    self.assertIs(solve.call_args.kwargs["compact"], compact)

    def test_linear_compact_requires_a_normalized_linear_field(self):
        field = dict(schema="fem-projector-field-v1", material_model="linear", compact=True,
                     shape_normalization="isolated_bz2_integral")
        receipt = {"field": field}
        check_projector_model(receipt, "compact_linear")
        self.assertIn("no saturation", plot_suffix(receipt))
        for model in ("linear", "nonlinear", "compact"):
            with self.assertRaises(ValueError):
                check_projector_model(receipt, model)
        for key in field:
            invalid = field.copy()
            del invalid[key]
            with self.assertRaises(ValueError):
                plot_suffix({"field": invalid})
        for change in (dict(schema="unknown"), dict(compact=False), dict(material_model="nonlinear"), dict(saturation=True),
                       dict(shape_normalization="peak")):
            with self.assertRaises(ValueError):
                plot_suffix({"field": dict(field, **change)})

    def test_compact_windings_must_match_equivalent_drives(self):
        gains = dict(OL=1., DL=.5, IL=2., P1=.8, P2=1.3)
        field = dict(schema="fem-projector-field-v1", material_model="linear", compact=True,
                     shape_normalization="isolated_bz2_integral", coil_a_per_input_a=gains)
        cal = dict(currents_a=dict.fromkeys(gains, 2.), coil_currents_a={k: 2*g for k, g in gains.items()})
        receipt = dict(field=field, calibration=cal)
        check_projector_model(receipt, "compact_linear")
        cal["coil_currents_a"]["P1"] = 2.
        with self.assertRaisesRegex(ValueError, "matched field drives"):
            check_projector_model(receipt, "compact_linear")
        del cal["coil_currents_a"]
        with self.assertRaisesRegex(ValueError, "Incomplete compact winding"):
            check_projector_model(receipt, "compact_linear")

    def test_reject_unknown_models_or_crossed_designs(self):
        check_projector_model({}, "linear")
        trial = {"field": {"compact": True, "material_model": "nonlinear"}}
        check_projector_model(trial, "compact")
        self.assertIn("design trial", plot_suffix(trial))
        for model in ("linear", "nonlinear", "compact_linear"):
            with self.assertRaises(ValueError):
                check_projector_model(trial, model)
        for field in ({"compact": True}, {"compact": "false"}, {"material_model": "unknown"}, None):
            with self.assertRaises(ValueError):
                check_projector_model({"field": field}, "linear")

    def test_nonlinear_field_must_match_the_recorded_calibration(self):
        field = {"schema": "fem-nonlinear-projector-v1", "material_model": "nonlinear",
                 "compact": True, "current_A": {"P2": 3.}}
        receipt = {"field": field, "calibration": {"currents_a": {"P2": 3.}}}
        check_projector_model(receipt, "compact")
        receipt["calibration"]["currents_a"]["P2"] = 4.
        with self.assertRaises(ValueError):
            check_projector_model(receipt, "compact")
        receipt["calibration"]["currents_a"]["P2"] = 3.
        del field["compact"]
        with self.assertRaises(ValueError):
            check_projector_model(receipt, "nonlinear")
