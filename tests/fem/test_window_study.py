"""Recompose tiny synthetic winding tables and compare with windowing the raw fields."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from temsim.fem.lens_scan_fields import C2_RESPONSE, c2_reference, load_bore_table
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.window_study import WindowStudy
from temsim.physics.hard_edge_lens import decay_length_mm, window_mask, windowed_field


C1 = "condenser_lens_1/physical-pack-0"
C2 = "condenser_lens_2/physical-pack-1"
OBJ = ("objective_lens/physical-pack-4", "objective_lens/physical-pack-5")


class WindowStudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.z = np.linspace(.45, .49, 161)
        self.r = np.array([0., .0003, .0007, .0012])
        self.angles = np.arange(8) * 2 * np.pi / 8
        self.nominal = {C1: -6., C2: 0., OBJ[0]: 3., OBJ[1]: 3.}
        self.profile = dict(current_A=self.nominal, assets={}, solution_sha256="solution",
                            refinement=dict(magnetic=dict(material_model="linear", relative_residual=1e-6)))
        shape = len(self.z), len(self.r), len(self.angles), 3
        rng = np.random.default_rng(35)
        self.raw = {key: rng.normal(size=shape) for key in self.nominal}
        self.edge = dict(decomposition="linear-winding-superposition-v1",
                         windowing="divergence-free-vector-potential-v1",
                         residual_fraction=.001, edge_smoothing_mm=0.,
                         shield_planes_from_tip_mm=[450.], windows=[], contributions={})
        # Keep the field tables synthetic but use real module identities so the
        # shared tip and specimen-stage definitions undergo normal validation.
        installed = load_profile(default_fem_profile())["assets"]
        for name, asset in installed.items():
            if name.endswith("_manifest") or name.startswith("linked/"):
                self.profile["assets"][name] = asset
        for name in ("starting_refinement", "solution_receipt", "gun_table"):
            self.document(name, {})
        self.document("geometry_recipe", dict(current_A=self.nominal,
                      recipe=dict(sources={k: dict(kind="round") for k in self.nominal})))
        total = np.zeros(shape)
        basis = {}
        for i, (key, amps) in enumerate(self.nominal.items()):
            if amps == 0.:
                continue
            window, (lo, hi, samples) = self.direct(key)
            total[lo:hi] += samples
            self.edge["windows"].append(window)
            self.edge["contributions"][key] = dict(current_a=amps, column=dict(start=lo, stop=hi, key=str(i)))
            basis[str(i)] = samples
        self.edge["basis_sha256"] = self.archive("winding_basis", **basis)
        column_sha = self.archive("column_table", field_sha="solution", z_m=self.z, radii_m=self.r,
                                  polar_field_T=total, cylinder_stencil="preserved")
        self.document("table_receipt", dict(solution_sha256="solution", hard_edge_lens=self.edge,
                      column_table_sha256=column_sha, azimuth_nodes=len(self.angles),
                      gun_table_sha256=self.profile["assets"]["gun_table"]["sha256"]))
        self.table = load_bore_table(self.profile, "column")

    def direct(self, key, residual=.001, smoothing=0.):
        radius, start = (2., 456.) if key in (C1, C2) else (1.5, 485.1)
        length = decay_length_mm(radius, residual)
        window = dict(source=key, gap_from_tip_mm=[start, start+2.],
                      bore_radius_mm=radius, decay_length_mm=length,
                      window_from_tip_mm=[start-length, start+2.+length])
        mask = window_mask(self.z, [window], [450.], smoothing)
        return window, windowed_field(self.raw[key], self.z, self.r, self.angles, mask)

    def register(self, name, path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.profile["assets"][name] = dict(path=str(path), sha256=digest)
        return digest

    def document(self, name, data):
        path = self.root / (name + ".json")
        path.write_text(json.dumps(data), encoding="utf-8")
        return self.register(name, path)

    def archive(self, name, **data):
        path = self.root / (name + ".npz")
        np.savez(path, **data)
        return self.register(name, path)

    def install_unit(self):
        window, (start, stop, samples) = self.direct(C2)
        digest = self.archive("c2-unit-field", column=samples)
        self.document("c2-unit-field", dict(
            schema=C2_RESPONSE, reference=c2_reference(self.profile), winding=C2,
            window=window, basis_sha256=digest, relative_residual=1e-10,
            contribution=dict(current_a=1., column=dict(key="column", start=start, stop=stop))))

    def test_nominal_is_bit_exact_and_detached(self):
        study = WindowStudy(self.profile, self.table)
        original = self.table["polar_field_T"]
        for result in (study.compose(), study.compose(study.currents)):
            self.assertEqual(str(result["field_sha"]), "solution")
            self.assertEqual(result["polar_field_T"].tobytes(), original.tobytes())
            self.assertFalse(np.shares_memory(result["polar_field_T"], original))
        np.testing.assert_array_equal(study.axial(), original[:, 0, 0, 2])
        self.assertNotIn(C2, study.windows)
        self.assertNotIn(C2, study.currents)
        json.dumps(study.summary(), allow_nan=False)

    def test_narrowing_and_current_changes_match_raw_vector_windowing(self):
        self.install_unit()
        study = WindowStudy(self.profile, self.table)
        self.assertEqual(study.currents, self.nominal)
        updates = {C1: 1.5, C2: -2., OBJ[0]: -3., OBJ[1]: -3.}
        identities = set()
        # Include a one-node shift, shared gap, a smoothed edge and a clipped objective.
        for residual, smoothing in ((.001, 0.), (.00125, 0.), (.01, 0.), (.02, 1.), (.5, .25)):
            expected = np.zeros_like(self.table["polar_field_T"])
            for key, nominal in self.nominal.items():
                _, (lo, hi, raw) = self.direct(key, residual, smoothing)
                expected[lo:hi] += raw * (updates[key] / (nominal or 1.))
            settings = dict(residual_fraction=residual, smoothing_mm=smoothing)
            result = study.compose(updates, **settings)
            self.assertEqual(str(result["cylinder_stencil"]), "preserved")
            np.testing.assert_allclose(result["polar_field_T"], expected, rtol=1e-12, atol=1e-13)
            np.testing.assert_array_equal(study.axial(updates, **settings), result["polar_field_T"][:, 0, 0, 2])
            identities.add(str(result["field_sha"]))
        self.assertEqual(len(identities), 5)
        np.testing.assert_array_equal(study.axial(), self.table["polar_field_T"][:, 0, 0, 2])

    def test_bad_overrides_and_lost_support_are_rejected(self):
        study = WindowStudy(self.profile, self.table)
        for updates in ({C2: .1}, {"missing": 1.}, {C1: float("nan")}, {C1: True}, {C1: "1"},
                        {OBJ[0]: 1.}, {OBJ[0]: 3., OBJ[1]: -3.}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                study.axial(updates)
        for residual, smoothing in ((1e-4, 0.), (.001, .001), (.01, 2.), (.01, -1.), (1., 0.), (.1, np.inf)):
            with self.subTest(residual=residual, smoothing=smoothing), self.assertRaises(ValueError):
                study.compose(residual_fraction=residual, smoothing_mm=smoothing)

    def test_refuses_foreign_basis_or_table(self):
        with self.assertRaisesRegex(ValueError, "linear"):
            WindowStudy(self.profile, dict(self.table, field_sha="another"))
        wrong = dict(self.table, polar_field_T=np.zeros_like(self.table["polar_field_T"]))
        with self.assertRaisesRegex(ValueError, "reproduce"):
            WindowStudy(self.profile, wrong)
        self.install_unit()
        np.savez(self.root / "c2-unit-field.npz", column=np.empty(0))
        with self.assertRaisesRegex(ValueError, "checksum"):
            WindowStudy(self.profile, self.table)
