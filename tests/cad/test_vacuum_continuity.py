"""Vacuum continuity audit on real declarations and damaged immutable snapshots."""
from collections import Counter
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from temsim.cad.stage_holder import physical_liner_rows
from temsim.cad.vacuum_continuity import check_continuity
from temsim.cad.vacuum_tube import CONTINUOUS_TUBE_KEY, PROFILE, SLOT_KEYS
from temsim.column.module_assembly import module_vacuum_liners
from temsim.component_keys import ENERGY_FILTER_ENTRANCE_APERTURE
from temsim.manifest_editor import ManifestEditor
from temsim.paths import INSTRUMENT_CONFIG_ROOT


def _edited_module(assembly, module, **changes):
    edited = replace(module, geometry={**module.geometry, **changes})
    return replace(assembly, modules=tuple(edited if m is module else m for m in assembly.modules))


def _edited_part(assembly, key, **changes):
    def edit(part):
        if part.key != key:
            return part
        return replace(part, data={**part.data, **changes})
    return replace(assembly, parts=tuple(map(edit, assembly.parts)))


class TestVacuumContinuity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = []

        def visit(assembly):
            record = check_continuity(assembly)
            cls.records.append(record)
            if record["filter_handoff"]:
                cls.filtered = assembly
            elif assembly.modules[1].key == "column:c3_probecorrector":
                cls.base = assembly

        ManifestEditor(INSTRUMENT_CONFIG_ROOT).load_audited_catalog(visit_assembly=visit)

    def assert_error(self, assembly, detail):
        result = check_continuity(assembly)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["status"], "error", result)
        self.assertIn(detail, result["detail"])

    def test_all_real_paths_have_continuous_numerical_boundaries_but_open_questions(self):
        json.dumps(self.records, allow_nan=False)
        self.assertEqual(Counter(r["status"] for r in self.records), {"review": 84})
        self.assertEqual(Counter(r["minimum_bore_id_mm"] for r in self.records),
                         {0.5: 56, 1.0: 14, 4.0: 14})
        self.assertEqual(Counter(r["minimum_tube_wall_mm"] for r in self.records),
                         {0.12: 36, 5.72: 36, 6.72: 12})
        self.assertEqual(sum(r["filter_handoff"] for r in self.records), 42)
        self.assertEqual(sum(r["slot_count"] for r in self.records), 156)
        self.assertEqual(sum(bool(r["unverified_supports"]) for r in self.records), 72)
        for row in self.records:
            self.assertIn(row["start_z_mm"], (-6., -2.5))
            self.assertLess(row["physical_liner_count"], row["liner_count"])
            self.assertIn("beam_deflector", row["tube_restrictions"])
            self.assertIn("sealing is unverified", row["detail"])

    def test_physical_faces_follow_the_installed_blanker_and_column(self):
        counts = Counter()
        for row in self.records:
            *upstream, projector = row["joins"]
            overlaps = tuple(j["radial_overlap_mm"] for j in upstream)
            counts[overlaps] += 1
            self.assertEqual(row["unsupported_join_count"], len(upstream))
            self.assertEqual(row["component_join_count"], 1)
            self.assertEqual(row["max_radial_gap_mm"], -min(overlaps))
            self.assertEqual(projector["contact"], "component_boundary")
            self.assertIsNone(projector["downstream_id_od_mm"])
            self.assertIsNone(projector["radial_overlap_mm"])
            self.assertEqual(upstream[-1]["downstream_id_od_mm"], [5.76, 19.2])
        self.assertEqual(counts, {(-0.13,): 42, (-0.25, -0.63): 42})

    def test_edge_contact_and_finite_annular_seat_are_distinct(self):
        gun = self.base.modules[0]
        gun_rows = [s for s in self.base.vacuum_bore_segments if s.end_z_mm <= gun.exit_z_mm]
        tail = tuple(s for s in self.base.vacuum_liner_segments if s.start_z_mm >= gun.exit_z_mm)
        for thickness, contact in ((0.38, "edge_only"), (0.48, "annular_contact")):
            edited = _edited_module(self.base, gun, vacuum_liner_wall_thickness_mm=thickness)
            head = module_vacuum_liners(edited.modules[0], 0., gun_rows)
            record = check_continuity(replace(edited, vacuum_liner_segments=head + tail))
            self.assertEqual(record["status"], "review", record["detail"])
            self.assertEqual(record["joins"][0]["contact"], contact)
            self.assertEqual(record["unsupported_join_count"], int(contact == "edge_only"))

    def test_filter_handoff_is_a_limit_and_must_match_the_installed_branch(self):
        assembly = self.filtered
        inlet = assembly.part(ENERGY_FILTER_ENTRANCE_APERTURE)
        result = check_continuity(assembly)
        self.assertEqual(result["end_z_mm"], inlet.center_z_mm)
        self.assertLess(result["end_z_mm"], assembly.exit_z_mm)
        self.assertIn("curved branch", result["detail"])
        parts = tuple(p for p in assembly.parts if p.key != inlet.key)
        self.assert_error(replace(assembly, parts=parts), "energy filter handoff")
        parts += (replace(inlet, center_z_mm=float("nan")),)
        self.assert_error(replace(assembly, parts=parts), "finite")

    def test_missing_gapped_overlapping_and_invalid_bores_or_liners(self):
        for field in ("vacuum_bore_segments", "vacuum_liner_segments"):
            chain = getattr(self.base, field)
            self.assert_error(replace(self.base, **{field: chain[1:]}), "gap")
            self.assert_error(replace(self.base, **{field: chain[:-1]}), "coverage ends")
            for delta, detail in ((0.0001, "gap"), (-0.0001, "overlap")):
                damaged = replace(chain[1], start_z_mm=chain[1].start_z_mm + delta)
                self.assert_error(replace(self.base, **{field: (chain[0], damaged, *chain[2:])}), detail)
            for diameter, detail in ((float("nan"), "invalid span or ID"),
                                     (chain[0].inner_diameter_mm + .1, "inner_diameter_mm")):
                damaged = replace(chain[0], inner_diameter_mm=diameter)
                self.assert_error(replace(self.base, **{field: (damaged, *chain[1:])}), detail)

    def test_wrong_port_or_extra_conducting_wall(self):
        gun, *tail = self.base.modules
        modules = (replace(gun, exit_interface="wrong"), *tail)
        self.assert_error(replace(self.base, modules=modules), "interface identities")
        liners = self.base.vacuum_liner_segments
        first = replace(liners[0], outer_diameter_mm=liners[0].outer_diameter_mm + .1)
        self.assert_error(replace(self.base, vacuum_liner_segments=(first, *liners[1:])), "outer_diameter_mm")

    def test_missing_independent_liner_does_not_pass_with_an_intact_bore(self):
        rows = physical_liner_rows(self.base)
        with patch("temsim.cad.vacuum_continuity.physical_liner_rows", return_value=rows[1:]):
            self.assert_error(self.base, "independent liner material")

    def test_profile_and_upper_objective_must_match(self):
        damaged = _edited_part(self.base, "objective_upper_pole", pole_vacuum_connector_outer_diameter_mm=18.)
        self.assert_error(damaged, "connector")
        column = self.base.modules[1]
        profile = column.geometry[PROFILE]
        inner = next(s.inner_diameter_mm for s in self.base.vacuum_liner_segments if s.key == CONTINUOUS_TUBE_KEY)
        profile = ((profile[0][0], inner), *profile[1:])
        self.assert_error(_edited_module(self.base, column, **{PROFILE: profile}), "OD must exceed")

    def test_entry_slots_are_required_but_support_hardware_must_stay_outside(self):
        column = self.base.modules[1]
        keys = column.geometry[SLOT_KEYS]
        self.assert_error(_edited_module(self.base, column, **{SLOT_KEYS: keys[1:]}), "entry slots")
        damaged = _edited_part(self.base, "condenser_aperture_2", aperture_support_rod_start_y_mm=9.)
        self.assert_error(damaged, "rod and screw must remain outside")
        self.assertEqual(check_continuity(self.base)["unverified_supports"], [])
