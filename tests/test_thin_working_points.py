import unittest

from temsim.editable_auxiliary import _STATIONS
from temsim.thin_working_points import load_thin_working_points


def _default_nanoprobe_state():
    """Mirror the workbench start-up: Nanoprobe applied in unified, then thin selected."""
    from temsim.assembly_catalog import AssemblyCatalog
    from temsim.column.state_layout import apply_physical_layout_to_state
    from temsim.editable_optics import select_optics_mode
    from temsim.operating_modes import apply_operating_mode_pair
    from temsim.optics.column import default_state
    from temsim.simulation_modes import switch_mode

    catalog = AssemblyCatalog()
    selection = catalog.default_selection()
    state = default_state()
    catalog.apply(state, selection)
    switch_mode(state, "unified")
    apply_operating_mode_pair(state, "nano_probe", "diffraction",
                              column_name=selection.column, recording_name=selection.recording)
    apply_physical_layout_to_state(state)
    select_optics_mode(state, "thin")
    return state, selection


class ThinWorkingPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.point = load_thin_working_points()["nano_probe"]
        cls.state, cls.selection = _default_nanoprobe_state()

    def assert_working_point(self, state):
        surface = state.sample.upper_surface_z_mm
        for key, setting in self.point.lenses.items():
            row = state.thin_lens_planes[key]
            self.assertEqual(row["field_t"], setting.field_t, key)
            if setting.specimen_offset_mm is not None:
                self.assertAlmostEqual(row["z_mm"], surface + setting.specimen_offset_mm, places=9)
        hexapoles = [row for row in state.thin_lens_planes[_STATIONS].values()
                     if row["owner"] in self.point.hexapoles_off]
        self.assertEqual(len(hexapoles), len(self.point.hexapoles_off))
        for row in hexapoles:
            self.assertEqual((row["x"], row["y"]), (0., 0.))

    def test_objective_plane_sits_above_the_specimen(self):
        objective = self.point.lenses["objective_lens"]
        self.assertLess(objective.specimen_offset_mm, 0.)

    def test_first_thin_entry_uses_the_thin_working_point(self):
        self.assert_working_point(self.state)

    def test_preset_in_thin_mode_restores_the_working_point(self):
        from temsim.editable_optics import set_thin_lens
        from temsim.operating_modes import apply_operating_mode_pair

        # The preset leaves the shared state at the working point again.
        state = self.state
        set_thin_lens(state, "condenser_lens_3", field_t=0.05)
        set_thin_lens(state, "objective_lens", z_mm=state.sample.upper_surface_z_mm)
        apply_operating_mode_pair(state, "nano_probe", "diffraction",
                                  column_name=self.selection.column,
                                  recording_name=self.selection.recording)
        self.assert_working_point(state)

    def test_other_columns_are_not_changed(self):
        from copy import deepcopy
        from temsim.thin_working_points import apply_thin_working_point

        state = self.state
        before = deepcopy(state.thin_lens_planes)
        self.assertIsNone(apply_thin_working_point(state, "nano_probe", column_name="C3"))
        self.assertEqual(state.thin_lens_planes, before)


if __name__ == "__main__":
    unittest.main()
