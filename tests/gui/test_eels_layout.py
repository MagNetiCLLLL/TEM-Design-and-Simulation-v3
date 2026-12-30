"""Exercise the actual filter assembly and its two distinct Qt views."""

from dataclasses import replace
import unittest

from PySide6.QtWidgets import QApplication

from temsim.assembly.catalog import AssemblyCatalog
from temsim.gui.diagnostic_tabs import EnergyFilterView
from temsim.gui.eels_cutaway import SpectrometerAssembly
from temsim.optics.column import default_state


class EelsLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_assembly_cutaway_is_selectable_and_does_not_cover_rays(self):
        catalog = AssemblyCatalog()
        state = default_state()
        option = next(o for o in catalog.recording_systems if o.properties["energy_filter"])
        catalog.apply(state, replace(catalog.default_selection(), recording=option.name))
        view = EnergyFilterView(show_rays=False)
        self.addCleanup(view.close)
        view.display_geometry(state)
        self.assertTrue(view.filter_assembly.isEnabled())
        dialog = SpectrometerAssembly(state, view)
        self.addCleanup(dialog.close)
        dialog.component.setCurrentIndex(dialog.component.findData("energy_filter_multipole_04"))
        self.assertEqual(len(dialog.view._meshes), 24)
        dialog.shell.setChecked(True)
        dialog.section.setChecked(False)
        dialog.view.set_axial_view()
        self.assertEqual(len(dialog.view._meshes), 25)
        self.assertFalse(dialog.view._section)
        self.assertEqual(len(view._multipole_housing_items), 20)
        self.assertEqual(len(view._prism_clear_aperture_items), 2)
        keys = [view._selectable_item_keys[id(item)] for item in view._filter_hardware_items]
        self.assertEqual(keys.count("energy_filter_tapered_prism"), 4)
        self.assertEqual(keys.count("energy_filter_slit"), 4)
        for element in state.energy_filter.multipoles:
            self.assertEqual(keys.count(element.key), 2)

        rays = EnergyFilterView(show_rays=True)
        self.addCleanup(rays.close)
        rays.display_geometry(state)
        self.assertFalse(rays._filter_hardware_items)
        self.assertFalse(rays._multipole_housing_items)
        self.assertTrue(rays._reference_plane_items)
        catalog.apply(state, catalog.default_selection())
        view.display_geometry(state)
        self.assertFalse(view.filter_assembly.isEnabled())
        self.assertFalse(view._filter_hardware_items)
        self.assertFalse(view._selectable_item_keys)
