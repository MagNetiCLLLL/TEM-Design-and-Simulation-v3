"""Magnetic EELS survey windows on the same projector reference and fixed mesh."""

import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from temsim.fem import eels, eels_joint, eels_mesh, eels_stable as stable
from temsim.fem.eels_magnets import inputs_sha256
from temsim.fem.eels_trace3d import JointFilter
from temsim.fem.eels_transport import layout, rigidity
from temsim.fem.eels_volume import DRIVES
from temsim.paths import project_root


class MagneticScanTests(TestCase):
    def setUp(self):
        self.meta = dict(eels_mesh.FIXED_METADATA, inputs_sha256=inputs_sha256())
        recipe = json.loads((project_root() / "configs/physics/eels_relay.json").read_text(encoding="utf8"))
        self.reference = recipe["reference_ev"]

    def currents(self, centre=None):
        return stable.installed(
            self.meta, self.reference, stable.HIGH_GAIN, strip_centre_loss_ev=centre
        )

    def test_all_windings_preserve_the_reference_orbit(self):
        original = self.currents()
        np.testing.assert_array_equal(self.currents(stable.CENTRE_LOSS_EV), original)
        for centre in (0.0, 0.62, 2.2, 3.8, 5.4, 7.0):
            shifted = self.currents(centre)
            np.testing.assert_allclose(
                shifted / rigidity(self.reference - centre),
                original / rigidity(self.reference - stable.CENTRE_LOSS_EV),
                rtol=1e-14, atol=0.0,
            )
            self.assertLess(shifted[0], original[0])

    def test_no_offset_on_a_different_focus_or_invalid_centre(self):
        for offset in (True, np.nan, np.inf, 300_000.0, "0.62"):
            with self.assertRaises(ValueError):
                self.currents(offset)
        with self.assertRaises(ValueError):
            stable.installed(self.meta, self.reference, 480, strip_centre_loss_ev=0.62)
        with self.assertRaisesRegex(ValueError, "strip offset"):
            JointFilter(self.meta, {}, self.reference, strip_centre_loss_ev=0.62)
        with self.assertRaisesRegex(ValueError, "strip offset"):
            eels_joint.expose(None, None, None, dispersion=480, stable_focus=True, strip_centre_loss_ev=0.62)

    def test_archive_uses_electromagnetic_setpoints_and_independent_pencils(self):
        # A linear pencil response isolates the energy convention from lens aberrations.
        centre = 7.0
        gain = stable._detail_gain(self.reference, centre)

        def pencils(states, energy):
            local_loss = self.reference - centre - energy
            trajectory = np.zeros((len(states), 6))
            trajectory[:, 3] = -0.008 * local_loss
            trajectory[:, 4] = gain * local_loss
            return trajectory, None

        beam = SimpleNamespace(
            geometry=layout(), energy_ev=self.reference, centre_loss_ev=centre, trace=pencils
        )
        r, _, a = eels.calibrate(beam)
        r.update(
            column=dict(reference_ev=self.reference), field=self.meta,
            target_um_ev=stable.HIGH_GAIN, stable_focus=True, corrected=True,
            path_step_mm=0.5, drives_a=dict(zip(DRIVES, self.currents(centre))),
        )
        stable.verify_strip(r, a)
        self.assertAlmostEqual(a["loss_axis_ev"].mean(), centre)
        for bad, data in (
            (dict(r, strip_centre_loss_ev=centre + 0.01), a),
            (dict(r, drives_a=dict(zip(DRIVES, self.currents()))), a),
            (dict(r, field=dict(self.meta, mesh_id="changed")), a),
            (r, dict(a, loss_axis_ev=a["loss_axis_ev"] - centre)),
            (r, dict(a, reference_loss_ev=a["reference_loss_ev"] + 0.01)),
        ):
            with self.assertRaises(ValueError):
                stable.verify_strip(bad, data)
