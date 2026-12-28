"""Nonlinear fixed-field safety, numerical tangent and instrument checks."""
import json
import unittest
import numpy as np

from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector import solve_projector, verify_projector
from temsim.fem.projector_calibration import calibrate, transport
from temsim.fem.projector_field import projector_field
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_nonlinear import OperatingPoint, _materials, calibrate_nonlinear, circuit
from temsim.fem.projector_transport import ProjectorTransport
from temsim.physics.coupled_magnetostatics import CoupledCircuit
from temsim.physics.nonlinear_magnetostatics import prepared_mesh, solve_nonlinear


class CircuitTests(unittest.TestCase):
    def setUp(self):
        grid = tuple(np.linspace(0.,.06,17))
        self.mesh = mesh = prepared_mesh(grid,grid)
        r,z = mesh.centres.T
        self.iron = (r>.03) & (r<.045)
        self.j = np.array([(r<.02)*(z<.03),(r<.02)*(z>.03)],float)*1.e7
        self.data = dict(b_t=[0.,.05,.15,.6,5.],h_a_per_m=[0.,120.,900.,50000.,3500000.],
                         label="Numerical test", source_url="synthetic", source_sha256="0"*64)
        self.circuit = CoupledCircuit(mesh,self.iron.astype(int)-1,dict(test=self.data),self.j)

    def test_independent_nonlinear_solve_and_reversal(self):
        state = self.circuit.solve([1.2,.4])
        ref = solve_nonlinear(self.mesh.r,self.mesh.z,lambda r,z:self.iron.astype(int)-1,
                              lambda r,z:1.2*self.j[0]+.4*self.j[1],[self.data],relative_tolerance=1.e-9)
        self.assertAlmostEqual(state.peaks_t["test"],ref.peak_material_t,places=7)
        np.testing.assert_allclose(self.circuit.solve([-1.2,-.4]).potential,-state.potential,atol=1.e-12)
        np.testing.assert_allclose(state.potential.reshape(ref.a_phi_tm.shape),ref.a_phi_tm,
                                   rtol=2.e-7,atol=1.e-12)
        doubled = self.circuit.solve([2.4,.8])
        self.assertFalse(np.allclose(self.circuit.flux(doubled.potential),
                                     2*self.circuit.flux(state.potential),rtol=1.e-5,atol=1.e-9))
        self.assertEqual(np.max(abs(self.circuit.solve([0.,0.]).potential)),0.)

    def test_exact_tangent_on_both_drives(self):
        state = self.circuit.solve([1.2,.4],tolerance=1.e-10)
        for j,step in enumerate(np.eye(2)*1.e-5):
            high,low = [self.circuit.solve(state.currents+d,initial=state.potential,tolerance=1.e-11)
                        for d in (step,-step)]
            np.testing.assert_allclose((high.potential-low.potential)/2.e-5,state.derivative[:,j],
                                       rtol=1.e-5,atol=1.e-11)

    def test_reject_out_of_range_and_pack_overlap(self):
        with self.assertRaisesRegex(ValueError,"data range"):
            self.circuit.solve([1000.,1000.])
        with self.assertRaisesRegex(ValueError,"overlap"):
            CoupledCircuit(self.mesh,self.iron.astype(int)-1,dict(test=self.data),np.ones_like(self.j))
        with self.assertRaises(ValueError):
            self.circuit.solve([np.nan,0.])

    def test_two_distinct_pinned_material_curves(self):
        keys = ("armco_pure_iron", "permenorm_5000_h2")
        materials = _materials(load_profile(default_fem_profile()), {k:dict(material=k) for k in keys})
        labels = np.where(self.iron, (self.mesh.centres[:,1]>.03).astype(int), -1)
        solver = CoupledCircuit(self.mesh, labels, materials, self.j)
        state = solver.solve([.2,.15])
        self.assertEqual(set(state.peaks_t), set(keys))
        for key in keys:
            self.assertGreater(state.peaks_t[key], 0.)
            self.assertLess(state.peaks_t[key], materials[key]["b_t"][-1])
        self.assertLess(state.relative_residual,1.e-8)


class NonlinearProjectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_profile(default_fem_profile())
        cls.g = projector_geometry(cls.p,"camera",objective_um=30.)
        cls.ref = projector_field(cls.p,cls.g.detector_z_mm)

    def test_compact_branch_keeps_incident_ol_and_rejects_rescaling(self):
        field, solution = calibrate_nonlinear(self.p,self.ref,self.g,"imaging",target=400000.,
            objective_a=-11.714,energy_ev=300000.,pitch_mm=1.5,compact=True)
        self.assertAlmostEqual(field.bz_t[0],self.ref.bz_t_per_a[0,0]*-11.714)
        self.assertTrue(field.meta["compact"])
        self.assertEqual(field.meta["material_model"],"nonlinear")
        self.assertLess(field.meta["mesh"]["relative_residual"],1.e-8)
        for m in field.meta["materials"].values():
            self.assertLess(m["peak_T"],m["limit_T"])
        self.assertAlmostEqual(abs(solution.a[-1]),400000.,delta=.01)
        tracer = ProjectorTransport(field,self.g,solution.currents_a,subdivide=2)
        self.assertEqual(verify_projector(tracer,solution)["status"],"PASS")
        alt = dict(solution.currents_a,P1=solution.currents_a['P1']+.001)
        with self.assertRaisesRegex(ValueError,"rescaled"):
            transport(field,self.g,alt)
        with self.assertRaisesRegex(ValueError,"rescaled"):
            ProjectorTransport(field,self.g,alt)
        with self.assertRaisesRegex(ValueError,"solved again"):
            calibrate(field,self.g,"imaging")
        json.dumps(field.meta,allow_nan=False)

    def test_installed_diffraction_resolves_edge_and_conserves_symmetry(self):
        g = projector_geometry(self.p,"camera")
        field, sol = calibrate_nonlinear(self.p,self.ref,g,"diffraction",target=500.,
            objective_a=-11.714,energy_ev=300000.,pitch_mm=1.5,compact=False)
        self.assertEqual(len(field.edge_positions_mm),8)
        self.assertAlmostEqual(abs(sol.b_mm[-1]),500.,delta=.001)
        tr = ProjectorTransport(field,g,sol.currents_a)
        self.assertEqual(verify_projector(tr,sol)["status"],"PASS")
        states = np.array([[0.,0.,.006,0.],[0.,0.,-.006,0.]])
        result = tr.trace(states,300000.,canonical=True)
        self.assertTrue(result.hit.all())
        np.testing.assert_allclose(result.final_mm.sum(axis=0),0.,atol=1.e-10)

    def test_no_auto_switch_or_hidden_geometry_write(self):
        before = json.dumps(self.p,sort_keys=True)
        report = load_profile(input_file(self.p, "result"))
        _, receipt = solve_projector(self.p, report, "imaging", "camera", target=400000.,
                                     objective_um=30., compact=True)
        field, cal = receipt["field"], receipt["calibration"]
        self.assertEqual(field["material_model"], "linear")
        self.assertFalse(field["saturation"])
        self.assertEqual(receipt["validation"]["status"], "PASS")
        self.assertAlmostEqual(receipt["validation"]["a_norm"], 400000., delta=.01)
        for name, value in cal["coil_currents_a"].items():
            self.assertEqual(value, cal["currents_a"][name] * field["coil_a_per_input_a"][name])
        with self.assertRaises(ValueError):
            circuit(self.p,.1)
        op = OperatingPoint(self.p,self.ref,self.g,-11.714,300000.,2.,compact=True)
        self.assertEqual(before,json.dumps(self.p,sort_keys=True))
        self.assertFalse(np.any(op.use & (self.ref.bz_t_per_a[:,0]!=0)))
        self.assertEqual(set(op.solver.curves),{"armco_pure_iron"})


if __name__=="__main__":
    unittest.main()
