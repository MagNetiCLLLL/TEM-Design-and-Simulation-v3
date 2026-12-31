"""Independent nonlinear DL/IL/P1/P2 calibration at a fixed incident OL.

These four windings share the complete downstream return path. The incident
3-D field and magnetic specimen are held fixed at the hard-edge boundary.
"""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path
from scipy.interpolate import CubicSpline

from temsim.fem.profiles import input_file, load_profile
from temsim.fem.projector_field import _axis, _extract, compact_section, LENSES
from temsim.physics.condenser_geometry_study import Pack
from temsim.physics.nonlinear_magnetostatics import prepared_mesh
from temsim.physics.coupled_magnetostatics import CoupledCircuit

NAMES = tuple(LENSES)[1:]


@dataclass(frozen=True)
class NonlinearField:
    """Absolute axial and radial fields at exactly one set of excitations."""
    z_mm: np.ndarray
    radii_mm: np.ndarray
    bz_t: np.ndarray
    bz_t_r: np.ndarray
    currents_a: tuple
    meta: dict
    edge_positions_mm: tuple
    names: tuple = tuple(LENSES)

    def require_currents(self, amps):
        if not np.array_equal(amps,self.currents_a):
            raise ValueError("A nonlinear projector cannot be rescaled. Recompute its magnetic field.")


def _materials(profile, sections):
    keys = sorted({row['material'] for row in sections.values()})
    recipe = load_profile(input_file(profile,'geometry_recipe'))['recipe']
    materials = {}
    for key in keys:
        rows = [s['curve'] for s in recipe['solids'] if s['material']==key]
        if not rows or any(r!=rows[0] for r in rows):
            raise ValueError(f"Missing or conflicting B-H curves for {key}")
        digest = hashlib.sha256(json.dumps(rows[0],sort_keys=True).encode()).hexdigest()
        if digest!=profile['constitutive_curves'][key]['sha256'] or rows[0]['key']!=key:
            raise ValueError(f"Material curve differs from the reference for {key}")
        materials[key] = rows[0]
    return materials


def circuit(profile, pitch_mm, padding_mm=170., *, compact=False):
    if not .375 <= pitch_mm <= 3. or not 115. <= padding_mm <= 500.:
        raise ValueError("Invalid projector mesh pitch or air padding")
    origin,_,windows,edge,recipe = _extract(profile)
    spec = json.loads(recipe)
    if compact:
        compact_section(spec,origin,windows,edge)
    sections = {k:v for k,v in spec['iron'].items() if not k.startswith(('mini_condenser_', 'objective_'))}
    materials = _materials(profile,sections)
    packs = [[Pack(**row) for row in spec['packs'][k]] for k in NAMES]
    zr = np.vstack([row['zr_mm'] for row in sections.values()])
    radial = [0.,*zr[:,1],*(v for group in packs for p in group for v in (p.inner,p.outer))]
    axial = [*zr[:,0],*(v for group in packs for p in group for v in (p.start,p.stop))]
    rbands = [(0.,30.,pitch_mm),(0.,4.,pitch_mm/3)]
    zbands = []
    for name in NAMES:
        (a,b),radius = spec['gaps'][name]
        zbands.append((a-radius,b+radius,pitch_mm))
    r = _axis(radial,rbands,3*pitch_mm,padding_mm)
    z = _axis(axial,zbands,3*pitch_mm,padding_mm)
    mesh = prepared_mesh(tuple(r),tuple(z))
    labels = np.full(len(mesh.triangles),-1)
    for row in sections.values():
        inside = Path(np.array(row['zr_mm'])*.001).contains_points(mesh.centres[:,::-1])
        label = list(materials).index(row['material'])
        if np.any(inside & (labels != -1) & (labels != label)):
            raise ValueError("Conflicting projector materials")
        labels[inside] = label
    drive = [sum(p.density(*mesh.centres.T) for p in group) for group in packs]
    return CoupledCircuit(mesh,labels,materials,drive),origin,windows,edge


def bore_samples(solver, state, *, derivatives=True):
    """Return Bz and optional differential responses from the nodal potential."""
    mesh = solver.mesh
    nr = np.searchsorted(mesh.r,.010)+3
    r = mesh.r[:nr]
    values = state.potential[:,None]
    if derivatives:
        values = np.column_stack((values,state.derivative))
    a = values.reshape(len(mesh.r),len(mesh.z),-1)[:nr]
    bz = np.gradient(a,r,axis=0,edge_order=2)
    bz[0] *= 2
    bz[1:] += a[1:]/r[1:,None,None]
    return r*1000.,bz


class OperatingPoint:
    """Maintain exact current-dependent fields with a common hard-edge support."""
    def __init__(self, profile, field, geometry, objective_a, energy_ev, pitch_mm, *, compact=False):
        from temsim.physics.hard_edge_lens import window_mask
        self.solver,self.origin,windows,edge = circuit(profile,pitch_mm,compact=compact)
        self.compact = compact
        self.windows = windows
        self.edge_positions_mm = () if compact else tuple(
            pos for key in NAMES for pos in windows[key]['window_from_tip_mm'])
        self.field = field
        self.objective_a = objective_a
        self.geometry = geometry
        self.energy_ev = energy_ev
        self.pitch_mm = pitch_mm
        self.z = field.z_mm
        self.z_mesh = self.solver.mesh.z*1000 + self.origin
        self.masks = np.array([window_mask(self.z*.001,[windows[k]],edge['shield_planes_from_tip_mm'],
                                          edge['edge_smoothing_mm']) for k in NAMES])
        self.mask = self.masks.max(axis=0)
        self.use = self.mask > 0
        if (not np.isfinite([objective_a,energy_ev]).all() or objective_a == 0 or energy_ev <= 0
                or np.any(self.use & (field.bz_t_per_a[:,0]!=0))
                or self.z[self.use][0] < self.z_mesh[0] or self.z[self.use][-1] > self.z_mesh[-1]):
            raise ValueError("Incompatible incident objective or downstream hard-edge support")

    def axial(self, state):
        _,bz = bore_samples(self.solver,state)
        col = np.zeros((len(self.z),5))
        col[:,0] = self.field.bz_t_per_a[:,0]*self.objective_a
        col[self.use] = CubicSpline(self.z_mesh,bz[0],axis=0)(self.z[self.use])*self.mask[self.use,None]
        return col

    def radial(self,state):
        r,bz = bore_samples(self.solver,state,derivatives=False)
        native = CubicSpline(r**2,bz[:,:,0],axis=0)(self.field.radii_mm**2)
        tube = self.field.bz_t_per_a_r[:,:,0]*self.objective_a
        tube[self.use] = CubicSpline(self.z_mesh,native.T,axis=0)(self.z[self.use])*self.mask[self.use,None]
        return tube


    def correct(self, seed, mode, target, *, max_steps=12, trace=None):
        """Follow the selected branch using the exact differential B-H tangent.

        The field evaluation in each outer step is a new equilibrium. Only local
        derivatives of the optical map are taken on the current tangent plane.
        """
        from types import SimpleNamespace
        from temsim.fem import projector_calibration as pc
        if mode not in ('imaging','diffraction') or not np.isfinite(target) or target <= 0:
            raise ValueError("Expected imaging or diffraction and a positive target")
        diff = mode=='diffraction'
        x = np.asarray(seed,float)
        scale = np.maximum(abs(x),1.)
        guess = None
        sign = None
        for it in range(max_steps):
            state = self.solver.solve(x,initial=guess,tolerance=2.e-9)
            linearization = SimpleNamespace(z_mm=self.z,names=tuple(LENSES),bz_t_per_a=self.axial(state),
                                            edge_positions_mm=self.edge_positions_mm)
            _,h,u,v,_ = pc._nodes(linearization,self.geometry,self.energy_ev)
            def endpoint(delta):
                direction = np.r_[1.,delta]
                values = pc._integrate(h,*pc._strength(u@direction,v@direction),1.,np.empty((0,4)))
                return np.array(values[:2])
            ab = endpoint(np.zeros(4))
            if sign is None:
                sign = 1. if ab[int(diff)] >= 0 else -1.
            goal = np.array([0.,sign*target]) if diff else np.array([sign*target,0.])
            error = goal-ab
            if trace is not None:
                trace.append(dict(currents_A=x.tolist(),a=float(ab[0]),b_mm=float(ab[1]),
                                  iterations=state.iterations,relative_residual=state.relative_residual,
                                  peak_T=state.peaks_t))
            if abs(error[int(not diff)]) < 1.e-5 and abs(error[int(diff)])/target < 2.e-8:
                return state
            eps = 1.e-6
            jac = np.column_stack([(endpoint(d)-endpoint(-d))/(2*eps) for d in np.diag(eps*scale)])
            step = np.linalg.lstsq(jac,error,rcond=1.e-12)[0]
            dx = scale*step/max(1.,np.max(abs(step))/.3)
            if not np.isfinite(dx).all() or np.max(abs(dx))<1.e-12:
                break
            x = x+dx
            guess = state.potential + state.derivative@dx
        raise ValueError(f"No nonlinear projector calibration on the selected {mode} branch for {target:g}")


    def fixed_field(self, state, trace):
        """Freeze the converged solution for transport; no tangent enters the rays."""
        tube = np.ascontiguousarray(self.radial(state))
        axis = np.ascontiguousarray(tube[:,0])
        if not np.isfinite(tube).all() or not np.allclose(axis,self.axial(state)[:,0],rtol=0,atol=1.e-10):
            raise ValueError("Inconsistent nonlinear field")
        currents = (float(self.objective_a), *map(float,state.currents))
        indices = {}
        for k,row in self.windows.items():
            lo,hi = row['window_from_tip_mm']
            indices[k] = int(np.argmax(np.where((self.z>=lo)&(self.z<=hi),abs(axis),-1.)))
        solver = self.solver
        meta = dict(schema='fem-nonlinear-projector-v1',material_model='nonlinear',compact=self.compact,
                    scope='Joint DL/IL/P1/P2 nonlinear B-H solve. Incident OL remains the archived 3-D field.',
                    solution_sha256=self.field.meta['solution_sha256'],
                    geometry='Compact independent returns (design trial)' if self.compact else 'Installed downstream geometry',
                    current_A=dict(zip(LENSES,currents)),
                    axial_field_sha256=hashlib.sha256(axis.tobytes()).hexdigest(),
                    radial_field_sha256=hashlib.sha256(tube.tobytes()).hexdigest(),
                    windows_mm={k:v['window_from_tip_mm'] for k,v in self.windows.items()},
                    peak_z_mm={k:float(self.z[j]) for k,j in indices.items()},
                    signed_peak_t={k:float(axis[j]) for k,j in indices.items()},
                    materials={k:dict(label=c.material['label'],limit_T=float(c.b[-1]),peak_T=state.peaks_t[k],
                                      source_sha256=c.material['source_sha256'],
                                      curve_sha256=hashlib.sha256(json.dumps(c.material,sort_keys=True).encode()).hexdigest())
                               for k,c in solver.curves.items()},
                    mesh=dict(pitch_mm=self.pitch_mm,nodes_rz=[len(solver.mesh.r),len(solver.mesh.z)],
                              padding_mm=170.,relative_residual=state.relative_residual),
                    calibration_history=trace)
        for array in (tube,axis):
            array.setflags(write=False)
        return NonlinearField(self.z,self.field.radii_mm,axis,tube,currents,meta,self.edge_positions_mm)


def _branch(compact, mode, detector, target):
    """Coarse RZ search seeds only, in DL/IL/P1/P2 order. Never accept without a new solve."""
    if mode == 'diffraction':
        if detector == 'camera':
            if target <= 100.:
                return [3.43,5.42,1.06,4.83] if compact else [7.30,12.63,8.02,5.13]
            return [3.47,5.64,8.55,10.56] if compact else [7.18,15.09,3.39,30.09]
        return [2.42,3.08,8.15,9.19] if compact else [7.38,9.64,13.19,.34]
    if not compact:
        return [6.52,12.28,27.92,13.94]
    if target>=200000.:
        return [2.883,14.68,13.89,14.89]
    if target>=50000.:
        return [2.92,9.91,10.22,11.54]
    return [3.,7.35,6.27,10.43]


def calibrate_nonlinear(profile, reference, geometry, mode, *, objective_a, energy_ev, target, pitch_mm, compact, held=None):
    """Recalibrate the selected physical branch without scaling any field."""
    from temsim.fem.projector_calibration import validate_setting
    if mode not in ('imaging','diffraction'):
        raise ValueError("Choose diffraction or imaging")
    if target is None:
        target = 50. if mode=='diffraction' else 100000.
    if not np.isfinite(target) or target<=0.:
        raise ValueError("Expected a positive finite projector target")
    op = OperatingPoint(profile,reference,geometry,objective_a,energy_ev,pitch_mm,compact=compact)
    history = []
    seed = _branch(compact,mode,geometry.detector,target)
    try:
        state = (op.correct(seed,mode,target,trace=history) if held is None else
                 op.solver.solve(np.asarray(held[1:], float), tolerance=2.e-9))
    except ValueError as exc:
        if held is None and not compact and mode == 'imaging' and target>10000.:
            raise ValueError(
                f"Installed nonlinear projector could not verify {target:g}x on this branch. "
                f"Try 10000x or select the separate compact pole design trial. {exc}") from exc
        raise
    field = op.fixed_field(state,history)
    solution = validate_setting(field,geometry,mode,target,energy_ev,np.asarray(field.currents_a))
    return field,solution
