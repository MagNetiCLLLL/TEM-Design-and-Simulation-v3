"""Align paired electrons by varying physical hard-edge FEM coil excitations.

Reusable state is restricted to geometry, basis fields, and physical controls.
Each trial re-emits at the cathode, repeats gun transport and applies all stops.
Final candidates must be checked separately with the normal fresh beam solver.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import psutil
from scipy.constants import c
from scipy.optimize import lsq_linear

import single_fan as sf
from pair_alignment import _coeff, _metrics
from fresh import _write
from tangent_fields import winding_derivatives
from tangent_map import landing_jacobian
from temsim.physics.joint_fem_column import column_inputs, trace_column

# Numerical coordinates, in A. Not certified hardware ratings.
SCALE = dict(ol=.00015, qpolx=.001, qpoly=.001, hp1=.32, hp2=.32, hpolx=3., hpoly=3.,
             hpcx=12., hpcy=12., adl=.12, tl22=.22, tl21=.22, tl12=.22, mini=.06)


class FieldScan:
    """Interpolate the verified linear winding basis once per integration grid."""
    def __init__(self, point, controls, gun, column):
        self.base = sf.read_controls(point["current_A"])
        self.controls = list(controls)
        self.gun = gun
        self.inputs = sf.read(sf.input_file(point, "electrodes"))["request"]
        geom = sf.gun_transport_geometry(self.inputs)
        self.exit = geom["gun_exit_m"]
        table = sf.load_bore_table(point, "column")
        ref = sf.column_reference_grid(self.inputs, point["specimen_upper_surface_z_mm"])
        z = sf.column_grid(ref, self.exit, magnetic_z_m=table["z_m"])
        radius, _, owner = sf.column_stops(z, self.inputs)
        if column not in (1, 2, 4) or gun not in (1, 2, 4, 8):
            raise ValueError("Invalid training grid")
        for _ in range(column.bit_length()-1):
            z, radius, owner = sf.subdivide(z, radius, owner, 2)
        self.z, self.radius = z, radius
        nodes = np.empty(len(self.z)*2-1)
        nodes[::2] = self.z
        nodes[1::2] = .5*(self.z[:-1]+self.z[1:])
        self.obs = np.array([0, len(self.z)-1])
        with np.load(sf.input_file(point,"electric_fem"),allow_pickle=False) as el:
            if str(el["sha"]) != point["electrode_request_sha256"]:
                raise ValueError("Mismatched electrode definition")
            self.ef, self.bf, self.metal = sf.gun_inputs(geom, el, sf.load_bore_table(point,"gun"))
            ez = el["z"]
            j = np.searchsorted(ez,nodes,side="right")-1
            dz = ez[j+1]-ez[j]
            mesh = dict(z=self.z,electric_index=j,electric_r=el["r"],electric_v=el["voltage"],
                        electric_dz=dz,electric_fraction=(nodes-ez[j])/dz,
                        reference_factor=c/(2*np.sqrt(300000.*(300000.+2*sf.REST_EV))))
            # Empty entrance array requests fields only. No trajectory is precomputed.
            _,_,self.field,self.radii,self.ep,self.r2,self.factor,polar = column_inputs(
                mesh,table,np.empty((0,6)))
        if not polar:
            raise ValueError("Requires polar FEM bore tables")
        self.responses = winding_derivatives(point,table,nodes,self.controls)

    def initial_pairs(self, cathode):
        phase, tags = sf.launches(cathode, False)
        return phase[training_rows(tags)]

    def emit(self, settings, *, differential=True):
        if settings.keys() != self.base.keys() or any(
                k not in self.controls and v != self.base[k] for k,v in settings.items()):
            raise ValueError("Changed control outside solved winding basis")
        b = self.field.copy()
        for key,(lo,resp,_) in zip(self.controls,self.responses,strict=True):
            delta = settings[key]-self.base[key]
            if delta:
                b[lo:lo+len(resp)] += delta*resp
        phase = self.initial_pairs(self.inputs["cathode_geometry"])
        np.testing.assert_array_equal(phase[::2]*sf.OPPOSITE,phase[1::2])
        event,ends,_ = sf.transport(phase,self.ef,self.bf,self.metal,np.empty(0),0,
                                    .5/self.gun,gun_exit_m=self.exit)
        if np.any(event != -1) or np.any(ends[:,5] <= 0):
            raise ValueError("Gun transmission changed")
        u = ends[:,3:6]
        u2 = (u*u).sum(axis=1)
        energy = sf.REST_EV*u2/(np.sqrt(1+u2)+1.)
        initial = np.column_stack((ends[:,:2],u[:,:2]/u[:,2,None]))
        stages = np.empty((len(u),len(self.z)-1,4,4)) if differential else None
        slots = np.arange(len(u)) if differential else None
        end, loss, _ = trace_column(initial,energy,self.z,self.radius,self.obs,b,self.radii,
                                    self.ep,self.r2,self.factor,True,np.empty((len(u),3)),
                                    stage_slots=slots,recorded_stages=stages)
        if np.any(loss != -1) or not np.isfinite(end).all():
            raise ValueError("Ray missing at C2 or specimen")
        jac = None
        if differential:
            s = (initial[:,:2]**2).sum(1)
            j = np.searchsorted(self.r2,s,side="right")-1
            phi = self.ep[0,j,0]+(s-self.r2[j])*self.ep[0,j,1]
            jac = landing_jacobian(stages,self.z,energy,phi,b,self.radii,self.ep,self.r2,
                                   self.factor,self.responses)
        return end, jac


def training_rows(tags):
    return np.isin(tags[:,2],[2,6,9,12,14,16,17,18]) & (tags[:,3]%2 == 0)


def check_composition(root, reference, target, gun, column, *, winding_half_turn=False):
    """Cross-check two independent emissions through separately composed physical fields."""
    with TemporaryDirectory(dir=root) as tmp:
        p = sf.live_fields(Path(tmp),settings=reference,winding_half_turn=winding_half_turn)
        active = [k for k,i in target.items() if sf.read_controls(p['current_A'])[k] != i]
        scan = FieldScan(p,active,gun,column)
        end,_ = scan.emit(target,differential=False)
        del scan
    with TemporaryDirectory(dir=root) as tmp:
        p = sf.live_fields(Path(tmp),settings=target,winding_half_turn=winding_half_turn)
        tags,s,ok = sf.shoot(p,root,"independent",splits=column,gun_scale=.5/gun,
                             subset=lambda x:training_rows(x) | (x[:,2] < 0))
        if not ok.all() or tags[-1,2] != -1 or end.shape != s[:-1,-1,:4].shape:
            raise ValueError("Disagreement at the physical apertures")
        error = end-s[:-1,-1,:4]
        report = dict(n=len(end),field=p['solution_sha256'],
                      max_position_pm=float(np.linalg.norm(error[:,:2],axis=1).max()*1e12),
                      max_slope_mrad=float(np.linalg.norm(error[:,2:],axis=1).max()*1e3))
        _write(root/"cross-check.json",report)
        print(report, flush=True)
        if report["max_position_pm"] > .01 or report["max_slope_mrad"] > 1e-6:
            raise ArithmeticError("Check linear field composition before using tuning estimates")

# Penalties on the signed slope-gradient components. The common scale
# corresponds to the 30 mrad reference of single_aberrations.
WEIGHT = dict(C1=.45,A1=.15,B2=.35,A2=.055,C3=.50,C5=.50,S3=.12,D4=.045,A5=.50)


def loss_vector(end,weights,angles,focus,angular):
    coef = _coeff(end)
    target = np.concatenate([(coef[k]-focus.get(k,0.))*w for k,w in weights.items()])
    slope = np.linalg.norm(end[:,2:4],axis=1)
    x = end[:,:2]*1e9
    mid = (x[::2]+x[1::2])*.5
    n = np.sqrt(len(end))
    return np.r_[x.ravel()/n, .75*mid.ravel()/n, target, (np.arctan(slope)-angles)*1e3*angular/n]


def linearize(end,jac,scales,weights,angles,focus,angular):
    def calc(e):
        return loss_vector(e,weights,angles,focus,angular)
    out = calc(end)
    cols = []
    for i,scale in enumerate(scales):
        step = jac[:,:,i]*scale*1e-5
        cols.append((calc(end+step)-calc(end-step))/2e-5)
    return out,np.column_stack(cols)


def run(root, settings, iterations, *, gun=2,column=1,focus=.035,reg=.002,
        angular=.125,bound=1.,sphere=1.,include_c3=False,goals=None,refocus=False,winding_half_turn=False):
    scales = SCALE.copy()
    if include_c3:
        scales.update(c3=.0004)
    weights = WEIGHT.copy()
    focus = {"C1":focus}
    if goals is not None:
        config = sf.read(goals)
        weights.update(config.get("weights",{}))
        focus.update(config.get("targets",{}))
        scales.update(config.get("scales",{}))
    weights['C3'] *= sphere
    weights['C5'] *= sphere
    if iterations < 0 or min(scales.values()) <= 0 or bound <= 0 or reg < 0:
        raise ValueError("Expect positive scales and radius and nonnegative iterations and damping")
    _write(root/"definition.json",dict(weights=weights,targets=focus,scales=scales,angular=angular,
                                       bound=bound,reg=reg,sphere=sphere,gun=gun,column=column,
                                       refocus=refocus,iterations=iterations, winding_half_turn=winding_half_turn))
    with TemporaryDirectory(dir=root) as tmp:
        point = sf.live_fields(Path(tmp),settings=settings,winding_half_turn=winding_half_turn)
        scan = FieldScan(point,scales,gun,column)
        settings = scan.base.copy()
        angles = None
        best = None
        radius = bound
        correction = False
        for it in range(iterations+1):
            t0 = time.monotonic()
            end,jac = scan.emit(settings,differential=(it<iterations))
            if angles is None:
                angles = np.arctan(np.linalg.norm(end[:,2:4],axis=1))
            score = np.linalg.norm(loss_vector(end,weights,angles,focus,angular))
            stats = _metrics(end)
            terms = _coeff(end)
            ok = best is None or score < best[0]
            row = dict(index=it,score=float(score),accepted=bool(ok),settings=settings,
                       metrics=stats,gun=gun,column=column,trust_radius=radius,
                       field_reference=point['solution_sha256'],training_rays=len(end))
            _write(root/f"currents-{it}.json",settings)
            print(it, round(time.monotonic()-t0,1), 'take' if ok else 'reject',
                  *(round(float(v),5) for v in (score,stats["rms_nm"],stats["mid_nm"],stats["alpha95_mrad"],
                  terms["C1"][0],terms["C3"][0],terms["C5"][0],
                  *(stats["terms_nm"][k] for k in ("B2","A2","D4","A5")))),flush=True)
            if ok:
                best_index = it
                best = (score, settings, None, None)
                if it < iterations:
                    f,J = linearize(end,jac,list(scales.values()),weights,angles,focus,angular)
                    best = (score,settings,f,J)
            if it == iterations:
                _write(root/f"step-{it}.json",row)
                _write(root/"best.json",dict(index=best_index,score=float(best[0]),settings=best[1],
                                             validation_required=True))
                break
            if refocus and not correction and it > 0 and abs(terms['C1'][0]-focus['C1']) > .014:
                # Recheck the nonlinear focus after a finite multipole step.
                # This is a physical objective-current change, not a shifted plane.
                h = 1e-8
                dy = jac[:,:,scan.controls.index("ol")]*h
                der = (_coeff(end+dy)['C1'][0]-_coeff(end-dy)['C1'][0])/(2*h)
                if abs(der) > 1.:
                    limit = min(.0006, radius*scales["ol"])
                    adj = float(np.clip((focus['C1']-terms['C1'][0])/der,-limit,limit))
                    row['focus_step_A'] = adj
                    row['base_index'] = it
                    _write(root/f"step-{it}.json",row)
                    settings = settings | {"ol":settings["ol"]+adj}
                    correction = True
                    continue
            correction = False
            if ok:
                radius = min(bound,radius*1.4)
            else:
                radius *= .40
            _,base,f,J = best
            size = len(scales)
            sol = lsq_linear(np.vstack([J,reg*np.eye(size)]),np.r_[-f,np.zeros(size)],
                             method="bvls",bounds=(-radius,radius),tol=1e-11, max_iter=500)
            if not sol.success:
                raise ArithmeticError(sol.message)
            delta = {k:float(x*scales[k]) for k,x in zip(scales,sol.x)}
            row["trial_delta_A"] = delta
            row["base_index"] = best_index
            row["trial_radius"] = radius
            _write(root/f"step-{it}.json",row)
            settings = base | {k:base[k]+v for k,v in delta.items()}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("currents", type=Path)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--reg", type=float, default=.002)
    parser.add_argument("--bound", type=float, default=1.)
    parser.add_argument("--sphere", type=float, default=1.)
    parser.add_argument("--angular", type=float, default=.125)
    parser.add_argument("--focus", type=float, default=.035)
    parser.add_argument("--gun", type=int, default=2)
    parser.add_argument("--column", type=int, default=1)
    parser.add_argument("--include-c3", action="store_true")
    parser.add_argument("--refocus", action="store_true")
    parser.add_argument("--goals", type=Path)
    parser.add_argument("--check-target", type=Path, help="Compare the search and installed FEM integrators")
    parser.add_argument("--winding-half-turn", action="store_true")
    args=vars(parser.parse_args())
    if hasattr(psutil,"BELOW_NORMAL_PRIORITY_CLASS"):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    dest=args.pop("output").resolve()
    dest.mkdir(parents=True,exist_ok=False)
    ref = sf.read(args.pop("currents"))
    target = args.pop("check_target")
    if target:
        check_composition(dest,ref,sf.read(target),args["gun"],args["column"],
                          winding_half_turn=args["winding_half_turn"])
    else:
        run(dest,ref,**args)
