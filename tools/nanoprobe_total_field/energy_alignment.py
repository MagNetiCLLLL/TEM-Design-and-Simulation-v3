"""Joint fit of geometric terms and same-transverse-momentum energy sensitivity."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from scipy.optimize import LinearConstraint, lsq_linear, minimize

from energy_pairs import momentum
from fresh import _write
from order_alignment import FieldScan, sf, _metrics, _coeff


RINGS = (5, 9, 12, 15, 17, 18)
N = 16*len(RINGS)
EXTRA = np.arange(N).reshape(-1,8)[[4, 5, 10, 11], :].ravel()


class EnergyScan(FieldScan):
    def initial_pairs(self, cathode):
        phase,tags=sf.launches(cathode,False)
        choose=np.isin(tags[:,2],RINGS) & (tags[:,3]%2==0)
        normal=phase[choose]
        if len(normal)!=N:
            raise ValueError('Unexpected training angles')
        high=normal[EXTRA].copy()
        # Apex launch only. The longitudinal momentum follows from E and q.
        high[:,5]=np.sqrt(momentum(.90)**2-(high[:,3:5]**2).sum(axis=1))
        return np.vstack((normal,high))


def components(end):
    geom=end[:N]
    xy=geom[:,:2]*1e9
    pupil=np.arctan(np.linalg.norm(geom[:,2:4],axis=1))*1e3
    mid=(xy[::2]+xy[1::2])*.5
    dispersion=(end[N:,:2]-geom[EXTRA,:2])*1e9
    return xy,mid,dispersion,pupil,_coeff(geom)


def residual(end, reference, config):
    xy,mid,disp,pupil,terms=components(end)
    target=config['targets']
    parts=[xy.ravel()/np.sqrt(N),config['mid']*mid.ravel()/np.sqrt(len(mid)),
           config['dispersion']*disp.ravel()/np.sqrt(len(disp)),
           config['angular']*(pupil-reference)/np.sqrt(N)]
    for name,w in config['weights'].items():
        parts.append(w*(terms[name]-target.get(name,0.)))
    for name,(limit,w) in config.get('limits',{}).items():
        parts.append([w*max(0.,np.linalg.norm(terms[name])-limit)])
    return np.concatenate(parts)


def protected_step(J, f, reg, lo, hi, terms, response, limits):
    """Solve the damped tangent problem while bounding both quadratures of each term.

    The step is only a proposal. Nonlinear feasibility is checked on newly
    traced rays, including any subsequent focus corrections.
    """
    design = np.vstack((J, reg*np.eye(len(lo))))
    u, singular, vh = np.linalg.svd(design, full_matrices=False)
    if singular[-1] <= 0.:
        raise ArithmeticError("A positive damping is required for protected steps")
    transform = vh.T/singular
    target = -u[:len(f)].T @ f
    box = LinearConstraint(transform, lo, hi)
    models = []
    for name, limit in limits.items():
        value, slope = terms[name]/limit, (response[name] @ transform)/limit
        models.append((value, slope))
    # On the first step the current point is exactly on the boundary.
    # Try a small inward margin first, then the original (feasible) box.
    for cap in (.9997, .99995, 1.):
        constraints = [box]
        for value, slope in models:
            constraints.append(dict(type="ineq",
                fun=lambda z,v=value,s=slope,c=cap: c*c - np.sum((v+s@z)**2),
                jac=lambda z,v=value,s=slope: -2.*(v+s@z)@s))
        sol = minimize(lambda z: .5*np.sum((z-target)**2), np.zeros(len(lo)),
                       jac=lambda z: z-target, method="SLSQP", constraints=constraints,
                       options=dict(ftol=1.e-10, maxiter=350))
        x = transform @ sol.x
        if (sol.success and np.isfinite(x).all() and np.all(x >= lo-1.e-8)
                and np.all(x <= hi+1.e-8)
                and all(np.linalg.norm(v+s@sol.x) <= cap+1.e-8 for v,s in models)):
            return np.clip(x, lo, hi)
    raise ArithmeticError(f"No feasible constrained coil step: {sol.message}")


def tune(folder, settings, cfg, iterations):
    folder.mkdir(parents=True,exist_ok=False)
    _write(folder/'definition.json',cfg)
    controls=list(cfg['scales'])
    step=np.array(list(cfg['scales'].values()))
    fine=[controls.index(k) for k in ('ol','hp1','hp2','qpolx','qpoly')]
    small=np.asarray(cfg.get('correction_A',[.0004,.02,.02,.0006,.0006]))
    protect=tuple(cfg.get('protect', ()))
    limits={}
    with TemporaryDirectory(dir=folder) as tmp:
        point=sf.live_fields(Path(tmp),settings=settings)
        scan=EnergyScan(point,controls,cfg['gun'],cfg['column'])
        base=scan.base.copy()
        best_score=np.inf
        radius=cfg.get('bound',1.)
        orig=cfg.get('origin',base)
        for i in range(iterations+1):
            end,jac=scan.emit(base,differential=i==0 and i<iterations)
            if i==0:
                pupil=components(end)[3]
            def loss(v):
                return residual(v,pupil,cfg)
            if i:
                # After a large relay change the linearized current step can
                # miss focus. Re-solve the sensitive channels at that point,
                # checking each resulting setting by actual fresh emission.
                for _ in range(2):
                    err=loss(end)-predicted
                    delta=np.linalg.lstsq(local, -err, rcond=1e-9)[0]
                    if np.linalg.norm(local@delta)<.004:
                        break
                    move=np.clip(delta,-1.,1.)*small
                    for k,v in zip(fine,move,strict=True):
                        key=controls[k]
                        a,b=cfg.get('bounds_A',{}).get(key,(-np.inf,np.inf))
                        base[key]=float(np.clip(base[key]+v,orig[key]+a,orig[key]+b))
                    end,_=scan.emit(base,differential=False)
                # A fresh derivative is needed only if a corrected point is
                # accepted for a new linearization.
            score=float(np.linalg.norm(loss(end)))
            stats=_metrics(end[:N])
            d=components(end)[2]
            disp=float(np.sqrt(np.mean((d*d).sum(axis=1))))
            if i == 0:
                limits={k: stats['terms_nm'][k] for k in protect}
                if any(v <= 0. for v in limits.values()):
                    raise ValueError("Protected magnitudes must be positive")
            feasible=all(stats['terms_nm'][k] <= cap for k,cap in limits.items())
            ok=feasible and score<best_score
            row=dict(index=i,accepted=ok,score=score,settings=base,metrics=stats,dispersion_nm=disp,
                     trust_radius=radius,mono_count=N,high_count=len(EXTRA),
                     protected_nm=limits,feasible=feasible)
            _write(folder/f'step-{i}.json',row)
            _write(folder/f'currents-{i}.json',base)
            print(i,'take' if ok else 'reject',np.round([score,disp,stats['rms_nm'],stats['mid_nm'],
                  stats['alpha95_mrad'],stats['signed_nm']['C1'][0],
                  *(stats['terms_nm'][k] for k in ['A1','S3','B2','A2','D4','A5','C3','C5'])],5),flush=True)
            if ok:
                best_score,best,best_id=score,base,i
            if i==iterations:
                break
            if ok:
                if i:
                    end,jac=scan.emit(base)
                f=loss(end)
                J=np.column_stack([(loss(end+v)-loss(end-v))/(2.e-5)
                    for v in np.moveaxis(jac*(step*1.e-5),-1,0)])
                local=J[:,fine]*(small/step[fine])
                if protect:
                    tangent=np.moveaxis(jac*(step*1.e-5),-1,0)
                    terms=_coeff(end[:N])
                    sides=[(_coeff((end+v)[:N]),_coeff((end-v)[:N])) for v in tangent]
                    response={k:np.column_stack([(a[k]-b[k])/2.e-5 for a,b in sides])
                              for k in protect}
                radius=min(cfg['bound'],radius*1.28)
            else:
                radius*=.42
            lo,hi=np.full(len(step),-float(radius)),np.full(len(step),float(radius))
            for k,(a,b) in cfg.get('bounds_A',{}).items():
                j=controls.index(k)
                lo[j]=max(lo[j],(a+orig[k]-best[k])/step[j])
                hi[j]=min(hi[j],(b+orig[k]-best[k])/step[j])
            if protect:
                delta=protected_step(J,f,cfg['reg'],lo,hi,terms,response,limits)
            else:
                result=lsq_linear(np.vstack((J,np.eye(len(step))*cfg['reg'])),
                                  np.r_[-f,np.zeros(len(step))],method='bvls',tol=1e-10,
                                  bounds=(lo,hi),max_iter=500)
                if not result.success:
                    raise ArithmeticError(result.message)
                delta=result.x
            predicted=f+J@delta
            trial=best | {k:best[k]+float(v) for k,v in zip(controls,step*delta,strict=True)}
            base=trial.copy()
        _write(folder/'selected.json',best)
        _write(folder/'best.json',dict(score=best_score,index=best_id,validation_required=True))


if __name__=='__main__':
    if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('output','currents','config'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--iterations',type=int,default=8)
    args=parser.parse_args()
    tune(args.output.resolve(),sf.read(args.currents),sf.read(args.config),args.iterations)
