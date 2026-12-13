"""Tune real hard-edge FEM currents against the large-radius tail of paired landings.

Each evaluation launches a new apex fan and integrates through the gun and
all stops. Area weights approximate a filled pupil for search only. Always
validate with an independent, current-weighted, freshly emitted population.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from scipy.optimize import lsq_linear

from order_alignment import FieldScan, sf, _coeff, _write
from energy_alignment import protected_step
from paired_midpoints import split_midpoints

# Transverse momentum in 1e-6 m_e c, with extra sampling near the aperture.
RADII = np.array([6., 14., 21., 27., 31., 34., 36., 38., 39.6])
N_AZ = np.array([16]*6 + [32]*3)
EDGES = np.r_[0., (RADII[:-1]+RADII[1:])/2, 40.]
WEIGHT = np.repeat(np.diff(EDGES**2)/N_AZ, N_AZ) / EDGES[-1]**2
PAIR_RING = np.repeat(np.arange(len(RADII)), N_AZ//2)
PAIR_TERMS = ('pair_mid', 'outer_mid', 'outer_half', 'azimuth', 'ring_mean',
              'outer_azimuth', 'outer_ring_mean')
FINE = ['ol', 'hp1', 'hp2', 'qpolx', 'qpoly']
TRIM = np.array([.0005, .04, .04, .0008, .0008])


class ApertureScan(FieldScan):
    def initial_pairs(self, cathode):
        rows = []
        u = np.sqrt(.30*(.30+2*sf.REST_EV))/sf.REST_EV
        for i, (q, n) in enumerate(zip(RADII, N_AZ, strict=True)):
            polar = np.degrees(np.arcsin(q*1.e-6/u))
            start = sf.Emission(0., 0., .30, polar, 0.).phase(cathode)
            for j in range(n//2):
                phi = (j + .25*(i % 2))*2*np.pi/n
                phase = start.copy()
                phase[3:5] = start[3]*np.array([np.cos(phi), np.sin(phi)])
                rows.extend([phase,phase*sf.OPPOSITE])
        result = np.array(rows)
        if len(result) != len(WEIGHT) or not np.allclose(
                np.linalg.norm(result[:,3:5],axis=1), np.repeat(RADII, N_AZ)*1.e-6,
                rtol=1.e-12, atol=1.e-16):
            raise ValueError("Unexpected apex emission coordinates")
        return result


def geometry(end):
    xy = end[:,:2]*1.e9
    center = WEIGHT @ xy
    xy = xy-center
    mid = .5*(xy[::2]+xy[1::2])
    slopes = end[:,2:4] - WEIGHT @ end[:,2:4]
    angle = 1.e3*np.arctan(np.linalg.norm(slopes, axis=1))
    return xy, mid, center, angle


def percentile(values, fraction=.95):
    if not 0. < fraction <= 1.:
        raise ValueError("Expected a positive cumulative fraction up to one")
    order = values.argsort()
    mass = WEIGHT[order].cumsum()
    return float(values[order[np.searchsorted(mass, fraction*mass[-1])]])


def direction_error(end):
    """Angle vector after a pi rotation of one direction in each pair."""
    dirs = np.column_stack((end[:,2:4], np.ones(len(end))))
    dirs /= np.linalg.norm(dirs,axis=1)[:,None]
    return 1.e3*(dirs[::2]*[-1.,-1.,1.] - dirs[1::2])


def fixed_outer_weights(end, threshold_mrad):
    """Keep both partners and their initial membership as the currents change."""
    raw = 1.e3*np.arctan(np.linalg.norm(end[:,2:4], axis=1))
    mask = raw.reshape(-1, 2).mean(axis=1) >= threshold_mrad
    weight = 2*WEIGHT[::2]*mask
    if not np.isfinite(threshold_mrad) or threshold_mrad < 0 or not mask.any():
        raise ValueError("Select a nonempty angular band from the initial FEM fan")
    return weight/weight.sum()


def pair_vectors(end, outer):
    """Separate deviations within each emission ring from its mean displacement."""
    xy, mid, _, _ = geometry(end)
    half = .5*(xy[::2]-xy[1::2])
    azimuth, mean = split_midpoints(mid, PAIR_RING, 2*WEIGHT[::2])
    outer_az, outer_mean = split_midpoints(mid, PAIR_RING, outer)
    return dict(pair_mid=(np.sqrt(2*WEIGHT[::2,None])*mid).ravel(),
                azimuth=azimuth, ring_mean=mean,
                outer_azimuth=outer_az, outer_ring_mean=outer_mean,
                outer_mid=(np.sqrt(outer[:,None])*mid).ravel(),
                outer_half=(np.sqrt(outer[:,None])*half).ravel())


def residual(end, ref, cfg, radius, term_weights, outer=None, core_radius=None):
    xy, mid, center, angle = geometry(end)
    w = np.sqrt(WEIGHT)
    r = np.linalg.norm(xy, axis=1)
    # Freeze the initial FEM r95 throughout the search and its derivatives.
    width = .05*radius
    over = width*np.logaddexp(0., (r-radius)/width)
    a = angle/ref
    floor = np.minimum(a-cfg['floor'],0.)*ref
    coeff = _coeff(end)
    edge = []
    if outer is not None:
        parts = pair_vectors(end, outer)
        edge = [cfg[name]*parts[name] for name in PAIR_TERMS[1:] if name in cfg]
    if cfg.get('core_weight', 0.):
        # A differentiable containment objective at the initial median
        # radius. Measure the actual D50 again on every physical trial.
        if core_radius is None or core_radius <= 0. or cfg['core_weight'] < 0.:
            raise ValueError("Expected a positive reference radius and core weight")
        outside = .5 + .5*np.tanh((r-core_radius)/(.2*core_radius))
        edge.append(np.array([cfg['core_weight']*core_radius*(WEIGHT @ outside)]))
    return np.concatenate([
        (w[:,None]*xy).ravel(),
        cfg['tail']*w*over,
        cfg['mid']*(np.sqrt(2.)*w[::2,None]*mid).ravel(),
        cfg.get('direction',0.)*(np.sqrt(2.)*w[::2,None]*direction_error(end)).ravel(),
        cfg['center']*center,
        cfg['angle']*w*(angle-ref),
        w*floor,
        *edge,
        *(v*coeff[k] for k,v in term_weights.items()),
    ])


def summary(end, radius):
    xy, mid, center, angle = geometry(end)
    r = np.linalg.norm(xy,axis=1)
    return dict(d50_nm=2*percentile(r,.50), d95_nm=2*percentile(r),
                rms_nm=float(np.sqrt(WEIGHT@(r*r))),
                mid_nm=float(np.sqrt((2*WEIGHT[::2])@np.sum(mid*mid,axis=1))),
                center_nm=list(center), alpha95_mrad=percentile(angle),
                outside=float(WEIGHT[r>radius].sum()), reference_r95_nm=radius,
                direction_chord_rms_mrad=float(np.sqrt(
                    (2*WEIGHT[::2])@np.sum(direction_error(end)**2,axis=1))),
                terms_nm={k:float(np.linalg.norm(v)) for k,v in _coeff(end).items()})


def optimize(folder, currents, config, iterations):
    folder.mkdir(parents=True,exist_ok=False)
    _write(folder/'definition.json',config)
    scales = config['scales']
    keys = list(scales)
    step = np.array(list(scales.values()))
    fine = [keys.index(k) for k in FINE]
    trust = config['trust']
    protect = tuple(config.get('protect', ()))
    outer = None
    if 'outer_mrad' not in config and (set(config).intersection(PAIR_TERMS[1:])
            or set(protect).intersection(PAIR_TERMS)):
        raise ValueError("Paired edge controls require an explicit outer_mrad threshold")

    def components(beam):
        terms = _coeff(beam)
        if outer is not None:
            terms.update(pair_vectors(beam, outer))
        return terms

    if 'min_alpha' in config and 'min_alpha_ratio' in config:
        raise ValueError("Choose either an explicit or a relative angular limit")
    best_score = np.inf
    with TemporaryDirectory(dir=folder) as tmp:
        point = sf.live_fields(Path(tmp), settings=currents,
                               winding_half_turn=config.get('winding_half_turn', False))
        scan = ApertureScan(point, keys, config.get('gun', 8), config.get('column', 4))
        candidate = scan.base.copy()
        for i in range(iterations+1):
            end, jac = scan.emit(candidate,differential=(i==0))
            if i == 0:
                xy, _, _, ref = geometry(end)
                radii = np.linalg.norm(xy,axis=1)
                radius = percentile(radii)
                core = percentile(radii,.50)
                if not np.isfinite(radius) or radius <= 0. or np.any(ref <= 0.):
                    raise ValueError("The initial FEM fan needs a finite pupil and spot")
                min_alpha = config.get('min_alpha', config.get('min_alpha_ratio',0.)*percentile(ref))
                if 'outer_mrad' in config:
                    outer = fixed_outer_weights(end, config['outer_mrad'])
                    _write(folder/'outer.json', dict(threshold_mrad=config['outer_mrad'],
                            pair_indices=np.flatnonzero(outer).tolist(),
                            weights=outer[outer>0].tolist()))
                norms = {k:float(np.linalg.norm(v)) for k,v in components(end).items()}
                limits = {k:norms[k] for k in protect}
                weights = config['terms'].copy()
                if config.get('normalize_terms',False):
                    rms = np.sqrt(WEIGHT@np.sum(xy**2,axis=1))
                    weights = {k:float(v*rms/max(norms[k],1.e-12)) for k,v in weights.items()}
                if any(cap <= 0 for cap in limits.values()):
                    raise ValueError("A protected term needs nonzero initial amplitude")
                _write(folder/'reference.json',dict(
                    reference_r50_nm=core, reference_r95_nm=radius, alpha95_mrad=percentile(ref),
                    min_alpha_mrad=min_alpha, protected_nm=limits, term_weights=weights,
                    basis="fresh FEM apex fan, area weighted", field=point['solution_sha256']))
                def loss(beam):
                    return residual(beam,ref,config,radius,weights,outer,core)
            else:
                # A small relay current shift may induce large defocus. Use
                # the last tangent only to propose physical trims, then re-emit.
                for _ in range(2):
                    trim = np.linalg.lstsq(local,expected-loss(end),rcond=1.e-9)[0]
                    if np.linalg.norm(local@trim)<.0008:
                        break
                    for k,v in zip(FINE, np.clip(trim,-1.,1.)*TRIM, strict=True):
                        candidate[k] += float(v)
                    end,_ = scan.emit(candidate,differential=False)
            score = float(np.linalg.norm(loss(end)))
            stats = summary(end,radius)
            if outer is not None:
                stats['pair_rms_nm'] = {k:float(np.linalg.norm(v))
                                        for k,v in pair_vectors(end, outer).items()}
            observed = stats['terms_nm'] | stats.get('pair_rms_nm', {})
            feasible = (stats['alpha95_mrad'] >= min_alpha and
                        all(observed[k] <= cap for k,cap in limits.items()))
            ok = score < best_score and feasible
            row = dict(index=i, accepted=bool(ok), score=score, metrics=stats,
                       training_count=len(end), trust=trust, settings=candidate, feasible=feasible)
            _write(folder/f'step-{i}.json',row)
            print(i, 'take' if ok else 'reject', np.round([score,
                  *(stats[k] for k in ('d95_nm','rms_nm','alpha95_mrad','outside','mid_nm')),
                  *(stats['terms_nm'][k] for k in ('A5','A2','D4','B2'))],6),flush=True)
            if ok:
                best_score, best, which = score, candidate.copy(), i
                _write(folder/f'currents-{i}.json',best)
            if not np.isfinite(best_score):
                raise ValueError("Initial training pupil fails the angular bound")
            if i == iterations:
                break
            if ok:
                if i:
                    end, jac = scan.emit(best)
                f = loss(end)
                tangent = np.moveaxis(jac*(step*1.e-5), -1, 0)
                J = np.column_stack([(loss(end+d)-loss(end-d))/2.e-5 for d in tangent])
                local = J[:,fine]*(TRIM/step[fine])
                trust = min(config['trust'], trust*1.4)
                if i == 0 or protect:
                    cols = []
                    for d in tangent:
                        plus,minus = components(end+d), components(end-d)
                        cols.append({k:list((plus[k]-minus[k])/2.e-5) for k in plus})
                    if i == 0:
                        _write(folder/'response.json',dict(zip(keys,cols,strict=True)))
                    response = {k:np.column_stack([col[k] for col in cols]) for k in protect}
                    terms = components(end)
            else:
                trust *= .45
            if protect:
                bound = np.full(len(keys),trust)
                x = protected_step(J,f,config['damping'],-bound,bound,terms,response,limits)
            else:
                fit = lsq_linear(np.vstack([J,config['damping']*np.eye(len(keys))]),
                                 np.r_[-f,np.zeros(len(keys))],method='bvls',
                                 bounds=(-trust,trust),tol=1.e-11,max_iter=500)
                if not fit.success:
                    raise ArithmeticError(fit.message)
                x = fit.x
            delta = step*x
            expected = f+J@x
            def move(scale):
                return best | {k:best[k]+float(scale*v) for k,v in zip(keys,delta,strict=True)}
            if i == 0:
                # Independent centered current differences, never used as optical output.
                h = .0002
                pos,_ = scan.emit(move(h),differential=False)
                neg,_ = scan.emit(move(-h),differential=False)
                measured = (pos-neg)/(2*h)
                predicted = jac@delta
                errors = [float(np.linalg.norm((predicted-measured)[:,s])/
                                max(np.linalg.norm(predicted[:,s]),1.e-20))
                          for s in (slice(0,2),slice(2,4))]
                _write(folder/'derivative-check.json',dict(position=errors[0],slope=errors[1]))
                if max(errors) > .01:
                    raise ArithmeticError(f"Check winding tangent {errors}")
            candidate = move(1.)
        _write(folder/'selected.json',best)
        _write(folder/'best.json',dict(index=which,score=best_score,validation_required=True))


if __name__=='__main__':
    if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['output','currents','settings']:
        parser.add_argument(key,type=Path)
    parser.add_argument('--iterations',type=int,default=8)
    a=parser.parse_args()
    optimize(a.output.resolve(),sf.read(a.currents),sf.read(a.settings),a.iterations)
