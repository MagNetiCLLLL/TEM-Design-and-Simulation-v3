"""Fresh, non-persistent paired-ray alignment on the active Hard-Edge Lens FEM."""
import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil
import single_fan as sf
from fresh import _write


def _rms(x):
    return float(np.sqrt(np.mean(np.sum(x*x, axis=1))))


def _sparse(tags):
    ring, az = tags[:, 2], tags[:, 3]
    return ((np.isin(ring, [0, 4, 9, 10, 13, 16, 17, 18, 19, 20])
             & (az % 4 == 0)) | (ring < 0))


def compare(a, b):
    ta, sa, oka = a
    tb, sb, okb = b
    np.testing.assert_array_equal(ta, tb)
    rows = oka & okb & (ta[:, 2] >= 0)
    if not np.array_equal(rows[:-1:2], rows[1:-1:2]):
        raise ValueError("Unpaired arrival in convergence test")
    delta = (sb[rows, -1, :2]-sa[rows, -1, :2])*1e12
    mid = (delta[::2]+delta[1::2])*.5
    half = (delta[::2]-delta[1::2])*.5
    return dict(common=int(rows.sum()), changed=int((oka != okb).sum()),
                gun_xy_nm=_rms((sb[rows, 0, :2]-sa[rows, 0, :2])*1e9),
                gun_slope_urad=_rms((sb[rows, 0, 2:4]-sa[rows, 0, 2:4])*1e6),
                specimen_pm=_rms(delta), mid_pm=_rms(mid), half_pm=_rms(half))


def converge(root, settings=None):
    with TemporaryDirectory(dir=root) as temp:
        point = sf.live_fields(Path(temp), settings=settings)
        _write(root/"inputs.json", dict(currents=sf.read_controls(point['current_A']),
                                        field=point["solution_sha256"]))
        results, report = {}, {}
        for gun, column in [(1,1),(1,2),(1,4),(2,1),(4,1),(8,1),(16,1),(8,4),(16,8)]:
            label = f"g{gun}-c{column}"
            start = time.perf_counter()
            trial = sf.shoot(point, root, label, splits=column, gun_scale=.5/gun, subset=_sparse)
            results[label] = trial
            against = ["g1-c1"]
            if gun == 1 and column > 2:
                against.append(f"g1-c{column//2}")
            elif gun > 2 and column == 1:
                against.append(f"g{gun//2}-c1")
            elif gun > 1 and column > 1:
                against.append(f"g{gun}-c1")
                if (gun,column) == (8,4):
                    against.append("g1-c4")
                if (gun,column) == (16,8):
                    against.append("g8-c4")
            row = report[label] = {ref: compare(results[ref], trial) for ref in against}
            print(label, round(time.perf_counter()-start, 2), row, flush=True)
        _write(root/"convergence.json", report)


# Local scales are in A. They regularize numerical search directions, not hardware limits.
SCALES = dict(ol=.000025, qpolx=.00018, qpoly=.00018, hp1=.07, hp2=.07,
              hpolx=.7, hpoly=.7, hpcx=3., hpcy=3.)


class Derivatives:
    """Compute physical winding responses on the current RK stages only."""

    def __init__(self, point, controls):
        self.point = point
        self.controls = list(controls)

    def allocate(self, size, steps):
        if size*steps*128 > 1024**3:
            raise MemoryError("Reduce the number of training pairs")
        return np.arange(size), np.empty((size, steps, 4, 4))

    def evaluate(self, slots, stages, loss, end, initial, energy, z, table, field, scales, ep, r2, factor):
        from tangent_fields import winding_derivatives
        from tangent_map import landing_jacobian
        if (loss != -1).any():
            raise ValueError("A tuning ray was clipped")
        nodes = np.empty(2*len(z)-1)
        nodes[::2], nodes[1::2] = z, .5*(z[1:]+z[:-1])
        responses = winding_derivatives(self.point, table, nodes, self.controls)
        s = np.sum(initial[:, :2]**2, axis=1)
        j = np.searchsorted(r2, s, side="right") - 1
        phi = ep[0, j, 0] + (s-r2[j])*ep[0, j, 1]
        self.jac = landing_jacobian(stages, z, energy, phi, field, scales, ep, r2, factor, responses)


def _training(tags):
    # Never use off-axis or energy-shifted rays in a monoenergetic fit.
    return ((np.isin(tags[:, 2], [1, 5, 8, 11, 13, 15, 16, 17, 18])
             & (tags[:, 3] % 2 == 0)) | (tags[:, 2] < 0))


def _coeff(end):
    from single_aberrations import _basis, _solve
    basis, _, blocks = _basis(end[:, 2:4])
    coef, _, _ = _solve(basis.reshape(2*len(end), -1), end[:, :2].ravel()*1e9)
    if coef is None:
        raise ValueError("Angular sample cannot identify all terms")
    return {k: coef[v] for k, v in blocks.items()}


def _metrics(end):
    terms = _coeff(end)
    xy = end[:, :2]*1e9
    mid = (xy[::2]+xy[1::2])*.5
    a = np.arctan(np.linalg.norm(end[:, 2:4], axis=1))*1e3
    return dict(rms_nm=_rms(xy-xy.mean(0)), axis_nm=_rms(xy), mid_nm=_rms(mid),
                centered_mid_nm=_rms(mid-mid.mean(0)), alpha95_mrad=float(np.percentile(a, 95)),
                terms_nm={k: float(np.linalg.norm(v)) for k, v in terms.items()},
                signed_nm={k: v.tolist() for k, v in terms.items()})


def proposal(end, jac, scales, reg, balance=False):
    from scipy.optimize import lsq_linear
    # Penalize actual landing displacement from the mechanical axis, a
    # change in radial semi-angle, and changes in the fitted high orders.
    x = end[:, :2]*1e9
    j = jac[:, :2]*1e9
    slope = end[:, 2:4]
    r = np.linalg.norm(slope, axis=1)
    angle = 1e3*np.einsum('ij,ijk->ik',slope,jac[:, 2:4])/(r*(1+r*r))[:, None]
    a = np.array(list(scales.values()))
    def target(y):
        coef = _coeff(y)
        if balance:
            return np.concatenate([coef['A2'], coef['D4'], 6*coef['A5'], 5*coef['B2'],
                                   1.5*coef['C3'], 1.5*coef['C5']])
        return np.concatenate([coef[k] for k in ("A2", "D4", "A5")])
    col = []
    for i, step in enumerate(a*1e-4):
        delta = jac[:, :, i]*step
        col.append((target(end+delta) - target(end-delta))/(2*step))
    n = len(x)
    terms = .045
    A = np.vstack([j.reshape(2*n, -1)/np.sqrt(n), angle*.6/np.sqrt(n),
                   np.array(col).T*terms])
    b = np.r_[x.ravel()/np.sqrt(n), np.zeros(n), terms*target(end)]
    result = lsq_linear(np.vstack((A*a, reg*np.eye(len(a)))), np.r_[-b, np.zeros(len(a))],
                        bounds=(-1, 1), tol=1e-12)
    if not result.success:
        raise RuntimeError(result.message)
    return {key:float(v) for key,v in zip(scales,result.x*a)}


def tune(root, steps, settings=None, *, coupled=False, gun=4, column=2, reg=.006, scale=1.,
         balance=False):
    scales = SCALES.copy()
    if coupled:
        scales.update(adl=.025, tl22=.045, tl21=.045, tl12=.045, mini=.012)
    scales = {k: v*scale for k, v in scales.items()}
    report = []
    for i in range(steps+1):
        start = time.perf_counter()
        with TemporaryDirectory(dir=root) as temp:
            point = sf.live_fields(Path(temp), settings=settings)
            settings = sf.read_controls(point['current_A'])
            observer = Derivatives(point, scales) if i < steps else None
            t,s,ok = sf.shoot(point,root,f"train-{i}",splits=column,gun_scale=.5/gun,
                              subset=_training,differential=observer)
            if not ok.all() or t[-1,2] != -1 or not np.all(s[-1,-1,:4] == 0):
                raise ValueError("Unexpected occlusion or reference shift")
            end = s[:-1,-1,:4]
            stats = _metrics(end)
            row = dict(index=i,gun=gun,column=column,field=point["solution_sha256"],
                       settings=settings, metrics=stats)
            print(i,round(time.perf_counter()-start,2),stats,flush=True)
            _write(root/f"currents-{i}.json",settings)
            if observer is not None:
                step = proposal(end,observer.jac[:-1],scales,reg,balance)
                row.update(step_A=step)
                print("Trial change A",step,flush=True)
                settings = settings | {k: settings[k]+v for k,v in step.items()}
            report.append(row)
            _write(root/f"tune-{i}.json",row)
    _write(root/"tuning.json",report)


def verify(root, settings, *, fine=True, varied=False):
    """Test only on new emissions, including angles between all of the training rings."""
    report = {}
    with TemporaryDirectory(dir=root) as temp:
        point = sf.live_fields(Path(temp), settings=settings)
        _write(root/"inputs.json", dict(currents=sf.read_controls(point['current_A']),
                                        field=point["solution_sha256"]))
        if fine:
            checks = {}
            for gun,column in [(8,4),(16,8)]:
                label = f"g{gun}-c{column}"
                checks[label] = sf.shoot(point, root, label, splits=column,
                                         gun_scale=.5/gun, subset=_sparse)
            resolution = compare(checks["g8-c4"], checks["g16-c8"])
            _write(root/"resolution.json", resolution)
            print("Resolution",resolution,flush=True)
        for label, split, gun in [("native",1,1),("fine",4,8)]:
            tags,s,ok = sf.shoot(point,root,label,splits=split,gun_scale=.5/gun,interleaved=True)
            if not ok.all() or tags[-1,2] != -1 or not np.all(s[-1,-1,:4] == 0):
                raise ValueError("Held-out ring clipping or reference shift")
            end = s[:-1,-1,:4]
            stats = _metrics(end)
            stats.update(n=len(end), splits=split, gun_divisor=gun,
                         max_radius_nm=float(np.linalg.norm(end[:,:2],axis=1).max()*1e9))
            report[label] = stats
            print(label,stats,flush=True)
            _write(root/f"{label}.json",stats)
        # Same settings, fresh controlled emissions, no finite-difference
        # approximations in the evaluation.
        tags, s, ok = sf.shoot(point, root, 'pair', controls=False)
        report['pair'] = sf.check_individual(point, root, tags, s, ok)
        if varied:
            report['varied'] = varied_scan(point, root)
        _write(root/"validation.json",report)


def varied_scan(point, root):
    """Probe off-axis origins and kinetic energies on a distinct validation grid."""
    def subset(tags):
        return ((np.isin(tags[:, 2], [1, 3, 5, 7, 8, 10, 11, 13, 15, 17, 18, 19])
                 & (tags[:, 3] % 2 == 1)) | (tags[:, 2] < 0))
    tags, states, at = sf.shoot(point, root, 'varied', controls=True, subset=subset,
                                interleaved=True, splits=4, gun_scale=.0625)
    rows = []
    for r,e in np.unique(tags[:-1,:2],axis=0):
        mask = (tags[:,0]==r) & (tags[:,1]==e) & (tags[:,2]>=0)
        use = mask & at
        if not np.array_equal(use[:-1:2],use[1:-1:2]):
            raise ValueError("One-sided stop in varied emission")
        x = states[use,-1,:2]*1e9
        rows.append(dict(radius_nm=float(r),energy_eV=float(e),emitted=int(mask.sum()),sample=len(x),
                         rms_nm=_rms(x-x.mean(0)),mid_nm=_rms((x[::2]+x[1::2])*.5)))
    _write(root/"varied.json", rows)
    return rows


def verify_grid(root, settings, grid):
    """Independently re-emit all interleaved apex rings at a specified resolution."""
    gun, column = grid
    if gun not in (1, 2, 4, 8, 16, 32) or column not in (1, 2, 4, 8):
        raise ValueError("Unsupported single-electron integration grid")
    with TemporaryDirectory(dir=root) as temp:
        point = sf.live_fields(Path(temp), settings=settings)
        tags, states, at = sf.shoot(point, root, "fine", splits=column,
                                    gun_scale=.5/gun, interleaved=True)
        if not at.all() or tags[-1, 2] != -1 or np.any(states[-1, -1, :4]):
            raise ValueError("Interleaved ring clipping or reference shift")
        stats = _metrics(states[:-1, -1, :4])
        stats.update(n=len(tags)-1, splits=column, gun_divisor=gun,
                     field=point["solution_sha256"], currents=sf.read_controls(point["current_A"]))
        _write(root / "fine.json", stats)
        print("Verified", len(tags)-1, "rays", grid, stats["mid_nm"], flush=True)


def weighted(root, settings, n=4096, seed=28677, *, grid=(8,4)):
    """Fresh angular net for a current-weighted check at either integration grid."""
    from fresh import write_tip_source
    from temsim.fem.population import population_plan, launch_population
    from temsim.fem.profiles import fem_illumination_mode, paired_tip_population, TIP_PAIR_SCHEMA
    from temsim.physics.fem_source_sampling import landing_metrics
    with TemporaryDirectory(dir=root) as temp:
        point = sf.live_fields(Path(temp), settings=settings)
        request = sf.read(sf.input_file(point, "electrodes"))["request"]
        write_tip_source(point, Path(temp), request)
        plan = population_plan(fem_illumination_mode(point), n, seed=seed)
        radius = request["cathode_geometry"]["apex_radius_nm"]
        with np.load(Path(temp)/"tip-source.npz") as data:
            phase, weight, parent = launch_population(data["phase"], data["weight_uA"], radius, plan)
        phase, weight, identity = paired_tip_population(phase, weight, sampling=TIP_PAIR_SCHEMA)
        gun, column = grid
        if gun not in (1, 2, 4, 8, 16, 32) or column not in (1, 2, 4, 8):
            raise ValueError("Unsupported weighted integration grid")
        print("Independent emission", len(phase), "grid divisors", gun, column, flush=True)
        states, at, c2, _, names, _ = sf.trace_launches(
            point, request, phase, splits=column, gun_scale=.5/gun)
        if (np.any(at & ~c2) or names[-1] != "specimen"
                or np.any(at[::2] != at[1::2]) or np.any(c2[::2] != c2[1::2])):
            raise ValueError("Investigate asymmetric stops")
        end = states[at,-1,:4]
        current = weight[at]
        probe = landing_metrics(end,current,parent[at])
        mid = (end[::2,:2]+end[1::2,:2])*5e8
        probe["mid_nm"] = float(np.sqrt(np.average((mid*mid).sum(1),weights=current[::2])))
        row = dict(emitted=n, seed=seed, gun_divisor=gun, column_divisor=column, launch_sha=identity,
                   field=point["solution_sha256"], c2=int(c2.sum()), c2_pA=float(weight[c2].sum()*1e6),
                   probe=probe, currents=sf.read_controls(point["current_A"]))
        print(row, flush=True)
        _write(root/"weighted.json",row)
        np.savez_compressed(root/"weighted.npz",xy_nm=end[:,:2]*1e9,weights_pA=current*1e6,
                            ids=np.flatnonzero(at),parent_ids=parent[at])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tune", type=int)
    parser.add_argument("--currents", type=Path)
    parser.add_argument("--coupled", action="store_true")
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--gun", type=int, default=4)
    parser.add_argument("--column", type=int, default=2)
    parser.add_argument("--reg", type=float, default=.006)
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fan-grid", type=int, nargs=2, metavar=("GUN", "COLUMN"),
                        help="Re-emit the full interleaved single-electron fan on one grid")
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--weighted-grid", type=int, nargs=2, metavar=("GUN", "COLUMN"),
                        help="Weighted check with specified gun and column step divisors")
    parser.add_argument("--seed", type=int, default=28677, help="Seed for the weighted check")
    parser.add_argument("--skip-finest", action="store_true")
    parser.add_argument("--varied", action="store_true")
    args = parser.parse_args()
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    if args.fan_grid:
        verify_grid(folder, sf.read(args.currents) if args.currents else None, args.fan_grid)
    elif args.weighted or args.weighted_grid:
        weighted(folder, sf.read(args.currents) if args.currents else None, seed=args.seed,
                 grid=args.weighted_grid or (8,4))
    elif args.verify:
        verify(folder, sf.read(args.currents) if args.currents else None, fine=not args.skip_finest,
               varied=args.varied)
    elif args.varied:
        with TemporaryDirectory(dir=folder) as temp:
            settings = sf.read(args.currents) if args.currents else None
            varied_scan(sf.live_fields(Path(temp),settings=settings), folder)
    elif args.tune is not None:
        tune(folder, args.tune, sf.read(args.currents) if args.currents else None,
             coupled=args.coupled, gun=args.gun, column=args.column, reg=args.reg, scale=args.scale,
             balance=args.balance)
    else:
        converge(folder, sf.read(args.currents) if args.currents else None)
