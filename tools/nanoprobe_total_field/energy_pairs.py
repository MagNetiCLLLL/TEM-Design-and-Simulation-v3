"""New apex emissions at matched transverse momentum or matched polar angle."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil

import single_fan as sf
from fresh import _write
from pair_alignment import _coeff


ENERGIES = (.10, .15, .30, .45, .60, .90, 1.20)
REFERENCE = ENERGIES.index(.30)


def momentum(energy):
    k = energy / sf.REST_EV
    return np.sqrt(k*(2+k))


def grid(cathode, *, sparse=False):
    # q and polar grids coincide at 0.30 eV for some rings, but each
    # temperature and grid uses its own freshly emitted pairs.
    phase, labels = [], []
    for match in ('q', 'angle'):
        for energy in ENERGIES:
            radii = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39) if match == 'q' else (3, 7, 11, 15, 19)
            ref = momentum(energy if match == 'q' else .30)
            for q in radii:
                if sparse and q not in (7, 19, 31, 39):
                    continue
                polar = float(np.degrees(np.arcsin(q*1e-6/ref)))
                for j in range(0, 16, 4 if sparse else 1):
                    az = (j+.25)*11.25
                    a = sf.Emission(0., 0., energy, polar, az).phase(cathode)
                    phase.extend((a, a*sf.OPPOSITE))
                    labels.extend((match, energy, q, polar, az+delta) for delta in (0., 180.))
    phase = np.array(phase)
    np.testing.assert_array_equal(phase[::2]*sf.OPPOSITE,phase[1::2])
    return phase, labels


def rms(arr):
    return float(np.sqrt(np.mean(np.sum(arr*arr, axis=1))))


def parts(a):
    return (a[::2]+a[1::2])*.5, (a[::2]-a[1::2])*.5


def midpoint_modes(q, az_deg, xy_pm):
    """Complex vector harmonics and held-out radial fits for the full apex fan."""
    q = np.asarray(q).reshape(-1, 32)
    az = np.deg2rad(np.asarray(az_deg).reshape(-1, 32))
    np.testing.assert_allclose(q, np.broadcast_to(q[:, :1], q.shape))
    np.testing.assert_allclose(az[:, 1::2] - az[:, ::2], np.pi)
    np.testing.assert_allclose(np.diff(az[:, ::2], axis=1), np.pi / 16)
    radius = q[:, 0].astype(float)
    if len(radius) != 10 or np.any(np.diff(radius) <= 0) or radius[0] <= 0:
        raise ValueError("Expected the ten complete, ordered transverse momentum rings")
    xy = np.asarray(xy_pm).reshape(len(radius), 32, 2)
    pos = xy[..., 0] + 1j * xy[..., 1]
    mid = (pos[:, ::2] + pos[:, 1::2]) / 2
    mid -= mid.mean()
    modes = np.arange(-16, 16, 2)
    c = np.array([(mid * np.exp(-1j * h * az[:, ::2])).mean(axis=1) for h in modes])
    power = np.mean(abs(c)**2, axis=1)
    np.testing.assert_allclose(power.sum(), np.mean(abs(mid)**2), atol=1e-18)
    rows = [dict(q_micro_mc=float(r), harmonic=int(h), re_pm=float(v.real), im_pm=float(v.imag),
                 group_ms_pm2=float(p), group_frac=float(p / power.sum()) if power.sum() else 0.)
            for h, cc, p in zip(modes, c, power, strict=True)
            for r, v in zip(radius, cc, strict=True)]

    # In a frame rotating with emission azimuth, these terms have indices -3 and +3.
    keep = np.isin(modes, (-2, 4))
    remaining = power[~keep].sum()
    z = radius / radius.max()
    fits = []
    for order in (2, 4, 6, 8):
        predicted = np.zeros_like(c[keep])
        for j, h in enumerate(modes[keep]):
            powers = np.arange(abs(h), order + 1, 2)
            if not len(powers):
                continue
            design = z[:, None]**powers
            for i in range(len(z)):
                use = np.arange(len(z)) != i
                coeff = np.linalg.lstsq(design[use], c[keep][j, use], rcond=None)[0]
                predicted[j, i] = design[i] @ coeff
        err = abs(predicted - c[keep])**2
        fits.append(dict(order=order, initial_rms_pm=float(np.sqrt(power.sum())),
                         other_rms_pm=float(np.sqrt(remaining)),
                         loo_rms_pm=float(np.sqrt(err.mean(axis=1).sum() + remaining)),
                         loo_neg2_pm=float(np.sqrt(err[0].mean())),
                         loo_pos4_pm=float(np.sqrt(err[1].mean())),
                         loo_outer_2modes_pm=float(np.sqrt(err[:, -1].sum()))))
    return dict(coefficients=rows, validation=fits)


def summarize(phase, labels, states, at, c2, sparse):
    results = []
    for name in ('q', 'angle'):
        sel = np.array([k[0] == name for k in labels])
        ids = np.flatnonzero(sel).reshape(len(ENERGIES), -1)
        np.testing.assert_allclose(np.array([labels[i][1] for i in ids.ravel()]).reshape(ids.shape),
                                   np.broadcast_to(np.asarray(ENERGIES)[:,None],ids.shape))
        t = phase[ids, 3:5]
        if name == 'angle':
            t = t / phase[ids, 5, None]
        np.testing.assert_allclose(t, np.broadcast_to(t[REFERENCE],t.shape), rtol=1e-12,atol=1e-18)
        keep = np.all(at[ids] & c2[ids],axis=0)
        if not keep.any() or not np.array_equal(keep[::2],keep[1::2]):
            raise ValueError("No usable complete pairs")
        ref = states[ids[REFERENCE,keep], -1]
        m0, h0 = parts(ref[:,:2]*1e9)
        _, t0 = parts(ref[:,2:4])
        for energy, ix in zip(ENERGIES,ids,strict=True):
            s = states[ix[keep],-1]
            xy = s[:,:2]*1e9
            m,h = parts(xy)
            diff = h-h0
            axial = -np.sum(diff*t0)/np.sum(t0*t0)
            r = dict(match=name,energy_eV=energy,emitted=len(ix),c2=int(c2[ix].sum()),
                     sample=int(at[ix].sum()),common=len(s),mid_nm=rms(m),half_nm=rms(h),
                     centered_mid_nm=rms(m-m.mean(0)), centroid_nm=float(np.linalg.norm(m.mean(0))),
                     rms_nm=rms(xy-xy.mean(0)),delta_mid_nm=rms(m-m0),delta_half_nm=rms(diff),
                     axial_equivalent_nm=float(axial),nonaxial_nm=rms(diff+axial*t0),
                     energy_delta_error_eV=float(np.max(np.abs(s[:,4]-ref[:,4]-(energy-.30)))),
                     alpha_max_mrad=float(1e3*np.arctan(np.linalg.norm(s[:,2:4],axis=1)).max()))
            if name == 'q' and not sparse:
                r['C1_nm'] = float(_coeff(s[:,:4])['C1'][0])
                if keep.all():
                    r['midpoint_modes'] = midpoint_modes(
                        [labels[i][2] for i in ix], [labels[i][4] for i in ix], xy * 1000)
            results.append(r)
    return results


def run(root, settings, *, refine=False, winding_half_turn=False):
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(dir=root) as temp:
        p = sf.live_fields(Path(temp), settings=settings, winding_half_turn=winding_half_turn)
        req = sf.read(sf.input_file(p,'electrodes'))['request']
        checks = {}
        for label, split, divisor in [('main',4,8)]+([('extra',8,16)] if refine else []):
            phase, tags = grid(req['cathode_geometry'],sparse=(label=='extra'))
            print(label,len(phase),'fresh emissions',flush=True)
            states, at, c2, _, planes, _ = sf.trace_launches(
                p,req,phase,splits=split,gun_scale=.5/divisor)
            if (planes[-1] != 'specimen' or np.any(at & ~c2)
                    or np.any(at[::2]!=at[1::2]) or np.any(c2[::2]!=c2[1::2])):
                raise ValueError("Unexpected stops or specimen plane")
            summary = summarize(phase,tags,states,at,c2,label=='extra')
            data = dict(field=p['solution_sha256'],column_divisor=split,gun_divisor=divisor,groups=summary,
                        winding_half_turn=winding_half_turn, currents=sf.read_controls(p['current_A']))
            _write(root/(label+'.json'),data)
            print(label,int(c2.sum()),int(at.sum()),[(v['energy_eV'],round(v['axial_equivalent_nm'],4))
                  for v in summary if v['match']=='q'],flush=True)
            with (root/(label+'.csv')).open('x',newline='',encoding='utf8') as f:
                w=csv.writer(f)
                w.writerow('match energy_eV reference_q_micro_mc polar_deg az_deg actual_q_mc c2 sample x_nm y_nm tx ty final_eV'.split())
                for k,tag in enumerate(tags):
                    s = states[k,-1]
                    w.writerow([*tag,np.linalg.norm(phase[k,3:5]),int(c2[k]),int(at[k]),*(s[:2]*1e9),*s[2:]])
            checks[label]={tag:states[i,-1,:2] for i,tag in enumerate(tags) if at[i]}
        if refine:
            a,b=checks['main'],checks['extra']
            if not set(b).issubset(a):
                raise ValueError('Fine check changed transmitted set')
            err=np.stack([(a[k]-v)*1e12 for k,v in b.items()])
            _write(root/'step.json',dict(common=len(b),rms_pm=rms(err),
                                         max_pm=float(np.linalg.norm(err,axis=1).max())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('currents',type=Path)
    parser.add_argument('--refine',action='store_true')
    parser.add_argument('--winding-half-turn',action='store_true')
    args = parser.parse_args()
    if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    run(args.output.resolve(),sf.read(args.currents),refine=args.refine,
        winding_half_turn=args.winding_half_turn)
