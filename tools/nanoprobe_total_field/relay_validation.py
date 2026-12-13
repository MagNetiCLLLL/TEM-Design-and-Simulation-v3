"""Native-node hard-edge FEM relay observations and paired outer-pupil diagnostics."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil

import single_fan as sf
from fresh import _write
from outer_validation import _validate, _components
from pair_alignment import _metrics
from single_aberrations import _basis, _solve

PARTS = {
    'probe_hp2_hexapole': 'HP2', 'probe_tl22_lens': 'TL22',
    'probe_hpc_hexapole_x': 'HPC', 'probe_tl21_lens': 'TL21',
    'probe_hp1_hexapole': 'HP1', 'probe_hpol_hexapole_x': 'HPOL',
}


def relay_planes(z, request, receipt):
    """Keep the standard stations and add observation nodes without changing integration."""
    indices, names = sf._individual_planes(z, request, receipt)
    labels = dict(zip(indices, names, strict=True))
    windows = {v['source'].split('/')[0]: v for v in receipt['hard_edge_lens']['windows']}
    mm = z*1e3

    def mark(target, label):
        if not mm[0] < target < mm[-1]:
            raise ValueError('Relay outside the active column')
        labels.setdefault(int(np.argmin(abs(mm-target))), label)

    for key, name in PARTS.items():
        for group in ('window', 'gap'):
            lo, hi = windows[key][group+'_from_tip_mm']
            mark(lo, name+'_'+group+'_in')
            mark(hi, name+'_'+group+'_out')
    start = windows['probe_hp2_hexapole']['window_from_tip_mm'][0]
    last = windows['probe_hp1_hexapole']['window_from_tip_mm'][1]
    for t in np.r_[np.arange(start-2., start+5., .025), np.arange(start-4., last+3., .5)]:
        mark(t, 'relay_%.6f' % mm[int(np.argmin(abs(mm-t)))])
    positions = np.array(sorted(labels))
    return positions, np.array([labels[i] for i in positions])


class BlockRecorder:
    """Run the ordinary column integrator on consecutive slices of the same grid.

    Keep only the current axial field block. This path is for transmitted
    apex fans, never reuse an entrance ensemble after changing the fields.
    """
    @staticmethod
    def gun(phase, ef, bf, metal, scale, exit_z):
        event, ends, _ = sf.transport(phase, ef, bf, metal, np.empty(0), 0, scale,
                                       gun_exit_m=exit_z)
        return event, ends

    @staticmethod
    def column(mesh, table, exits, indices, ids):
        from temsim.physics.joint_fem_column import column_inputs, trace_column

        z = mesh['z']
        planes = np.full((len(ids), len(indices), 5), np.nan)
        slots = np.full(len(z), -1, dtype=np.int64)
        slots[indices] = np.arange(len(indices))
        # Keep the polar interpolation and electric arrays well below the
        # per-process commit limit during concurrent background traces.
        block = 6000
        for start in range(0, len(z)-1, block):
            stop = min(start+block, len(z)-1)
            piece = dict(mesh, z=z[start:stop+1], radius=mesh['radius'][start:stop])
            for key in ('electric_index', 'electric_dz', 'electric_fraction'):
                piece[key] = mesh[key][2*start:2*stop+1]
            initial, kin, field, radii, ep, r2, factor, polar = column_inputs(piece, table, exits)
            if start == 0:
                xy = initial
            # Carry the entrance K-phi throughout, using the same local
            # interpolation as the regular 3D trace at every shared node.
            s = (xy[:, :2]**2).sum(axis=1)
            j = np.searchsorted(r2, s, side='right')-1
            if np.any(j < 0) or np.any(j >= len(r2)-1):
                raise ValueError('Block starts outside the electric field')
            phi = ep[0, j, 0] + (s-r2[j])*ep[0, j, 1]
            if start == 0:
                phi0 = phi
            xy, loss, _ = trace_column(
                xy, kin+(phi-phi0), piece['z'], piece['radius'], np.array([0, stop-start]),
                field, radii, ep, r2, factor, polar, np.empty((len(ids), 3)),
                plane_slots=slots[start:stop+1], plane_states=planes)
            if np.any(loss != -1):
                raise ValueError('Expected all apex pairs to pass each physical stop')
            del field, ep
        return xy, loss, dict(plane_z=z[indices], plane_states=planes)


def trace(folder, currents, gun=16, column=8, *, winding_half_turn=False):
    """Fresh controlled apex fan, including a separately launched axial reference."""
    folder.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=folder) as tmp:
        point = sf.live_fields(Path(tmp), settings=currents, winding_half_turn=winding_half_turn)
        request = sf.read(sf.input_file(point, 'electrodes'))['request']
        phase, tags = sf.launches(request['cathode_geometry'], False, interleaved=True)
        states, at, c2, stops, labels, z = sf.trace_launches(
            point, request, phase, splits=column, gun_scale=.5/gun, plane_selector=relay_planes,
            recorder=BlockRecorder())
        if not (at.all() and c2.all() and tags[-1, 2] == -1 and np.isfinite(states).all()
                and not np.any(states[-1, -1, :4])):
            raise ValueError('Check transmission and axis before evaluating the relay')
        sf._write_fan(point, folder, 'fine', phase, tags, states, at, c2, stops,
                      labels, z, column, .5/gun, True)
        result = _metrics(states[:-1, -1, :4])
        result.update(n=len(tags)-1, splits=column, gun_divisor=gun, winding_half_turn=winding_half_turn,
                      field=point['solution_sha256'], currents=sf.read_controls(point['current_A']))
        _write(folder/'fine.json', result)
        receipt = sf.read(sf.input_file(point, 'table_receipt'))
        _write(folder/'windows.json', [w for w in receipt['hard_edge_lens']['windows']
                                       if w['source'].split('/')[0] in PARTS])


def half_validation(end, tags, outer):
    """Test unseen pair half-differences in pm. Fit raw x,y separately on each fold."""
    rings = _validate(end, tags, outer)
    a, _, blocks = _basis(end[:, 2:4])
    xy = end[:, :2]*1e12
    folds = [tags[:, 3] % 4 == i for i in range(4)]
    errors = {}
    cases = [(), ('C1',), ('C3',), ('C5',), ('C3','C5'), ('C1','C3','C5'),
             ('A1',), ('S3',), ('A5',)]
    for label, masks, members in [
            ('outer_azimuth', folds, outer),
            ('outer_rings', [tags[:, 2] >= rings[-2]], np.ones(len(outer), bool))]:
        results = {}
        for omitted in cases:
            keep = np.ones(a.shape[-1], dtype=bool)
            for term in omitted:
                keep[blocks[term]] = False
            x = a[:, :, keep]
            residuals = []
            for mask in masks:
                test = mask & np.repeat(members, 2)
                if not np.array_equal(mask[::2], mask[1::2]):
                    raise ValueError('Never split a pair across a fold')
                fit, _, _ = _solve(x[~mask].reshape(-1, keep.sum()), xy[~mask].ravel())
                if fit is None:
                    raise ValueError('Incomplete basis on training pupil')
                d = (x[test] @ fit - xy[test])
                residuals.append(.5*(d[::2]-d[1::2]))
            v = np.concatenate(residuals)
            results['+'.join(omitted) or 'complete'] = dict(
                pairs=len(v), rms_pm=float(np.sqrt(np.mean(np.sum(v*v, axis=1)))))
        errors[label] = results
    return errors


def half_components(end, tags, outer):
    """Equal weight per selected pair, consistent with half_difference_change."""
    _validate(end, tags, outer)
    if not np.any(outer):
        raise ValueError('No outer pairs')

    def half(v):
        return .5*(v[::2]-v[1::2])[outer]

    def dot(u, v):
        return float(np.mean(np.sum(u*v, axis=1)))

    def size(v):
        return np.sqrt(dot(v, v))

    h = half(end[:, :2]*1e12)
    parts = {k: half(v) for k, v in _components(end)[0].items()}
    np.testing.assert_allclose(sum(parts.values()), h, atol=1.e-8)
    projections = {k: dot(v, h) for k, v in parts.items()}
    np.testing.assert_allclose(sum(projections.values()), dot(h, h), atol=1.e-7)
    c3, c5 = parts['C3'], parts['C5']
    cross = 2*dot(c3, c5)
    both = c3+c5
    np.testing.assert_allclose(dot(both, both), dot(c3, c3)+dot(c5, c5)+cross, atol=1.e-7)
    return dict(pairs=int(outer.sum()), half_pm=size(h), joint_pm=size(both),
                with_focus_pm=size(both+parts['C1']), cross_pm2=cross,
                norm_pm={k: size(v) for k, v in parts.items()}, signed_pm2=projections)


def section_metrics(states, names, z_mm, pair_weight):
    """Use two-dimensional displacements in pm and exact 3D direction angles in mrad."""
    w = np.asarray(pair_weight, float)
    if (states.shape[:2] != (2*len(w), len(names)) or len(z_mm) != len(names)
            or np.any(np.diff(z_mm) <= 0) or not np.isfinite(states).all()
            or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0):
        raise ValueError('Require complete pairs at ordered observation planes')
    w = w/w.sum()
    a = states[:, :, :2]
    m = (a[::2]+a[1::2])*5e11
    h = (a[::2]-a[1::2])*5e11
    c = np.einsum('i,ijk->jk', w, m)
    dirs = np.concatenate((states[:, :, 2:4], np.ones((*states.shape[:2], 1))), axis=2)
    u = dirs[::2]*[-1., -1., 1.]
    v = dirs[1::2]
    angle = 1e3*np.arctan2(np.linalg.norm(np.cross(u, v), axis=2), (u*v).sum(axis=2))

    def rms(x):
        return np.sqrt(w @ (x*x).sum(axis=2))

    center = np.linalg.norm(c, axis=1)
    axis, relative, spread = rms(m), rms(m-c), rms(h)
    np.testing.assert_allclose(axis**2, relative**2+center**2, atol=1.e-7)
    direction = np.sqrt(w @ (angle*angle))
    return [dict(name=str(name), z_mm=float(z_mm[i]), axis_pm=axis[i],
                 centroid_pm=center[i], centered_pm=relative[i], half_pm=spread[i],
                 direction_mrad=direction[i]) for i, name in enumerate(names)]


def relay_similarity(states, names, pair_weight):
    """Least-squares scale and rotation of measured half-vectors between the gap centres."""
    w = np.asarray(pair_weight, float)
    if (len(states) != 2*len(w) or not np.isfinite(states).all()
            or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0):
        raise ValueError('Require complete, weighted opposite pairs')
    w = w/w.sum()
    xy = (states[:, :, 0]+1j*states[:, :, 1])*1e6
    h = .5*(xy[::2]-xy[1::2])
    a, b = [h[:, list(names).index(label)] for label in ('HP2', 'HP1')]
    norm_a, norm_b = w @ abs(a)**2, w @ abs(b)**2
    if min(norm_a, norm_b) <= 0.:
        raise ValueError('Degenerate relay')
    g = (w @ (a.conj()*b))/norm_a
    err = np.sqrt(w @ abs(b-g*a)**2)
    return dict(scale=abs(g), rotation_deg=float(np.angle(g, deg=True)),
                residual_um=err, relative_pct=100*err/np.sqrt(norm_b))


if __name__ == '__main__':
    if hasattr(psutil, 'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('currents', type=Path)
    parser.add_argument('--standard', action='store_true', help='Use 8/4 for comparison with the full-grid fan')
    parser.add_argument('--winding-half-turn', action='store_true')
    args = parser.parse_args()
    trace(args.output.resolve(), sf.read(args.currents), *((8, 4) if args.standard else (16, 8)),
          winding_half_turn=args.winding_half_turn)
