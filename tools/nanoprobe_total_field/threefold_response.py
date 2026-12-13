"""Measure signed A2/D4 and threefold responses with fresh paired Hard-Edge FEM rays."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil

from fresh import _write
from order_alignment import FieldScan, _coeff, sf

# Current increments in A for central differences, not hardware limits.
STEPS = dict(hp1=.002, hp2=.002, hpcx=.10, hpcy=.10, hpolx=.02, hpoly=.02,
             ol=1.e-6, qpolx=1.e-5, qpoly=1.e-5, tl12=.0001, tl21=.0001,
             tl22=.0001, adl=.0001, mini=.0001)
HEX = ('hp1', 'hp2', 'hpcx', 'hpcy', 'hpolx', 'hpoly')
RADII = np.arange(3., 40., 4.)


class RingScan(FieldScan):
    """Equal numbers of opposite pairs at fixed transverse launch momenta."""
    offset = 0.
    n = 16

    def initial_pairs(self, cathode):
        self.phi, phase = launch(cathode, self.offset, self.n)
        return phase


def launch(cathode, offset, n):
    momentum = np.sqrt(.30 * (.30 + 2 * sf.REST_EV)) / sf.REST_EV
    angles = (np.arange(n // 2) + .25) * 360 / n
    rows = []
    for q in RADII + offset:
        polar = np.degrees(np.arcsin(1.e-6 * q / momentum))
        for angle in angles:
            start = sf.Emission(0., 0., .30, polar, angle).phase(cathode)
            rows.extend((start, start * sf.OPPOSITE))
    return np.deg2rad(angles), np.array(rows)


def fine_fan(point, offset=0., n=16):
    """Trace a fresh full-resolution fan with a separately composed column."""
    req = sf.read(sf.input_file(point, "electrodes"))["request"]
    phi, phase = launch(req["cathode_geometry"], offset, n)
    np.testing.assert_array_equal(phase[::2]*sf.OPPOSITE, phase[1::2])
    states, at, c2, _, planes, _ = sf.trace_launches(point, req, phase, splits=4, gun_scale=.5/8)
    if planes[-1] != "specimen" or not at.all() or not c2.all():
        raise ValueError("The independently emitted fan must pass C2 and reach the specimen")
    return states[:, -1, :4], phi


def components(end, phi):
    """Complex centred pair means in pm, separated into two vector harmonics."""
    xy = (end[:, 0] + 1j * end[:, 1]) * 1.e12
    mid = ((xy[::2] + xy[1::2]) / 2 - xy.mean()).reshape(len(RADII), len(phi))
    modes = np.array([(mid * np.exp(-1j * h * phi)).mean(axis=1) for h in (-2, 4)])
    return xy, mid, modes


def norm(v):
    return float(np.sqrt(np.mean(abs(v)**2)))


def observe(end, phi):
    xy, mid, modes = components(end, phi)
    terms = _coeff(end)
    angle = np.arctan(np.linalg.norm(end[:, 2:4] - end[:, 2:4].mean(axis=0), axis=1))
    return dict(emitted=len(end), c2=len(end), specimen=len(end),
                inner_pm=norm(mid[:5]), outer_pm=norm(mid[5:]), mid_pm=norm(mid),
                centroid_pm=float(abs(xy.mean())), rms_pm=norm(xy-xy.mean()),
                d95_pm=float(2*np.quantile(abs(xy-xy.mean()), .95)),
                alpha95_mrad=float(1.e3*np.quantile(angle, .95)),
                minus2_pm=norm(modes[0]), plus4_pm=norm(modes[1]),
                signed_pm={k: (1000*terms[k]).tolist() for k in ('A2', 'D4', 'C1', 'A1', 'C3', 'A5')})


def response(scan, folder):
    """All stops are checked by FieldScan.emit, which fails on any missing ray."""
    base, _ = scan.emit(scan.base, differential=False)
    start = observe(base, scan.phi)
    _write(folder/'start.json', start)
    print('reference', start, flush=True)
    jac, rows = [], {}
    for name, step in STEPS.items():
        measurements = []
        for sign in (-1, 1):
            currents = scan.base | {name: scan.base[name] + sign*step}
            end, _ = scan.emit(currents, differential=False)
            measurements.append(end)
        a, b = measurements
        minus, plus = [observe(s, scan.phi) for s in measurements]
        slope = (b-a)/(2*step)
        jac.append(slope)
        chi = np.concatenate([(np.array(plus['signed_pm'][term]) -
                               np.array(minus['signed_pm'][term]))/(2*step)
                              for term in ('A2', 'D4')])
        _, mid, modes = components(slope, scan.phi)
        raw = (b[:, :2]-a[:, :2]) / 2
        even = (b[:, :2]+a[:, :2]) / 2 - base[:, :2]
        quality = float(np.linalg.norm(even) / max(np.linalg.norm(raw), 1.e-30))
        rows[name] = dict(step_A=step, minus=minus, plus=plus, signed_pm_A=chi.tolist(),
                          inner_pm_A=norm(mid[:5]), outer_pm_A=norm(mid[5:]),
                          minus2_pm_A=norm(modes[0]), plus4_pm_A=norm(modes[1]),
                          asymmetry_ratio=quality)
        print(name, np.round(chi, 5), 'inner, outer, nonlinearity',
              np.round([norm(mid[:5]), norm(mid[5:]), quality], 7), flush=True)
    matrix = np.array([rows[k]['signed_pm_A'] for k in HEX]).T
    scale = np.linalg.norm(matrix, axis=0)
    if np.any(scale == 0) or not np.isfinite(scale).all():
        raise ValueError("Unresolved hexapole response")
    normalized = matrix / scale
    sv = np.linalg.svd(normalized, compute_uv=False)
    _write(folder/'response.json', dict(rows=rows, normalized_singular_values=sv.tolist()))
    print('normalized singular values', sv, flush=True)
    return base, np.stack(jac, axis=-1)


def objective(end, ref, phi):
    xy, mid, _ = components(end, phi)
    old, _, _ = components(ref, phi)
    half_change = ((xy[::2]-xy[1::2]) - (old[::2]-old[1::2]))/2
    angle_change = (end[:, 2:4] - ref[:, 2:4]) * 1.e3
    # Equal ring weights, concentrating on the common displacement of each pair.
    # Penalize changes in focus, beam angle and the position of the optical axis.
    residuals = np.r_[mid.ravel(), .25*half_change, .10*(xy-xy.mean()),
                      8*xy.mean(), 8*angle_change.ravel()]
    return np.r_[residuals.real, residuals.imag]/np.sqrt(len(end)/2)


def propose(scan, folder, base, jac):
    from scipy.optimize import lsq_linear
    keys = list(STEPS)
    scales = dict(hp1=.04, hp2=.06, hpcx=1.5, hpcy=1.5, hpolx=.25, hpoly=.25,
                  ol=.00005, qpolx=.0003, qpoly=.0003, tl12=.04, tl21=.04,
                  tl22=.04, adl=.04, mini=.01)
    scale = np.array([scales[k] for k in keys])
    def loss(state):
        return objective(state, base, scan.phi)
    f = loss(base)
    # Only the proposal uses the linear response. Measure every physical trial again.
    J = np.column_stack([loss(base + jac[:, :, j]*s)-f for j, s in enumerate(scale)])
    trim = [keys.index(k) for k in ('hp1', 'hp2', 'ol', 'qpolx', 'qpoly')]
    solution = lsq_linear(np.vstack([J, .1*np.eye(len(keys))]),
                          np.r_[-f, np.zeros(len(keys))], bounds=(-1., 1.),
                          method='bvls', tol=1.e-11, max_iter=500)
    if not solution.success:
        raise ArithmeticError(solution.message)
    step = solution.x
    trials = []
    for i in range(3):
        currents = scan.base | {k: scan.base[k]+float(ds)
                                for k, ds in zip(keys, step*scale, strict=True)}
        end, _ = scan.emit(currents, differential=False)
        metrics = observe(end, scan.phi)
        trials.append(dict(currents=currents, metrics=metrics, score=float(np.linalg.norm(loss(end)))))
        print('measured', i, metrics, flush=True)
        error = loss(end) - (f + J @ step)
        delta = np.linalg.lstsq(J[:, trim], -error, rcond=1.e-10)[0]
        if np.linalg.norm(J[:, trim] @ delta) < .001:
            break
        step[trim] = np.clip(step[trim]+delta, -1., 1.)
    choice = min(trials, key=lambda item: item['score'])
    _write(folder/'trials.json', trials)
    _write(folder/'candidate.json', choice['currents'])
    return choice['currents']


def validate(folder, settings, label):
    with TemporaryDirectory(dir=folder) as tmp:
        point = sf.live_fields(Path(tmp), settings=settings, winding_half_turn=True)
        # Independently composed fields, twice as many directions and shifted radii.
        end, phi = fine_fan(point, offset=-1., n=32)
        result = observe(end, phi)
        result['field'] = point['solution_sha256']
        _write(folder/(label+'.json'), result)
        print(label, result, flush=True)


def compare_beams(baseline, trial):
    """Reduce a matched, current-weighted pair of finite-tip traces from this run."""
    from paired_convergence import compare_fresh

    result = compare_fresh(baseline, trial)
    for label, beam in (('reference', baseline), ('candidate', trial)):
        x = beam['end'][:, :2] * 1.e12
        w = beam['weights_pA'][beam['ids']]
        midpoint = (x[::2] + x[1::2]) / 2 - np.average(x, axis=0, weights=w)
        result[label]['mid_pm'] = float(np.sqrt(np.average(
            np.sum(midpoint**2, axis=1), weights=w[::2])))
    return result


def verify_finite_tip(folder, reference, candidate, count, seed):
    from precision_beam import run as trace

    beams = []
    for name, settings in (('reference-beam', reference), ('candidate-beam', candidate)):
        directory = folder/name
        trace(directory, settings, seed, count, 8, 4, tip_spread=.25, separate=True,
              winding_half_turn=True, wave_bins=3)
        with np.load(directory/'beam.npz', allow_pickle=False) as data:
            beams.append(dict(data))
    outcome = compare_beams(*beams)
    _write(folder/'weighted.json', outcome)
    print('finite tip', outcome, flush=True)


def run(folder, settings, count=0, seed=12132302):
    if count < 0 or count % 2:
        raise ValueError('Use an even finite-tip count, or zero for the fan only')
    folder.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=folder) as tmp:
        point = sf.live_fields(Path(tmp), settings=settings, winding_half_turn=True)
        scan = RingScan(point, STEPS, 8, 4)
        _write(folder/'input.json', dict(field=point['solution_sha256'], currents=scan.base,
                                         half_turn=point['linear_composition']['reference']['winding_half_turn']))
        base, jac = response(scan, folder)
        candidate = propose(scan, folder, base, jac)
        del scan
    validate(folder, settings, 'reference-check')
    validate(folder, candidate, 'candidate-check')
    if count:
        verify_finite_tip(folder, settings, candidate, count, seed)


if __name__ == '__main__':
    if hasattr(psutil, 'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('currents', type=Path)
    parser.add_argument('--count', type=int, default=0, help='Finite-tip electrons per setting')
    parser.add_argument('--seed', type=int, default=12132302)
    args = parser.parse_args()
    run(args.output.resolve(), sf.read(args.currents), args.count, args.seed)
