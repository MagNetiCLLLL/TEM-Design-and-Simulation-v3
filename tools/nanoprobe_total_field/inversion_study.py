"""Fresh fixed-pupil interventions on the half-turn symmetry of an installed FEM bore.

The projector changes only a temporary field array inside the recorder. It is
not a new current setting. Launches and stops always use the live FEM path.
"""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil

import single_fan as sf
from fresh import WindowStudy, _write
from relay_validation import BlockRecorder, relay_planes, section_metrics
from temsim.fem.optical_controls import ELEMENTS
from temsim.physics.bore_symmetry import check_geometry, turned, project_winding

HEX = frozenset(('hp2', 'hp1', 'hpcx', 'hpcy', 'hpolx', 'hpoly'))
MAIN = frozenset(('hp2', 'hp1'))
RINGS = (3, 7, 11, 15, 18, 19)


def breaking(b):
    return .5*(b-turned(b))


def quadrupole(b):
    """Extract cylindrical m=2, which preserves a half-turn but breaks a third-turn."""
    n = b.shape[2]
    if n < 6 or n % 2:
        raise ValueError('Require a uniform even angular grid with at least six points')
    angle = np.arange(n)*(2*np.pi/n)
    cs, sn = np.cos(angle), np.sin(angle)
    mode = np.exp(2j*angle)

    def select(v):
        a = (v @ mode.conj()) / n
        return 2*(a[..., None]*mode).real

    br = select(b[..., 0]*cs+b[..., 1]*sn)
    bt = select(b[..., 1]*cs-b[..., 0]*sn)
    result = np.stack((br*cs-bt*sn, br*sn+bt*cs, select(b[..., 2])), axis=-1)
    result[:, 0] = 0.
    return .5*(result+turned(result))


def sources(point, table):
    """Recover signed winding contributions. Require exact reconstruction."""
    profile = sf.read(sf.default_fem_profile())
    study = WindowStudy(profile, sf.load_bore_table(profile, 'column'), inputs_only=True)
    if not all(np.array_equal(table[k], study._table[k]) for k in ('radii_m', 'z_m')):
        raise ValueError('Winding grid changed')
    keys = {v: k for k, v in ELEMENTS.items()}
    amps = {k: point['current_A'][k] for k in study.currents}
    _, _, plan = study._plan(amps, *study._original)
    full = np.zeros_like(table['polar_field_T'])
    for key, part in study._responses.items():
        tag = keys[key.split('/')[0]]
        if not amps[key]:
            continue
        scale, extra, _ = plan[key]
        b = part.adjusted(scale, extra, study._radii, study._angles)
        b *= amps[key]/part.reference_a
        full[part.section] += b
        yield tag, key, part.section, b
    np.testing.assert_array_equal(full, table['polar_field_T'])


def winding_parity(point, table, case):
    """Project each signed linear response separately in a half-turn symmetric model.

    This diagnostic is restricted to the centred linear installation with
    opposite coils and no dipole currents. The total field may still contain
    hexapoles. Do not project the combined field onto the even subspace.
    """
    choices = {'winding': set(ELEMENTS), 'winding_hp1': {'hp1'},
               'winding_tl22': {'tl22'}, 'winding_both': {'hp1', 'tl22'}}
    selected = choices[case]
    data = sf.read(sf.input_file(point, 'geometry_recipe'))['recipe']
    if point['refinement']['magnetic']['material_model'] != 'linear':
        raise ValueError('Linear winding responses required')
    if any(point['current_A'][key] for key, v in data['sources'].items() if v['kind'] == 'saddle'):
        raise ValueError('An active saddle channel requires a separate symmetry analysis')
    geometry = check_geometry(data, point['current_A'])
    result = np.zeros_like(table['polar_field_T'])
    log = []
    for tag, key, sl, b in sources(point, table):
        sign = geometry['signs'][key]
        expected = project_winding(b, sign)
        np.testing.assert_array_equal(expected, sign*turned(expected))
        result[sl] += expected if tag in selected else b
        reject = b-expected
        rms = np.sqrt(np.mean(np.sum(reject[:, 1]**2, axis=-1), axis=-1))
        log.append(dict(control=tag, name=key, sign=sign, applied=tag in selected,
                        radius_um=float(table['radii_m'][1]*1e6),
                        peak_uT=float(rms.max()*1e6),
                        peak_z_mm=float(table['z_m'][sl][rms.argmax()]*1e3)))
    digest = hashlib.sha256(np.ascontiguousarray(result)).hexdigest()
    report = dict(case=case, raw_field=point['solution_sha256'], projected_array_sha256=digest,
                  geometry=geometry, rejected_by_winding=log)
    return dict(table, polar_field_T=result, field_sha=np.array(digest)), report


def intervention(point, table, case):
    if case.startswith('winding'):
        return winding_parity(point, table, case)
    raw = table['polar_field_T']
    result = .5*(raw+turned(raw))
    fields = []
    keep = {'pi': set(), 'rotated': None, 'all': None, 'hp1': {'hp1'}, 'hp2': {'hp2'},
            'main': MAIN, 'main_c': MAIN | {'hpcx', 'hpcy'}, 'hex': HEX,
            'nonhex': set(ELEMENTS)-HEX, 'tl22': {'tl22'}, 'no_tl22': set(ELEMENTS)-{'tl22'},
            'no_adl': set(ELEMENTS)-{'adl'}, 'no_hex_tl22': set(ELEMENTS)-HEX-{'tl22'}}
    remove_quad = {'no_m2': set(ELEMENTS), 'no_hp1_m2': {'hp1'},
                   'no_qpol_m2': {'qpolx', 'qpoly'}, 'no_mixed_m2': set(ELEMENTS)-{'qpolx', 'qpoly'}}
    allowed = keep['all' if case in remove_quad else case]
    if case in remove_quad:
        result = raw.copy()
    for tag, key, sl, b in sources(point, table):
        bad = breaking(b)
        if tag in remove_quad.get(case, ()):
            result[sl] -= quadrupole(b)
        if allowed is not None and tag in allowed:
            result[sl] += bad
        amp = np.linalg.norm(bad[:, 1], axis=-1)*1.e6
        rms = np.sqrt((amp*amp).mean(axis=-1))
        fields.append(dict(name=key, control=tag, current_A=float(point['current_A'][key]),
                           radius_um=float(table['radii_m'][1]*1.e6),
                           peak_rms_uT=float(rms.max()),
                           peak_z_mm=float(table['z_m'][sl][rms.argmax()]*1.e3),
                           max_uT=float(amp.max()), max_axis_Bz_uT=float(abs(b[:,0,0,2]).max()*1.e6)))
    if case == 'rotated':
        result = turned(raw)
    if case == 'all':
        result = raw.copy()
    if case in remove_quad:
        np.testing.assert_allclose(breaking(result), breaking(raw), rtol=1.e-13, atol=1.e-15)
    else:
        np.testing.assert_allclose(result+turned(result), raw+turned(raw), rtol=1.e-13, atol=1.e-15)
    digest = hashlib.sha256(np.ascontiguousarray(result)).hexdigest()
    report = dict(case=case, raw_field=point['solution_sha256'], projected_array_sha256=digest,
                  breaking_sources=sorted(allowed) if allowed is not None else ('rotated' if case == 'rotated' else 'all'),
                  removed_m2=sorted(remove_quad.get(case, ())), winding_fields=fields)
    return dict(table, polar_field_T=result, field_sha=np.array(digest)), report


class InterventionRecorder(BlockRecorder):
    def __init__(self, point, case):
        self.point, self.case = point, case

    def column(self, mesh, table, exits, indices, ids):
        diagnostic, self.report = intervention(self.point, table, self.case)
        return super().column(mesh, diagnostic, exits, indices, ids)


def run(folder, settings, case, rings=RINGS):
    folder.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=folder) as path:
        point = sf.live_fields(Path(path), settings=settings)
        request = sf.read(sf.input_file(point, 'electrodes'))['request']
        phase, tags = sf.launches(request['cathode_geometry'], False, interleaved=True)
        use = np.isin(tags[:, 2], [-1, *rings])
        phase, tags = phase[use], tags[use]
        np.testing.assert_array_equal(phase[1:-1:2], phase[:-1:2]*sf.OPPOSITE)
        recorder = InterventionRecorder(point, case)
        states, at, c2, stops, names, z = sf.trace_launches(
            point, request, phase, splits=4, gun_scale=.5/8, recorder=recorder, plane_selector=relay_planes)
        if not (at.all() and c2.all() and np.isfinite(states).all() and not np.any(states[-1,-1,:4])):
            raise ValueError('Expected intact apex pairs and an on-axis reference')
        rep = recorder.report
        rows = section_metrics(states[:-1], names, z, tags[:-1:2, 5])
        rep.update(controls=sf.read_controls(point['current_A']), rings=list(rings),
                   c2=int(c2.sum()), sample=int(at.sum()), specimen=rows[-1])
        np.savez_compressed(folder/'planes.npz', phase=phase, tags=tags, states=states, names=names,
                            z_mm=z, passed=c2, arrived=at, field=rep['projected_array_sha256'])
        _write(folder/'check.json', rep)
        print(case, rep['sample'], rep['specimen'], flush=True)


if __name__ == '__main__':
    if hasattr(psutil, 'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('currents', type=Path)
    parser.add_argument('case', nargs='+')
    cli = parser.parse_args()
    for label in cli.case:
        run(cli.output.resolve()/label, sf.read(cli.currents), label)
