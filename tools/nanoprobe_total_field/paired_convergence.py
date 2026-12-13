"""Stopping decision on matched, freshly emitted finite-tip Hard-Edge FEM beams."""
from decimal import Decimal
import math

import numpy as np

from temsim.physics.beam_statistics import _weighted_quantile
from temsim.physics.fem_source_sampling import landing_metrics


def d95_change(reference_nm, trial_nm, minimum_pct=10.):
    """A reduction exactly at the specified minimum qualifies for continuation."""
    if not (math.isfinite(reference_nm) and reference_nm > 0.
            and math.isfinite(trial_nm) and trial_nm >= 0.
            and 0. < minimum_pct < 100.):
        raise ValueError('Expected finite spot diameters and a percentage between 0 and 100')
    ref, trial, minimum = (Decimal(str(x)) for x in (reference_nm, trial_nm, minimum_pct))
    limit = ref*(100-minimum)/100
    return dict(reference_nm=float(ref), trial_nm=float(trial), limit_nm=float(limit),
                gain_pct=float(100*(ref-trial)/ref), minimum_pct=float(minimum),
                converged=trial > limit)


def _specimen(beam):
    """Check the complete transmission masks before reading the fixed physical plane."""
    ids = np.flatnonzero(beam['at'])
    if (not len(ids) or len(ids) % 2 or not np.array_equal(ids, beam['ids'])
            or not np.array_equal(ids[::2]+1, ids[1::2]) or (ids[::2] % 2).any()
            or np.any(beam['at'] & ~beam['c2']) or beam['names'][-1] != 'specimen'):
        raise ValueError('Require complete transmitted pairs at the specimen')
    end = beam['end']
    if not np.array_equal(beam['states'][ids, -1, :4], end):
        raise ValueError('Reported endpoints differ from the physical specimen')
    w = beam['weights_pA'][ids]
    if not np.array_equal(w[::2], w[1::2]):
        raise ValueError('Pair weights differ')
    result = landing_metrics(end, w*1.e-6, beam['parent'][ids])
    xy = end[:, :2]-end[0, :2]
    xy -= np.average(xy, axis=0, weights=w)
    r = np.linalg.norm(xy, axis=1)*1.e9
    result['d50_nm'] = 2.*float(_weighted_quantile(r, w, .5))
    return {key: result[key] for key in ('sample', 'sample_pA', 'd50_nm', 'd95_nm',
                                         'rms_radius_nm', 'alpha95_mrad')}


def compare_fresh(reference, candidate, minimum_pct=10.):
    """Caller supplies the two populations of this experiment, using the same seed.

    The decision uses only the current-weighted diameter at the physical
    sample. A changed aperture selection is not evidence of convergence.
    """
    for key in ('source', 'weights_pA', 'parent', 'c2', 'at', 'z_mm', 'names'):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f'Unmatched physical input, observation or aperture mask: {key}')
    source = reference['source']
    if (len(source) % 2 or not np.array_equal(
            source[::2]*[-1., -1., 1., -1., -1., 1.], source[1::2])):
        raise ValueError('Expected opposite physical emissions')
    old, new = _specimen(reference), _specimen(candidate)
    change = d95_change(old['d95_nm'], new['d95_nm'], minimum_pct)
    return dict(reference=old, candidate=new, decision=change,
                z_mm=float(reference['z_mm'][-1]), emitted=len(source),
                c2=int(reference['c2'].sum()),
                c2_pA=float(reference['weights_pA'][reference['c2']].sum()))
