"""Checked superposition of signed winding fields at the installed RK nodes."""

from __future__ import annotations

from copy import copy

import numpy as np
from numba import njit

from temsim.fem.illumination import packs
from temsim.physics.fem_inner_batch import _batch


@njit(nogil=True, cache=True)
def _changed(base, sample):
    """Retain every differing block, including weak spline tails."""
    n = len(base)
    changed = np.zeros((n+63)//64, np.bool_)
    for i in range(n):
        if changed[i//64]:
            continue
        for j in range(base.shape[1]):
            if base[i, j] != sample[i, j]:
                changed[i//64] = True
                break
    return changed


@njit(nogil=True, cache=True)
def _add(out, reference, delta, scale, reset):
    for j in range(len(out)):
        out[j] = (reference[j] if reset else out[j]) + delta[j]*scale


class _Field:
    """Mutable scratch, disjoint from the check solver and the accepted fields."""

    def __init__(self, source):
        self.reference = source.copy(order="C")
        self.output = self.reference.copy()
        self.dirty = []
        self.previous = ()

    def difference(self, sample):
        ref = self.reference
        changed = _changed(ref.reshape(len(ref), -1), sample.reshape(len(sample), -1))
        edges = np.flatnonzero(np.diff(changed, prepend=False, append=False))*64
        return [(slice(i, j), (sample[i:j]-ref[i:j]).ravel()) for i, j in edges.reshape(-1, 2)]

    def combine(self, terms):
        # Restore only touched intervals. Always start at the capture to
        # prevent accumulated roundoff during large or reversing gestures.
        key = tuple((name, scale) for name, scale, _ in terms)
        if self.previous == key:
            return
        self.previous = None
        pending = {(s.start, s.stop) for _, _, parts in terms for s, _ in parts}
        for section in self.dirty:
            if (section.start, section.stop) not in pending:
                self.output[section] = self.reference[section]
        self.dirty.clear()
        # Partition only the scratch writes. Reset each overlapping block
        # once, fused with its first addition in winding order.
        stride = self.output[0].size
        edges = sorted({x for section in pending for x in section})
        for start, end in zip(edges, edges[1:]):
            end = min(end, len(self.output))
            reset = True
            for _, scale, parts in terms:
                for section, delta in parts:
                    if section.start <= start < section.stop:
                        i = (start-section.start)*stride
                        _add(self.output[start:end].ravel(), self.reference[start:end].ravel(),
                             delta[i:i+(end-start)*stride], scale, reset)
                        reset = False
        self.dirty.extend(slice(*bounds) for bounds in pending)
        self.previous = key


class DisplayFields:
    """Use signed winding responses only for the private display worker.

    The installed magnetic material is linear. The column Taylor coefficients,
    projector flux polynomials and the normal and skew harmonic samples are
    linear in excitation at fixed nodes. Only fields are combined, never rays.
    The actual nonlinear trajectory follows the same RK steps and apertures.
    """

    def __init__(self, session, model):
        self.session = session
        self.model = model
        self.tracer = copy(session.base)
        self.column = session.bundle
        self.fields = (_Field(self.column.inner), _Field(session.base.coeff), _Field(session.base.hexes))
        _, self.tracer.coeff, self.tracer.hexes = [f.output for f in self.fields]
        self.basis = {}
        self.valid = set()
        self.used = 0
        self.last = None

    def capture(self, name, delta):
        """Called right after numerical transport of a single signed drive."""
        if name in self.basis or not delta:
            return
        s = self.session
        incident = name in self.model.lenses or name in self.model.trims
        projected = name in self.model.down
        arrays = (self.column.inner, s.base.coeff, s.base.hexes)
        changes = tuple(f.difference(a) if enabled else [] for f, a, enabled in
                        zip(self.fields, arrays, (incident, projected, projected)))
        # Hexapole order and orientation tags must never vary with excitation.
        if any(np.any(d.reshape(-1, arrays[2].shape[1])[:, :3]) for _, d in changes[2]):
            return
        size = sum(d.nbytes for parts in changes for _, d in parts)
        if not size or self.used + size > 256 << 20:
            return
        self.basis[name] = (delta, changes)
        self.used += size

    def discard(self, name):
        self.valid.discard(name)
        if name in self.basis:
            _, maps = self.basis.pop(name)
            self.used -= sum(a.nbytes for blocks in maps for _, a in blocks)
            self.last = None
            for field in self.fields:
                field.previous = None

    def factors(self, up, down, checking=None):
        m = self.model
        if up.keys() != m.up.keys() or down.keys() != m.down.keys():
            return None
        changes = {name: down[name] for name in down if down[name] != m.down[name]}
        if up != m.up:
            expected = m.up.copy()
            for name in m.lenses:
                keys = packs(up, name)
                value = up[keys[0]]
                if value != m.values[name]:
                    changes[name] = value
                    for k in keys:
                        expected[k] = value
            for name, key in m.trims.items():
                if up[key] != m.up[key]:
                    expected[key] = changes[name] = up[key]
            if up != expected:
                return None
        if "OL" in down and (not down["OL"] or up[packs(up, "OL")[0]] != down["OL"]):
            return None
        terms = [[], [], []]
        for name, value in changes.items():
            if name not in self.basis or (name != checking and name not in self.valid):
                return None
            divisor, maps = self.basis[name]
            factor = (value-m.values[name])/divisor
            # Limit amplification of floating point differences. This is
            # a bound on field scaling, not a polynomial in ray position.
            if not abs(factor) <= 8.:
                return None
            for part, blocks in zip(terms, maps):
                if blocks:
                    part.append((name, factor, blocks))
        return terms

    def _projector(self, terms):
        for field, part in zip(self.fields[1:], terms[1:]):
            field.combine(part)

    def trace(self, up, down, stop, checking=None):
        terms = self.factors(up, down, checking)
        if terms is None:
            return None
        s = self.session
        c = self.column
        task = None
        if up == self.model.up:
            beam = s.original
        elif self.last is not None and self.last[0] == up:
            beam = self.last[1]
        else:
            if stop and stop():
                raise InterruptedError
            # Only the calling thread enters parallel RK. Overlap the
            # independent serial projector writes on an existing helper.
            if c.pool is not None and (terms[1] or terms[2]):
                task = c.pool.submit(self._projector, terms)
            try:
                self.fields[0].combine(terms[0])
                if stop and stop():
                    raise InterruptedError
                end, loss, paths = _batch(c.initial, c.energies, c.mesh["z"], c.aperture2, c.obs,
                                          c.r[1], c.factor, self.fields[0].output, c.vector)
            finally:
                if task is not None:
                    task.result()
            if np.any(loss != -1):
                return None
            prefix = s.original[2][:, :-len(c.obs)]
            beam = end, c.energies, np.concatenate((prefix, paths*1000.), axis=1)
            self.last = up.copy(), beam
        if stop and stop():
            raise InterruptedError
        if task is None:
            self._projector(terms)
            if stop and stop():
                raise InterruptedError
        end, energies, upstream = beam
        states = end.copy()
        states[:, :2] *= 1000.
        result = self.tracer.trace(states, energies, keep=len(states))
        if stop and stop():
            raise InterruptedError
        return dict(upstream=upstream, z_mm=result.z_mm, xy_mm=result.xy_mm,
                    hit=result.hit, source_ids=s.ids, exit_state=end)
