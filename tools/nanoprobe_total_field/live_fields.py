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

    def combine(self, terms, interrupt=None):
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
        # On interruption the next command restores every possibly touched
        # block. Never mark a partial field as a completed superposition.
        self.dirty = [slice(*bounds) for bounds in pending]
        # Partition only the scratch writes. Reset each overlapping block
        # once, fused with its first addition in winding order.
        stride = self.output[0].size
        edges = sorted({x for section in pending for x in section})
        written = 0
        for start, end in zip(edges, edges[1:]):
            stop = min(end, len(self.output))
            blocks = [(scale, delta, (start-section.start)*stride)
                      for _, scale, parts in terms for section, delta in parts
                      if section.start <= start < section.stop]
            if not blocks:
                continue
            target = self.output[start:stop].ravel()
            ref = self.reference[start:stop].ravel()
            # Keep a repeatedly updated overlapping span in cache. Poll once
            # per 16 MiB of drive data during large simultaneous changes.
            chunk = (1 << 15) if len(blocks) > 1 else (1 << 21)
            for lo in range(0, len(target), chunk):
                hi = min(lo+chunk, len(target))
                for j, (scale, delta, offset) in enumerate(blocks):
                    _add(target[lo:hi], ref[lo:hi], delta[offset+lo:offset+hi], scale, j == 0)
                written += (hi-lo)*len(blocks)
                if interrupt and written >= 1 << 21:
                    if interrupt():
                        raise InterruptedError("Superseded field combination")
                    written = 0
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
        self.fields = (None, _Field(session.base.coeff), _Field(session.base.hexes))
        if self.column is not None:
            self.attach_column(self.column)
        self.tracer.coeff, self.tracer.hexes = (f.output for f in self.fields[1:])
        from tools.nanoprobe_total_field.live_projector import DisplayRelay
        self.relay = DisplayRelay(self.tracer, getattr(session, "original", None), model.reference)
        self.basis = {}
        self.valid = set()
        self.limits = {}
        self.used = 0
        self.last = None

    def attach_column(self, column):
        self.column = column
        self.fields = (_Field(column.inner), *self.fields[1:])

    def capture(self, name, delta):
        """Called after assembling a single signed drive on the fixed grid."""
        if name in self.basis or not delta:
            return
        s = self.session
        incident = name in self.model.lenses or name in self.model.trims
        projected = name in self.model.down
        arrays = (self.column.inner if incident else None, s.base.coeff, s.base.hexes)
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
        self.limits.pop(name, None)
        if name in self.basis:
            _, maps = self.basis.pop(name)
            self.used -= sum(a.nbytes for blocks in maps for _, a in blocks)
            self.last = None
            for field in self.fields:
                if field is not None:
                    field.previous = None

    def validate(self, name, predicted, actual):
        """After the independent opposite-drive test, assess headroom for wide drags.

        The field is linear, the ray response is not. This guards against
        magnifying subtraction noise in the field samples. It is not an
        error bound on trajectories at new currents. Always integrate those
        trajectories and enforce the original domain and aperture tests.
        """
        from tools.nanoprobe_total_field.live_response import _matches

        self.limits[name] = 100. if _matches(predicted, actual, gain=100.) else 8.
        self.valid.add(name)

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
            if not abs(factor) <= self.limits.get(name, 8.):
                return None
            if name.startswith("Image ") and (not value or not m.values[name]):
                # An unpowered round insert can change the set of axial
                # transport nodes. Leave that decision to the full solver.
                from temsim.fem.image_column import ROUND
                if name[6:] in ROUND:
                    return None
            for part, blocks in zip(terms, maps):
                if blocks:
                    part.append((name, factor, blocks))
        return terms

    def _projector(self, terms, interrupt):
        for field, part in zip(self.fields[1:], terms[1:]):
            field.combine(part, interrupt)

    def _column_trace(self, checking):
        c = self.column
        inner = self.fields[0].output
        # A direct column check may already have computed an exact handoff
        # before the active winding. Reuse that unrounded state only when
        # every sampled field through the boundary is bitwise identical.
        if checking is not None and getattr(c, "prefix", None) is not None:
            cut, state, head = c.prefix
            low = c.obs[cut]
            end = 2*low+1
            if np.array_equal(inner[:end].view(np.uint64), c.inner[:end].view(np.uint64)):
                out, loss, tail = _batch(state, c.energies, c.mesh["z"][low:], c.aperture2[low:],
                                         c.obs[cut:]-low, c.r[1], c.factor, inner[2*low:], c.vector)
                return out, loss, np.concatenate((head, tail), axis=1)
        return _batch(c.initial, c.energies, c.mesh["z"], c.aperture2, c.obs,
                      c.r[1], c.factor, inner, c.vector)

    def trace(self, up, down, stop, checking=None, *, interactive=False, column_only=False):
        terms = self.factors(up, down, checking)
        if terms is None:
            return None
        s = self.session
        c = self.column
        task = None
        interrupt = stop if interactive else None
        survivors = None
        info = {}
        if up == self.model.up:
            beam = s.original
        elif self.last is not None and self.last[0] == up:
            _, beam, survivors, info = self.last
        else:
            if stop and stop():
                raise InterruptedError
            # Only the calling thread enters parallel RK. Overlap the
            # independent serial projector writes on an existing helper.
            if c.pool is not None and (terms[1] or terms[2]):
                task = c.pool.submit(self._projector, terms, interrupt)
            try:
                self.fields[0].combine(terms[0], interrupt)
                if stop and stop():
                    raise InterruptedError
                end, loss, paths = self._column_trace(checking)
            finally:
                if task is not None:
                    task.result()
            if np.any(loss < -1):
                # A ray leaving the near-axis table is not a physical loss.
                # Keep only its verified prefix for the GUI. Never use such
                # a packet for range validation or a population result.
                from temsim.physics.fem_inner_batch import _REPLAY
                if (checking is not None or not getattr(s, "allow_partial_preview", False)
                        or np.any((loss < -1) & (loss != _REPLAY))):
                    return None
                info["pending"] = loss == _REPLAY
            if np.any(loss != -1):
                # The RK kernel already stopped each intercepted path at
                # its last recorded plane. Its returned state still holds
                # the launch coordinates, which must not reach the relay.
                survivors = loss == -1
                end[~survivors] = np.nan
            prefix = s.original[2][:, :-len(c.obs)]
            beam = end, c.energies, np.concatenate((prefix, paths*1000.), axis=1)
            self.last = up.copy(), beam, survivors, info
        if stop and stop():
            raise InterruptedError
        if column_only:
            if checking is None or terms[1] or terms[2]:
                raise ValueError("Only incident-field checks can share a projector")
            return beam if survivors is None else None
        end, energies, upstream = beam
        if survivors is not None:
            z = self.tracer.z[self.tracer.obs]
            xy = np.full((len(end), len(z), 2), np.nan)
            hit = np.zeros(len(end), dtype=bool)
            if not survivors.any():
                return dict(upstream=upstream, z_mm=z, xy_mm=xy,
                            hit=hit, source_ids=s.ids, exit_state=end, **info)
        if task is None:
            self._projector(terms, interrupt)
            if stop and stop():
                raise InterruptedError
        states = end.copy() if survivors is None else end[survivors]
        if survivors is not None:
            energies = energies[survivors]
        states[:, :2] *= 1000.
        paths, hits = self.relay.trace(states, energies, terms, beam is s.original, interrupt)
        if stop and stop():
            raise InterruptedError
        if survivors is None:
            xy, hit = paths, hits
        else:
            xy[survivors], hit[survivors] = paths, hits
        return dict(upstream=upstream, z_mm=self.tracer.z[self.tracer.obs], xy_mm=xy,
                    hit=hit, source_ids=s.ids, exit_state=end, **info)
