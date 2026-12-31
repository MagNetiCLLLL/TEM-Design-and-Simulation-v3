"""Resume matched display rays at unchanged projector observation planes."""

import numpy as np
from scipy.constants import c

from temsim.fem.projector_prefix import segment
from temsim.fem.projector_transport import REST_EV, ProjectorTransport


class DisplayRelay:
    """Checkpoints are canonical momenta, never slopes estimated from the plot."""

    def __init__(self, tracer, original, reference):
        self.cuts = []
        self.tracer = t = tracer
        if (type(t) is not ProjectorTransport or t.cs_index != -1 or t.hexes is None
                or t.obs[0] != 0 or t.obs[-1] != len(t.z)-1 or not reference["hit"].all()):
            return
        end, energy, _ = original
        state = end.copy()
        state[:, :2] *= 1000.
        factor = self._factor(energy)
        # The private field buffers still contain the captured fields. Check
        # all handoffs against the full receiver paths before enabling reuse.
        self.xy = reference["xy_mm"]
        a = 0
        for b in np.unique(np.searchsorted(t.obs, np.linspace(1, t.obs[-1], 12, dtype=int)[1:])):
            next_state = np.empty_like(state)
            paths, _, lost, _ = segment(t, state, factor, a, b, next_state)
            if np.any(lost != -1) or not np.array_equal(paths, self.xy[:, a:b+1]):
                self.cuts.clear()
                return
            if b < len(t.obs)-1:
                self.cuts.append((b, next_state))
            a, state = b, next_state

    @staticmethod
    def _factor(energy):
        return c*.001/np.sqrt(energy*(energy+2.*REST_EV))

    def trace(self, states, energy, terms, same_incident, interrupt, *, direct=None):
        t = self.tracer if direct is None else direct[0]
        if not self.cuts or not (same_incident or interrupt):
            result = t.trace(states, energy, keep=len(states))
            return result.xy_mm, result.hit
        if (not np.isfinite(states).all() or not np.isfinite(energy).all() or np.any(energy <= 0.)
                or np.any(np.hypot(states[:, 0], states[:, 1]) > t.radii[0])):
            raise ValueError("Invalid live specimen exits")
        start, initial = 0, states
        if same_incident:
            # Both the round spline tails and the image multipoles matter.
            # A change at the boundary itself excludes that handoff.
            first = min((block.start for field in terms[1:] for _, _, blocks in field
                         for block, _ in blocks), default=0)
            for plane, state in self.cuts:
                if 2*t.obs[plane] >= first:
                    break
                start, initial = plane, state
            if start and direct is not None:
                # The negative field response only proposes the checkpoint.
                # Check the independently assembled positive endpoint against
                # the capture through the shared RK boundary, including tails.
                _, coeff, hexes = direct
                end = 2*t.obs[start]+1
                for updated, base in ((t.coeff, coeff), (t.hexes, hexes)):
                    if not np.array_equal(updated[:end].view(np.uint64), base[:end].view(np.uint64)):
                        start, initial = 0, states
                        break
        final = len(t.obs)-1
        parts = [self.xy[:, :start]] if start else []
        factor = self._factor(energy)
        if interrupt and t.obs[final]-t.obs[start] > 1024:
            mid = int(np.searchsorted(t.obs, (t.obs[start]+t.obs[final])//2))
            if start < mid < final:
                checkpoint = np.empty_like(initial)
                head, _, lost, _ = segment(t, initial, factor, start, mid, checkpoint)
                if interrupt():
                    raise InterruptedError("Superseded projector packet")
                if np.any(lost != -1):
                    # Never continue an intercepted or invalid state. Let the
                    # ordinary integrator classify the entire group instead.
                    result = t.trace(states, energy, keep=len(states))
                    return result.xy_mm, result.hit
                parts.append(head[:, :-1])
                initial, start = checkpoint, mid
        tail, xy, lost, _ = segment(t, initial, factor, start, final, None)
        if np.any(lost == -2):
            raise ValueError("Projected ray left the forward field domain")
        hit = (lost == -1) & t.geometry.active(xy[:, 0], xy[:, 1])
        return (np.concatenate([*parts, tail], axis=1) if parts else tail), hit
