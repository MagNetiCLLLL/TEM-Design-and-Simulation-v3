"""Exact updates of a private, fixed-geometry linear projector for live paths."""
from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from temsim.physics.live_spline import LiveSpline

from .projector_prefix import segment
from .projector_transport import REST_EV, _flux_coefficients


class LiveRelay:
    """Own a single projector. Keep the original bore, stops, multipoles and RK grid."""

    def __init__(self, tracer, currents):
        self.tracer = t = tracer
        self.field, _ = t.linear_basis
        self.currents = currents.copy()
        if t.cs_index != -1 or t.hexes is None or t.obs[0] or t.obs[-1] != len(t.z)-1:
            raise ValueError("Live relay requires a complete installed linear B column")
        knots, _, bz = t.field_samples
        self.nodes = np.sort(np.r_[t.z, .5*(t.z[:-1]+t.z[1:])])
        self.intervals = np.clip(np.searchsorted(knots, self.nodes, side="right")-1, 0, len(knots)-2)
        self.spline = LiveSpline(knots)
        self.gradient = self.spline.slopes(bz)
        reference = CubicSpline(knots, bz).c
        rebuilt = CubicHermiteSpline(knots, bz, self.gradient).c
        self.reference = None if np.array_equal(reference.view(np.uint64), rebuilt.view(np.uint64)) else reference
        self.states = self.energies = None
        self.parts = []

    def update(self, currents):
        """Return the first possibly changed RK field sample, including spline tails."""
        t = self.tracer
        if currents == self.currents:
            return len(t.coeff)
        field = self.field
        amps = np.array([currents[k] for k in field.names], dtype=float)
        if (currents.keys() != self.currents.keys() or currents["OL"] != self.currents["OL"]
                or not np.all(np.isfinite(amps))):
            raise ValueError("Invalid projector currents")
        knots, r, old_bz = t.field_samples
        bz = field.bz_t_per_a_r @ amps
        if not np.allclose(bz[:, 0], field.bz_t_per_a @ amps, atol=1.e-10, rtol=1.e-10):
            raise ValueError("Radial projector field differs on axis")
        # Solve at every native axial knot and radius. Rebuild the radial flux
        # polynomial only on intervals whose binary coefficients have changed.
        if self.reference is None:
            gradient = self.spline.slopes(bz)
            if not np.isfinite(gradient).all():
                raise ValueError("Non-finite projector field derivative")
            # Both endpoint values and derivatives determine one cubic.
            affected = (np.any(bz.view(np.uint64) != old_bz.view(np.uint64), axis=1)
                        | np.any(gradient.view(np.uint64) != self.gradient.view(np.uint64), axis=1))
            changed = affected[:-1] | affected[1:]
        else:
            spline = CubicSpline(knots, bz)
            changed = np.any(spline.c.view(np.uint64) != self.reference.view(np.uint64), axis=(0, 2))
        dirty = np.flatnonzero(changed[self.intervals])
        if len(dirty):
            first, end = int(dirty[0]), int(dirty[-1])+1
            if self.reference is None:
                section = slice(self.intervals[first], self.intervals[end-1]+2)
                spline = CubicHermiteSpline(knots[section], bz[section], gradient[section])
            # Keep full-width radial products and adjacent samples together.
            t.coeff[first:end] = _flux_coefficients(r, spline(self.nodes[first:end]))
        t.field_samples = knots, r, bz
        t.sample_bz_t = float(bz[0, 0])
        if self.reference is None:
            self.gradient = gradient
        else:
            self.reference = spline.c
        self.currents = currents.copy()
        return first if len(dirty) else len(t.coeff)

    def trace(self, states, energies, currents):
        t = self.tracer
        first = self.update(currents)
        start, initial = 0, states
        previous, self.parts = self.parts, []
        if (self.states is not None and states.dtype == self.states.dtype == np.float64
                and np.array_equal(states.view(np.uint64), self.states.view(np.uint64))
                and np.array_equal(energies, self.energies)):
            for stop, part, checkpoint in previous:
                if 2*t.obs[stop] >= first:
                    break
                self.parts.append((stop, part, checkpoint))
                start, initial = stop, checkpoint
        self.states, self.energies = states.copy(), energies.copy()
        if (not np.isfinite(states).all() or not np.isfinite(energies).all() or np.any(energies <= 0.)
                or np.any(np.hypot(states[:, 0], states[:, 1]) > t.radii[0])):
            self.parts.clear()
            raise ValueError("Invalid live specimen exits")
        factor = c*.001/np.sqrt(energies*(energies+2.*REST_EV))
        planes = t.z[t.obs]
        # A candidate handoff must precede the first changed sample above.
        # The margins only affect how much work may be reusable.
        windows = self.field.meta["windows_mm"]
        margin = 600.*np.diff(t.field_samples[0])[0]
        cuts = np.searchsorted(planes, [windows[k][0]-margin for k in ("DL", "IL", "P1", "P2")])
        last = len(planes)-1
        for stop in np.r_[np.unique(cuts[(cuts > start) & (cuts < last)]), last]:
            checkpoint = np.empty_like(states)
            part, final, lost, _ = segment(t, initial, factor, start, stop, checkpoint)
            if np.any(lost != -1):
                self.parts.clear()
                result = t.trace(states, energies, keep=len(states), check_turns=True)
                return result.z_mm, result.xy_mm, result.hit
            if stop != last:
                self.parts.append((stop, part[:, :-1], checkpoint))
                start, initial = stop, checkpoint
        xy = np.concatenate([*(p for _, p, _ in self.parts), part], axis=1)
        return planes, xy, t.geometry.active(final[:, 0], final[:, 1])
