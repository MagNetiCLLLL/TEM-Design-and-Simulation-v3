"""Exact updates of a private, fixed-geometry linear projector for live paths."""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.constants import c
from scipy.interpolate import CubicSpline

from temsim.physics.live_spline import LiveSpline

from .projector_prefix import segment
from .projector_transport import REST_EV, _flux_coefficients, _flux_weights


@njit(nogil=True, cache=True)
def _on_nodes(knots, bz, gradient, intervals, nodes, rows):
    """Construct and evaluate Hermite pieces in SciPy's ascending power order."""
    values = np.empty((len(rows), bz.shape[1]))
    for i in range(len(rows)):
        k = intervals[rows[i]]
        step = knots[k+1]-knots[k]
        t = nodes[rows[i]]-knots[k]
        tt, ttt = t*t, t*t*t
        for j in range(bz.shape[1]):
            secant = (bz[k+1, j]-bz[k, j])/step
            a = (gradient[k, j]+gradient[k+1, j]-2.*secant)/step
            b = (secant-gradient[k, j])/step-a
            values[i, j] = bz[k, j]+gradient[k, j]*t+b*tt+(a/step)*ttt
    return values


@njit(nogil=True, cache=True)
def _store_flux(coeff, rows, s, bz, flux, first):
    """SciPy Hermite construction directly in RK order, with no full-sized transpose."""
    for i in range(len(rows)):
        left = first[i]
        for j in range(len(s)-1):
            right = (.5*bz[i, j+1]-flux[i, j+1])/s[j+1]
            step = s[j+1]-s[j]
            secant = (flux[i, j+1]-flux[i, j])/step
            a = (left+right-2.*secant)/step
            coeff[rows[i], j, 0] = a/step
            coeff[rows[i], j, 1] = (secant-left)/step-a
            coeff[rows[i], j, 2] = left
            coeff[rows[i], j, 3] = flux[i, j]
            left = right


def initial_flux(r, values):
    """Build the live reference in RK order after a host arithmetic check."""
    s, matrix, derivative = _flux_weights(r)
    flux = values @ matrix
    first = .25*(values @ derivative)
    if not (np.isfinite(flux).all() and np.isfinite(first).all()):
        raise ValueError("Non-finite radial projection flux")
    coeff = np.empty((len(values), len(s)-1, 4))
    _store_flux(coeff, np.arange(len(values)), s, values, flux, first)
    # Use complete BLAS blocks for the comparison. Any discrepancy falls
    # back to the same SciPy reference as the full-population solver.
    n = min(512, len(values))
    ref = _flux_coefficients(r, values[:n])
    if np.array_equal(coeff[:n].view(np.uint64), ref.view(np.uint64)):
        return coeff, True
    return _flux_coefficients(r, values), False


class LiveRelay:
    """Own a single projector. Keep the original bore, stops, multipoles and RK grid."""

    def __init__(self, tracer, currents):
        self.tracer = t = tracer
        self.field, _ = t.linear_basis
        self.currents = currents.copy()
        if t.cs_index != -1 or t.hexes is None or t.obs[0] or t.obs[-1] != len(t.z)-1:
            raise ValueError("Live relay requires a complete installed linear B column")
        knots, _, bz = t.field_samples
        grid = getattr(t, "_live_grid", None)
        if grid is None:
            self.nodes = np.sort(np.r_[t.z, .5*(t.z[:-1]+t.z[1:])])
            reference = CubicSpline(knots, bz)
            samples = reference(self.nodes)
        else:
            self.nodes, reference, samples, self.fast_flux = grid
            del t._live_grid
        self.intervals = np.clip(np.searchsorted(knots, self.nodes, side="right")-1, 0, len(knots)-2)
        self.spline = LiveSpline(knots)
        self.gradient = self.spline.slopes(bz)
        rows = np.arange(len(self.nodes))
        rebuilt = _on_nodes(knots, bz, self.gradient, self.intervals, self.nodes, rows)
        same = np.array_equal(samples.view(np.uint64), rebuilt.view(np.uint64))
        self.reference = None if same else reference.c
        # Warm the RK-order store and check this host's Hermite arithmetic.
        self.weights = _flux_weights(t.field_samples[1])
        if grid is None:
            test = rebuilt[:512]
            ref = _flux_coefficients(t.field_samples[1], test)
            work = np.empty_like(ref)
            self._install(work, np.arange(len(test)), test)
            self.fast_flux = np.array_equal(work.view(np.uint64), ref.view(np.uint64))
        self.states = self.energies = None
        self.parts = []
        self.insert = None
        if hasattr(t, "live_insert") and any(k.startswith("Image ") for k in currents):
            from .live_insert import LiveInsert

            self.insert = LiveInsert(self.field, self.nodes, t.live_insert, currents, t.hexes)

    def _install(self, coeff, rows, values):
        s, matrix, derivative = self.weights
        flux = values @ matrix
        first = .25*(values @ derivative)
        if not (np.isfinite(flux).all() and np.isfinite(first).all()):
            raise ValueError("Non-finite radial projection flux")
        _store_flux(coeff, rows, s, values, flux, first)

    def update(self, currents, superseded=None):
        """Return the first possibly changed RK field sample, including spline tails."""
        t = self.tracer
        if currents == self.currents:
            return len(t.coeff)
        field = self.field
        if (currents.keys() != self.currents.keys() or not np.isfinite(list(currents.values())).all()
                or (self.insert is None and currents["OL"] != self.currents["OL"])):
            raise ValueError("Invalid projector currents")
        knots, r, old_bz = t.field_samples
        changed = len(t.coeff)
        hexes = None
        if self.insert is not None:
            bz, hexes = self.insert.update(self.currents, currents, old_bz, t.hexes)
            if hexes is not None:
                if not np.isfinite(hexes).all():
                    raise ValueError("Non-finite image multipole")
                indices = np.flatnonzero(np.any(hexes.view(np.uint64) != t.hexes.view(np.uint64), axis=1))
                if len(indices):
                    changed = int(indices[0])
        else:
            amps = np.array([currents[k] for k in field.names], dtype=float)
            bz = field.bz_t_per_a_r @ amps
            if not np.allclose(bz[:, 0], field.bz_t_per_a @ amps, atol=1.e-10, rtol=1.e-10):
                raise ValueError("Radial projector field differs on axis")
        if bz is not None:
            changed = min(changed, self._round(knots, r, old_bz, bz, superseded))
        if hexes is not None:
            t.hexes = hexes
        self.currents = currents.copy()
        return changed

    def _round(self, knots, r, old_bz, bz, superseded):
        t = self.tracer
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
        # An abandoned slope solve can be discarded. Once the first RK row
        # changes, finish installing the whole update before yielding.
        if superseded is not None and superseded():
            raise InterruptedError("Superseded projector edit")
        dirty = np.flatnonzero(changed[self.intervals])
        if len(dirty):
            # BLAS may reduce an incomplete final block in a different order.
            # Keep the same complete row blocks (and final tail) as Transport.
            blocks = np.unique(dirty//64)
            rows = (blocks[:, None]*64+np.arange(64)).ravel()
            rows = rows[rows < len(self.nodes)]
            first = int(rows[0])
            if self.reference is None:
                values = _on_nodes(knots, bz, gradient, self.intervals, self.nodes, rows)
            else:
                values = spline(self.nodes[rows])
            if self.fast_flux:
                self._install(t.coeff, rows, values)
            else:
                t.coeff[rows] = _flux_coefficients(r, values)
        t.field_samples = knots, r, bz
        t.sample_bz_t = float(bz[0, 0])
        if self.reference is None:
            self.gradient = gradient
        else:
            self.reference = spline.c
        return first if len(dirty) else len(t.coeff)

    def trace(self, states, energies, currents, superseded=None):
        t = self.tracer
        first = self.update(currents, superseded)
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
            if superseded is not None and superseded():
                raise InterruptedError("Superseded projector trace")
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
