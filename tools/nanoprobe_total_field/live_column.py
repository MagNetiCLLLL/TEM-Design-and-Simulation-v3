"""Exact column transport with disjoint field updates for the live display."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait

from numba import get_num_threads, njit
from llvmlite.binding import get_host_cpu_features
import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.illumination import LENSES, compose_field, read_lenses, set_lenses
from temsim.fem.symmetry import single_order
from temsim.physics.bore_interpolation import CYLINDER_STENCIL, column_samples, inner_coefficients
from temsim.physics.fem_inner_batch import _batch, _REPLAY
from temsim.physics.live_spline import LiveSpline, _coeff, _rhs, coefficients
from temsim.physics.joint_fem_column import RoundFlux, column_launch, polar_samples


@njit(nogil=True, cache=True)
def _axial(intervals, nodes, knots, coeff, delta, direction, out, offset):
    """Evaluate the installed PPoly in increasing powers at pre-indexed RK nodes."""
    for j in range(len(nodes)):
        idx = intervals[j]
        x = nodes[j]-knots[idx]
        idx -= offset
        x2, x3 = x*x, x*x*x
        for r in range(4):
            for q in range(direction.shape[0]):
                for k in range(3):
                    v = coeff[3, idx, r, q, k]+coeff[2, idx, r, q, k]*x
                    v += coeff[1, idx, r, q, k]*x2
                    v += coeff[0, idx, r, q, k]*x3
                    if k < 2:
                        v += delta[j, r]*direction[q, k]
                    out[j, r, q, k] = v
    return out[:len(nodes)]


def _combine(unit_a, unit_b, a, b, direction, project, out=None):
    if out is None:
        out = np.empty_like(unit_a)
    return _mix(unit_a, unit_b, a, b, direction, project, out)


@njit(nogil=True, cache=True)
def _mix(unit_a, unit_b, a, b, direction, project, out):
    """Exact winding superposition followed by the installed 32-angle round projection."""
    for i in range(out.shape[0]):
        for r in range(out.shape[1]):
            for j in range(out.shape[2]):
                for k in range(3):
                    out[i, r, j, k] = a*unit_a[i, r, j, k]+b*unit_b[i, r, j, k]
            if project:
                _round(out, i, r, direction)
    return out


@njit(nogil=True, cache=True)
def _round(out, i, r, direction):
    # NumPy complex128 sum at 32 points uses four interleaved lanes.
    br = np.zeros(4)
    bz = np.zeros(4)
    for j in range(32):
        br[j % 4] += out[i, r, j, 0]*direction[j, 0]+out[i, r, j, 1]*direction[j, 1]
        bz[j % 4] += out[i, r, j, 2]
    radial = ((br[0]+br[1])+(br[2]+br[3]))/32.
    axial = ((bz[0]+bz[1])+(bz[2]+bz[3]))/32.
    for j in range(32):
        out[i, r, j, 0] = radial*direction[j, 0]-0.*direction[j, 1] if r else 0.
        out[i, r, j, 1] = radial*direction[j, 1]+0.*direction[j, 0] if r else 0.
        out[i, r, j, 2] = axial


@njit(nogil=True, cache=True)
def _project(block, direction):
    for i in range(len(block)):
        for r in range(block.shape[1]):
            _round(block, i, r, direction)


@njit(nogil=True, cache=True)
def _accumulate(block, unit, scale):
    # Keep the original multiply and add separate, including where several
    # corrective windings share the same axial planes.
    out = block.reshape(-1)
    field = unit.reshape(-1)
    for i in range(len(out)):
        out[i] += field[i]*scale


@njit(nogil=True, cache=True)
def _m3(block, ct, st, projection):
    """Third harmonic in the original angular order, excluding the direct outer ring."""
    bt = np.empty((len(block), block.shape[1]-1), dtype=np.complex128)
    bz = np.empty((len(block), block.shape[1]-2), dtype=np.complex128)
    for i in range(len(block)):
        for r in range(block.shape[1]-1):
            cx = cy = ax = 0j
            for q in range(32):
                cx += block[i, r, q, 1]*ct[q]
                cy += block[i, r, q, 0]*st[q]
                ax += block[i, r, q, 2]*projection[q]
            bt[i, r] = cx-cy
            if r:
                bz[i, r-1] = ax
    return bt, bz


def _add3(block, radial, azimuthal, axial, mode, direction):
    # NumPy's vector complex product may round differently from Numba's.
    # Preserve the reference reconstruction for all three components.
    cs, sn = direction.T
    br = 2*(radial[..., None]*mode).real
    bt = 2*(azimuthal[..., None]*mode).real
    block[:, 1:4, :, 0] += br*cs - bt*sn
    block[:, 1:4, :, 1] += br*sn + bt*cs
    block[:, 1:-1, :, 2] += 2*(axial[..., None]*mode).real


def _continue(table, block, direction):
    """In-place equivalent of column_samples for four inner Taylor rings.

    The derivative at the first three nonzero radii uses the complete
    radial spline. Every axial ring contributes to the flux integral.
    """
    r = table["radii_m"][:-1]
    s = r[1:]**2
    bias = r[1]**2/8
    scale = (1 + bias/s[-1])/(s + bias)
    mode = np.exp(3j*(np.arange(32)*(2*np.pi/32)))
    projection = mode.conj()/32
    start = np.searchsorted(table["z_m"], float(table.get("gun_exit_m", .45)) + .02)
    block = block[start:]
    if not len(block):
        return
    bt, bz = _m3(block, direction[:, 0]*projection, direction[:, 1]*projection, projection)
    g = bt[:, 1:] * scale / (3j)
    dg = CubicSpline(s, g, axis=1)(s[:3], 1)
    # Interior centred differences, preserving gradient operation order.
    old = (bt[:, 2:5]*r[2:5]/(3j)-bt[:, :3]*r[:3]/(3j))/(2*r[1])
    radial = (3*g[:, :3]+2*s[:3]*dg)*s[:3]-old
    azimuthal = 3j*s[:3]*g[:, :3]-bt[:, 1:4]
    _add3(block, radial, azimuthal, bz*(s*scale-1), mode, direction)


@njit(nogil=True, cache=True)
def _radial(intervals, nodes, z, c):
    """Negative derivative of potential minus radial field, in SciPy PPoly order."""
    result = np.empty((len(nodes), 4))
    for j in range(len(nodes)):
        i = intervals[j]
        x = nodes[j]-z[i]
        x2, x3 = x*x, x*x*x
        for k in range(4):
            v = c[2, i, k]+2*c[1, i, k]*x
            v += 3*(c[0, i, k]*x2)
            r = c[3, i, k+4]+c[2, i, k+4]*x
            r += c[1, i, k+4]*x2
            r += c[0, i, k+4]*x3
            result[j, k] = -v-r
    return result


@njit(nogil=True, cache=True)
def _last_change(derivatives, previous, begin):
    for i in range(len(derivatives)-1, begin-1, -1):
        for j in range(derivatives.shape[1]):
            if derivatives[i, j] != previous[i, j]:
                return i
    return begin-1


@njit(nogil=True, cache=True)
def _first_change(derivatives, previous, stop):
    for i in range(stop):
        for j in range(derivatives.shape[1]):
            if derivatives[i, j] != previous[i, j]:
                return i
    return stop


@njit(nogil=True, cache=True)
def _sweep(upper, diagonal, factors, rhs, forward, slopes, start, stop):
    """Resume the unpivoted tridiagonal solve only through identical binary tails."""
    n, width = rhs.shape
    before = forward.view(np.uint64)
    solved = slopes.view(np.uint64)
    previous = np.empty(width, np.uint64)
    if start == 0:
        forward[0] = rhs[0]
    end = n
    for i in range(max(1, start), n):
        if i >= stop:
            previous[:] = before[i]
        for k in range(width):
            forward[i, k] = rhs[i, k]-factors[i-1]*forward[i-1, k]
        if i >= stop and np.array_equal(previous, before[i]):
            end = i
            break
    if end == n:
        slopes[-1] = forward[-1]/diagonal[-1]
    for i in range(min(n-2, end-1), -1, -1):
        if i < start:
            previous[:] = solved[i]
        for k in range(width):
            slopes[i, k] = (forward[i, k]-upper[i+1]*slopes[i+1, k])/diagonal[i]
        if i < start and np.array_equal(previous, solved[i]):
            return i+1, end
    return 0, end


class _WindowSlopes:
    """Cache both substitution passes, never discard an axial spline tail by magnitude."""

    def __init__(self, spline, slopes):
        self.spline = spline
        self.upper, self.diagonal, self.factors = spline.a.copy()
        self.active = False
        self.pending = None
        if not spline.native:
            return
        for i in range(len(self.diagonal)-1):
            if abs(self.diagonal[i]) < abs(self.factors[i]):
                return  # Keep the general pivoted solver on nonuniform grids.
            self.factors[i] /= self.diagonal[i]
            self.diagonal[i+1] -= self.factors[i]*self.upper[i+1]
        self.forward = np.empty_like(slopes)
        self.slopes = np.empty_like(slopes)
        self.solve(0, len(slopes))
        self.active = np.array_equal(self.slopes.view(np.uint64), slopes.view(np.uint64))

    def solve(self, start, stop):
        return _sweep(self.upper, self.diagonal, self.factors, self.spline.rhs,
                      self.forward, self.slopes, start, stop)

    def update(self, values, span):
        # The not-a-knot boundary equations depend on the first/last three
        # knots. The interior RHS uses just three neighbouring ordinates.
        s = self.spline
        h, rhs = s.h, s.rhs
        n = len(values)
        start = 0 if span.start <= 2 else span.start-1
        stop = n if span.stop >= n-2 else span.stop+1
        part = slice(max(0, start-1), min(n, stop+1))
        _rhs(h[part], values[part], rhs[part])
        if start == 0:
            left = s.a[0, 1]
            diff = np.diff(values[:3], axis=0)/h[:2, None]
            rhs[0] = ((h[0]+2*left)*h[1]*diff[0]+h[0]**2*diff[1])/left
        if stop == n:
            right = s.a[2, -2]
            diff = np.diff(values[-3:], axis=0)/h[-2:, None]
            rhs[-1] = (h[-1]**2*diff[0]+(2*right+h[-1])*h[-2]*diff[1])/right
        left, right = self.solve(start, stop)
        # An interrupted request may have updated these slopes before its
        # Taylor coefficients were installed. Include that entire span too.
        if self.pending is not None:
            left, right = min(left, self.pending[0]), max(right, self.pending[1])
        self.pending = left, right
        return self.slopes


def _span(sections):
    return slice(min(s.start for s in sections), max(s.stop for s in sections))


def _sections(changes):
    """Unite overlapping supports without recomputing unrelated lenses in gaps."""
    result = []
    for part in sorted(changes, key=lambda item: item.start):
        if result and part.start <= result[-1].stop:
            result[-1] = slice(result[-1].start, max(result[-1].stop, part.stop))
        else:
            result.append(part)
    return result


def _node_spans(intervals, ranges, delta, previous):
    """Conservatively cover every changed axial segment and radial correction."""
    # Each knot affects the two adjacent cubics. Flux can differ outside
    # these spans even when the inner Taylor rings have not changed.
    dirty = np.any(delta.view(np.uint64) != previous.view(np.uint64), axis=1)
    for part in ranges:
        start = np.searchsorted(intervals, part.start-1)
        stop = np.searchsorted(intervals, part.stop)
        dirty[start:stop] = True
    rows = np.flatnonzero(dirty)
    # Include small unchanged gaps rather than launch a separate task for
    # every rounding difference at the ends of nearly identical tails.
    cuts = np.flatnonzero(np.diff(rows) > 512)+1
    return [(int(part[0]), int(part[-1])+1) for part in np.split(rows, cuts) if len(part)]


def _magnetic_launch(mesh, exits):
    """Check the entire electric stencil without expanding a constant 300 kV slab.

    Live transport only accepts zero electric coefficients. For a uniform
    reference potential every valid interpolation yields the same zeros.
    Use one representative coefficient row for the launch check. The
    original mesh, RK nodes, material partitions and gun exits are untouched.
    """
    if "electric_index" in mesh:
        j, dz, fraction = mesh["electric_index"], mesh["electric_dz"], mesh["electric_fraction"]
        r = mesh["electric_r"]
        r = r[:np.searchsorted(r, .004)+2]
        voltage = mesh["electric_v"]
        if (j.ndim == 1 and j.dtype.kind in "iu" and len(j)
                and j.shape == dz.shape == fraction.shape
                and np.isfinite(dz).all() and np.all(dz > 0.) and np.isfinite(fraction).all()
                and np.isfinite(r).all() and np.all(np.diff(r*r) > 0.)
                and j.min() >= 0 and j.max() < voltage.shape[1]-1
                and np.all(voltage[:len(r), int(j.min()):int(j.max())+2] == 300000.)):
            mesh = dict(mesh, electric_index=j[:1], electric_dz=dz[:1], electric_fraction=fraction[:1])
    return column_launch(mesh, exits)


class LiveColumn:
    """Keep the full axial grid and specialize only the inner Taylor disk.

    The full transport verifies the initial field. Every warm update recomputes
    the global axial splines for the four rings used by the Taylor expansion,
    along with the radial flux integrals over *all* rings. A node can reuse its
    previous coefficients only if both its spline and flux correction agree
    bit for bit. An excursion outside the disk requires full transport.
    """

    def __init__(self, mesh, exits, observations, study, split, round_only):
        self.mesh, self.exits, self.obs = mesh, exits, observations
        self.study, self.split, self.round_only = study, split, round_only
        z = mesh["z"]
        self.nodes = np.empty(2*len(z)-1)
        self.nodes[::2], self.nodes[1::2] = z, (z[:-1]+z[1:])/2
        self.aperture2 = mesh["radius"]*mesh["radius"]
        if (not len(exits) or not len(observations) or observations[0] != 0
                or observations[-1] != len(z)-1 or np.any(np.diff(observations) <= 0)
                or self.aperture2.shape != (len(z)-1,)):
            raise ValueError("Unsupported live column observations")
        self.vector = bool(get_host_cpu_features().get("avx512f", False))
        self.previous = None
        self.other_drives = None
        self.dirty = None
        self.sections = []
        self.pending_ranges = []
        self.prefix = None
        self.pool = None
        self.enable_parallel_updates()
        self.direct = True

    def enable_parallel_updates(self):
        if self.pool is None and get_num_threads() > 1:
            # Threads start lazily. At most three helpers plus the caller
            # process disjoint slices, within the current admission.
            self.pool = ThreadPoolExecutor(3)

    def _both(self, first, second):
        # Two independent jobs at most. Never run them during the Numba
        # transport stage, which uses the full admitted thread budget.
        if self.pool is None:
            return first(), second()
        future = self.pool.submit(first)
        try:
            right = second()
        finally:
            left = future.result()
        return left, right

    def _start(self, trial):
        initial, energies, ep, r2, factor = _magnetic_launch(self.mesh, self.exits)
        field, scales = polar_samples(trial, self.nodes, transverse_rings=4)
        if ("objective_field" in trial or field.shape[2] < 12
                or not 0. < scales[1] < scales[-1]/1.2 or len(r2) < 2 or r2[0] != 0.
                or r2[-1] <= (1.2*scales[1])**2 or not np.all(np.diff(r2) > 0.)
                or any(a.dtype != np.float64 for a in (initial, energies, self.mesh["z"],
                                                       self.mesh["radius"], scales, field))
                or not np.all(np.isfinite(energies) & (energies > 0.)) or np.any(ep)):
            raise ValueError("Live Taylor display requires the installed magnetic B field")
        self.initial, self.energies, self.factor = initial, energies, factor
        self.z, self.r = trial["z_m"], scales
        self.spline = LiveSpline(self.z)
        self.round_spline = LiveSpline(self.z)
        self.coeff = np.empty((4, len(self.z)-1, 4*field.shape[2]*3))
        theta = np.arange(field.shape[2])*(2*np.pi/field.shape[2])
        self.direction = np.column_stack((np.cos(theta), np.sin(theta)))
        self.paired = (field.shape[2] == 32 and trial["polar_field_T"].dtype == np.float64
                       and all(u.dtype == np.float64 for u in self.split.units))
        index = np.searchsorted(self.z, self.nodes, side="right")-1
        self.intervals = np.minimum(index, len(self.z)-2)
        self.inner = np.empty((len(self.nodes), 21, 3))
        return field

    def _flux(self, samples, full):
        # Reuse only the unaffected angular means. Integrate Bz over every
        # radial ring in the original order, including the direct outer ring.
        if full:
            r = self.r
            integral = CubicSpline(r*r, np.eye(len(r))).antiderivative()
            self.weights = integral(r*r)-integral(0.)
            self.weights[1:] /= 2*r[1:, None]
            self.br = np.empty(samples.shape[:2])
            self.bz = np.empty(samples.shape[:2])
        blocks = [slice(None)] if full else self.sections or [self.dirty or self.split.span]
        for block in blocks:
            self.br[block] = np.einsum("zrac,ac->zr", samples[block, ..., :2], self.direction)/len(self.direction)
            self.bz[block] = np.mean(samples[block, ..., 2], axis=2)
        values = np.column_stack(((self.bz @ self.weights.T)[:, :4], self.br[:, :4]))
        slopes = self.round_spline.slopes(values)
        coeff = coefficients(self.z, values, slopes)
        return _radial(self.intervals, self.nodes, self.z, coeff)

    def _reference(self, samples):
        # SciPy remains the reference on hosts with different FP behaviour.
        field = CubicSpline(self.z, samples[:, :4])(self.nodes)
        return RoundFlux(self.z, self.r, samples, output_rings=4).apply(self.nodes, field)

    def _update(self, samples, full, superseded=None, exact=None):
        if not self.direct:
            self.inner[:] = inner_coefficients(self._reference(samples))
            self.prefix = None
            return 0
        span = self.dirty or self.split.span
        values = samples[:, :4].reshape(len(self.z), -1)
        local = not full and self.local.active
        ranges = []

        def update_slopes():
            if not local:
                return self.spline.slopes(values, None if full else span.stop)
            for section in self.sections or [span]:
                slopes = self.local.update(values, section)
                ranges.append(self.local.pending)
                self.local.pending = None
            # Preserve interrupted edits, without treating all the knots
            # between two distant lenses as dirty on the next release.
            self.pending_ranges = _sections(self.pending_ranges + [slice(a, b) for a, b in ranges])
            return slopes

        delta, slopes = self._both(lambda: self._flux(samples, full), update_slopes)
        # Before committing the Taylor coefficients, a superseding edit
        # can still reuse the previous slopes and include the pending span.
        if not full and superseded is not None and superseded():
            raise InterruptedError("Superseded display request")
        # A local change perturbs both tails of the global spline. Include
        # the intervals on either side of every changed value or derivative
        # and check the independent radial correction at every RK node.
        if full:
            self.local = _WindowSlopes(self.spline, slopes)
        if local and len(self.pending_ranges) > 1:
            spans = _node_spans(self.intervals, self.pending_ranges, delta, self.delta)
        else:
            old = slopes if full else self.previous
            low, high = (0, len(self.z)) if full else (span.start, span.stop)
            if local:
                part, = self.pending_ranges
                left, right = part.start, part.stop-1
            else:
                left = _first_change(slopes.view(np.uint64), old.view(np.uint64), int(low))
                right = _last_change(slopes.view(np.uint64), old.view(np.uint64), int(high))
            first_node = int(np.searchsorted(self.intervals, max(0, left-1)))
            last_node = int(np.searchsorted(self.intervals, min(len(self.z)-1, right+1)))
            if not full:
                first_node = _first_change(delta.view(np.uint64), self.delta.view(np.uint64), first_node)
                last_node = _last_change(delta.view(np.uint64), self.delta.view(np.uint64), last_node)+1
            spans = [(first_node, last_node)]
        if exact is None and self.previous is None:
            exact = self._reference(samples)
        for first, last in spans:
            if last <= first:
                continue
            self._install(values, slopes, delta, first, last, exact)
        self.previous, self.delta = slopes, delta
        self.pending_ranges = []
        first_node = spans[0][0] if spans else len(self.nodes)
        if self.prefix is not None and 2*self.obs[self.prefix[0]] >= first_node:
            self.prefix = None
        return first_node

    def _install(self, values, slopes, delta, first_node, last_node, exact):
        start = int(self.intervals[first_node])
        end = int(self.intervals[last_node-1])+2
        if not np.isfinite(delta[first_node:last_node]).all() or not np.isfinite(slopes[start:end]).all():
            raise ValueError("Live column left the tabulated radial flux field")
        # Keep the same contiguous coefficient layout on the first edit,
        # avoiding an additional JIT signature after the capture.
        _coeff(self.z[start:end], values[start:end], slopes[start:end], self.coeff)
        co = self.coeff.reshape(4, len(self.z)-1, 4, len(self.direction), 3)
        offset = start

        def compute(start, stop):
            # Project each block while it is hot. Never materialise the
            # full angular field on a warm edit.
            scratch = np.empty((256, 4, len(self.direction), 3))
            for low in range(start, stop, len(scratch)):
                part = slice(low, min(stop, low+len(scratch)))
                field = _axial(self.intervals[part], self.nodes[part], self.z, co,
                               delta[part], self.direction, scratch, offset)
                if exact is not None and not np.array_equal(field.view(np.uint64), exact[part].view(np.uint64)):
                    return False
                self.inner[part] = inner_coefficients(field)
            return True

        # The matrix products are independent per axial node. Always wait
        # for all writers before reusing the scratch field on another edit.
        changed = last_node-first_node
        lanes = min(4, get_num_threads()) if self.pool and changed >= 2048 else 1
        stops = [first_node+changed*i//lanes for i in range(lanes+1)]
        jobs = [self.pool.submit(compute, stops[i], stops[i+1]) for i in range(1, lanes)]
        try:
            first = compute(stops[0], stops[1])
        finally:
            if jobs:
                wait(jobs)
        valid = [first, *(job.result() for job in jobs)]
        if not all(valid):
            self.direct = False
            self.inner[:] = inner_coefficients(exact)

    def _pair(self, lenses, out=None):
        a, b = float(lenses["C1"]), float(lenses["C2"])
        if self.paired and str(self.pair_table.get("cylinder_stencil", "")) == CYLINDER_STENCIL:
            if out is None:
                out = np.empty_like(self.split.units[0])

            def project(part):
                table = dict(self.pair_table, z_m=self.pair_table["z_m"][part])
                ua, ub = self.split.units
                _combine(ua[part], ub[part], a, b, self.direction, self.round_only, out[part])
                _continue(table, out[part], self.direction)

            half = len(out)//2
            self._both(lambda: project(slice(None, half)), lambda: project(slice(half, None)))
            return out
        block = (a*self.split.units[0]+b*self.split.units[1]).astype(self.native_dtype, copy=False)
        if self.round_only:
            for j in range(0, len(block), 128):
                block[j:j+128] = single_order(block[j:j+128], 0)
        return column_samples(self.pair_table, block, transverse_rings=4)

    def _prepare_windows(self, other):
        # The basis is already validated by WindowStudy. Retain its insertion
        # order and exactly the taper/edge corrections used by compose().
        self.windows = {}
        if not self.paired or str(self.pair_table.get("cylinder_stencil", "")) != CYLINDER_STENCIL:
            return
        values, _, plan = self.study._plan(other, 1.e-3, 0.)
        if values.keys() != other.keys():
            return
        windows = {}
        for key, part in self.study._responses.items():
            if key.partition("/")[0] in (LENSES["C1"], LENSES["C2"]):
                continue
            scale, extra, _ = plan[key]
            field = part.field
            if np.any(scale != 1.) or np.any(extra):
                field = part.adjusted(scale, extra, self.r, self.study._angles)
            if (part.section.start < self.split.span.stop or field.dtype != np.float64
                    or not field.flags.c_contiguous):
                return
            windows[key] = part.section, part.reference_a, field
        self.windows = windows

    def _downstream(self, span, currents, out):
        # Replay all contributors on each changed slice, even the unchanged
        # neighbours. Adding deltas to an existing field would drift over time.
        out.fill(0.)
        for key, (section, reference, field) in self.windows.items():
            left, right = max(span.start, section.start), min(span.stop, section.stop)
            if right <= left or not currents[key]:
                continue
            _accumulate(out[left-span.start:right-span.start],
                        field[left-section.start:right-section.start], currents[key]/reference)
        if self.round_only:
            _project(out, self.direction)
        _continue(dict(self.pair_table, z_m=self.z[span]), out, self.direction)

    def _samples(self, currents):
        lenses = read_lenses(currents)
        other = set_lenses(currents, {"C1": 0., "C2": 0.})
        pair = lenses["C1"], lenses["C2"]
        span = self.split.span
        if self.other_drives is None or (not self.windows and self.other_drives != other):
            trial = compose_field(self.study, currents, self.split, round_only=self.round_only)
            samples = self._start(trial) if self.previous is None else column_samples(trial, transverse_rings=4)
            self.native_dtype = trial["polar_field_T"].dtype
            self.pair_table = {k: trial[k] for k in ("radii_m", "gun_exit_m", "cylinder_stencil") if k in trial}
            self.pair_table["z_m"] = self.z[span]

            def matches(section, test):
                rows = ((samples[section, :4], test[:, :4]), (samples[section, ..., 2], test[..., 2]))
                return all(np.array_equal(ref.view(np.uint64), live.view(np.uint64)) for ref, live in rows)

            def verify_windows():
                if not matches(span, self._pair(lenses)):
                    self.paired = False
                    if not matches(span, self._pair(lenses)):
                        raise ValueError("Live condenser continuation differs from the full field")
                self._prepare_windows(other)
                if self.windows:
                    # Guard the fast route against different host arithmetic and
                    # warm it before the first slider request. Bound scratch space.
                    for lo in range(span.stop, len(self.z), 256):
                        part = slice(lo, min(len(self.z), lo+256))
                        candidate = np.empty_like(samples[part])
                        self._downstream(part, other, candidate)
                        if not matches(part, candidate):
                            self.windows.clear()
                            break

            # Both checks only read the freshly continued magnetic samples.
            # Complete both before any edited field can overwrite them.
            reference = None
            if self.previous is None:
                reference, _ = self._both(lambda: self._reference(samples), verify_windows)
            else:
                verify_windows()
            self.samples, self.other_drives, self.pair = samples, other, pair
            self.dirty = None
            self.sections = []
            return samples, True, reference

        # An interruption may come after raw samples or the global slope
        # solve but before the Taylor update. Retain every touched interval
        # until a complete field update commits it.
        changes = list(self.sections)
        pair_changed = self.pair != pair
        sections = []
        if self.other_drives != other:
            values, _, _ = self.study._plan(other, 1.e-3, 0.)
            if self.round_only and any(v and k.partition("/")[0] not in LENSES.values()
                                       for k, v in values.items()):
                raise ValueError("Cannot remove powered multipoles in round illumination")
            changed = [self.windows[k][0] for k in values if self.other_drives[k] != values[k]]
            sections = _sections(changed)

        def downstream():
            for section in sections:
                self._downstream(section, values, self.samples[section])

        if pair_changed:
            # The condenser support cannot overlap downstream windows.
            # Keep the pair on the caller thread as it can submit a helper.
            if sections:
                _, block = self._both(downstream, lambda: self._pair(lenses, self.samples[span]))
            else:
                block = self._pair(lenses, self.samples[span])
            self.samples[span] = block
            self.pair = pair
            changes.append(span)
        else:
            downstream()
        if sections:
            self.other_drives = values
            changes.extend(sections)
        self.sections = _sections(changes)
        self.dirty = _span(changes) if changes else None
        return self.samples, False, None

    def _transport(self, first_node, superseded=None):
        # Cache one unchanged RK prefix for repeated edits far down the
        # column. Use the double precision mechanical state at a real
        # observation, never a rounded display coordinate. The margin can
        # only shorten a cache hit. _update invalidates a checkpoint at the
        # first changed RK sample, including nonlocal spline and flux tails.
        z = self.mesh["z"]

        def segment(initial, start, stop):
            low, high = self.obs[start], self.obs[stop]
            return _batch(initial, self.energies, z[low:high+1], self.aperture2[low:high],
                          self.obs[start:stop+1]-low, self.r[1], self.factor,
                          self.inner[2*low:2*high+1], self.vector)

        cut = int(np.searchsorted(self.obs, first_node//2))-1
        start, initial, head = self.prefix or (0, self.initial, None)
        if cut > start+8 and self.obs[cut]-self.obs[start] > len(z)//8:
            cut -= 8
            checkpoint, loss, history = segment(initial, start, cut)
            if np.any(loss != -1):
                return checkpoint, loss, history
            part = history[:, :-1]
            head = part if head is None else np.concatenate((head, part), axis=1)
            start, initial = cut, checkpoint
            self.prefix = start, initial, head
        # Split long drags at an exact double-precision observation so a
        # newly released command need not wait for the entire stale trace.
        last = len(self.obs)-1
        if superseded is not None and last-start > 128:
            mid = (start+last)//2
            checkpoint, loss, history = segment(initial, start, mid)
            if superseded():
                raise InterruptedError("Superseded display request")
            if np.any(loss != -1):
                return checkpoint, loss, history
            part = history[:, :-1]
            head = part if head is None else np.concatenate((head, part), axis=1)
            start, initial = mid, checkpoint
        end, loss, tail = segment(initial, start, last)
        return end, loss, tail if head is None else np.concatenate((head, tail), axis=1)

    def prepare_field(self, currents, superseded=None):
        try:
            samples, full, reference = self._samples(currents)
            # Only a partial update carries a pending span into the next edit.
            if not full and superseded is not None and superseded():
                raise InterruptedError("Superseded display request")
            if full or self.dirty is not None:
                first_node = self._update(samples, full, superseded, reference)
                self.dirty = None
                self.sections = []
            else:
                first_node = 0
        except (ValueError, ArithmeticError):
            self.other_drives = None
            raise
        # Keep the spline, angular samples and Taylor tables consistent even
        # when a newer release makes this transport unnecessary.
        if superseded is not None and superseded():
            raise InterruptedError("Superseded display request")
        return first_node

    def trace(self, currents, *, superseded=None):
        first_node = self.prepare_field(currents, superseded)
        end, loss, paths = self._transport(first_node, superseded)
        if np.any(loss == _REPLAY):
            raise ValueError("Display IDs require full off-axis interpolation")
        if np.any(loss != -1):
            raise ValueError("Display IDs intercepted")
        # The pure magnetic transport leaves the specimen energies unchanged.
        return end, self.energies, paths
