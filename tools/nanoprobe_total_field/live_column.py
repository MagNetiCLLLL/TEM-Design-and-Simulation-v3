"""Exact, warm column transport for the live display's fixed specimen IDs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait

from numba import get_num_threads, njit
from llvmlite.binding import get_host_cpu_features
import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.illumination import compose_field, read_lenses, set_lenses
from temsim.fem.symmetry import single_order
from temsim.physics.bore_interpolation import CYLINDER_STENCIL, column_samples, inner_coefficients
from temsim.physics.fem_inner_batch import _batch, _REPLAY
from temsim.physics.live_spline import LiveSpline, _coeff, coefficients
from temsim.physics.joint_fem_column import RoundFlux, column_launch, polar_samples


@njit(nogil=True, cache=True)
def _axial(intervals, nodes, knots, coeff, delta, direction, out):
    """Evaluate the installed PPoly in increasing powers at pre-indexed RK nodes."""
    for j in range(len(nodes)):
        idx = intervals[j]
        x = nodes[j]-knots[idx]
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
    return out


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
        initial, energies, ep, r2, factor = column_launch(self.mesh, self.exits)
        field, scales = polar_samples(trial, self.nodes)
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
        block = slice(None) if full else self.split.span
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

    def _update(self, samples, full, superseded=None):
        if not self.direct:
            self.inner[:] = inner_coefficients(self._reference(samples))
            return
        values = samples[:, :4].reshape(len(self.z), -1)
        delta, slopes = self._both(
            lambda: self._flux(samples, full),
            lambda: self.spline.slopes(values, None if full else self.split.span.stop),
        )
        # The persistent Taylor coefficients and reference slopes are still
        # untouched. The next pair edit replaces this entire span again.
        if not full and superseded is not None and superseded():
            raise InterruptedError("Superseded display request")
        # Only the split cartridge has new raw field samples. The global
        # solve above includes all spline tails. Check both the derivatives
        # and the round flux correction before retaining a previous node.
        old = slopes if full else self.previous
        begin = len(self.z) if full else self.split.span.stop
        last = _last_change(slopes.view(np.uint64), old.view(np.uint64), int(begin))
        end = min(len(self.z), last+2)
        changed = int(np.searchsorted(self.intervals, end-1))
        if not full:
            last = _last_change(delta.view(np.uint64), self.delta.view(np.uint64), changed)
            if last >= changed:
                changed = last+1
                end = self.intervals[changed-1]+2
        if not np.isfinite(delta[:changed]).all() or not np.isfinite(slopes[:end]).all():
            raise ValueError("Live column left the tabulated radial flux field")
        # Keep the same contiguous coefficient layout on the first edit,
        # avoiding an additional JIT signature after the capture.
        _coeff(self.z[:end], values[:end], slopes[:end], self.coeff)
        co = self.coeff.reshape(4, len(self.z)-1, 4, len(self.direction), 3)
        exact = self._reference(samples) if self.previous is None else None

        def compute(start, stop):
            # Project each block while it is hot. Never materialise the
            # full angular field on a warm edit.
            scratch = np.empty((256, 4, len(self.direction), 3))
            for low in range(start, stop, len(scratch)):
                part = slice(low, min(stop, low+len(scratch)))
                field = _axial(self.intervals[part], self.nodes[part], self.z, co,
                               delta[part], self.direction, scratch)
                if exact is not None and not np.array_equal(field.view(np.uint64), exact[part].view(np.uint64)):
                    return False
                self.inner[part] = inner_coefficients(field)
            return True

        # The matrix products are independent per axial node. Always wait
        # for all writers before reusing the scratch field on another edit.
        lanes = min(4, get_num_threads()) if self.pool and changed >= 2048 else 1
        stops = [changed*i//lanes for i in range(lanes+1)]
        jobs = [self.pool.submit(compute, stops[i], stops[i+1]) for i in range(1, lanes)]
        try:
            first = compute(0, stops[1])
        finally:
            if jobs:
                wait(jobs)
        valid = [first, *(job.result() for job in jobs)]
        if not all(valid):
            self.direct = False
            self.inner[:] = inner_coefficients(exact)
        self.previous, self.delta = slopes, delta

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

    def _samples(self, currents):
        lenses = read_lenses(currents)
        other = set_lenses(currents, {"C1": 0., "C2": 0.})
        span = self.split.span
        full = self.other_drives != other
        if full:
            trial = compose_field(self.study, currents, self.split, round_only=self.round_only)
            if self.previous is None:
                samples = self._start(trial)
            else:
                samples = column_samples(trial)
            self.native_dtype = trial["polar_field_T"].dtype
            self.pair_table = {k: trial[k] for k in ("radii_m", "gun_exit_m", "cylinder_stencil") if k in trial}
            self.pair_table["z_m"] = self.z[span]

            def matches(pair):
                rows = ((samples[span, :4], pair[:, :4]), (samples[span, ..., 2], pair[..., 2]))
                return all(np.array_equal(ref.view(np.uint64), live.view(np.uint64)) for ref, live in rows)

            if not matches(self._pair(lenses)):
                self.paired = False
                if not matches(self._pair(lenses)):
                    raise ValueError("Live condenser continuation differs from the full field")
            self.samples, self.other_drives = samples, other
        else:
            self.samples[span] = self._pair(lenses, self.samples[span])
        return self.samples, full

    def trace(self, currents, *, superseded=None):
        try:
            samples, full = self._samples(currents)
            # The next pair update overwrites the entire split span. Only
            # abort here if no other drive changed the underlying field.
            if not full and superseded is not None and superseded():
                raise InterruptedError("Superseded display request")
            self._update(samples, full, superseded)
        except (ValueError, ArithmeticError):
            self.other_drives = None
            raise
        # Keep the spline, angular samples and Taylor tables consistent even
        # when a newer release makes this transport unnecessary.
        if superseded is not None and superseded():
            raise InterruptedError("Superseded display request")
        end, loss, paths = _batch(self.initial, self.energies, self.mesh["z"], self.aperture2,
                                  self.obs, self.r[1], self.factor, self.inner, self.vector)
        if np.any(loss == _REPLAY):
            raise ValueError("Display IDs require full off-axis interpolation")
        if np.any(loss != -1):
            raise ValueError("Display IDs intercepted")
        # The pure magnetic transport leaves the specimen energies unchanged.
        return end, self.energies, paths
