"""Exact, warm column transport for the live display's fixed specimen IDs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from numba import get_num_threads, njit
from llvmlite.binding import get_host_cpu_features
import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.illumination import compose_field, read_lenses, set_lenses
from temsim.fem.symmetry import single_order
from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.fem_inner_batch import _batch, _REPLAY
from temsim.physics.live_spline import LiveSpline, coefficients
from temsim.physics.joint_fem_column import RoundFlux, column_launch, polar_samples


@njit(cache=True)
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


@njit(cache=True)
def _combine(unit_a, unit_b, a, b, direction, project):
    """Exact winding superposition followed by the installed 32-angle round projection."""
    out = np.empty_like(unit_a)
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
        self.pool = ThreadPoolExecutor(1) if get_num_threads() > 1 else None
        self.direct = True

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
        theta = np.arange(field.shape[2])*(2*np.pi/field.shape[2])
        self.direction = np.column_stack((np.cos(theta), np.sin(theta)))
        self.paired = (field.shape[2] == 32 and trial["polar_field_T"].dtype == np.float64
                       and all(u.dtype == np.float64 for u in self.split.units))
        index = np.searchsorted(self.z, self.nodes, side="right")-1
        self.intervals = np.minimum(index, len(self.z)-2)
        self.inner = np.empty((len(self.nodes), 21, 3))
        self.buffer = np.empty((len(self.nodes), 4, field.shape[2], 3))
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
        potential = CubicSpline(self.z, (self.bz @ self.weights.T)[:, :4], axis=0, extrapolate=False)
        radial = CubicSpline(self.z, self.br[:, :4], axis=0, extrapolate=False)
        return -potential(self.nodes, 1)-radial(self.nodes)

    def _reference(self, samples):
        # SciPy remains the reference on hosts with different FP behaviour.
        field = CubicSpline(self.z, samples[:, :4])(self.nodes)
        return RoundFlux(self.z, self.r, samples, output_rings=4).apply(self.nodes, field)

    def _update(self, samples, full):
        if not self.direct:
            self.inner[:] = inner_coefficients(self._reference(samples))
            return
        values = samples[:, :4].reshape(len(self.z), -1)
        delta, slopes = self._both(
            lambda: self._flux(samples, full),
            lambda: self.spline.slopes(values, None if full else self.split.span.stop),
        )
        if not np.isfinite(delta).all() or not np.isfinite(slopes).all():
            raise ValueError("Live column left the tabulated radial flux field")
        if full:
            end = len(self.z)
            changed = len(self.nodes)
        else:
            # The changed magnetic samples occupy only the split cartridge.
            # Determine the exact last affected interval including spline tails.
            different = np.any(slopes.view(np.uint64) != self.previous.view(np.uint64), axis=1)
            last = np.flatnonzero(different)
            end = min(len(self.z), max(self.split.span.stop, 1+last[-1] if len(last) else 0)+1)
            changed = np.searchsorted(self.intervals, end-1)
            delta_diff = np.flatnonzero(np.any(delta.view(np.uint64) != self.delta.view(np.uint64), axis=1))
            if len(delta_diff) and delta_diff[-1] >= changed:
                changed = delta_diff[-1]+1
                end = self.intervals[changed-1]+2
        co = coefficients(self.z[:end], values[:end], slopes[:end])
        co = co.reshape(4, end-1, 4, len(self.direction), 3)
        field = _axial(self.intervals, self.nodes[:changed], self.z, co, delta, self.direction, self.buffer)
        if self.previous is None:
            exact = self._reference(samples)
            if not np.array_equal(field.view(np.uint64), exact.view(np.uint64)):
                self.direct = False
                field = exact
        half = len(field)//2
        left, right = self._both(lambda: inner_coefficients(field[:half]),
                                 lambda: inner_coefficients(field[half:]))
        self.inner[:half] = left
        self.inner[half:changed] = right
        self.previous, self.delta = slopes, delta

    def _pair(self, lenses):
        # SplitCondenser.apply replaces exactly this span in a blank cartridge.
        # Preserve the assignment dtype before projecting the m=0 component.
        a, b = float(lenses["C1"]), float(lenses["C2"])
        if self.paired:
            block = _combine(*self.split.units, a, b, self.direction, self.round_only)
        else:
            block = (a*self.split.units[0] + b*self.split.units[1]).astype(self.native_dtype, copy=False)
        if self.round_only and not self.paired:
            for j in range(0, len(block), 128):
                block[j:j+128] = single_order(block[j:j+128], 0)
        # The cylindrical continuation is independent at each native z.
        # Use the full radial stencil, including the direct outer ring.
        if not self.paired or len(block) <= 512 or "cylinder_stencil" not in self.pair_table:
            return column_samples(self.pair_table, block, transverse_rings=4)

        def project(part):
            table = dict(self.pair_table, z_m=self.pair_table["z_m"][part])
            block[part] = column_samples(table, block[part], transverse_rings=4)

        self._both(lambda: project(slice(None, 512)), lambda: project(slice(512, None)))
        return block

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
            self.samples[span] = self._pair(lenses)
        return self.samples, full

    def trace(self, currents):
        try:
            self._update(*self._samples(currents))
        except (ValueError, ArithmeticError):
            self.other_drives = None
            raise
        end, loss, paths = _batch(self.initial, self.energies, self.mesh["z"], self.aperture2,
                                  self.obs, self.r[1], self.factor, self.inner, self.vector)
        if np.any(loss == _REPLAY):
            raise ValueError("Display IDs require full off-axis interpolation")
        if np.any(loss != -1):
            raise ValueError("Display IDs intercepted")
        # The pure magnetic transport leaves the specimen energies unchanged.
        return end, self.energies, paths
