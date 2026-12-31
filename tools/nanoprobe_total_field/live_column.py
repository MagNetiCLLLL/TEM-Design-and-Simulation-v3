"""Exact, warm column transport for the live display's fixed specimen IDs."""

from __future__ import annotations

from llvmlite.binding import get_host_cpu_features
import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.illumination import compose_field, read_lenses, set_lenses
from temsim.fem.symmetry import single_order
from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.fem_inner_batch import _batch, _REPLAY
from temsim.physics.joint_fem_column import RoundFlux, column_inputs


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

    def _start(self, trial):
        initial, energies, field, scales, ep, r2, factor, polar = column_inputs(self.mesh, trial, self.exits)
        if (not polar or "objective_field" in trial or field.shape[2] < 12
                or not 0. < scales[1] < scales[-1]/1.2 or len(r2) < 2 or r2[0] != 0.
                or r2[-1] <= (1.2*scales[1])**2 or not np.all(np.diff(r2) > 0.)
                or any(a.dtype != np.float64 for a in (initial, energies, self.mesh["z"],
                                                       self.mesh["radius"], scales, field))
                or not np.all(np.isfinite(energies) & (energies > 0.)) or np.any(ep)):
            raise ValueError("Live Taylor display requires the installed magnetic B field")
        self.initial, self.energies, self.factor = initial, energies, factor
        self.z, self.r = trial["z_m"], scales
        index = np.searchsorted(self.z, self.nodes, side="right")-1
        self.intervals = np.minimum(index, len(self.z)-2)
        self.inner = inner_coefficients(field)

    def _update(self, samples):
        # Each right-hand side is independent in CubicSpline's axial solve.
        # Keep all knots, including both endpoints and the spline tails.
        spline = CubicSpline(self.z, samples[:, :4], axis=0)
        flux = RoundFlux(self.z, self.r, samples)
        delta = -flux._potential(self.nodes, 1)[:, :4] - flux._radial(self.nodes)[:, :4]
        if not np.isfinite(delta).all():
            raise ValueError("Live column left the tabulated radial flux field")
        if self.previous is None:
            changed = slice(None)
        else:
            coeff, prior = self.previous
            changes = np.any(spline.c.view(np.uint64) != coeff.view(np.uint64), axis=(0, 2, 3, 4))
            changed = np.flatnonzero(changes[self.intervals] |
                                     np.any(delta.view(np.uint64) != prior.view(np.uint64), axis=1))
            if not len(changed):
                return
        field = spline(self.nodes[changed])
        for k in range(2):
            field[..., k] += delta[changed, :, None] * flux.direction[:, k]
        inner = inner_coefficients(field)
        if self.previous is None and not np.array_equal(inner.view(np.uint64), self.inner.view(np.uint64)):
            raise ValueError("Live Taylor expansion differs from the full radial grid")
        self.inner[changed] = inner
        self.previous = spline.c, delta

    def _pair(self, lenses):
        # SplitCondenser.apply replaces exactly this span in a blank cartridge.
        # Preserve the assignment dtype before projecting the m=0 component.
        a, b = float(lenses["C1"]), float(lenses["C2"])
        block = (a*self.split.units[0] + b*self.split.units[1]).astype(self.native_dtype, copy=False)
        if self.round_only:
            for j in range(0, len(block), 128):
                block[j:j+128] = single_order(block[j:j+128], 0)
        # The cylindrical continuation is independent at each native z.
        # Use the full radial stencil, including the direct outer ring.
        return column_samples(self.pair_table, block)

    def _samples(self, currents):
        lenses = read_lenses(currents)
        other = set_lenses(currents, {"C1": 0., "C2": 0.})
        span = self.split.span
        if self.other_drives != other:
            trial = compose_field(self.study, currents, self.split, round_only=self.round_only)
            if self.previous is None:
                self._start(trial)
            self.native_dtype = trial["polar_field_T"].dtype
            self.pair_table = {k: trial[k] for k in ("radii_m", "gun_exit_m", "cylinder_stencil") if k in trial}
            self.pair_table["z_m"] = self.z[span]
            samples = column_samples(trial)
            if self._pair(lenses).tobytes() != samples[span].tobytes():
                raise ValueError("Live condenser continuation differs from the full field")
            self.samples, self.other_drives = samples, other
        else:
            self.samples[span] = self._pair(lenses)
        return self.samples

    def trace(self, currents):
        self._update(self._samples(currents))
        end, loss, paths = _batch(self.initial, self.energies, self.mesh["z"], self.aperture2,
                                  self.obs, self.r[1], self.factor, self.inner, self.vector)
        if np.any(loss == _REPLAY):
            raise ValueError("Display IDs require full off-axis interpolation")
        if np.any(loss != -1):
            raise ValueError("Display IDs intercepted")
        # The pure magnetic transport leaves the specimen energies unchanged.
        return end, self.energies, paths
