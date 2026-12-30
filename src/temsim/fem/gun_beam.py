"""FEM gun display paths and physical beam statistics at the column handoff."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from temsim.fem.ray_paths import representative_indices
from temsim.physics.beam_statistics import _weighted_quantile
from temsim.physics.fei_tip_transport import REST_EV, transport


@dataclass(frozen=True)
class GunTrace:
    """Hold the actual emission and solver inputs only until the display IDs are known."""

    phase: np.ndarray
    electric: tuple
    magnetic: tuple | np.ndarray
    stops: np.ndarray
    exit_m: float
    step: float
    events: np.ndarray

    def paths(self, entering, exits, selected, groups):
        """Reintegrate only the display subset and check every selected gun-exit state."""
        if (len(self.phase) != len(self.events)
                or not np.array_equal(entering, np.flatnonzero(self.events == -1))
                or exits.shape != (len(entering), 10) or groups.shape != entering.shape
                or selected.ndim != 1 or selected.dtype.kind not in "iu"
                or np.any(selected < 0) or np.any(selected >= len(entering))
                or len(np.unique(selected)) != len(selected)):
            raise ValueError("Gun and column must belong to the same source population")
        stopped = representative_indices(np.flatnonzero(self.events != -1), 36)
        keep = len(selected)
        source = np.r_[entering[selected], stopped]
        categories = np.r_[groups[selected], np.zeros(len(stopped), dtype=groups.dtype)]
        # Tip apex at z=0. Include both faces of every material stop and
        # refine the extractor and gun-lens regions well below the normal
        # millimetre display pitch. No points are invented after interception.
        z = np.unique(np.r_[np.linspace(0., .002, 101), np.linspace(.002, .040, 153),
                            np.linspace(.040, self.exit_m, 411), self.stops[:, :2].ravel()])
        z = z[(z >= 0.) & (z <= self.exit_m)]
        # Nominally equal regular and material planes can differ by one ULP.
        z = z[np.r_[np.diff(z) > 1.e-14, True]]
        events, ends, paths = transport(self.phase[source], self.electric, self.magnetic, self.stops,
                                        z, len(source), self.step, gun_exit_m=self.exit_m)
        if (not np.array_equal(events, self.events[source])
                or not np.array_equal(ends[:keep], exits[selected])):
            raise ValueError("Gun display retrace differs from the measured exit or a physical stop")
        # At the final clipped step rounding can put the last observation
        # beyond the exact contact. The transported state is authoritative.
        paths[:keep, -1] = ends[:keep, :2]
        # For the cold field boundary the classical trajectory starts on
        # a matching shell outside the surface. If z=0 precedes that shell,
        # plot the actual radial emission site as the tip marker only.
        positive = self.phase[source, 2] > 0
        if positive.any():
            from temsim.physics.cold_feg_sampling import MATCH_NM, R_NM
            xyz = self.phase[source[positive], :3]*1.e9 + [0., 0., R_NM]
            if not np.allclose(np.linalg.norm(xyz, axis=1), R_NM+MATCH_NM, rtol=0, atol=1e-9):
                raise ValueError("Unrecognized positive-z emission boundary")
            paths[positive, 0] = xyz[:, :2]*1.e-9*(R_NM/(R_NM+MATCH_NM))
        if not np.isfinite(paths[:keep]).all() or np.isfinite(paths[keep:, -1]).any():
            raise ValueError("Gun display paths have an inconsistent exit plane")
        return dict(gun_z_mm=z*1000., gun_xy_mm=paths*1000.,
                    gun_source_ids=source, gun_groups=categories)


def kinetic_eV(u):
    """Kinetic energy in eV given dimensionless mechanical momentum p/(m_e c)."""
    u2 = np.sum(u*u, axis=1)
    return REST_EV*u2/(np.sqrt(1.+u2)+1.)


def distribution(values, w):
    """Absolute quantiles, mean and population standard deviation for unit-sum current fractions."""
    mean = float(w @ values)
    return dict(mean=mean, sigma=float(np.sqrt(w @ (values-mean)**2)),
                **{f"p{n:02}": _weighted_quantile(values, w, n/100.) for n in (5, 50, 95)},
                minimum=float(values.min()), maximum=float(values.max()))


def beam_metrics(exits, current_uA, ids):
    """Use every forward gun survivor before column selection, with absolute weights."""
    if (exits.shape != (len(ids), 10) or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or current_uA.ndim != 1 or not len(ids) or ids[0] < 0 or ids[-1] >= len(current_uA)
            or np.any(ids[1:] <= ids[:-1]) or not np.isfinite(exits).all() or np.any(exits[:, 5] <= 0.)
            or not np.isfinite(current_uA).all() or np.any(current_uA <= 0.)
            or not np.allclose(exits[:, 2], exits[0, 2], rtol=0., atol=1.e-12)):
        raise ValueError("Require positive source currents and ordered forward rays at one gun-exit plane")
    accepted = current_uA[ids]
    w = accepted / accepted.sum()
    u = exits[:, 3:6]
    xy_um = exits[:, :2]*1.e6
    slope = u[:, :2]/u[:, 2, None]
    xy = xy_um - w @ xy_um
    ds = slope - w @ slope
    radius = np.linalg.norm(xy, axis=1)
    angle = np.arctan(np.linalg.norm(ds, axis=1))*1.e3
    radial = distribution(radius, w)
    divergence = distribution(angle, w)
    gamma = np.sqrt(1.+np.sum(u*u, axis=1))
    velocity = c*u/gamma[:, None]

    def emittance(j, ordinate):
        # The position is already in µm. Scale the angular factor to mrad.
        x = xy[:, j]
        y = ordinate[:, j] - w @ ordinate[:, j]
        det = (w @ x**2)*(w @ y**2) - (w @ (x*y))**2
        return 1000.*float(np.sqrt(max(0., det)))

    std_xy = np.sqrt(w @ xy**2)
    std_ds = np.sqrt(w @ ds**2)
    covariance = w @ (xy*ds)
    correlation = [float(v/s) if s > 0 else None for v, s in zip(covariance, std_xy*std_ds)]
    return dict(schema="fem-gun-exit-v1", z_mm=float(exits[0, 2]*1000.),
                emitted=len(current_uA), emitted_uA=float(current_uA.sum()), survivors=len(w),
                exit_nA=float(accepted.sum()*1000.), transmission=float(accepted.sum()/current_uA.sum()),
                effective_rays=float(1./(w @ w)), centroid_um=(w @ xy_um).tolist(),
                mean_slope_mrad=(w @ slope*1000.).tolist(), radius_um=radial,
                rms_radius_um=float(np.sqrt(w @ radius**2)), d50_um=2.*radial["p50"], d95_um=2.*radial["p95"],
                divergence_mrad=divergence, rms_divergence_mrad=float(np.sqrt(w @ angle**2)),
                kinetic_eV=distribution(kinetic_eV(u), w), mean_velocity_m_s=(w @ velocity).tolist(),
                mean_speed_m_s=float(w @ np.linalg.norm(velocity, axis=1)),
                time_of_flight_ns=distribution(exits[:, 6]*1.e9, w),
                transverse_slope_rms_mrad=(std_ds*1.e3).tolist(), transverse_rms_um=std_xy.tolist(),
                position_slope_correlation=correlation,
                geometric_rms_emittance_um_mrad=[emittance(i, slope) for i in range(2)],
                normalized_rms_emittance_um_mrad=[emittance(i, u) for i in range(2)])
