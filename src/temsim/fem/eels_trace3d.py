"""Transfer in the jointly solved magnetic field with finite apertures and blades."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from scipy.constants import mu_0
from scipy.interpolate import CubicSpline, LinearNDInterpolator

from . import eels_mesh
from .eels_focus import Match, _correct, _measures, _step
from .eels_transport import rigidity, _stop
from .eels_volume import DRIVES


def _outer(data, drive, g, *, fixed):
    """Direct FE vacuum potential samples for dispersed rays leaving the central disk."""
    xy = data["points"]
    potential = np.zeros((len(xy), len(data["s"])))
    potential[data["free"]] = (data["potential"] @ drive).T * (-mu_0 * 1.0e3)
    if fixed:
        samples = eels_mesh.interpolate(potential)
    else:
        x = np.arange(-39.0, 40.0)
        y = np.arange(0.0, 23.0)
        samples = LinearNDInterpolator(xy, potential)(x[:, None], y[None, :])
    phi = samples.transpose(2, 0, 1)
    if not np.isfinite(phi).all():
        raise ValueError("Incomplete FE field around spectrometer")
    bx, by = np.gradient(phi, axis=(1, 2))
    bs = CubicSpline(data["s"], phi)(data["s"], 1)
    table = np.ascontiguousarray(np.stack((bx, by, bs), axis=-1))
    z = np.empty(len(g.steps) * 2 + 1)
    z[::2] = g.s
    z[1::2] = (g.s[1:] + g.s[:-1]) * 0.5
    return table, np.interp(z, data["s"], np.arange(len(data["s"])))


@njit(cache=True)
def _edge_field(table, pos, x, y, u, v, h, inv):
    bx, by, bs = 0.0, 0.0, 0.0
    s = int(pos)
    xx = min(77.9999, max(0.0, x + 39.0))
    yy = min(21.9999, abs(y))
    a, b = int(xx), int(yy)
    for i in range(s, s + 2):
        for j in range(a, a + 2):
            for k in range(b, b + 2):
                wt = (1.0 - abs(i - pos)) * (1.0 - abs(j - xx)) * (1.0 - abs(k - yy))
                bx += wt * table[i, j, k, 0]
                by += wt * table[i, j, k, 1]
                bs += wt * table[i, j, k, 2]
    if y < 0.0:
        bx, bs = -bx, -bs
    w = math.sqrt(max(1.0e-14, 1.0 - u * u - v * v))
    metric = 1.0 + h * x
    t = inv * metric / w
    return (
        u * metric / w,
        v * metric / w,
        h * w + t * (v * bs / metric - w * by),
        t * (w * bx - u * bs / metric),
    )


@njit(cache=True)
def _track(state, inv, steps, field, outer, pos, hardware, blade, path, record):
    x, y, tx, ty = state
    scale = 1.0 / math.sqrt(1.0 + tx * tx + ty * ty)
    u, v = tx * scale, ty * scale
    front = slit = np.nan
    x += hardware[7] * tx
    y += hardware[7] * ty
    if record:
        path[0, 0], path[0, 1] = x, y
    for k in range(len(steps)):
        row = steps[k]
        if k == hardware[8] and x * x + y * y > hardware[0] ** 2:
            return 1, k, front, slit, np.nan, np.nan
        code = _stop(x, y, row, hardware, blade)
        if code:
            return code, k, front, slit, np.nan, np.nan
        if x * x + y * y <= 5.8**2:
            x, y, u, v = _step(x, y, u, v, row, inv, field, k * 2)
        else:
            if abs(x) > 38.0 or abs(y) > 21.0:
                return 8, k, front, slit, np.nan, np.nan
            # Midpoint step on the piecewise linear outer grid.
            h, d = row[1], row[0]
            a, b, c, f = _edge_field(outer, pos[2 * k], x, y, u, v, h, inv)
            a, b, c, f = _edge_field(
                outer,
                pos[2 * k + 1],
                x + 0.5 * d * a,
                y + 0.5 * d * b,
                u + 0.5 * d * c,
                v + 0.5 * d * f,
                h,
                inv,
            )
            x, y, u, v = x + d * a, y + d * b, u + d * c, v + d * f
        if not (u * u + v * v < 1.0 and math.isfinite(x + y)):
            return 9, k + 1, front, slit, np.nan, np.nan
        if record:
            path[k + 1, 0], path[k + 1, 1] = x, y
        if row[11]:
            front = x
        if row[12]:
            slit = x
        code = _stop(x, y, row, hardware, blade)
        if code:
            return code, k + 1, front, slit, np.nan, np.nan
    return 0, len(steps), front, slit, x, y


@njit(cache=True, parallel=True)
def _batch(states, inv, steps, field, outer, pos, hardware, blade, keep):
    paths = np.full((max(1, keep), len(steps) + 1, 2), np.nan)
    results = np.empty((len(states), 6))
    for j in prange(len(states)):
        r = _track(
            states[j],
            inv[j],
            steps,
            field,
            outer,
            pos,
            hardware,
            blade,
            paths[np.int64(j) if j < keep else 0],
            j < keep,
        )
        results[j, 0], results[j, 1], results[j, 2], results[j, 3], results[j, 4], results[j, 5] = r
    return results, paths[:keep]


class JointFilter:
    """Calibrated instrument for the actual projector reference energy."""

    def __init__(
        self,
        meta,
        data,
        energy_ev,
        dispersion=240.0,
        *,
        step=0.5,
        drives=None,
        corrected=True,
        standard_focus=False,
        stable_focus=False,
        strip_centre_loss_ev=None,
    ):
        from . import eels_stable

        allowed = (480, eels_stable.HIGH_GAIN) if stable_focus else (65, 240, 480, 1600, 4800, 12000)
        if not 299900.0 < energy_ev < 300100.0 or dispersion not in allowed:
            raise ValueError(f"Expected 300 kV and a dispersion in {allowed} micrometres per eV")
        self.energy_ev = energy_ev
        self.meta = meta
        if strip_centre_loss_ev is not None and not stable_focus:
            raise ValueError("A strip offset requires matched high-gain EELS")
        self.centre_loss_ev = eels_stable.strip_centre(energy_ev, dispersion, strip_centre_loss_ev)
        model = Match(data, energy_ev - self.centre_loss_ev, step)
        self.geometry = g = model.g
        d = min(dispersion, 480.0) * 0.001
        self.target = dispersion
        gain = 0.005 if dispersion >= 480.0 else 0.004

        def matched(currents):
            x, y, b, c, slit, detector, vertical = _measures(model, currents, False)
            return (
                abs(x) < 0.00003
                and abs(y) < 0.0007
                and abs(b) < 0.2
                and abs(c) < 10.0
                and abs(slit + gain) < 0.00002
                and abs(detector - d) < 0.00025
                and abs(vertical) < 10.0
            )

        if stable_focus:
            if not corrected or standard_focus or step != 0.5:
                raise ValueError("Matched EELS requires corrected optics and a 0.5 mm step")
            eels_mesh.verify(meta, data)
            profile = eels_stable.installed(meta, energy_ev, dispersion, strip_centre_loss_ev=strip_centre_loss_ev)
            if drives is not None and not np.array_equal(drives, profile):
                raise ValueError("Unexpected matched EELS winding currents")
            drives = profile
            model.test_loss_ev = 0.5
        elif dispersion == 12000:
            from . import eels_native

            if not corrected or standard_focus or not np.isclose(step, 0.5, rtol=0, atol=1e-9):
                raise ValueError("Use corrected 12000 µm/eV optics with the installed 0.5 mm tracking step")
            eels_mesh.verify(meta, data)
            profile = eels_native.installed(meta, energy_ev)
            if drives is not None and not np.array_equal(drives, profile):
                raise ValueError("Unexpected 12000 µm/eV winding currents")
            drives = profile
            self.measured = eels_native.validate(model, drives)
            model.test_loss_ev = 0.5
        if drives is None:
            drives = model.centre(model.initial(data, d, gain))
            drives = _correct(model, drives, d, gain)
            if corrected:
                drives = _correct(model, drives, d, gain, True)
            drives = _correct(model, drives, d, gain, repeats=6)
            if d == 0.48 and not matched(drives):
                # A large single current change can miss the converging branch
                # on a different mesh. Walk up from the broad low-loss focus.
                drives = model.centre(model.initial(data, 0.24, 0.004))
                for target in np.linspace(0.24, d, 9):
                    drives = _correct(model, drives, target, 0.004 + (target - 0.24) / 0.24 * 0.001)
                if corrected:
                    drives = _correct(model, drives, d, gain, True)
                drives = _correct(model, drives, d, gain, repeats=6)
            if not matched(drives):
                raise ValueError("The requested 3D EELS orbit, focus or dispersion did not converge")
            if dispersion == 480.0 and corrected:
                # Optimise the finite slit acceptance at the survey setting.
                # Preserve the established orbit if the extra constraints
                # cannot be met on this mesh.
                refined = _correct(
                    model, drives, d, gain, True, repeats=18, bounded=True, blade_margin_ev=0.32
                )
                refined = _correct(model, refined, d, gain, repeats=9)
                if matched(refined):
                    drives = refined
                if not standard_focus and eels_mesh.is_fixed(meta):
                    # Reduce angular blur and incline the chief ray across the
                    # finite blades. The specified opening still spans 3.2 eV.
                    refined = _correct(
                        model, drives, d, gain, True, repeats=45, bounded=True, blade_margin_ev=0.50
                    )
                    drives = _correct(model, refined, d, gain, repeats=9)
                    travel = np.diff(model.slit_positions(drives))[0]
                    if not matched(drives) or abs(travel + 0.50 * gain) > 0.00002:
                        raise ValueError("Finite-blade EELS focus did not converge")
            if dispersion > 480.0:
                # A 17 eV off-energy pencil misses this narrow strip.
                model.test_loss_ev = 3.0
                for value in (520, 580, 650, 720, 800, *range(900, 1601, 100)):
                    d = value * 0.001
                    drives = _correct(model, drives, d, gain, repeats=7)
                if corrected:
                    refined = _correct(model, drives, d, gain, True, repeats=22, bounded=True)
                    refined = _correct(model, refined, d, gain, repeats=9)
                    if matched(refined):
                        drives = refined
                if not matched(drives):
                    raise ValueError("Narrow-band EELS dispersion did not converge")
                # Continue from the 1600 setting. Keep the off-energy
                # aberration pencil inside the central part of the relay.
                for target in range(2400, int(dispersion) + 1, 800):
                    model.test_loss_ev = min(2.0, 6500.0 / target)
                    for value in range(target - 700, target + 1, 100):
                        d = value * 0.001
                        drives = _correct(model, drives, d, gain)
                    if corrected:
                        drives = _correct(model, drives, d, gain, True, repeats=45, bounded=True)
                        drives = _correct(model, drives, d, gain, repeats=12)
                if not matched(drives):
                    raise ValueError("High-dispersion EELS focus did not converge")
        if not stable_focus and 480.0 < dispersion < 12000:
            model.test_loss_ev = min(3.0, 6500.0 / dispersion)
        self.drives = drives
        self.field = model.field(drives)
        if not stable_focus and dispersion != 12000:
            self.measured = _measures(model, drives, True)
        self.test_loss_ev = model.test_loss_ev
        self.slit_positions_um = model.slit_positions(drives) * 1000
        if self.centre_loss_ev:
            self.slit_positions_um = (
                model.pilot(drives, losses=[16.7 - self.centre_loss_ev], indices=model.slit_faces)[0, :, 0]
                * 1000
            )
        self.outer, self.pos = _outer(data, drives, g, fixed=eels_mesh.is_fixed(meta))
        # Only the joint 3D mesh supplies magnetic forces. The longitudinal
        # table contributes physical stops and sector curvature exclusively.
        self.hardware = np.array(
            [
                g.aperture_mm / 2,
                g.prism_clear,
                g.half_gap,
                g.taper,
                100.0,
                100.0,
                g.slit_height_mm / 2,
                g.s[0],
                model.index["EA"],
            ]
        )
        if stable_focus:
            self.measured = eels_stable.validate(self, model)
        elif dispersion == 12000:
            self.measured[11:13] = eels_native.check_strip(self)

    def magnet_report(self):
        from . import eels_stable

        report = dict(
            field=self.meta,
            prism_current_a=self.drives[0],
            prism_field_mt=self.field[np.argmax(self.field[:, 0]), 0] * 1000,
            target_um_ev=self.target,
            drives_a=dict(zip(DRIVES, self.drives.tolist())),
            optical_checks=self.measured.tolist(),
            aberration_test_loss_ev=self.test_loss_ev,
            slit_probe=dict(
                loss_ev=16.7,
                front_x_um=float(self.slit_positions_um[0]),
                back_x_um=float(self.slit_positions_um[1]),
            ),
        )
        if self.target == eels_stable.HIGH_GAIN:
            report["strip_centre_loss_ev"] = self.centre_loss_ev
        return report

    def trace(self, states, energy_ev, *, blade=None, keep=0):
        states = np.ascontiguousarray(states, dtype=float)
        energy = np.broadcast_to(np.asarray(energy_ev, float), (len(states),))
        if (
            states.shape != (len(states), 4)
            or not 0 <= keep <= len(states)
            or not np.isfinite(states).all()
            or not np.isfinite(energy).all()
            or np.any(energy <= 0.0)
        ):
            raise ValueError("Bad EELS entrance phase space")
        g = self.geometry
        blade = np.array([-0.5, 0.5]) * g.max_gap_mm if blade is None else np.array(blade, float)
        if (
            blade.shape != (2,)
            or not np.isfinite(blade).all()
            or blade[1] < blade[0]
            or np.max(np.abs(blade)) > g.max_gap_mm / 2
        ):
            raise ValueError("Blade outside mechanical limits")
        return _batch(
            states,
            1.0 / rigidity(energy),
            g.steps,
            self.field,
            self.outer,
            self.pos,
            self.hardware,
            blade,
            keep,
        )
