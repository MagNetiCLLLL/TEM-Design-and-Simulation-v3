"""Current matching for a joint 3-D EELS magnetic solution."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from temsim.physics.fei_tip_transport import REST_EV
from .eels_transport import layout, rigidity


@njit(cache=True)
def _first_order(ds, curvature, field, br, slope, planes):
    """Symmetric drift/kick transfer estimate at the mechanical reference."""
    ax, bx, ay, by, d = 1.0, 0.0, 1.0, 0.0, 0.0
    ua, ub, va, vb, ud = 0.0, 1.0, 0.0, 1.0, 0.0
    out = np.empty((len(planes), 5))
    n = 0
    for i in range(len(ds)):
        dt = ds[i]
        b = field[i, 0] / br
        q = field[i, 1] / br
        kx = (curvature[i] * b + q) * dt
        ky = q * dt
        h = 0.5 * dt
        ax, bx, ay, by, d = ax + h * ua, bx + h * ub, ay + h * va, by + h * vb, d + h * ud
        ua -= kx * ax
        ub -= kx * bx
        va += ky * ay
        vb += ky * by
        ud -= kx * d + slope * b * dt
        ax, bx, ay, by, d = ax + h * ua, bx + h * ub, ay + h * va, by + h * vb, d + h * ud
        if i + 1 == planes[n]:
            out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4] = ax, bx, ay, by, d
            n += 1
            if n == len(planes):
                break
    return out


def _estimate(data, energy_ev, dispersion, *, slope_focus=0.0, slit_gain=0.004):
    """Choose the branch with a dispersed focus and a second spectrum image."""
    g = layout(1.0)
    names = dict((key, int(np.argmin(abs(g.s - z)))) for z, key in g.stations)
    planes = np.array([names[k] for k in ("M04", "M06", "Slit", "M09", "M10", "EELS")])
    ss = (g.s[:-1] + g.s[1:]) * 0.5
    table = CubicSpline(data["s"], data["coefficients"])(ss)[:, :2, :11].copy()
    table[:, 0, 1:] = 0.0
    ds = np.diff(g.s)
    br = float(rigidity(energy_ev))
    slope = (energy_ev + REST_EV) / (energy_ev * (energy_ev + 2 * REST_EV))
    current = br / g.radius / np.mean(table[abs(ss - 210) < 20, 0, 0])
    seed = np.array(
        [-0.01610, -0.04884, 0.00519, 0.02482, -0.07003, -0.06693, 0.00785, 0.07695, -0.03978, -0.05074]
    )
    norm = (ds @ table[:, 1, 1:]) * 2.1006578 / br
    q0 = seed / norm

    def para(q):
        fields = table @ np.r_[current, q]
        return _first_order(ds, g.steps[:, 1], fields, br, slope, planes)

    def cost(q):
        a, b, l, f, h, r = para(q)
        reg = (q - q0) * 0.15
        return np.r_[
            (l[1] + slope_focus * l[0]) / 2.0,
            (r[1] + slope_focus * r[0]) / 20.0,
            (l[4] + slit_gain) * 2000,
            (r[4] - dispersion) * 80,
            l[0] / 3.0,
            r[0] * 0.01,
            b[3] * 0.003,
            f[3] * 0.001,
            h[3] * 0.0005,
            r[3] * 0.001,
            a[1] * 0.0007,
            h[4] * 10.0,
            reg,
        ]

    fit = least_squares(cost, q0, max_nfev=130, bounds=(-5.0, 5.0))
    return np.r_[current, fit.x], para(fit.x), fit.cost


@njit(cache=True)
def _axis(steps, field, br):
    # All columns are transported through the same reference gradient.
    x = np.zeros(12)
    u = np.zeros(12)
    paths = np.empty((len(steps) + 1, 12))
    paths[0] = x
    for i, step in enumerate(steps):
        d, h = step[:2]
        b = field[i, 0, 0]
        kx = (field[i, 1, 0] + h * b) / br
        x += d * 0.5 * u
        u += (-kx * x - field[i, 0] / br) * d
        u[0] += h * d
        x += d * 0.5 * u
        paths[i + 1] = x
    return paths


def _orbit(table, g, currents, br):
    p = np.empty((len(g.steps), 2, 12))
    p[:, :, 0] = table[:, :2, :11] @ currents
    p[:, :, 1] = table[:, :2, 0]
    p[:, :, 2:] = table[:, :2, 11:21]
    paths = _axis(g.steps, p, br)
    weights = np.ones(len(paths))
    weights[(g.s > 370.0) | (g.s < 65.0)] = 5.0
    weights[-1] = 100.0
    paths *= weights[:, None]
    shift = np.linalg.lstsq(paths[:, 1:], -paths[:, 0], rcond=1.0e-12)[0]
    return np.r_[currents[0] + shift[0], currents[1:], shift[1:], np.zeros(10)]


@njit(inline="always")
def _rhs(x, y, u, v, h, inv, b):
    w = np.sqrt(max(1.0e-14, 1.0 - u * u - v * v))
    metric = 1.0 + h * x
    a, d = x * x, y * y
    by = b[0] + x * b[1] + a * b[2] + 3 * d * b[3] + x * a * b[4] + 3 * d * x * b[5]
    bx = y * (b[1] + 2 * x * b[2] + 3 * a * b[4] + d * b[5])
    bs = y * (b[6] + x * b[7] + a * b[8] + d * b[9] + a * x * b[10] + x * d * b[11]) / metric
    t = inv * metric / w
    return u * metric / w, v * metric / w, h * w + t * (v * bs - w * by), t * (w * bx - u * bs)


@njit(cache=True)
def _step(x, y, u, v, row, inv, b, i):
    ds, h = row[0], row[1]
    half = ds * 0.5
    a, j, c, d = _rhs(x, y, u, v, h, inv, b[i])
    e, f, g, k = _rhs(x + half * a, y + half * j, u + half * c, v + half * d, h, inv, b[i + 1])
    l, m, n, o = _rhs(x + half * e, y + half * f, u + half * g, v + half * k, h, inv, b[i + 1])
    p, q, r, t = _rhs(x + ds * l, y + ds * m, u + ds * n, v + ds * o, h, inv, b[i + 2])
    return (
        x + ds / 6 * (a + 2 * (e + l) + p),
        y + ds / 6 * (j + 2 * (f + m) + q),
        u + ds / 6 * (c + 2 * (g + n) + r),
        v + ds / 6 * (d + 2 * (k + o) + t),
    )


@njit(cache=True)
def _pilot(steps, field, initials, inv, indexes):
    # Outside the bore clamp divergent trial rays only during optimisation.
    z = np.empty((len(initials), len(indexes), 2))
    for r in range(len(initials)):
        x, y, u, v = initials[r]
        k = 0
        for i in range(len(steps)):
            x, y, u, v = _step(x, y, u, v, steps[i], inv[r], field, 2 * i)
            if abs(x) > 10.0 or abs(y) > 10.0 or u * u + v * v >= 0.9:
                x, y = min(10.0, max(-10.0, x)), min(10.0, max(-10.0, y))
                u = v = 0.0
            if i + 1 == indexes[k]:
                z[r, k, 0], z[r, k, 1] = x, y
                k += 1
                if k == len(indexes):
                    break
    return z


def align_grid(g, knots):
    """Split RK intervals at spline knots, retaining mechanical faces and slit readouts."""
    knots = knots[(knots > g.s[0]) & (knots < g.s[-1])]
    side = np.searchsorted(g.s, knots)
    new = knots[np.minimum(knots - g.s[side - 1], g.s[side] - knots) > 1.0e-8]
    axis = np.sort(np.r_[g.s, new])
    idx = np.searchsorted(g.s, 0.5 * (axis[1:] + axis[:-1])) - 1
    rows = g.steps[idx].copy()
    rows[:, 0] = np.diff(axis)
    rows[:, 11:] *= (axis[1:] == g.s[idx + 1])[:, None]
    return replace(g, s=axis, steps=rows, prism_end=np.searchsorted(axis, g.s[g.prism_end]))


class Match:
    def __init__(self, data, energy_ev, step=0.5):
        from .eels_relay import branch

        self.energy_ev = energy_ev
        self.test_loss_ev = 17.0
        g = layout(step)
        # The incoming states are specified at the nominal (field-free)
        # conjugate. Start at the retracted camera to include upstream flux.
        length, radius = branch()
        before = np.linspace(-length, 0.0, int(np.ceil(length / step)) + 1)
        pad = np.zeros((len(before) - 1, g.steps.shape[1]))
        pad[:, 0], pad[:, 2], pad[:, 9], pad[:, 10] = np.diff(before), -1, 5, radius
        g = replace(
            g, s=np.r_[before[:-1], g.s], steps=np.vstack((pad, g.steps)), prism_end=g.prism_end + len(pad)
        )
        self.g = g = align_grid(g, data["s"])
        self.br = float(rigidity(energy_ev))
        self.index = {label: int(np.argmin(abs(g.s - z))) for z, label in g.stations}
        self.planes = np.array([self.index["Slit"], len(g.s) - 1])
        slab = np.flatnonzero(g.steps[:, 9] == 4)
        self.slit_faces = np.array([slab[0], slab[-1] + 1])
        ss = np.empty(2 * len(g.steps) + 1)
        ss[::2], ss[1::2] = g.s, (g.s[1:] + g.s[:-1]) * 0.5
        spline = CubicSpline(data["s"], data["coefficients"])
        self.table = np.ascontiguousarray(np.concatenate((spline(ss), spline(ss, 1)), axis=1))
        # Monitor the orbit on a uniform physical pitch. Counting RK steps
        # would overweight the densely sampled ends of the windings.
        monitors = np.arange(g.s[0] + 0.5, g.s[-1], 4.0)
        self.indices = np.unique(np.r_[np.searchsorted(g.s, monitors), self.planes])

    def field(self, drive):
        return self.table @ drive

    def slit_positions(self, drive):
        """Return physical entrance and exit X in mm at the 16.7 eV Si loss."""
        return self.pilot(drive, losses=[16.7], indices=self.slit_faces)[0, :, 0]

    def pilot(self, drive, states=None, losses=None, indices=None):
        if states is None:
            states = np.zeros((1, 4))
        states = np.array(states, float)
        states[:, :2] += self.g.s[0] * states[:, 2:]
        states[:, 2:] /= np.sqrt(1.0 + np.sum(states[:, 2:] ** 2, axis=1))[:, None]
        ev = self.energy_ev - (np.zeros(len(states)) if losses is None else np.asarray(losses))
        return _pilot(
            self.g.steps,
            self.field(drive),
            states,
            1.0 / rigidity(ev),
            self.planes if indices is None else indices,
        )

    def centre(self, drive, iterations=5):
        # Iterated orbit correction on real 3-D fields, preserving all ten
        # quadrupole settings. Prismatic field and dipole components steer.
        drive = drive.copy()
        ids = np.r_[0, 11:21]
        weights = np.where((self.g.s[self.indices] < 65.0) | (self.g.s[self.indices] > 375.0), 4.0, 1.0)
        weights[np.isin(self.indices, self.planes)] = 100.0

        def orbit():
            return self.pilot(drive, indices=self.indices)[0, :, 0] * weights

        for _ in range(iterations):
            z = orbit()
            jac = []
            for j in ids:
                d = 1.0e-8
                drive[j] += d
                jac.append((orbit() - z) / d)
                drive[j] -= d
            change = np.linalg.lstsq(np.array(jac).T, -z, rcond=1.0e-11)[0]
            drive[ids] += change
            if np.max(abs(change)) < 1.0e-9:
                break
        return drive

    def initial(self, data, dispersion, slit_gain=0.004):
        a, _, _ = _estimate(data, self.energy_ev, dispersion, slit_gain=slit_gain)
        return _orbit(self.table[1::2], self.g, a, self.br)


def _measures(model, drive, nonlinear):
    t = 1.0e-4 if nonlinear else 1.0e-5
    states = np.zeros((8 if nonlinear else 6, 4))
    states[1:3, 2] = [-t, t]
    states[3, 3] = t
    ev = np.zeros(len(states))
    ev[4:6] = [-1.0, 1.0]
    if nonlinear:
        states[6:, 2] = [-t, t]
        ev[6:] = model.test_loss_ev
    p = model.pilot(drive, states, ev)
    x = p[:, :, 0]
    anchor = x[0]
    b = (x[2] - x[1]) / (2 * t)
    d = (x[5] - x[4]) / 2
    v = p[3, -1, 1] / t
    if nonlinear:
        second = np.r_[(x[1] + x[2]) * 0.5 - anchor, x[3] - anchor]
        chrom = (x[7] - x[6]) * 0.5 - b * t
        return np.r_[anchor, b, d, v, second, chrom]
    return np.r_[anchor, b, d, v]


def _correct(
    model,
    drive,
    dispersion,
    slit_gain,
    nonlinear=False,
    repeats=10,
    verbose=False,
    *,
    bounded=False,
    blade_margin_ev=None,
):
    # Gauss-Newton on the full 3-D trajectory response. Smallest scaled
    # current changes retain the selected branch of the multipole transfer.
    target = np.array([0.0, 0.0, 0.0, 0.0, -slit_gain, dispersion, 0.0])
    units = np.array([0.01, 0.5, 10.0, 500.0, 0.001, 0.05, 200.0])
    weights = np.r_[0.0002, np.ones(10), np.full(10, 0.007)]
    if nonlinear:
        weights = np.r_[weights, np.full(10, 0.6)]
        target = np.r_[target, np.zeros(6)]
        units = np.r_[units, 0.00005, 0.003, 0.00005, 0.003, 0.00003, 0.002]
    if blade_margin_ev is not None:
        # The two finite blade faces see different positions even with
        # perfect focus at the slit centre. At the Si plasmon, reserve
        # part of the nominal 3.2 eV window as a geometric rejection margin.
        # Adjust only the chief-ray inclination. The physical blades
        # still determine acceptance at each transport step.
        target = np.r_[target, -slit_gain * blade_margin_ev]
        units = np.r_[units, 0.00015]

    def residual(current):
        value = _measures(model, current, nonlinear)
        if blade_margin_ev is not None:
            front, back = model.slit_positions(current)
            value = np.r_[value, back - front]
        return (value - target) / units

    drive = drive.copy()
    best, score = drive.copy(), np.inf
    for _ in range(repeats):
        delta = residual(drive)
        if np.max(abs(delta)) < score:
            best, score = drive.copy(), np.max(abs(delta))
        if verbose:
            print("residual", np.round(delta, 5))
        if np.max(abs(delta)) < 0.0003:
            break
        jac = []
        for j in range(len(weights)):
            perturb = 1.0e-7 if j else 1.0e-9
            trial = drive.copy()
            trial[j] += perturb
            jac.append((residual(trial) - delta) * weights[j] / perturb)
        step = np.linalg.lstsq(np.array(jac).T, -delta, rcond=1.0e-8 if bounded else 1.0e-7)[0]
        step *= min(1.0, 0.8 / max(1.0e-14, np.max(abs(step))))
        change = weights * step
        if bounded:
            # At large dispersion a full Newton step can drive the angular
            # pencils outside the bore and erase their gradients. Backtrack
            # on the joint residual before changing any of the excitations.
            for scale in 0.5 ** np.arange(9):
                trial = drive.copy()
                trial[: len(step)] += scale * change
                if np.linalg.norm(residual(trial)) < np.linalg.norm(delta):
                    drive = trial
                    break
            else:
                break
        else:
            drive[: len(step)] += change
    return drive if bounded else best
