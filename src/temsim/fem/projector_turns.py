"""Check suspected turning points of the open beam in path length, independent of dz/ds."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from temsim.fem.projector_transport import _trace, _flux_coefficients

TURNED = -3


def _integrate_segment(state, z0, z1, radius, coeff, dr, factor, max_step):
    """Continue a canonical state in mm. The axial direction cosine w may cross zero."""
    def field(x, y, z):
        s = x*x + y*y
        j = min(int(np.sqrt(s)/dr), coeff.c.shape[2]-1)
        t = s - (j*dr)**2
        a, b, d, e = coeff(z)[j]*factor
        az, bz, dz, ez = coeff(z, 1)[j]*factor
        return (((a*t+b)*t+d)*t+e, (3*a*t+2*b)*t+d, ((az*t+bz)*t+dz)*t+ez)

    def rhs(_, p):
        x, y, px, py, z, w = p
        k, kr2, kz = field(x, y, z)
        u, v = px-k*y, py+k*x
        angular = x*v-y*u
        radial = -2.*kr2*angular
        return u, v, radial*x-k*v, radial*y+k*u, w, -kz*angular

    def wall(_, p):
        return radius**2 - p[0]**2 - p[1]**2

    def turn(_, p):
        return p[5]

    def exit_plane(_, p):
        return z1-p[4]

    for event in (wall, turn, exit_plane):
        event.direction = -1
        event.terminal = True
    x, y, px, py = state
    k = field(x, y, z0)[0]
    w2 = 1.-(px-k*y)**2-(py+k*x)**2
    if not w2 > 0. or x*x+y*y >= radius**2:
        raise ValueError("Invalid checkpoint for a forward momentum check")
    initial = [x, y, px, py, z0, np.sqrt(w2)]
    result = solve_ivp(rhs, (0., 12.*(z1-z0)+2.), initial, method="DOP853",
                       events=(wall, turn, exit_plane), rtol=2.e-10, atol=1.e-12, max_step=max_step)
    if result.status != 1 or len(result.t_events[2]) or np.any(np.diff(result.y[4]) <= 0.):
        raise ValueError("Could not resolve the forward trajectory before leaving the suspect interval")
    is_turn = bool(len(result.t_events[1]))
    if is_turn and rhs(None, result.y[:, -1])[-1] >= 0:
        raise ValueError("The axial velocity did not reverse at the suspected turn")
    x, y, px, py, z, w = result.y
    k = np.array([field(a, b, c)[0] for a, b, c in zip(x, y, z)])
    norm_error = np.max(abs((px-k*y)**2+(py+k*x)**2+w*w-1.))
    angular = x*py-y*px
    angular_error = np.max(abs(angular-angular[0]))
    if norm_error > 1.e-6 or angular_error > 1.e-6:
        raise ValueError("Momentum invariants failed near a suspected axial turn")
    return is_turn, result.y, float(norm_error), float(angular_error)


def check_forward_limit(tracer, states, factors, canonical, i, paths, loss, end_z):
    """Classify only stable events. A failed RK stage alone never becomes a physical loss."""
    z, faces = tracer.z, tracer.geometry.boundaries_mm
    bad_z = end_z[i]
    face = np.searchsorted(faces, bad_z, side="right")
    start = int(np.searchsorted(z, max(faces[face-1], bad_z-4.)))
    z0, z1 = z[start], min(faces[face], bad_z+2.)
    checkpoint = np.empty((1, 4))
    _, _, status, _ = _trace(states[i:i+1], factors[i:i+1], canonical, z[:start+1],
                              tracer.coeff, tracer.dr, tracer.radii, tracer.owners, tracer.obs, 0, checkpoint,
                              tracer.cs_index, tracer.excitation, tracer.hexes)
    if status[0] != -1:
        raise ValueError("Could not retrace to a valid forward state")
    if start <= tracer.cs_index and z[tracer.cs_index] <= z1:
        raise ValueError("Cannot classify a turn across a discrete multipole map")
    if tracer.hexes is not None and np.any(tracer.hexes[2*start:2*np.searchsorted(z,z1)+1,0]):
        raise ValueError("Cannot classify a turn with a round-field model inside a hexapole")
    knots, radii, bz = tracer.field_samples
    # Guard knots isolate this local spline from its endpoint conditions.
    lo = max(0, np.searchsorted(knots, z0)-32)
    hi = np.searchsorted(knots, z1)+33
    coeff = CubicSpline(knots[lo:hi], _flux_coefficients(radii, bz[lo:hi]))
    args = checkpoint[0], z0, z1, tracer.radii[start], coeff, tracer.dr, factors[i]
    step = min(.04, float(knots[1]-knots[0]))
    coarse = _integrate_segment(*args, step)
    turn, history, norm, angular = _integrate_segment(*args, step/2)
    difference = float(np.max(abs(history[[0,1,4], -1]-coarse[1][[0,1,4], -1])))
    if turn != coarse[0] or difference > 1.e-5:
        raise ValueError("Axial turn or aperture intersection did not converge in path length")
    end_z[i] = history[4, -1]
    loss[i] = TURNED if turn else tracer.owners[start]
    if i < len(paths):
        obs = z[tracer.obs]
        live = (obs >= z0) & (obs <= end_z[i])
        for axis in range(2):
            paths[i, live, axis] = np.interp(obs[live], history[4], history[axis])
        paths[i, obs > end_z[i]] = np.nan
    return dict(index=int(i), outcome="turn" if turn else "wall", z_mm=float(end_z[i]),
                xy_mm=history[:2, -1].tolist(), checkpoint_z_mm=float(z0), step_mm=step/2,
                refinement_delta_mm=difference, momentum_norm_error=norm, angular_momentum_error_mm=angular)
