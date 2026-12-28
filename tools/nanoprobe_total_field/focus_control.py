"""Refocus from the same transmitted distribution using the installed FEM winding basis."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.illumination import packs, read_lenses, set_lenses
from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.joint_fem_column import RoundFlux, _trace_column, column_inputs, trace_column

if __package__:
    from .relay_fit import _potential, stratified_indices
else:
    from relay_fit import _potential, stratified_indices


def focus_offset(states, weights):
    """Position of the local tangent RMS minimum, in nm, relative to the specimen."""
    weights = np.asarray(weights, dtype=float)
    states = np.asarray(states, dtype=float)
    if (states.shape != (len(weights), 4) or len(weights) < 3 or not np.isfinite(states).all()
            or weights.ndim != 1 or not np.all(np.isfinite(weights) & (weights > 0))):
        raise ValueError("Need finite, positively weighted probe rays")
    w = weights / weights.sum()
    centered = states - w @ states
    variance = w @ np.sum(centered[:, 2:]**2, axis=1)
    if variance <= 0:
        raise ValueError("A perfectly parallel beam has no finite tangent focus")
    return -float(w @ np.sum(centered[:, :2]*centered[:, 2:], axis=1) / variance)*1.e9


def calibrate_focus(study, mesh, table, rays, settings, *, lens="OL", target_nm=0., strata=128):
    """Compute and check a local current derivative with paired signed perturbations.

    Split in a field-free drift before the selected winding. Reuse its *own*
    unit response only, including the round-field radial flux at RK nodes.
    Never substitute the linear focus extrapolation for final transport.
    """
    if lens not in ("OL", "Mini", "C3") or not np.isfinite(target_nm):
        raise ValueError("Choose C3, Mini or OL and a finite focus offset")
    exits, entering, weights, _ = rays
    knots, z = table["z_m"], mesh["z"]
    nominal = read_lenses(settings)[lens]
    if not nominal:
        raise ValueError(f"Cannot linearise an inactive {lens}")
    start = min(study.windows[k]["window_from_tip_mm"][0] for k in packs(settings, lens))
    cut = int(np.searchsorted(z, start*.001 - 40.*np.max(np.diff(knots))))
    if not 0 < cut < len(z)-1:
        raise ValueError("No valid split before the focus lens")
    init, energy, field, radii, ep, r2, factor, polar = column_inputs(mesh, table, exits)
    if not polar:
        raise ValueError("The focus calibration requires a polar field")
    at, loss, _ = trace_column(init, energy, z[:cut+1], mesh["radius"][:cut],
                               np.array([0, cut]), field[:2*cut+1], radii, ep[:2*cut+1], r2, factor, True)
    live = np.flatnonzero(loss == -1)
    if np.any(loss < -1) or len(live) < 3:
        raise ValueError("Too few valid rays entering the focus lens")
    w = weights[entering[live]]
    if len(live) > strata:
        live = live[stratified_indices(w, strata)]
        w = np.full(len(live), w.sum()/len(live))
    selected = at[live]
    energies = energy[live] + _potential(selected, ep[2*cut], r2) - _potential(init[live], ep[0], r2)
    tail = z[cut:]
    nodes = np.sort(np.r_[tail, .5*(tail[:-1]+tail[1:])])
    base = field[2*cut:].copy()
    del field
    inner = inner_coefficients(base)
    unit = study.compose(set_lenses(dict.fromkeys(study.currents, 0.), {lens: 1.}))
    part = column_samples(unit)
    active = np.flatnonzero(np.any(part, axis=(1, 2, 3)))
    if not len(active) or knots[active[0]] <= tail[0]:
        raise ValueError("Focus response extends upstream of the split")
    right = knots[min(active[-1]+40, len(knots)-1)]
    span = slice(0, np.searchsorted(nodes, right, side="right"))
    delta = CubicSpline(knots, part, axis=0)(nodes[span])
    RoundFlux(knots, radii, part).apply(nodes[span], delta)
    inner_delta = inner_coefficients(delta)
    obs = np.array([0, len(tail)-1])
    previous = 0.

    def measure(change):
        nonlocal previous
        base[span] += (change-previous)*delta
        inner[span] += (change-previous)*inner_delta
        previous = change
        end, losses, _ = _trace_column(selected, energies, tail, mesh["radius"][cut:], obs, base,
                                       radii, ep[2*cut:], r2, factor, True, None, inner)
        if np.any(losses != -1):
            raise ValueError("A focus adjustment clipped or lost a training ray")
        return focus_offset(end, w)

    change = 0.
    before = current_focus = measure(0.)
    probes = []
    step = abs(nominal)*1.e-5
    for _ in range(4):
        minus, plus = measure(change-step), measure(change+step)
        slope = (plus-minus)/(2*step)
        probes.append(dict(current_A=nominal+change, minus_nm=minus, plus_nm=plus, slope_nm_per_A=slope))
        if abs(current_focus-target_nm) < .01:
            break
        if not np.isfinite(slope) or abs(slope) < 1.e-6:
            raise ValueError("Lens has no usable focus leverage")
        change += (target_nm-current_focus)/slope
        if abs(change) > abs(nominal)*.02:
            raise ValueError("Focus request leaves the local two-percent search interval")
        current_focus = measure(change)
    if abs(current_focus-target_nm) > .05:
        raise ValueError("No converged local focus adjustment")
    return dict(lens=lens, target_nm=target_nm, before_nm=before, after_nm=current_focus,
                training_rays=len(w), distinct_training_rays=len(np.unique(live)),
                perturbation_A=step, measurements=probes, current_A=nominal+change)
