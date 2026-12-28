"""Close the C1/C2 loop using actual weighted trajectories before the C3 lens."""
from __future__ import annotations

import numpy as np

from temsim.fem.coupled_condenser import coordinated_currents
from temsim.fem.illumination import set_lenses
from temsim.physics.joint_fem_column import column_inputs, trace_column


def minimum_position(z, xy, weights):
    """Interpolate a local RMS minimum with common ray support on all three planes."""
    keep = np.isfinite(xy).all(axis=(1, 2)) & (weights > 0.)
    if keep.sum() < 3:
        raise ValueError("Too few rays in the condenser focus interval")
    w = weights[keep]/weights[keep].sum()
    points = xy[keep].astype(float)
    points -= np.einsum("i,ijk->jk", w, points)
    variance = np.einsum("i,ijk,ijk->j", w, points, points)
    i = int(variance.argmin())
    if not 0 < i < len(z)-1:
        raise ValueError("A condenser waist left the local measurement interval")
    dz = z[i-1:i+2]-z[i]
    a, b, _ = np.polyfit(dz, variance[i-1:i+2], 2)
    if not a > 0. or not dz[0] < -b/(2*a) < dz[-1]:
        raise ValueError("No local minimum in the sampled beam radius")
    return float(z[i]-b/(2*a))


class BeamResponse:
    """Trace the original polar unit responses with the gun population and actual stops.

    Clip at the C2 foil for a Large Angle image beyond it. Microprobe uses
    every live ray before the foil. C3 starts beyond both observation ranges.
    """
    def __init__(self, study, mesh, rays, *, round_only):
        from temsim.fem.symmetry import single_order
        exits, entering, weights, _ = rays
        self.weights = weights[entering]
        stop = np.searchsorted(mesh["z"], .835)+1
        part = dict(mesh, z=mesh["z"][:stop], radius=mesh["radius"][:stop-1])
        for name in ("electric_index", "electric_fraction", "electric_dz"):
            part[name] = mesh[name][:2*stop-1]
        self.z, self.radii = part["z"], part["radius"]
        self.fields = []
        for name in ("C1", "C2"):
            settings = set_lenses(dict.fromkeys(study.currents, 0.), {name:1.})
            table = study.compose(settings)
            n = np.searchsorted(table["z_m"], .855)
            table["z_m"] = table["z_m"][:n]
            table["polar_field_T"] = table["polar_field_T"][:n]
            if round_only:
                for i in range(0, n, 128):
                    block = table["polar_field_T"][i:i+128]
                    block[:] = single_order(block, 0)
            initial, energies, field, scales, ep, r2, factor, polar = column_inputs(part, table, exits)
            self.fields.append(field)
        self.initial, self.energies = initial, energies
        self.extra = scales, ep, r2, factor, polar

    def measure(self, design, first, second):
        # No fields after 588 mm until C3. The short observation grid still
        # uses every integration step, both foil faces and all upstream bores.
        z = self.z*1000.
        end = int(np.searchsorted(z, 630. if second is None else (764. if second < 765. else 833.)))
        select = [np.flatnonzero(abs(z-first) < 3.)]
        if second is not None:
            select.append(np.flatnonzero((z > (640. if second < 765. else 765.2)) & (z < z[end])))
        obs = np.unique(np.r_[0, np.concatenate(select), end])
        size = 2*end+1
        field = self.fields[0][:size]*design["C1"] + self.fields[1][:size]*design["C2"]
        _, loss, paths = trace_column(self.initial, self.energies, self.z[:end+1], self.radii[:end],
                                     obs, field, *self.extra)
        if np.any(loss < -1):
            raise ValueError("An incident ray left the calibrated beam volume")
        return np.array([minimum_position(z[indices], paths[:, np.searchsorted(obs, indices)], self.weights)
                         for indices in select])


def adjust(model, mode, response, settings, plan):
    """Use measured image shifts to update both coils together, retaining the selected branch."""
    first, second = plan["spot_mm"], plan["second_mm"]
    target = np.array([first] if second is None else [first, second])
    control = target.copy()
    original = plan
    history = []
    previous = None
    for _ in range(6):
        actual = response.measure(settings, first, second)
        history.append(dict(input_mm=control.tolist(), measured_mm=actual.tolist(),
                            currents_a=[settings["C1"], settings["C2"]]))
        print("C1/C2 beam check", history[-1], flush=True)
        error = target-actual
        if abs(error[0]) < .003 and (second is None or abs(error[1]) < .1):
            return settings, dict(plan, spot_mm=first, second_mm=second, beam_iterations=history,
                                  achieved_mm=actual.tolist(), pencil_inputs_mm=control.tolist())
        update = error.copy()
        if previous is not None:
            delta = actual-previous[1]
            valid = abs(delta) > np.array([.002, .02])[:len(actual)]
            update[valid] *= np.clip((control-previous[0])[valid]/delta[valid], .5, 2.)
        previous = control, actual
        control = control+update
        settings, plan = coordinated_currents(model, mode, spot_mm=float(control[0]),
            second_mm=None if second is None else float(control[1]), foil_gain=original["foil_gain"])
    raise ValueError("The weighted beam could not reach both C1/C2 targets on the local branch")
