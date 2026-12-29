"""Display-only stratification of a calculated column, preserving source lineage."""

import numpy as np

from temsim.physics.ray_identity import branch_identity


def _spread(indices, count):
    if len(indices) <= count:
        return indices
    return indices[np.linspace(0, len(indices)-1, count, dtype=int)]


def select_paths(simulation, bundles, limit, arrivals_only, receiver_z):
    """Reserve drawing slots for rare specimen and receiver arrivals.

    Preserve the measured population at each stop. A thin-aperture calculation
    can have just one transmitted ray outside an evenly spaced drawing subset.
    For compacted or reordered exits, match explicit lineage, never row order.
    """
    incident, *exits = bundles
    alive = np.asarray(incident.alive, bool)
    transmitted = alive.copy()
    if getattr(incident, "ray_weight", None) is not None:
        transmitted &= np.asarray(incident.ray_weight) > 0.
    arrivals_only = arrivals_only and transmitted.any()
    source_ids = branch_identity(incident, simulation)[0]
    downstream = []
    reaches_receiver = np.zeros_like(transmitted)
    for branch in exits:
        ids = branch_identity(branch, simulation)[0]
        stops = np.asarray(branch.blocked_z)
        visible = np.isnan(stops) | (stops >= float(branch.z[0]) - 1.e-9)
        downstream.append((branch, ids, visible))
        if receiver_z is not None and branch.z[-1] >= receiver_z - 1.e-9:
            there = np.isnan(stops) | (stops >= receiver_z - 1.e-9)
            reaches_receiver |= np.isin(source_ids, ids[there & (ids >= 0)])

    # Leave room for first-intercept examples in the unfiltered view.
    others = np.flatnonzero(~transmitted)
    targets = np.flatnonzero(transmitted & reaches_receiver)
    rest = np.flatnonzero(transmitted & ~reaches_receiver)
    slots = limit if arrivals_only else limit - min(limit // 3, len(others))
    take = min(len(targets), slots - min(slots // 3, len(rest)))
    chosen = np.r_[_spread(targets, take), _spread(rest, slots-take)]
    matched_ids = source_ids[chosen]
    if not arrivals_only:
        chosen = np.r_[chosen, _spread(others, limit - len(chosen))]
        matched_ids = source_ids[chosen[alive[chosen]]]
    selected = {id(incident): np.sort(chosen)}
    for branch, ids, visible in downstream:
        known = ids >= 0
        if known.any():
            visible &= known & np.isin(ids, matched_ids)
        elif arrivals_only:
            # Unknown lineage cannot certify a match to the selected arrivals.
            visible[:] = False
        selected[id(branch)] = _spread(np.flatnonzero(visible), limit)
    return selected, int(transmitted.sum())
