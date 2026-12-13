"""Common observation planes for comparing hard-edge column integrations."""

import numpy as np

from temsim.fem.optical_controls import ELEMENTS


EDGE_OFFSET_MM = 1.5

_LABELS = {part: name.upper() for name, part in ELEMENTS.items()}
_LABELS.update({
    "condenser_lens_1": "C1_C2", "condenser_lens_2": "C1_C2",
    "qpolx": "QPOL", "qpoly": "QPOL", "mini_condenser": "Mini",
    "probe_hpol_hexapole_x": "HPOL", "probe_hpol_hexapole_y": "HPOL",
    "probe_hpc_hexapole_x": "HPC", "probe_hpc_hexapole_y": "HPC",
})


def edge_planes(z, windows, indices, names):
    """Bracket original winding boundaries on the native integration grid.

    Preserve the names of existing stations. Multiple packs on the same
    edge share a pair of measurements. Edges within 1.5 mm of either end
    use the nearest available terminal node on that side.
    """
    labels = {int(i): str(name) for i, name in zip(indices, names)}
    boundaries = {}
    for window in windows:
        for side, mm in zip(("entry", "exit"), window["window_from_tip_mm"]):
            if z[0] < mm * .001 < z[-1]:
                boundaries.setdefault((mm, side), []).append(window["source"])

    pairs = []
    for (mm, side), sources in sorted(boundaries.items()):
        parts = {source.split("/")[0] for source in sources}
        components = sorted({_LABELS.get(part, part) for part in parts})
        name = "_".join([*components, side])
        pair = dict(name=name, sources=sorted(sources), z_mm=float(mm))
        for suffix, sign in (("before", -1), ("after", 1)):
            target = (mm + sign * EDGE_OFFSET_MM) * .001
            slot = int(np.argmin(np.abs(z - target)))
            if sign * (z[slot] - mm * .001) <= 0:
                raise ValueError(f"Column grid cannot bracket {name}")
            pair[suffix + "_plane"] = labels.setdefault(slot, name + "_" + suffix)
            pair[suffix + "_z_mm"] = float(z[slot] * 1000)
        pairs.append(pair)
    if not pairs or len(set(labels.values())) != len(labels):
        raise ValueError("Expected distinct observation names around the installed field edges")
    ordered = np.array(sorted(labels))
    return ordered, np.asarray([labels[i] for i in ordered]), pairs


def subdivide(z, radius, owner, substeps):
    """Keep physical stops and all original mesh nodes at their original z."""
    if type(substeps) is not int or substeps not in (1, 2):
        raise ValueError("Column integration requires one or two substeps")
    if substeps == 1:
        return z, radius, owner
    refined = np.empty(2 * len(z) - 1, dtype=z.dtype)
    refined[::2] = z
    refined[1::2] = (z[:-1] + z[1:]) * .5
    if not np.all(np.diff(refined) > 0):
        raise ValueError("Column grid has a non-resolvable interval")
    return refined, np.repeat(radius, 2), np.repeat(owner, 2)
