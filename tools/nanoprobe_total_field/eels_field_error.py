"""Separate changes in the actual FEM bore field from transport and detector errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.eels_volume import DRIVES, read


def field_integrals(path):
    """Integrate the same interpolated on-axis coefficients used by the pilot rays."""
    meta, data = read(path)
    knots = data["s"]
    spline = CubicSpline(knots, data["coefficients"])
    integrated = spline.integrate(knots[0], knots[-1])
    # The vertical field of the prism at unit excitation and each quadrupole's
    # normal gradient at unit excitation are independent of the fitted drives.
    diagonal = np.r_[integrated[0, 0], integrated[1, 1:11]]
    return meta, diagonal


def compare(paths):
    rows = []
    for path in paths:
        meta, values = field_integrals(path)
        if not rows:
            reference = values
        ppm = (values / reference - 1) * 1.0e6
        rows.append(
            dict(
                field=meta["digest"],
                section_scale=meta["section_scale"],
                subdivisions=meta["subdivisions"],
                transverse_nodes=meta["transverse_nodes"],
                integral_By_T_mm_per_A=values[0],
                integrated_gradient_T_per_A=values[1:].tolist(),
                relative_change_ppm=dict(zip(DRIVES[:11], ppm.tolist(), strict=True)),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("fields", type=Path, nargs="+", help="Reference first, then each alternate field")
    args = p.parse_args()
    if args.output.exists() or len(args.fields) < 2:
        p.error("Supply a new output path and at least two field archives")
    report = compare(args.fields)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
