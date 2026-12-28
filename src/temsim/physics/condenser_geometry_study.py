"""Compare C1/C2 magnetic sections without changing the installed instrument.

Lengths in a section are column-local millimetres. The existing linear A-phi
solver takes metres. Both coils retain their actual copper cross-section and
turn count. The two alternate sections are numerical design probes only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path
from scipy.interpolate import CubicSpline

from temsim.physics.axisymmetric_magnetostatics import solve_axisymmetric
from temsim.physics.condenser_response import paraxial_response


@dataclass(frozen=True)
class Pack:
    start: float
    stop: float
    inner: float
    outer: float
    turns: int

    def __post_init__(self):
        if not (0 <= self.start < self.stop and 0 < self.inner < self.outer and self.turns > 0
                and np.isfinite([self.start, self.stop, self.inner, self.outer, self.turns]).all()):
            raise ValueError("Invalid winding envelope or turns")

    def density(self, r, z):
        area = (self.outer-self.inner)*(self.stop-self.start)*1e-6
        inside = ((r > self.inner*.001) & (r < self.outer*.001)
                  & (z > self.start*.001) & (z < self.stop*.001))
        return inside * (self.turns/area)


def _rectangle(start, stop, inner, outer):
    if not (start < stop and 0 < inner < outer):
        raise ValueError("Empty magnetic section")
    return [[start, inner], [start, outer], [stop, outer], [stop, inner]]


def variants(installed, packs, gaps):
    """Reassign the inner carrier and pole steel, preserving both external end plates.

    The additional radial return plate occupies the free space between the
    winding packs. The control omits this plate but has identical gap faces.
    """
    parts = {k: np.asarray(v, float) for k, v in installed.items()}
    original = {k: v.tolist() for k, v in parts.items()}
    fixed = {k: parts[k].tolist() for k in ("yoke1", "yoke2", "end1", "end2")}
    start, joint = parts["yoke1"][:, 0].min(), parts["yoke1"][:, 0].max()
    stop = parts["yoke2"][:, 0].max()
    height = np.ptp(parts["end1"][:, 0])
    yoke = parts["yoke1"][:, 1].min()
    inner, outer = np.min(parts["carrier1"][:, 1]), np.max(parts["carrier1"][:, 1])
    faces = [parts["pole1"][:, 0].max(), parts["pole2"][:, 0].min()]
    if not (faces[0] < joint < faces[1] and
            np.allclose(faces, [parts["carrier1"][:, 0].max(), parts["carrier2"][:, 0].min()])):
        raise ValueError("Expected one common gap across both poles and carriers")
    left, right = joint - height/2, joint + height/2
    (a, b), (c, d) = gaps
    if not (start < a < b < left < right < c < d < stop
            and packs[0].stop < left and right < packs[1].start
            and all(outer < p.inner < p.outer < yoke for p in packs)
            and np.allclose([parts["carrier2"][:, 1].min(), parts["carrier2"][:, 1].max()],
                            [inner, outer])
            and np.isclose(parts["yoke2"][:, 0].min(), joint)
            and np.isclose(parts["yoke2"][:, 1].min(), yoke)):
        raise ValueError("The trial gaps or midplane return do not fit this two-winding envelope")
    split = dict(fixed, carrier1=_rectangle(start, a, inner, outer),
                 middle=_rectangle(b, c, inner, outer), carrier2=_rectangle(d, stop, inner, outer))
    for number, (low, high), gap in zip((1, 2), ((start, joint), (joint, stop)), gaps):
        pole = parts[f"pole{number}"]
        if not np.isclose(np.max(pole[:, 1]), inner):
            raise ValueError("Pole and carrier radii differ")
        # Reflect each tapered pole about the new gap. Shorten the back
        # of a shank only when necessary to fit the original lens envelope.
        sign = 1 if number == 1 else -1
        distance = np.max(sign*pole[:, 0]) - sign*pole[:, 0]
        if np.max(distance[distance < distance.max()]) >= min(gap[0]-low, high-gap[1]):
            raise ValueError("Insufficient axial clearance for both tapered noses")
        for side, face, span, direction in (("entry", gap[0], gap[0]-low, -1),
                                             ("exit", gap[1], high-gap[1], 1)):
            zz = face + direction*np.minimum(span, distance)
            split[f"pole{number}_{side}"] = np.column_stack((zz, pole[:, 1])).tolist()
    return {"installed": original, "split": split,
            "split_return": dict(split, midplate=_rectangle(left, right, outer, yoke))}


def _axis(edges, pitch, padding, radial):
    cuts = np.unique(np.round(edges, 9))
    if cuts[0] != 0 or not np.isfinite(cuts).all():
        raise ValueError("The section must start at the column origin")
    # Align the rectangular edges and the vertices of the tapered pole faces.
    core = [np.linspace(lo, hi, int(np.ceil((hi-lo)/pitch))+1)[:-1]
            for lo, hi in zip(cuts, cuts[1:])]
    count = int(np.ceil(np.log1p(.10*padding/pitch)/np.log(1.10)))
    air = padding*np.expm1(np.linspace(0, np.log1p(.10*padding/pitch), count+1)) / (.10*padding/pitch)
    left = np.empty(0) if radial else -air[:0:-1]
    return .001*np.concatenate([left, *core, cuts[-1]+air])


def mesh_axes(sections, packs, pitch_mm, padding_mm):
    """The three sections share mesh lines, including all changed interfaces."""
    if not (.5 <= pitch_mm <= 5. and 50 <= padding_mm <= 500):
        raise ValueError("Use 0.5 to 5 mm mesh pitch and 50 to 500 mm exterior padding")
    zr = np.vstack([part for section in sections.values() for part in section.values()])
    z = _axis([0., *zr[:, 0], *(v for p in packs for v in (p.start, p.stop))], pitch_mm, padding_mm, False)
    r = _axis([0., *zr[:, 1], *(v for p in packs for v in (p.inner, p.outer))], pitch_mm, padding_mm, True)
    return r, z


def solve_pair_maps(axes, section, packs, mu_r):
    """Solve linear unit fields for both packs in their common magnetic return."""
    if len(packs) != 2 or not np.isfinite(mu_r) or mu_r < 1:
        raise ValueError("Expected two winding packs and a positive iron permeability")
    paths = [Path(np.asarray(shape)*.001) for shape in section.values()]

    def permeability(r, z):
        points = np.column_stack((z, r))
        iron = np.zeros(len(points), dtype=bool)
        for path in paths:
            iron |= path.contains_points(points)
        if any(np.any(pack.density(r[iron], z[iron])) for pack in packs):
            raise ValueError("Magnetic material intersects a winding pack")
        return np.where(iron, mu_r, 1.)

    return tuple(solve_axisymmetric(*axes, permeability, pack.density) for pack in packs)


def solve_pair(axes, section, packs, mu_r):
    """Extract the native on-axis Bz per ampere."""
    maps = solve_pair_maps(axes, section, packs, mu_r)
    return np.array([f.bz_t[0] for f in maps]), [f.relative_residual for f in maps]


def compare(axes, section, packs, mu_r, *, exit_mm, foil_mm, window_mm, energy_ev, operating_points):
    """Separate the axial-field shape test from first-order optical leverage."""
    native, residuals = solve_pair(axes, section, packs, mu_r)
    length = foil_mm - exit_mm
    if not 0 < window_mm[0] < window_mm[1] < length < axes[1][-1]*1000:
        raise ValueError("The shared comparison window must lie between the gun and foil")
    z = np.linspace(0., length, int(np.ceil(length/.25))+1)
    fields = CubicSpline(axes[1], native, axis=1)(z*.001)
    peaks = np.argmax(abs(fields), axis=1)
    norm = np.linalg.norm(fields, axis=1)
    if np.any(norm == 0):
        raise ValueError("A winding produced no measurable field")
    unit = fields/norm[:, None]
    cosine = float(unit[0]@unit[1])
    # Clip both responses at exactly the same stations. Two disjoint
    # numerical windows would force orthogonality without proving it.
    outside = (z < window_mm[0]) | (z > window_mm[1])
    omitted = np.linalg.norm(fields[:, outside], axis=1)/norm
    clipped = fields.copy()
    clipped[:, outside] = 0.
    rows = []
    for currents in operating_points:
        scan = paraxial_response((exit_mm+z)*.001, np.asarray(currents)@clipped, clipped, energy_ev)
        rows.append(dict(currents_A=list(currents), aperture_row=scan["nominal"]["aperture_row"],
                         jacobian_per_A=scan["jacobian_per_A"],
                         singular_values_per_A=scan["singular_values_per_A"],
                         condition_number=scan["condition_number"]))
    return dict(native_peak_mm_from_tip=(exit_mm+z[peaks]).tolist(),
                native_peak_T_per_A=fields[np.arange(2), peaks].tolist(),
                native_cosine=cosine, omitted_norm_fraction=omitted.tolist(),
                relative_residuals=residuals, transfer=rows)
