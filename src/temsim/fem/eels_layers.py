"""Static condensation of nested layers in a triangular-prism EELS volume."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from . import eels_volume as volume


class Layers:
    """Dirichlet-to-Neumann blocks for one homogeneous cross section.

    On every layer K is the transverse stiffness and M multiplies the axial
    derivative. Both include the local metric and the same permeability.
    Diagonalizing K v = lambda M v decouples the *interior* degrees only.
    All transverse unknowns remain coupled at every material transition.
    """

    def __init__(self, k, m, f, levels):
        m = m.toarray()
        lam, v = eigh(k.toarray(), m, driver="gvd")
        if lam.min() <= 0:
            raise ArithmeticError("Indefinite EELS section")
        self.w = m @ v
        self.lam = lam
        self.f = v.T @ f
        self.levels = levels
        self.cache = {}

    def slab(self, width):
        width = round(width, 10)
        if width not in self.cache:
            # Even and odd face eigenvalues of the two-node linear FE.
            # Each doubling eliminates the shared plane of two equal slabs.
            # Never subtract two nearly equal O(1/h) diagonal terms.
            h = width / (2**self.levels)
            a = 0.5 * h * self.lam
            b = 2 / h + h * self.lam / 6
            # Difference between odd stiffness and pure axial stiffness,
            # divided by lambda. This avoids loss of the small load moment.
            m_odd = np.full_like(a, h / 6)
            for _ in range(self.levels):
                m_odd = 0.5 * (m_odd + a / self.lam)
                a, b = 2 * a * b / (a + b), (a + b) * 0.5
            m_even = a / self.lam
            u = self.w
            same = (u * ((a + b) * 0.5)) @ u.T
            cross = (u * ((a - b) * 0.5)) @ u.T
            # A linearly varying winding load has an affine particular
            # solution. Subtract its end derivative from the condensed flux.
            load0 = u @ (((m_even + m_odd) * 0.5)[:, None] * self.f)
            load1 = u @ (((m_even - m_odd) * 0.5)[:, None] * self.f)
            self.cache[width] = same, cross, load0, load1
        return self.cache[width]


def assemble(xy, tri, s, ends, radius, levels):
    free = xy[:, 1] > 1.0e-8
    data = {}
    for kind in ("air", "quad", "prism"):
        k, m, f = volume._transverse(xy, tri, kind, radius, volume.recipe())
        data[kind] = Layers(k[free][:, free], m[free][:, free], f[free], levels)
    rhs = np.zeros((len(s), int(free.sum()), len(volume.DRIVES)))
    diagonal, adjacent = [], []
    # Repeated pairs of layer widths and materials give identical Schur
    # blocks. Cholesky uses a private copy. Keep a single immutable sum.
    sums = {}
    for i, (a, b) in enumerate(zip(s, s[1:])):
        z = (a + b) / 2
        kind = "air"
        for j, (lo, hi, _, _) in enumerate(ends):
            if lo <= z <= hi:
                kind = "prism" if j == 0 else "quad"
                break
        block, off, load0, load1 = data[kind].slab(b - a)
        if i:
            pair = id(diagonal[-1]), id(block)
            if pair not in sums:
                sums[pair] = diagonal[-1] + block
            diagonal[-1] = sums[pair]
        else:
            diagonal.append(block)
        diagonal.append(block)
        adjacent.append(off)
        for j, (lo, hi, inner, outer) in enumerate(ends):
            if not lo - outer < z < hi + outer:
                continue
            mask = np.clip(
                (np.minimum(np.array([a, b]) - lo, hi - np.array([a, b])) + outer) / (outer - inner), 0.0, 1.0
            )
            for side in range(2):
                load = mask[side] * load0 + mask[1 - side] * load1
                if j == 0:
                    rhs[i + side, :, 0] += load[:, 0]
                else:
                    rhs[i + side, :, j::10] += load[:, -3:]
    return free, diagonal, adjacent, rhs
