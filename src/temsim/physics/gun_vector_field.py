"""Round and transverse gun fields at eight independent nearby coordinates.

Use the scalar expansion order of round_tables.gun_table_field without
contraction, reassociation or an approximation of the particles' axial
coordinates. LLVM legalizes vector widths for the host processor.
"""

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic, overload

from .round_tables import _LO, _STEP, gun_table_field


LANES = 8


@intrinsic
def _near8(typingctx, work, first, rows, cart, center, inverse):
    """Replace one complete group of midpoints with their field values."""
    for t in (work, rows, cart):
        if t.layout != "C" or t.dtype != types.float64 or t.ndim != 2:
            raise TypeError("Expected contiguous binary64 matrices")
    if center != types.float64 or inverse != types.float64 or first != types.intp:
        raise TypeError("Expected native index and binary64 scales")
    sig = types.void(work, first, rows, cart, center, inverse)

    def codegen(context, b, signature, args):
        def array(i):
            return context.make_array(signature.args[i])(context, b, value=args[i])

        data = array(0)
        r, c = array(2).data, array(3).data
        pitch = b.extract_value(data.shape, 1)
        vector = ir.VectorType(ir.DoubleType(), LANES)
        mul, add, sub = b.fmul, b.fadd, b.fsub

        def index(i):
            return ir.Constant(pitch.type, i)

        def splat(x):
            empty = ir.Constant(vector, ir.Undefined)
            scalar = b.insert_element(empty, x, ir.Constant(ir.IntType(32), 0))
            mask = ir.Constant(ir.VectorType(ir.IntType(32), LANES), [0]*LANES)
            return b.shuffle_vector(scalar, empty, mask)

        def coeff(target, k):
            return splat(b.load(b.gep(target, [index(k)])))

        def ptr(i):
            loc = b.add(args[1], b.mul(pitch, index(i)))
            return b.bitcast(b.gep(data.data, [loc]), vector.as_pointer())

        x, y, z = (b.load(ptr(i), align=8) for i in range(3))
        dz = sub(z, splat(args[4]))
        inv = splat(args[5])
        t = mul(dz, inv)
        s = mul(mul(add(mul(x, x), mul(y, y)), inv), inv)

        def horner(v, x, k):
            return k if v is None else add(mul(v, x), k)

        def axial(k):
            v = None
            for j in range(k+6, k-1, -2):
                w = None
                for p in range(12, -1, -1):
                    w = horner(w, t, coeff(r, 13*j+p))
                v = horner(v, s, w)
            return v

        def transverse(k):
            u = None
            for a in range(5, -1, -1):
                v = None
                for j in range(5-a, -1, -1):
                    h = None
                    for q in range(5-a-j, -1, -1):
                        i = ((a*11+j)*6+q)*3+k
                        h = horner(h, dz, coeff(c, i))
                    v = horner(v, y, h)
                u = horner(u, x, v)
            return u

        radial = mul(axial(1), inv)
        for i, v in enumerate((mul(x, radial), mul(y, radial), axial(0))):
            b.store(add(v, transverse(i)), ptr(i), align=8)
        return context.get_dummy_value()

    return sig, codegen


@njit(cache=True, nogil=True)
def evaluate(buf, table):
    """Reuse coefficients only if every lane has the same tile and order."""
    centers, inv, rows, cart = table
    if (rows.shape != (len(centers), 34, 13) or cart.shape != (len(centers), 11, 11, 6, 3)
            or len(inv) != len(centers) or len(centers) == 0 or buf.shape[0] < 3):
        raise ValueError("Invalid gun expansion or work buffer")
    n = buf.shape[1]
    flat = cart.reshape((len(cart), -1, 3))
    start = 0
    while start < n:
        end = min(start+LANES, n)
        i = int((buf[2, start]-_LO)/_STEP)
        if end-start == LANES and 0 <= i < len(centers):
            radius2 = 0.
            for k in range(start, end):
                z = buf[2, k]
                r2 = buf[0, k]*buf[0, k]+buf[1, k]*buf[1, k]
                if not (z >= _LO and int((z-_LO)/_STEP) == i and r2 < 1.e-7):
                    radius2 = 1.
                    break
                radius2 = max(radius2, r2)
            if radius2 < 1.e-7 and radius2*inv[i]*inv[i] < 1.e-5:
                _near8(buf, start, rows[i], flat[i], centers[i], inv[i])
                start = end
                continue
        # Mixed cells, wide rays or a partial group retain the scalar check.
        for k in range(start, end):
            good, bx, by, bz = gun_table_field(buf[0, k], buf[1, k], buf[2, k], *table)
            if not good:
                raise ValueError("Gun field table miss")
            buf[0, k], buf[1, k], buf[2, k] = bx, by, bz
        start = end


def scratch(q, table):
    """Without JIT compilation the existing scalar callback always applies."""
    return None


@overload(scratch)
def _scratch(q, table):
    # Only the four-table copper evaluator supports this expansion.
    if isinstance(table, types.BaseTuple) and len(table) == 4:
        def allocate(q, table):
            return np.empty((7, len(q)))
        return allocate

    def scalar(q, table):
        return None
    return scalar
