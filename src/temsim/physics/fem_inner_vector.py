"""Eight independent double-precision RK4 lanes for large FEM beam histories.

The scalar reference is fem_inner_batch._plane. Every lane follows its
Horner summation and RK4 operation order, including division, with no
fast-math flags. There are no reductions or permutations across lanes.
"""
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic


LANES = 8


@intrinsic
def _step8(typingctx, work, first, start, mid, end, h, cell, factor, aperture2):
    """Update a padded, C-contiguous 6 × block array for one field interval."""
    for array in (work, start, mid, end):
        if array.ndim != 2 or array.dtype != types.float64 or array.layout != "C":
            raise TypeError("The eight-lane kernel requires dense double buffers")
    if any(t != types.float64 for t in (h, cell, factor, aperture2)):
        raise TypeError("Double precision is required for physical scales")
    if first != types.intp:
        raise TypeError("Use a native-size loop index")
    sig = types.void(work, first, start, mid, end, h, cell, factor, aperture2)

    def codegen(context, b, signature, args):
        def array(i):
            t = signature.args[i]
            return context.make_array(t)(context, b, value=args[i])
        data = array(0)
        tables = [array(i).data for i in (2, 3, 4)]
        pitch = b.extract_value(data.shape, 1)
        index_type = pitch.type
        double = ir.DoubleType()
        vector = ir.VectorType(double, LANES)
        mul, add, sub, div = b.fmul, b.fadd, b.fsub, b.fdiv

        def index(n):
            return ir.Constant(index_type, n)

        def constant(x):
            return ir.Constant(vector, [x]*LANES)

        def broadcast(x):
            empty = ir.Constant(vector, ir.Undefined)
            value = b.insert_element(empty, x, ir.Constant(ir.IntType(32), 0))
            mask = ir.Constant(ir.VectorType(ir.IntType(32), LANES), [0]*LANES)
            return b.shuffle_vector(value, empty, mask)

        def row(i):
            pos = b.add(args[1], b.mul(pitch, index(i)))
            return b.bitcast(b.gep(data.data, [pos]), vector.as_pointer())

        sqrt_name = "llvm.sqrt.v%df64" % LANES
        sqrt = b.module.globals.get(sqrt_name)
        if sqrt is None:
            sqrt = ir.Function(b.module, ir.FunctionType(vector, [vector]), name=sqrt_name)
        one = constant(1.)
        dt, dr, force, opening = map(broadcast, args[5:])
        diameter = mul(constant(2.), dr)
        momentum = b.load(row(4), align=8)

        def component(x, y, g, axis):
            total = None
            for j in range(5, -1, -1):
                v = None
                for i in range(5-j, -1, -1):
                    pos = (i+j)*(i+j+1)//2+i
                    coeff = broadcast(b.load(b.gep(g, [index(3*pos+axis)])))
                    v = coeff if v is None else add(mul(v, x), coeff)
                total = v if total is None else add(mul(total, y), v)
            return total

        def rhs(p, g):
            x, y, tx, ty = p
            bx, by, bz = [component(div(x, diameter), div(y, diameter), g, k) for k in range(3)]
            xx, xy, yy = mul(tx, tx), mul(tx, ty), mul(ty, ty)
            norm = b.call(sqrt, [add(add(one, xx), yy)])
            mag = div(mul(force, norm), momentum)
            fx = add(sub(mul(ty, bz), mul(add(one, xx), by)), mul(xy, bx))
            fy = sub(sub(mul(add(one, yy), bx), mul(tx, bz)), mul(xy, by))
            return tx, ty, mul(mag, fx), mul(mag, fy)

        def advance(p, k, step):
            return [add(v, mul(step, s)) for v, s in zip(p, k)]

        def radius(p):
            return add(mul(p[0], p[0]), mul(p[1], p[1]))

        def maximum(x, y):
            return b.select(b.fcmp_ordered(">", y, x), y, x)

        p = [b.load(row(i), align=8) for i in range(4)]
        half, third, sixth = [div(dt, constant(v)) for v in (2., 3., 6.)]
        k1 = rhs(p, tables[0])
        p2 = advance(p, k1, half)
        k2 = rhs(p2, tables[1])
        p3 = advance(p, k2, half)
        k3 = rhs(p3, tables[1])
        p4 = advance(p, k3, dt)
        k4 = rhs(p4, tables[2])
        nxt = advance(advance(advance(advance(p, k1, sixth), k2, third), k3, third), k4, sixth)
        ends = maximum(radius(p), radius(nxt))
        swept = maximum(maximum(maximum(ends, radius(p2)), radius(p3)), radius(p4))
        total = add(add(add(nxt[0], nxt[1]), nxt[2]), nxt[3])
        live = b.fcmp_ordered("<=", div(b.call(sqrt, [swept]), dr), constant(1.15))
        finite = b.and_(b.fcmp_ordered("<", total, constant(float("inf"))),
                        b.fcmp_ordered(">", total, constant(-float("inf"))))
        stopped = b.select(b.fcmp_ordered(">", ends, opening), one, constant(0.))
        for i, value in enumerate(nxt):
            b.store(value, row(i), align=8)
        b.store(b.select(b.and_(live, finite), stopped, constant(-1.)), row(5), align=8)
        return context.get_dummy_value()

    return sig, codegen


@njit
def vector_plane(work, n, start, mid, end, h, cell, factor, aperture2):
    """Partial final packets use reserve lanes in the fixed-size work array."""
    if (work.shape[0] != 6 or work.shape[1] % LANES or n < 0 or n > work.shape[1]
            or start.shape != (21, 3) or mid.shape != (21, 3) or end.shape != (21, 3)):
        raise ValueError("Invalid Taylor vector block")
    for j in range(0, n, LANES):
        _step8(work, j, start, mid, end, h, cell, factor, aperture2)
