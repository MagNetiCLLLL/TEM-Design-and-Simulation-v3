"""Optional double precision CUDA evaluation of the Normal inner RK4 branch.

Each thread propagates one physical trajectory. Match the CPU solver's
coefficient and substep order, without multiply-add contraction. Reject
any radius outside the inner disk for a full replay in the CPU solver.
"""
from __future__ import annotations

import numpy as np
from temsim.physics.fei_tip_transport import REST_EV

_SOURCE = r"""
struct Ray { double x, y, tx, ty; };
__device__ __forceinline__ double component(double x, double y, const double *g, int axis) {
    double q = 0.;
    #pragma unroll
    for (int j=5; j>=0; --j) {
        double row=0.;
        #pragma unroll
        for (int i=5-j; i>=0; --i) {
            int pos=(i+j)*(i+j+1)/2+i;
            row=row*x+g[3*pos+axis];
        }
        q=q*y+row;
    }
    return q;
}
__device__ __forceinline__ Ray rhs(Ray p, const double *g, double diameter, double factor, double momentum) {
    double u=p.x/diameter, v=p.y/diameter;
    double bx=component(u,v,g,0), by=component(u,v,g,1), bz=component(u,v,g,2);
    double xx=p.tx*p.tx, xy=p.tx*p.ty, yy=p.ty*p.ty;
    double mag=factor*sqrt(1.+xx+yy)/momentum;
    return {p.tx,p.ty,mag*(p.ty*bz-(1.+xx)*by+xy*bx),mag*((1.+yy)*bx-p.tx*bz-xy*by)};
}
__device__ __forceinline__ Ray advance(Ray p, Ray k, double h) {
    return {p.x+h*k.x,p.y+h*k.y,p.tx+h*k.tx,p.ty+h*k.ty};
}
__device__ __forceinline__ double radius2(Ray p) {
    return p.x*p.x+p.y*p.y;
}
extern "C" __global__ void integrate(Ray *states, const double *mom, int *flag, const double *coeff,
    const double *z, const double *ap2, const int *observations, float2 *paths,
    double cell, double factor, int n, int start, int stop) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if (j>=n || flag[j]) return;
    Ray p=states[j];
    double diameter=2.*cell, momentum=mom[j];
    for (int i=start;i<stop;++i) {
        int obs=observations[i];
        if (obs>=0) paths[obs*n+j]=make_float2((float)p.x,(float)p.y);
        double h=z[i+1]-z[i];
        const double *g=coeff+126*i;
        Ray a=rhs(p,g,diameter,factor,momentum);
        Ray p2=advance(p,a,h/2.);
        Ray b=rhs(p2,g+63,diameter,factor,momentum);
        Ray p3=advance(p,b,h/2.);
        Ray c=rhs(p3,g+63,diameter,factor,momentum);
        Ray p4=advance(p,c,h);
        Ray d=rhs(p4,g+126,diameter,factor,momentum);
        Ray next=advance(advance(advance(advance(p,a,h/6.),b,h/3.),c,h/3.),d,h/6.);
        double ends=fmax(radius2(p),radius2(next));
        double swept=fmax(fmax(ends,radius2(p2)),fmax(radius2(p3),radius2(p4)));
        if (ends>ap2[i] || sqrt(swept)/cell>1.15 || !isfinite(next.x+next.y+next.tx+next.ty)) {
            flag[j]=1;
            return;
        }
        p=next;
    }
    states[j]=p;
}
"""


class VectorRelay:
    """Upload the verified magnetic grid once. CPU and device paths use the same observation indices."""
    def __init__(self, z, aperture, inner, cell, factor, observations):
        import cupy as cp
        self.cp = cp
        if (not np.all(np.diff(z) > 0.) or not np.all(aperture > 0.)
                or len(aperture) != len(z)-1 or observations[0] != 0 or observations[-1] != len(z)-1
                or not np.all(np.diff(observations) > 0) or inner.shape != (2*len(z)-1, 21, 3)
                or any(t.dtype != np.float64 for t in (z, aperture, inner))
                or not np.isfinite(inner).all() or cell <= 0.):
            raise ValueError("Expected double precision magnetic Taylor data and a complete axial grid")
        ids = np.full(len(z), -1, np.int32)
        ids[observations] = np.arange(len(observations))
        self.tables = tuple(cp.asarray(np.ascontiguousarray(v)) for v in (inner, z, aperture**2, ids))
        self.parameters = np.float64(cell), np.float64(factor)
        self.steps, self.planes = len(z)-1, len(observations)
        self.integrate = cp.RawKernel(_SOURCE, "integrate", options=("--fmad=false", "--std=c++14"))

    def trace(self, initial, energy):
        cp = self.cp
        n = len(initial)
        if (initial.shape != (n, 4) or initial.dtype != np.float64 or energy.dtype != np.float64
                or energy.shape != (n,) or not np.all(energy > 0) or not 0 < n <= 65536):
            raise ValueError("Use at most 65,536 double precision states per batch")
        states = cp.array(np.ascontiguousarray(initial))
        momentum = cp.asarray(np.sqrt(energy*(energy+2.*REST_EV)))
        status = cp.zeros(n, np.int32)
        paths = cp.empty((self.planes, n, 2), np.float32)
        batch = 256
        for i in range(0, self.steps, batch):
            self.integrate(((n+127)//128,), (128,),
                           (states, momentum, status, *self.tables, paths, *self.parameters,
                            np.int32(n), np.int32(i), np.int32(min(i+batch, self.steps))))
        end = states.get()
        histories = paths.get()
        histories[-1] = end[:, :2]
        return end, status.get(), histories.swapaxes(0, 1)
