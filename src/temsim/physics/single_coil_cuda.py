"""Opt-in CUDA execution of aligned copper RK stages for large vacuum populations.

Only the outer loop over particles is independent. Currents, induction work,
time, geometry and the exact axial integration mesh are preserved. A guarded
trial never publishes an unresolved material contact or waveform crossing.
"""
from threading import local

import numpy as np
from scipy.constants import c, e, m_e


_KERNEL = r"""
typedef const double *D;
typedef const int *I;
__device__ inline int cell(D r,int n,double x) {
    int a=0,b=n-1;
    while (b-a>1) {int i=(a+b)/2; if (x<r[i]) b=i; else a=i;}
    return a;
}
__device__ inline double electricity(double x,double y,double z,D r,int nr,D plane,int nz,D volt,
                                     double &ex,double &ey,double &ez) {
    double rho=hypot(x,y);
    int i=cell(r,nr,rho),j=cell(plane,nz,z);
    double ds=r[i+1]*r[i+1]-r[i]*r[i],dz=plane[j+1]-plane[j];
    double u=(rho*rho-r[i]*r[i])/ds,v=(z-plane[j])/dz;
    int k=i*nz+j;
    double a=volt[k],b=volt[k+nz],c=volt[k+1],d=volt[k+nz+1];
    double bottom=a+u*(b-a),top=c+u*(d-c);
    double derivative=((1.-v)*(b-a)+v*(d-c))/ds;
    ex=-2.*x*derivative; ey=-2.*y*derivative; ez=-(top-bottom)/dz;
    return bottom+v*(top-bottom);
}
__device__ inline double contact(int i,double x0,double y0,double z0,double x,double y,double z,
                                  D pieces,I which,I ends,D free2,int &owner){
    owner=-1;
    if (fmax(x0*x0+y0*y0,x*x+y*y)<free2[i]) return 2.;
    x0*=1000.; y0*=1000.; z0*=1000.;
    double dx=x*1000.-x0,dy=y*1000.-y0,dz=z*1000.-z0;
    bool moving=fabs(dz)>1.e-14;
    double best=2.;
    for(int h=ends[i];h<ends[i+1];h++) {
        int k=which[h]; D q=pieces+5*k;
        double p=z0-q[0],lower=q[1],upper=q[2],r=q[3];
        bool inside=lower<=p && p<=upper;
        double radial=hypot(x0,y0);
        if(inside && fabs(radial-r)<=7.11e-15*fmax(radial,r))return -1.;
        double aa=(lower-p)/(moving?dz:1.),bb=(upper-p)/(moving?dz:1.);
        double first=moving?fmax(0.,fmin(aa,bb)):0.;
        double last=moving?fmin(1.,fmax(aa,bb)):1.;
        bool enabled=moving?last>=first:inside;
        double a=x0+first*dx,b=y0+first*dy,f=x0+last*dx,g=y0+last*dy;
        double entry=a*a+b*b,end=f*f+g*g,r2=r*r;
        double trial=2.;
        if(enabled && (entry>r2 || end>r2 || r==0.)){
            double A=dx*dx+dy*dy,B=2.*(a*dx+b*dy),C=entry-r2;
            double root=(-B+sqrt(fmax(0.,B*B-4.*A*C)))/(A>0.?2.*A:1.);
            trial=fmin(fmax(entry>r2 || r==0.?first:first+root,first),last);
        }
        if(inside && !(q[4] ? (r>0. && radial<=r) : radial<r))trial=0.;
        if(trial<best){best=trial;owner=k;}
    }
    return best;
}
__device__ inline void include(double *box,double x,double y,double z){
    box[0]=fmin(box[0],x); box[1]=fmin(box[1],y); box[2]=fmin(box[2],z);
    box[3]=fmax(box[3],x); box[4]=fmax(box[4],y); box[5]=fmax(box[5],z);
}
__device__ inline void harmonics(double x,double y,D coeff,double *field){
    double real=1.,imag=0.,s=x*x+y*y;
    #pragma unroll
    for(int l=0;l<9;l++)field[l]=0.;
    int j=0;
    #pragma unroll 1
    for (int m=0;m<=16;m++){
        double u=real,v=imag;
        #pragma unroll 1
        for(int k=0;k<=(16-m)/2;k++){
            #pragma unroll
            for(int l=0;l<9;l++)field[l]+=u*coeff[j+l];
            j+=9;
            if(m){
                #pragma unroll
                for(int l=0;l<9;l++)field[l]+=v*coeff[j+l];
                j+=9;
            }
            u*=s;v*=s;
        }
        double a=x*real-y*imag;imag=y*real+x*imag;real=a;
    }
}
// Prefixes retain the same summation order as harmonics(). The omitted
// terms for each m cannot change a binary64 sum when each is smaller than
// 1/4 of its minimum ULP. Use the absolute sum of all terms at the cut
// radius for the bound and reserve a factor of two for arithmetic error.
extern "C" __global__ void pack_prefix(int n, D table, double *packed){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n*9)return;
    int plane=i/9,l=i%9;
    D src=table+plane*1377+l;
    double *out=packed+plane*315+l;
    int j=0,h=0;
    double limit=0.;
    for(int m=0;m<=16;m++){
        for(int k=0;k<=(16-m)/2;k++){
            int degree=m+2*k;
            for(int side=0;side<=(m?1:0);side++){
                if(degree<=6){out[h]=src[j];h+=9;}
                else limit+=fabs(src[j])*pow(1.20e-5,degree);
                j+=9;
            }
        }
        if(m<=6){
            out[h]=limit*7.205759403792794e16;
            if(m<6){limit=0.;h+=9;}
        }
        else out[h]=limit*7.205759403792794e16;
    }
}
__device__ inline bool prefix(double x,double y,D coeff,double *field){
    double s=x*x+y*y;
    if(!(s<1.44e-10))return false;
    #pragma unroll
    for(int l=0;l<9;l++)field[l]=0.;
    int j=0;
    double real=1.,imag=0.;
    bool ok=true;
    #pragma unroll
    for (int m=0;m<=6;m++){
        double u=real,v=imag;
        #pragma unroll
        for(int k=0;k<=(6-m)/2;k++){
            #pragma unroll
            for(int l=0;l<9;l++)field[l]+=u*coeff[j+l];
            j+=9;
            if(m){
                #pragma unroll
                for(int l=0;l<9;l++)field[l]+=v*coeff[j+l];
                j+=9;
            }
            u*=s;v*=s;
        }
        #pragma unroll
        for(int l=0;l<9;l++)ok &= coeff[j+l]<fabs(field[l]) || coeff[j+l]==0.;
        j+=9;
        double a=x*real-y*imag;imag=y*real+x*imag;real=a;
    }
    return ok;
}
extern "C" __global__ void copper_rays(int n,int first,int stop,int count,D z,I rows,I cp,
        D q,D inv,D axis,D limit,D dynamic,D small,int raster,D r,int nr,D plane,int nz,D volt,
        double low,double high,D pieces,I which,I ends,D free2,
        double epoch,D energy,D phi0,double *phase,double *times,int *active,double *blocked,
        int *owners,double *bounds,double *hist,double *clocks,double *energies,
        double *work,int *activity,double *boxes,int *bad,double e,double c,double mass0){
    int p=blockDim.x*blockIdx.x+threadIdx.x;
    if(p>=n)return;
    double state[6],box[6];
    #pragma unroll
    for(int k=0;k<6;k++){state[k]=phase[6*p+k];box[k]=bounds[6*p+k];}
    double t=times[p];
    bool alive=active[p];
    int owner;
    #pragma unroll 1
    for(int i=first;i<stop;i++){
        double x=state[0],y=state[1],lower=z[i]*.001;
        if(rows[i]>=0){
            int h=rows[i]*n+p;
            #pragma unroll
            for(int j=0;j<4;j++)hist[4*h+j]=state[j];
            clocks[h]=t;
            if(alive){
                double ex,ey,ez;
                double phi=electricity(x,y,lower,r,nr,plane,nz,volt,ex,ey,ez);
                energies[h]=energy[p]+phi-phi0[p]+state[5];
            }
        }
        if(cp[i]>=0){
            int h=cp[i]*n+p;
            work[h]=state[5];activity[h]=alive;
            #pragma unroll
            for(int j=0;j<6;j++)boxes[6*h+j]=box[j];
        }
        if(!alive || i==count-1)continue;
        double upper=z[i+1]*.001,h=upper-lower;
        double v[6],acc[6];
        state[4]=0.;
        #pragma unroll
        for(int k=0;k<6;k++)v[k]=state[k];
        #pragma unroll 1
        for (int stage=0;stage<4;stage++){
            int j=3*i+(stage==0?0:stage==3?2:1);
            double X=v[0],Y=v[1],sx=v[2],sy=v[3],Z=q[j];
            include(box,X,Y,Z);
            double f=contact(i,x,y,lower,X,Y,Z,pieces,which,ends,free2,owner);
            if(f<0.){bad[p]=i+1;return;}
            double dx=0.,dy=0.,rate=0.,induced=0.;
            if(f>=1.){
                double T=epoch+(t+v[4]),r2=X*X+Y*Y,s=r2*inv[j]*inv[j];
                if(!(T>low && T<high && r2<limit[j] && s<=.45*.45)){bad[p]=i+1;return;}
                int last=s<.01*.01?16:s<.1*.1?26:s<.25*.25?40:80;
                double bz=0.,br=0.;
                for(int k=last-2;k>=0;k-=2){bz=bz*s+axis[80*j+k];br=br*s+axis[80*j+k+1];}
                br*=inv[j];
                double a[9]={0.};
                if(raster && !prefix(X,Y,small+315*j,a)) harmonics(X,Y,dynamic+1377*j,a);
                double dt=raster ? T-low : 0.;
                double bx=X*br+(a[0]+dt*a[3]),by=Y*br+(a[1]+dt*a[4]);
                bz+=a[2]+dt*a[5];
                double ex,ey,ez;
                double phi=electricity(X,Y,Z,r,nr,plane,nz,volt,ex,ey,ez);
                double kinetic=(energy[p]+phi-phi0[p]+v[5])*e;
                if(!(kinetic>0. && isfinite(kinetic))){bad[p]=i+1;return;}
                double norm=sqrt(1.+sx*sx+sy*sy);
                double mom=sqrt(kinetic*(kinetic+2.*mass0*c*c))/c,pz=mom/norm;
                double mass=(kinetic+mass0*c*c)/(c*c);
                double magnetic=-e/pz,electric=-e*mass/(pz*pz);
                ex-=a[6]; ey-=a[7]; ez-=a[8];
                dx=magnetic*(sy*bz-(1.+sx*sx)*by+sx*sy*bx)+electric*(ex-sx*ez);
                dy=magnetic*((1.+sy*sy)*bx-sx*bz-sx*sy*by)+electric*(ey-sy*ez);
                rate=norm*mass/mom;induced=a[6]*sx+a[7]*sy+a[8];
            }
            double derivative[6]={sx,sy,dx,dy,rate,induced};
            #pragma unroll
            for(int k=0;k<6;k++){
                if(stage==0){acc[k]=derivative[k];v[k]=state[k]+h*derivative[k]/2.;}
                else if(stage<3){acc[k]+=2.*derivative[k];v[k]=state[k]+(stage==1?h*derivative[k]/2.:h*derivative[k]);}
                else state[k]+=h*(acc[k]+derivative[k])/6.;
            }
        }
        if(!(state[4]>=0. && epoch+t+state[4]<high)){bad[p]=i+1;return;}
        t+=state[4];
        double X=state[0],Y=state[1];
        include(box,X,Y,upper);
        double f=contact(i,x,y,lower,X,Y,upper,pieces,which,ends,free2,owner);
        if(f<0.){bad[p]=i+1;return;}
        if(owner>=0){
            alive=false;
            blocked[p]=z[i]+(z[i+1]-z[i])*f;
            owners[p]=owner;
            if(f==1. && rows[i+1]>=0){
                double ex,ey,ez;
                double phi=electricity(X,Y,upper,r,nr,plane,nz,volt,ex,ey,ez);
                energies[rows[i+1]*n+p]=energy[p]+phi-phi0[p]+state[5];
            }
        }
    }
    #pragma unroll
    for(int k=0;k<6;k++){phase[6*p+k]=state[k];bounds[6*p+k]=box[k];}
    times[p]=t;active[p]=alive;
}
"""

_LOCAL = local()


def _on_device(cp, fields):
    device = cp.cuda.runtime.getDevice()
    keep = getattr(_LOCAL, "fields", [])
    for ctx, original, cached in keep:
        if ctx == device and original is fields:
            return cached
    q, axis, dynamic, electric, interval = fields
    if axis[1].shape != (len(q), 80) or dynamic[1].shape not in ((0, 153, 9), (len(q), 153, 9)):
        raise ValueError("Incompatible copper stage table")
    if len(keep) >= 2:
        keep.pop(0)
    cached = [cp.asarray(np.ascontiguousarray(a)) for a in (q, *axis, *dynamic, *electric)]
    small = cp.empty((len(dynamic[1]),315), dtype=cp.float64)
    if len(dynamic[1]):
        pack = cp.RawKernel(_KERNEL, "pack_prefix", options=("--std=c++11","--fmad=false"))
        pack(((len(q)*9+127)//128,), (128,), (np.int32(len(q)), cached[4], small))
    cached.insert(5, small)
    keep.append((device, fields, cached))
    _LOCAL.fields = keep
    return cached


def run(cp, mesh, fields, geometry, initial, stage, output, check, progress):
    z, rows, indices = mesh
    lo, hi = fields[-1]
    origins, lower, upper, radii, aperture, _, which, ends, clearance = geometry
    epoch, energy, phi0 = initial
    pieces = np.column_stack((origins[:, 2], lower, upper, radii, aperture))
    kernel = cp.RawKernel(_KERNEL, "copper_rays", options=("--std=c++11", "--fmad=false"))
    def f(a):
        return cp.asarray(np.ascontiguousarray(a, dtype=np.float64))
    def iv(a):
        return cp.asarray(np.ascontiguousarray(a, dtype=np.int32))
    dstate = [iv(a) if k in (2,4) else f(a) for k,a in enumerate(stage)]
    dout = [iv(a) if k==4 else f(a) for k,a in enumerate(output)]
    q, inv, axis, limits, dynamic, small, r, plane, voltage = _on_device(cp, fields)
    n = len(energy)
    errors = cp.zeros(n, dtype=cp.int32)
    args = (np.int32(len(z)), f(z), iv(rows), iv(indices), q, inv, axis, limits, dynamic, small,
            np.int32(bool(len(dynamic))), r,
            np.int32(len(r)), plane, np.int32(len(plane)), voltage, np.float64(lo), np.float64(hi),
            f(pieces), iv(which), iv(ends), f(clearance), np.float64(epoch), f(energy), f(phi0),
            *dstate, *dout, errors, np.float64(e), np.float64(c), np.float64(m_e))
    for i in range(0, len(z), 384):
        check()
        stop = min(i+384, len(z))
        kernel(((n+31)//32,), (32,), (np.int32(n), np.int32(i), np.int32(stop), *args))
        if errors.get().any():
            return False
        progress(i)
    # The CPU fallback must restart at the exact entrance. Keep the small
    # evolving state untouched until every device transfer has completed.
    # Histories and checkpoints are scratch buffers, fully overwritten by
    # _particle apart from NaN energy entries for inactive electrons.
    staged = [device.get() for device in dstate]
    for target, device in zip(output, dout):
        target[:] = device.get()
    for target, value in zip(stage, staged):
        target[:] = value
    return True


def gpu_statistics():
    """Successful copper segments in the current worker thread only."""
    return dict(getattr(_LOCAL, "stats", dict(calls=0, rays=0, seconds=0.)))


def try_cuda(mesh, fields, geometry, initial, stage, output, check, progress):
    """Return False for a declined device trial, before any output is committed."""
    import os
    from time import perf_counter
    required = os.environ.get("TEMSIM_COIL_BATCH_CUDA") == "required"
    start = perf_counter()
    try:
        import cupy as cp
    except (ImportError, OSError):
        if required:
            raise
        return False
    try:
        result = run(cp, mesh, fields, geometry, initial, stage, output, check, progress)
    except (OSError, ImportError, cp.cuda.runtime.CUDARuntimeError, cp.cuda.memory.OutOfMemoryError,
            cp.cuda.compiler.CompileException):
        output[2][1:] = np.nan
        if required:
            raise
        return False
    except RuntimeError as exc:
        # CuPy can import successfully without the optional runtime compiler.
        if required or "CuPy failed to load nvrtc" not in str(exc):
            raise
        return False
    if not result and required:
        raise RuntimeError("CUDA copper trajectory outside the certified raster or geometry domain")
    if result:
        stats = gpu_statistics()
        stats["calls"] += 1
        stats["rays"] += len(initial[1])
        stats["seconds"] += perf_counter()-start
        _LOCAL.stats = stats
    return result
