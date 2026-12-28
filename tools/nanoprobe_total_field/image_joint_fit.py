"""Restore imaging conjugacy and refit the trims after independent 3D remeshing.

Inputs are a fresh illumination and fresh unit-current solutions from image_joint.py.
No previous trajectories, calibrated maps or archived camera frames enter the fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.integrate import trapezoid
from scipy.optimize import least_squares, root

from temsim.fem import image_bore as ib, image_column as ic
from temsim.fem import projector as pj, projector_calibration as ca
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.physics.fei_tip_transport import REST_EV
if __package__:
    from .image_corrector_fit import rays
    from .image_joint_audit import coefficients, statistics
else:
    from image_corrector_fit import rays
    from image_joint_audit import coefficients, statistics

ENERGY = 300000.


def load_basis(path,phase,*,auxiliary=False):
    with np.load(path,allow_pickle=False) as source:
        fields = dict(source)
    info = json.loads(str(fields.pop("info")))
    names = ib.NAMES+ib.TRIMS if auxiliary else ib.NAMES
    if (not info["shield"] or not info["dense_fringe"] or info["hp2_rad"] != phase
            or bool(info.get("auxiliary")) != auxiliary
            or tuple(fields["names"]) != names or info["bore_sha256"] != ib.field_digest(fields)):
        raise ValueError("Joint field identity, geometry or phase mismatch")
    return fields,info


def transfer_segments(base,geometry,fields,energy=ENERGY):
    """One linear transfer per non-overlapping window, including the drifts."""
    z = base.z_mm
    amplitudes = np.zeros((len(z),10))
    amplitudes[:,0] = base.bz_t_per_a[:,0]
    amplitudes[:,6:] = base.bz_t_per_a[:,1:]
    for i,(ix,f) in enumerate(ib.round_profiles(z,fields),1):
        amplitudes[ix,i] = f[:,0]
    cuts = [z[0],1810.,1900.,2090.,2170.,2250.,2330.,2620.,2750.,2934.,z[-1]]
    grid = np.unique(np.r_[z,cuts,geometry.boundaries_mm])
    h = np.diff(grid)
    mid = (grid[1:]+grid[:-1])/2
    curve = CubicSpline(z,amplitudes*(c*.001/2/np.sqrt(energy*(energy+2*REST_EV))))
    u,v = curve(mid-h*np.sqrt(3)/6),curve(mid+h*np.sqrt(3)/6)
    segments = []
    angles = []
    for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:],strict=True)):
        ix = (mid>a)&(mid<b)
        step,p,q = h[ix],u[ix,i],v[ix,i]
        left,right = ca._strength(p,q)
        angles.append(step @ (.5*(p+q)))
        keep = np.flatnonzero(abs(left)+abs(right)>1.e-26)
        lo,hi = max(0,keep[0]-2),min(len(step),keep[-1]+3)
        segments.append((np.r_[step[:lo].sum(),step[lo:hi],step[hi:].sum()],
                         np.r_[0.,left[lo:hi],0.],np.r_[0.,right[lo:hi],0.]))
    return segments, np.array(angles)


def vector(entry):
    values = entry["insert_A"]
    dp = values["DP"]*np.exp(6j*entry["dp_rad"])
    x = np.r_[[values[k] for k in (*ic.ROUND[:4],"HP1","HP2")],dp.real,dp.imag]
    y = np.r_[values["ADL"],[entry["drives_A"][k] for k in ("DL","IL","P1","P2")]]
    return x,y


def normalize(z,old,new,x,y):
    def strengths(b):
        return np.sqrt([trapezoid(q[:,0]**2,z[i]) for i,q in ib.round_profiles(z,b)])

    def integrated(b):
        return np.r_[abs(trapezoid(b["g3_T_mm2_A"][:,5:7],b["z_mm"],axis=0)),
                     abs(trapezoid(b["g6_T_mm5_A"][:,7:9],b["z_mm"],axis=0)),
                     abs(trapezoid(b["g3_T_mm2_A"][:,9:],b["z_mm"],axis=0))]
    gains = strengths(old)/strengths(new)
    x,y = x.copy(),y.copy()
    x[:4] *= gains[:4]
    y[0] *= gains[4]
    x[4:] *= integrated(old)/integrated(new)
    return x,y


class ImagingFit:
    """Use fast basis rescaling during fitting and a fresh full-column test afterwards."""

    def __init__(self,base,geometry,ol,phase,joint,x,y,*,energy=ENERGY):
        self.base,self.geometry,self.ol,self.phase,self.joint = base,geometry,ol,phase,joint
        self.energy = energy
        self.segments,self.angles = transfer_segments(base,geometry,joint[0],energy)
        self.tr = self.build(x,y)
        z = self.tr.z
        nodes = np.sort(np.r_[z,(z[:-1]+z[1:])/2])
        self.parts = []
        for key,amp in zip(ic.ROUND, np.r_[x[:4],y[0]],strict=True):
            mid = ic.CENTRES[key]
            region = slice(*np.searchsorted(nodes,[mid-19.5,mid+19.5]))
            self.parts.append((region,self.tr.coeff[region]/amp))
        a,b = base.meta["windows_mm"]["IL"]
        side = slice(*np.searchsorted(nodes,[a-1,b+1]))
        self.parts.append((side,self.tr.coeff[side]/y[2]))
        self.units = list(ib.components(nodes,joint[0]))

    def build(self,x,y,*,check=False):
        drives = dict(zip(ic.ROUND,np.r_[x[:4],y[0]],strict=True))
        field = ic.with_transfer(self.base,self.ol,drives,joint=self.joint)
        field.meta["image_insert"] = dict(z_mm=ic.JOINT_CENTRES,joint_scale=self.joint[1]["scale"],
            joint_sha256=self.joint[1]["bore_sha256"],
            rotation_rad=dict(HP1=0.,HP2=self.phase,DP=float(np.angle(complex(*x[6:8]))/6)),
            currents_a=drives|dict(HP1=x[4],HP2=x[5],DP=float(np.linalg.norm(x[6:8]))))
        if self.joint[1].get("auxiliary"):
            insert = field.meta["image_insert"]
            insert.update(z_mm=ic.BAND_CENTRES, auxiliary_hexapoles=ic.DODECA)
            for i,key in enumerate(ic.AUX):
                drive = complex(*x[8+2*i:10+2*i])
                insert["rotation_rad"][key] = float(np.angle(drive)/3)
                insert["currents_a"][key] = abs(drive)
        currents = dict(zip(field.names,np.r_[self.ol,y[1:]],strict=True))
        if check:
            solution = ca.calibrate(field,self.geometry,"imaging",objective_a=self.ol,energy_ev=self.energy,
                                    drives={k:v for k,v in currents.items() if k!="OL"})
            if len(solution.intermediate_planes()["images"])!=4:
                raise ValueError("Image count changed")
            currents=solution.currents_a
        tr = pj.ProjectorTransport(field,self.geometry,currents,subdivide=2,verification_fields=self.joint[0])
        return (tr,solution) if check else tr

    def endpoint(self,x,y):
        matrix = np.eye(2)
        for seg,v in zip(self.segments,np.r_[self.ol,x[:4],y],strict=True):
            local = np.array(ca._integrate(*seg,v*v,np.empty((0,4)))).reshape(2,2)
            matrix = local @ matrix
        return matrix[0]

    def conjugate(self,x,start):
        y = start.copy()

        def objective(value):
            y[[0,2]]=value
            a,b = self.endpoint(x,y)
            return np.array([(a+1.e5)/1.e5,b/100.])
        result = root(objective,y[[0,2]],tol=1.e-12)
        if np.linalg.norm(result.fun)>1.e-7:
            raise ValueError("ADL and IL could not restore the imaging conjugate")
        y[[0,2]]=result.x
        return y

    def trial(self,x,y,u,theta,energy=None,origin=0j):
        for (sl,data),v in zip(self.parts,np.r_[x[:4],y[0],y[2]],strict=True):
            self.tr.coeff[sl]=data*v
        for j in (0,1,*range(2,len(self.units),2)):
            ix,b = self.units[j]
            field = x[4+j]*b
            if j>=2:
                field += x[5+j]*self.units[j+1][1]
            self.tr.hexes[ix,3:7]=field.real
            self.tr.hexes[ix,7:]=field.imag
        rotation = np.r_[self.ol,x[:4],y] @ self.angles
        cal = dict(a=-1.e5,rotation_rad=rotation,mode="imaging")
        return rays(self.tr,cal,u,theta,self.energy if energy is None else energy,origin)[0]

    def fit(self,x,y,scale,penalty,steps):
        angle = np.arange(7)*2*np.pi/21
        u = np.sin([.015,.022,.027,.030,.035])[:,None]
        design = np.linalg.pinv((u/.030)**np.array([1,3,5,7,9]))

        def objective(d):
            v = x+scale*d
            e = self.trial(v,self.conjugate(v,y),u,angle)
            spectrum = np.fft.fft(e)/len(angle)
            c5 = (design @ e.mean(1).real)[2]
            spectrum *= np.array([.13,.25,.45,1.5,.14])[:,None]
            return np.r_[spectrum.ravel().view(float),penalty*c5,d*.0001]

        def jac(d):
            step=4.e-6
            baseline=objective(d)
            return np.column_stack([(objective(d+delta)-baseline)/step for delta in np.eye(len(d))*step])
        result=least_squares(objective,np.zeros(len(x)),jac=jac,bounds=(-1.,1.),xtol=5.e-9,max_nfev=steps)
        v=x+scale*result.x
        return v,self.conjugate(v,y),dict(evaluations=result.nfev,cost=result.cost,status=result.message)

    def verify(self,x,y):
        tr,sol=self.build(x,y,check=True)
        rec=sol.report()
        u=np.linspace(.001,.030,30)
        polar=rays(tr,rec,u[:,None],np.arange(24)*np.pi/12,self.energy)[0]
        ring=rays(tr,rec,np.sin(.03),np.arange(144)*np.pi/72,self.energy)[0]
        trims = {}
        if self.joint[1].get("auxiliary"):
            trims = {key:float(np.linalg.norm(x[8+2*i:10+2*i])) for i,key in enumerate(ic.AUX)}
        return dict(ring=statistics(ring),fits=coefficients(u,polar),
                    currents_A=dict(zip(ic.ROUND,np.r_[x[:4],y[0]],strict=True))|
                        dict(HP1=x[4],HP2=x[5],DP=float(np.linalg.norm(x[6:8])))|trims,
                    hp2_rad=self.phase,dp_rad=float(np.angle(complex(*x[6:8]))/6),
                    projector=sol.currents_a,images=sol.intermediate_planes()["images"],
                    lab=pj.verify_projector(tr,sol))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("illumination","nominal","refined","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report,_ = pj.trial_trace(args.illumination,profile)
    ol = pj.objective_current(profile,report)
    _,entry = pj._normal_settings(profile,report,"imaging","camera",1.e5,ol,ENERGY,prior_joint=True)
    phase = entry["hp2_rad"]
    geometry = ic.geometry(profile,"camera",shield=True)
    base = ic.blank(profile,geometry,ol)
    orig = load_basis(args.nominal,phase)
    fine = load_basis(args.refined,phase)
    if not orig[1]["scale"] < fine[1]["scale"]:
        raise ValueError("Expected a finer second mesh")
    x,y = vector(entry)
    study = ImagingFit(base,geometry,ol,phase,fine,x,y)
    data = dict(schema="image-remesh-v1",landings_sha256=report["landings_sha256"],
                fields=[b[1]["bore_sha256"] for b in (orig,fine)],
                fixed_currents_AB=study.endpoint(x,y).tolist(),iterations=[])
    print("Fixed A and B (mm)",data["fixed_currents_AB"],flush=True)
    x,y = normalize(base.z_mm,orig[0],fine[0],x,y)
    y = study.conjugate(x,y)
    data["normalized"] = study.verify(x,y)
    print("Normalized",data["normalized"]["ring"],flush=True)
    for penalty in (1.,4.):
        x,y,iteration = study.fit(x,y,np.array([.03,.06,.04,.04,.3,.15,60.,60.]),penalty,20)
        data["iterations"].append(iteration)
        print(iteration,flush=True)
    data["refit"] = study.verify(x,y)
    print("Refit",data["refit"]["ring"],data["refit"]["fits"]["9"],flush=True)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
