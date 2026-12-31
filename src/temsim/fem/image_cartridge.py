"""Wound, pole-fed downstream OL insert in the coupled 3D projector model."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from copy import deepcopy
import hashlib
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ive

from temsim.magnetic_materials import MU0
from . import image_joint as joint
from .image_column import ROUND

SCHEMA = "ol-cartridge-v1"
CENTRE = 1599.2
RING = .375
COILS = tuple(f"{key}{i+1:02}" for key in ("I","M","O") for i in range(12))+tuple(
    f"P{i+1:02}" for i in range(6))
MAIN = ("OLupper","OLlower")
PITCH = .055


def hardware():
    """Bucking and shaping bobbins followed by six pole-fed annular coils."""
    rows = dict(iron={}, packs={}, inner_mm=.35, outer_mm=2.32, start_mm=.26, stop_mm=11.56)
    def iron(tag, lo, hi, r, R):
        rows["iron"][tag] = dict(mu_r=3000., zr_mm=[[lo,r],[lo,R],[hi,R],[hi,r]])
    for key,r,R,N in (("I",.42,.82,100),("M",.91,1.45,130),("O",1.59,2.29,170)):
        for j in range(12):
            z = .26+.54*j
            rows["packs"][f"{key}{j+1:02}"] = dict(start=round(z,5),stop=round(z+.42,5),
                                                     inner=r,outer=R,turns=N)
    iron("return",6.84,11.56,2.,2.32)
    for j in range(7):
        z = round(6.92+.76*j,5)
        iron(f"pole{j:02}",round(z-.08,5),round(z+.08,5),.8,2.)
        if j<6:
            rows["packs"][f"P{j+1:02}"] = dict(start=round(z+.13,5),stop=round(z+.63,5),
                                                inner=.95,outer=1.90,turns=60)
    return rows


def mount(blocks, packs, sample, cartridge):
    """Add iron and independently powered current sheets to the same FEM assembly."""
    from .profiles import load_profile, default_fem_profile
    from .projector_field import _extract
    if abs(sample-CENTRE)>5.e-6:
        raise ValueError("Unexpected OL origin")
    origin, _, _, _, raw = _extract(load_profile(default_fem_profile()))
    for key, pack in zip(MAIN, json.loads(raw)["packs"]["OL"], strict=True):
        packs[key] = dict(pack, start=pack["start"]+origin, stop=pack["stop"]+origin)
    geometry = hardware()
    for key,p in geometry["packs"].items():
        packs[key] = dict(p, start=CENTRE+p["start"], stop=CENTRE+p["stop"])
    for key,b in geometry["iron"].items():
        blocks["cartridge/"+key] = dict(mu_r=b["mu_r"] if cartridge.get("installed",True) else 1.,
                                        zr_mm=[[z+CENTRE,r] for z,r in b["zr_mm"]])


def aperture(g):
    h = hardware()
    stop = (CENTRE+h["start_mm"], CENTRE+h["stop_mm"], h["inner_mm"], "ol_cartridge")
    return replace(g, stops=tuple(sorted((*g.stops,stop))))


def geometry(angle, scale, pitch, refined=False, installed=True, *, dense_tail=True, axes=None):
    return joint.grid(scale,1250. if refined else 800.,angle,True,1. if refined else scale,
                      radial_pitch=.2 if refined else None,dense_fringe=True,auxiliary=True,
                      cartridge=dict(pitch=pitch,installed=installed,dense_tail=dense_tail),axes=axes)


def meridian(mesh, names):
    """Angularly uniform comparison with the same objective, loaded and bare."""
    from scipy.sparse.linalg import splu
    base = replace(mesh,region=np.zeros_like(mesh.region))
    k,_,rhs,nodes = joint.meridian(base,0,names)
    nz = len(mesh.z)
    mask = (nodes//nz < len(mesh.r)-1) & (nodes%nz>0) & (nodes%nz<nz-1)
    nodes = nodes[mask]
    lu = splu(k[nodes][:,nodes].tocsc(),permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.)
    sol = np.zeros_like(rhs)
    sol[nodes] = lu.solve(rhs[nodes])
    return sol.reshape(len(mesh.r),nz,-1)[np.flatnonzero(mesh.r==RING).item()]


def continuation(mesh, phi, names):
    """Vacuum continuation at the inner cylinder. No window at the specimen.

    Remove the impressed current potential in the bore before continuing the
    total field. The finite period spans both ends of the driven main OL.
    """
    pot = phi.copy()
    for j, key in enumerate(names):
        if key in mesh.packs:
            p = mesh.packs[key]
            pot[:,j] -= p["turns"]*np.clip((mesh.z-p["start"])/(p["stop"]-p["start"]),0.,1.)
    z = np.arange(-11200,11200)*.025
    q = CubicSpline(mesh.z-CENTRE,pot)(z)
    slope = (q[-1]-q[0])/(z[-1]-z[0])
    k = 2*np.pi*np.fft.rfftfreq(len(z),.025)
    # Potential differences are periodic after subtracting the DC component.
    transform = np.fft.rfft(q-z[:,None]*slope,axis=0)
    use = (z>=-140.) & (z<=38.)
    data = []
    for r in [0.,.25,.5,.75]:
        u = (.5*k*r)**2
        gain = np.exp(-k*RING)/ive(0,k*RING)*(1.+u*(1.+u*(.25+u/36.)))
        bz = np.fft.irfft(transform*(1j*k*gain)[:,None],axis=0)
        data.append(-1000.*MU0*(bz[use]+slope))
    return z[use], np.stack(data,axis=1)


def round_check(angle=.12678343,scale=.65,pitch=PITCH,refined=False):
    mesh = geometry(angle,scale,pitch,refined)
    empty = geometry(angle,scale,pitch,refined,False)
    keys = MAIN+COILS
    z,v = continuation(mesh, meridian(mesh,keys), keys)
    _,bare = continuation(empty,meridian(empty,MAIN),MAIN)
    return dict(offset_mm=z,coils=v[:,:,2:],main=v[:,:,:2].sum(axis=2),bare=bare.sum(axis=2))


def coupled(angle=.12678343, scale=.65, pitch=PITCH, refined=False, *, dense_tail=True, experimental_mesh=False):
    """Resolve both parity sectors. Keep a bore witness inside all local poles."""
    from .image_bore import field_digest
    from . import projector_mesh
    axes = None
    fixed = not experimental_mesh
    if fixed:
        if (angle,scale,pitch,refined,dense_tail) != (.12678343,.65,.055,False,True):
            raise ValueError("The installed cartridge mesh is fixed. Use experimental_mesh=True for a study.")
        lock = projector_mesh.load()
        axes = lock["insert_r_mm"], lock["insert_theta_rad"], lock["insert_z_mm"]
    mesh = geometry(angle,scale,pitch,refined,dense_tail=dense_tail,axes=axes)
    empty = geometry(angle,scale,pitch,refined,False,dense_tail=dense_tail,axes=axes)
    if fixed:
        identity = projector_mesh.verify_insert(lock,mesh,empty)
        from . import projector_session
        session_path = projector_session.session_file(identity)
        cached = projector_session.read_basis(session_path, lock)
        if cached is not None:
            return cached
    witness = dict(radius=RING)
    even,axis,mb = joint.sector_solve(mesh,False,witness=witness)
    odd,_,ma = joint.sector_solve(mesh,True)
    if tuple(mb["names"]) != ROUND+MAIN+COILS+joint.DP:
        raise ValueError("Unexpected ordering of the round, OL and multipole loads")
    ids = [mb["names"].index(k) for k in ROUND+joint.DP]
    sub = replace(mesh,packs={k:mesh.packs[k] for k in ROUND})
    fields = joint.basis_fields(sub,odd,even[:,:,ids])
    z,v = continuation(mesh,witness["potential"],mb["names"])
    _,bare = continuation(empty,meridian(empty,MAIN),MAIN)
    start = len(ROUND)
    stop = start+len(MAIN)
    local = dict(offset_mm=z,coils=v[:,:,stop:stop+len(COILS)],main=v[:,:,start:stop].sum(axis=2),
                 bare=bare.sum(axis=2),round_bz=v[:,:,:start],dp_bz=v[:,:,-len(joint.DP):])
    direct = np.zeros(len(fields["names"]))
    for i in ids:
        direct[tuple(fields["names"]).index(mb["names"][i])] = -1.e3*MU0*(
            np.interp(mesh.sample+.5,mesh.z,axis[:,i])-np.interp(mesh.sample-.5,mesh.z,axis[:,i]))
    info = dict(scale=scale,hp2_rad=angle,shield=True,auxiliary=True,dense_fringe=True,
                padding_mm=1250. if refined else 800.,pitch_mm=pitch,grid_r_theta_z=[len(mesh.r),len(mesh.theta),len(mesh.z)],
                anti=ma,periodic=mb,unknowns=ma["unknowns"]+mb["unknowns"],sample_mm=mesh.sample,
                direct_specimen_Bz_T_per_A=direct.tolist(),bore_sha256=field_digest(fields),
                local_sha256=local_digest(local),hardware=hardware())
    if dense_tail:
        info["dense_tail"] = True
    if fixed:
        info["mesh"] = identity
        projector_mesh.verify_transfer(info,lock["insert"])
        projector_session.write_basis(session_path, fields, info, local)
    return fields,info,local


def local_digest(local):
    h = hashlib.sha256()
    for name in sorted(local):
        h.update(name.encode())
        h.update(np.ascontiguousarray(local[name]))
    return h.hexdigest()


@lru_cache(maxsize=2)
def basis(angle):
    fields,info,local = coupled(angle)
    for a in (*fields.values(),*local.values()):
        a.setflags(write=False)
    return fields,info,local


def profiles(base, ol, local, *, match_axis=True):
    """Return additive responses including the main-winding magnetisation change."""
    z = base.z_mm-CENTRE
    active = np.flatnonzero(z < 37.)
    raw = np.concatenate([(ol*(local["main"]-local["bare"]))[:,:,None],local["coils"]],axis=2)
    curves = CubicSpline(local["offset_mm"],raw)(z[active])
    # Reconstruct r², r⁴ and r⁶ around the axis. Only the central aperture is accessible.
    r = np.minimum(base.radii_mm[:13],1.)
    tube = CubicSpline((np.arange(4)*.25)**2,curves,axis=1)(r*r)
    if match_axis:
        # The transport integrates a global spline in r². An exterior node
        # can enforce the vacuum derivative at the axis without changing
        # any of the four inner samples. The resulting first two intervals
        # then equal the original vacuum cubic by the not-a-knot condition.
        s = base.radii_mm**2
        if not np.allclose(s[:4], (np.arange(4)*.25)**2):
            raise ValueError("Expected the 0.25 mm projector grid")
        w = CubicSpline(s,np.eye(len(s)))(0.,1)
        target = CubicSpline(s[:4],tube[:,:4],axis=1)(0.,1)
        tube[:,4] += (target-np.einsum("irk,r->ik",tube,w[:len(r)]))/w[4]
    return active, tube


def leakage(local, ol, amps):
    z = local["offset_mm"]
    up = z<=0.
    raw = ol*(local["main"]-local["bare"])+local["coils"]@amps
    curve = raw[up,0]
    p = z[up]
    front = p>=-12.
    return dict(sample_T=float(CubicSpline(z,raw[:,0])(-.0000025)),
                upstream_peak_T=float(np.max(abs(curve))),
                upstream_rms_T=float(np.mean(curve[front]**2)**.5),
                over_12mm_peak_T=float(np.max(abs(curve[~front]))),
                upstream_signed_T_mm=float(np.trapezoid(curve,p)),
                z_mm=p[front].tolist(), bz_T=curve[front].tolist())


def apply(base, ol, currents, local, *, detail=True, match_axis=True, _live_basis=None):
    """Transport uses the same solved incremental field on and after the specimen."""
    if ("post_objective" in base.meta or set(currents)!=set(COILS) or not np.isfinite(ol)
            or not ol or not np.all(np.isfinite(list(currents.values())))):
        raise ValueError("Invalid objective cartridge excitation or duplicate post-field")
    amps = np.array([currents[k] for k in COILS])
    ix, basis = profiles(base,ol,local,match_axis=match_axis)
    if _live_basis is not None:
        # Hand the full winding response to this solve's private live relay.
        # Its OL channel can change later, but all cartridge currents stay fixed.
        _live_basis["cartridge_profiles"] = ix, basis
    delta = basis@np.r_[1.,amps]
    bore = base.bz_t_per_a_r.copy()
    bore[ix,:13,0] += delta/ol
    axis = bore[:,0,:].copy()
    meta = deepcopy(base.meta)
    z = base.z_mm[ix]
    before, after = base.bz_t_per_a[ix,0]*ol, axis[ix,0]*ol
    peak = np.argmax(abs(after))
    meta["peak_z_mm"]["OL"],meta["peak_t_per_a"]["OL"] = float(z[peak]),float(abs(after[peak]/ol))
    meta["windows_mm"]["OL"][1] = CENTRE+37.
    if detail:
        meta["post_objective"] = dict(schema=SCHEMA, hardware=hardware(), main_A=ol, z_mm=z.tolist(),
            before_t=before.tolist(), after_t=after.tolist(), local_sha256=local_digest(local),
            peak_axis_trim_T=float(abs(delta[:,0]).max()),peak_bore_trim_T=float(abs(delta[:,:3]).max()),
            length_mm=CENTRE+37.-base.z_mm[0],bore_radius_mm=hardware()["inner_mm"],
            leakage=leakage(local,ol,amps), base_basis_sha256=meta["basis_sha256"],
            base_radial_basis_sha256=meta["radial_basis_sha256"],
            scope="Driven coils plus OL magnetisation change in the joint field. Leakage is measured "
                  "before hard-edge transport and includes the response of the new iron to the powered OL.")
    meta.update(basis_sha256=hashlib.sha256(axis).hexdigest(),radial_basis_sha256=hashlib.sha256(bore).hexdigest())
    return replace(base,meta=meta,bz_t_per_a=axis,bz_t_per_a_r=bore)
