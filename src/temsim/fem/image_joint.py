"""Coupled 3-D magnetostatic FEM for the projection insert and passive OL iron.

Use trilinear elements in (r, theta, z). Angular +/- periodicity across
60 degrees splits the winding loads into two invariant subspaces of the
same assembled problem. The mesh cuts every pole boundary, including a
clocked second hexapole. Within each rectangular pole sleeve and in the
remaining axisymmetric iron/air, diagonalise the angular FE matrices,
eliminate the interior unknowns, then solve continuity of potential and
normal flux at the shared nodes. All angular degrees of freedom survive.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import factorial

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh, solve
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import ive

from temsim.fem.image_column import JOINT_CENTRES as CENTRES, DODECA, ROUND, AUX, sections
from temsim.fem.image_hex_fem import design, _axes
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_field import _extract
from temsim.magnetic_materials import MU0

PERIOD = np.pi/3.
HP = ("HP1", "HP2")
DP = ("DP", "DPskew")
NAMES = ROUND+HP+DP
TRIMS = tuple(tag+suffix for tag in AUX for suffix in ("", "skew"))
BORE = 2.5
TRIM_CENTRE = CENTRES["DP"]


def layout(shield):
    profile = load_profile(default_fem_profile())
    origin, _, _, _, recipe = _extract(profile)
    spec = sections(shield=True)
    blocks = spec["iron"]
    if not shield:
        # Retain the shield's material boundaries on both comparison meshes.
        blocks["TL11shield"]["mu_r"] = 1.
    for key, row in json.loads(recipe)["iron"].items():
        if key.startswith("objective_"):
            blocks[key] = dict(mu_r=row["mu_r"], zr_mm=[[z+origin, r] for z, r in row["zr_mm"]])
    packs = {k: v[0] for k, v in zip(ROUND, spec["packs"].values(), strict=True)}
    if any(abs((p["start"]+p["stop"])/2.-CENTRES[k]) > 1.e-6 for k, p in packs.items()):
        raise ValueError("Transfer stages must be in physical order")
    return blocks, packs, profile["specimen_upper_surface_z_mm"]


def subdivide(corners, step):
    corners = np.unique(np.round(corners, 11))
    n = np.maximum(1, np.ceil(np.diff(corners)/step-1.e-8).astype(int))
    pieces = [np.linspace(a, b, m, endpoint=False) for a,b,m in zip(corners[:-1], corners[1:], n)]
    return np.r_[np.concatenate(pieces), corners[-1]]


def angular_grid(d, centres, scale):
    edges = [0., 60.]
    for centre in centres.values():
        for q in (d["pole_half_angle_deg"], *d["winding_side_deg"]):
            edges.extend((np.degrees(centre)+np.array([-q, q])) % 60.)
    return np.deg2rad(subdivide(edges, 4./scale))


def sector(theta, d, centres, which, anti, auxiliary=False, extra=0):
    """Return angular eigenvalues, forward/inverse transforms and winding factors."""
    n = len(theta)-1
    t, w = np.polynomial.legendre.leggauss(6)
    h = np.diff(theta)
    x = (theta[:-1,None]+.5*h[:,None]*(1.+t)).ravel()
    wt = (.5*h[:,None]*w).ravel()
    phi = np.vstack((np.eye(n), (-1. if anti else 1.)*np.eye(n)[0]))
    shape = (.5*(1.-t[None,:,None])*phi[:-1,None,:]+.5*(1.+t[None,:,None])*phi[1:,None,:]).reshape(-1,n)
    grad = np.repeat(np.diff(phi, axis=0)/h[:,None], len(t), axis=0)
    if which in centres:
        delta = (x-centres[which]+PERIOD/2.) % PERIOD-PERIOD/2.
        wt *= np.where(abs(delta)<np.deg2rad(d["pole_half_angle_deg"]), d["relative_permeability"], 1.)
    m = (shape.T*wt) @ shape
    k = (grad.T*wt) @ grad
    values, v = eigh(k, m)
    if not anti:
        values[0] = 0.
    if anti:
        a, b = np.deg2rad(d["winding_side_deg"])
        functions = []
        for key in HP:
            delta = x-centres[key]
            count = np.floor(delta/PERIOD+.5)
            functions.append((-1.)**count*np.clip((b-abs(delta-count*PERIOD))/(b-a), 0., 1.))
        if auxiliary:
            functions.extend([np.sin(3.*x), -np.cos(3.*x)]*len(AUX))
    else:
        functions = [np.ones_like(x)]*(len(ROUND)+extra)+[np.sin(6.*x), -np.cos(6.*x)]
    load = v.T @ ((shape.T*wt) @ np.array(functions).T)
    return values, v, v.T @ m, load


@dataclass
class Grid:
    r: np.ndarray
    theta: np.ndarray
    z: np.ndarray
    mu: np.ndarray
    region: np.ndarray
    border: dict
    centres: dict
    packs: dict
    sample: float
    auxiliary: bool


def grid(scale, padding, hp2_rad, shield, angular_scale, *, radial_pitch=None, dense_fringe=False, auxiliary=False,
         cartridge=None, axes=None):
    blocks, packs, sample = layout(shield)
    d = design()
    if cartridge is not None:
        from .image_cartridge import mount
        mount(blocks, packs, sample, cartridge)
    centres = dict(HP1=PERIOD/2., HP2=PERIOD/2.+hp2_rad)
    if axes is None:
        axes = _partition(d, centres, blocks, packs, sample, scale, padding, angular_scale,
                          radial_pitch, dense_fringe, auxiliary, cartridge)
    return _classify(d, centres, blocks, packs, sample, auxiliary, *axes)


def _partition(d, centres, blocks, packs, sample, scale, padding, angular_scale,
               radial_pitch, dense_fringe, auxiliary, cartridge):
    theta = angular_grid(d, centres, angular_scale)
    r, _, local = _axes(d, scale, padding)
    corners = np.vstack([b["zr_mm"] for b in blocks.values()])
    r = np.unique(np.r_[r[r <= d["return_outer_mm"]], corners[:,1], DODECA["inner"], DODECA["outer"], 10., 23.,
                        np.linspace(7., 9., int(np.ceil(scale*5))+1)])
    extra = [r[-1]]
    while extra[-1]*1.3 < padding:
        extra.append(extra[-1]*(1.+.2/scale))
    r = np.unique(np.round(np.r_[r, extra, padding], 10))
    if radial_pitch is not None:
        if not .1 <= radial_pitch <= 1.:
            raise ValueError("Invalid near-axis refinement")
        rim = DODECA["outer"]
        r = np.r_[subdivide(r[r<=rim], radial_pitch), r[r>rim]]
    local = local[local < 18.]
    z = list(corners[:,0])+list(sample+np.arange(-4, 5)*.5)
    for key in HP:
        z.extend(CENTRES[key]+np.r_[-local[:0:-1], local])
    for key, p in packs.items():
        z.extend([p["start"], .5*(p["start"]+p["stop"]), p["stop"]])
    z.extend(TRIM_CENTRE+np.array([-DODECA["end"], -DODECA["half"], 0., DODECA["half"], DODECA["end"]]))
    if dense_fringe:
        z.extend(TRIM_CENTRE+np.arange(-28.,29.,1.))
    if auxiliary:
        for centre in AUX.values():
            z.extend(centre+np.arange(-27.,28.,1.))
    if cartridge is not None:
        pitch = cartridge["pitch"]
        edges = [v[k] for v in packs.values() for k in ("inner", "outer")]
        r = np.unique(np.round(np.r_[r, edges, .375], 9))
        r = np.r_[subdivide(r[r<=2.88], 1.6*pitch), r[r>2.88]]
        # Merge the tip-coordinate rounding difference of the original sample limits.
        z = list(1599.2+np.round(np.asarray(z)-1599.2, 5))
        z.extend([1599.2-8.,1599.2+15.])
    z = np.unique(np.round(z, 10))
    mid = .5*(z[:-1]+z[1:])
    step = np.where(abs(mid-sample)<12., .75, 8.)
    for c in [CENTRES[k] for k in ROUND]+[TRIM_CENTRE]:
        step = np.where(abs(mid-c)<=16., .65, step)
    step = step/scale
    if cartridge is not None:
        if cartridge.get("dense_tail"):
            distance = abs(mid-1599.2)
            step = np.where(distance < 80., np.minimum(step, 1.), step)
            step = np.where(distance < 45., np.minimum(step, .30), step)
        step = np.where((mid>1591.2)&(mid<1614.2), cartridge['pitch'], step)
    inner = subdivide(z, step)
    extra = [0.]
    h = .75
    while extra[-1]+1.4*h < padding:
        extra.append(extra[-1]+h)
        h *= 1.+.2/scale
    extra.append(padding)
    z = np.r_[z[0]-np.array(extra[:0:-1]), inner, z[-1]+np.array(extra[1:])]
    return r, theta, z


def _classify(d, centres, blocks, packs, sample, auxiliary, r, theta, z):
    from matplotlib.path import Path as Boundary

    rr, zz = np.meshgrid(.5*(r[1:]+r[:-1]), .5*(z[1:]+z[:-1]), indexing="ij")
    points = np.column_stack((zz.ravel(), rr.ravel()))
    mu, region = np.ones_like(rr), np.zeros_like(rr, dtype=np.int8)
    for block in blocks.values():
        mask = Boundary(block["zr_mm"]).contains_points(points).reshape(rr.shape)
        mu[mask] = block["mu_r"]
    tip, ri, ro = d["tip_radius_mm"], d["return_inner_mm"], d["return_outer_mm"]
    border = {}
    for i, key in enumerate(HP, 1):
        offset = abs(zz-CENTRES[key])
        shell = (rr > ri) | (offset > d["endcap_start_mm"])
        mu[shell & (rr > tip) & (rr < ro) & (offset < d["endcap_stop_mm"])] = d["relative_permeability"]
        pole = (rr > tip) & (rr < ri) & (offset < d["pole_half_length_mm"])
        region[pole] = i
        lo, hi = np.where(pole)
        a, b = lo.min(), lo.max()+1
        c, e = hi.min(), hi.max()+1
        ids = np.arange(len(r)*len(z)).reshape(len(r), len(z))
        border[key] = np.r_[ids[[a,b], c:e+1].ravel(), ids[a+1:b, [c,e]].ravel()]
    return Grid(r, theta, z, mu, region, border, centres, packs, sample, auxiliary)


def meridian_cells(mesh, region_id):
    """The Q1 solver and mesh verification use the same ordered meridian cells."""
    i, j = np.nonzero(mesh.region == region_id)
    nz = len(mesh.z)
    return i, j, (i*nz+j)[:,None]+np.array([0, 1, nz, nz+1])


def meridian(mesh, region_id, names):
    """Element stiffnesses and weak source integrals on a meridional section."""
    r, z = mesh.r, mesh.z
    i, j, elements = meridian_cells(mesh, region_id)
    mu = mesh.mu[i, j]
    h, g = np.diff(r)[i], np.diff(z)[j]
    a, b = r[i], r[i+1]
    x, w = np.polynomial.legendre.leggauss(5)
    t = .5*(x+1.)
    shape = np.stack((1.-t, t))
    def mass(factors):
        return np.einsum("nk,ik,jk,k->nij", factors, shape, shape, .5*w)
    def tensor(s, t):
        return np.einsum("nij,nkl->nikjl", s, t).reshape(len(i), 4, 4)
    radius = a[:,None]+h[:,None]*t
    stencil = np.array([[1., -1.], [-1., 1.]])
    kr = (.5*(a+b)/h)[:,None,None]*stencil
    kz = (1./g)[:,None,None]*stencil
    mz = g[:,None,None]*np.array([[2., 1.], [1., 2.]])/6.
    base = tensor(kr, mz)+tensor(mass(h[:,None]*radius), kz)
    angle = tensor(mass(h[:,None]/radius), mz)
    n = len(r)*len(z)
    rows = np.broadcast_to(elements[:,:,None], base.shape)
    def matrix(local):
        values = local*mu[:,None,None]
        return coo_matrix((values.ravel(), (rows.ravel(), rows.transpose(0,2,1).ravel())),
                          shape=(n,n)).tocsr()
    rhs = np.zeros((n,len(names)))
    d = design()
    for q, key in enumerate(names):
        if key in mesh.packs:
            pack = mesh.packs[key]
            c, e = pack["start"], pack["stop"]
            inner, outer = pack["inner"], pack["outer"]
            active = (z[j]+.5*g > c) & (z[j]+.5*g < e)
            axial = pack["turns"]/(e-c)*np.clip((outer-radius)/(outer-inner), 0., 1.)
            load = ((axial*radius) @ (.5*w[:,None]*shape.T))*(active*h)[:,None]
            values = np.stack((-load[:,0], load[:,0], -load[:,1], load[:,1]),axis=1)
        else:
            if key in HP:
                centre = CENTRES[key]
                inner, outer = d["winding_radius_mm"]
                c, e = d["winding_end_mm"]
                turns = d["turns_per_pole"]
            else:
                centre, inner, outer = TRIM_CENTRE, DODECA["inner"], DODECA["outer"]
                if key in TRIMS:
                    centre = AUX[key.removesuffix("skew")]
                c, e, turns = DODECA["half"], DODECA["end"], DODECA["turns"]
            radial = .5*(a+b)
            active = (radial > inner) & (radial < outer)
            weight = np.clip((e-abs(z-centre))/(e-c), 0., 1.)
            u, v = weight[j], weight[j+1]
            load = turns*active*radial*g/(6.*(outer-inner))
            p0, p1 = load*(2*u+v), load*(u+2*v)
            values = np.stack((-p0,-p1,p0,p1),axis=1)
        rhs[:,q] = np.bincount(elements.ravel(), (values*mu[:,None]).ravel(), minlength=n)
    return matrix(base), matrix(angle), rhs, np.unique(elements)


def condensed(mesh, region_id, anti, names):
    key = (None, *HP)[region_id]
    edge = np.concatenate(list(mesh.border.values())) if key is None else mesh.border[key]
    n = len(mesh.theta)-1
    vals, v, inv, factors = sector(mesh.theta, design(), mesh.centres, key, anti, mesh.auxiliary, len(mesh.packs)-len(ROUND))
    k, t, load, nodes = meridian(mesh, region_id, names)
    nz = len(mesh.z)
    used = (nodes//nz < len(mesh.r)-1) & (nodes%nz > 0) & (nodes%nz < nz-1)
    interior = np.setdiff1d(nodes[used], edge)
    schur = np.empty((n, len(edge), len(edge)))
    rhs = np.empty((n, len(edge), len(names)))
    solves = []
    dof = 0
    for m, value in enumerate(vals):
        keep = interior if not anti and m==0 else interior[interior>=nz]
        dof += len(keep)
        a = k+value*t
        ii = a[keep][:,keep].tocsc()
        block = a[keep][:,edge].tocsr()
        lu = splu(ii, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options={"SymmetricMode": True})
        transfer = lu.solve(-block.toarray(order="F"))
        schur[m] = a[edge][:,edge].toarray()+block.T @ transfer
        rhs[m] = (load[edge]+transfer.T @ load[keep])*factors[m]
        if key is None:
            solves.append((keep,lu,block,load[keep]*factors[m]))
    # Modal boundary values are inv @ psi. The transpose transforms loads.
    basis = (inv[:,:,None]*inv[:,None,:]).reshape(n,-1)
    assembled = (schur.reshape(n,-1).T @ basis).reshape(len(edge), len(edge), n,n)
    assembled = assembled.transpose(0,2,1,3).reshape(len(edge)*n,-1)
    out = np.einsum("mi,mjk->jik",inv,rhs).reshape(len(edge)*n,len(names))
    return assembled, out, dof, solves, v, inv


def sector_solve(mesh, anti, *, witness=None):
    """Eliminate all interior degrees of freedom, preserving the shared shell interfaces."""
    names = (HP+TRIMS if mesh.auxiliary else HP) if anti else tuple(mesh.packs)+DP
    angular = len(mesh.theta)-1
    n = angular*sum(len(a) for a in mesh.border.values())
    matrix, rhs, size, solves, v, inv = condensed(mesh, 0, anti, names)
    start = 0
    for i,key in enumerate(HP,1):
        end = start+len(mesh.border[key])*angular
        delta, load, count, *_ = condensed(mesh, i, anti, names)
        matrix[start:end,start:end] += delta
        rhs[start:end] += load
        size += count
        start = end
    boundary = solve(matrix, rhs, assume_a="pos", check_finite=False)
    residual = np.linalg.norm(matrix @ boundary-rhs, axis=0)/np.linalg.norm(rhs, axis=0)
    if not np.all(np.isfinite(residual)) or np.max(residual)>1.e-6:
        raise ValueError("Excess 3-D interface residual")
    modes = np.einsum("mi,jik->mjk",inv,boundary.reshape(-1,angular,len(names)))
    nz = len(mesh.z)
    ring = np.flatnonzero(mesh.r == BORE).item()
    trace = np.zeros((angular, nz, len(names)))
    axis = np.zeros((nz, len(names)))
    if witness is not None:
        test_ring = np.flatnonzero(mesh.r == witness['radius']).item()
    for m,(idx, lu, block, load) in enumerate(solves):
        sol = lu.solve(load-block @ modes[m])
        target = idx//nz == ring
        trace[m,idx[target]%nz] = sol[target]
        if not anti and m==0:
            if witness is not None:
                near = idx//nz == test_ring
                surface = np.zeros_like(axis)
                surface[idx[near]%nz] = sol[near]*v[0,0]
                witness['potential'] = surface
            target = idx < nz
            axis[idx[target]] = sol[target]*v[0,0]
    psi = np.einsum("im,mjk->ijk",v,trace)
    meta = dict(unknowns=size+n, boundary_unknowns=n, relative_residual=residual.tolist(), names=list(names))
    return psi, axis, meta


def harmonic(theta, trace, order):
    """Recover angular coefficients at the bore cylinder using the known parity."""
    if order == 0:
        # Integrate the linear FE shape functions exactly. Interpolating
        # them on an irregular angular grid can mix m=6 into the mean.
        widths = np.diff(theta)
        weight = .5*(widths+np.roll(widths, 1))/PERIOD
        return np.tensordot(weight, trace, axes=1)
    if order == 3:
        x = np.r_[theta[:-1], PERIOD+theta]
        v = np.concatenate((trace,-trace,trace[:1]))
    else:
        x = theta
        v = np.concatenate((trace,trace[:1]))
    # Compute the projection weights once for every axial node and drive.
    sample = np.arange(512)*(PERIOD/512.)
    eye = np.eye(len(v))
    eye[-1] = eye[0]
    matrix = CubicSpline(x, eye, bc_type="periodic", axis=0)(sample)
    phase = -2j*np.exp(1j*order*sample)
    return np.tensordot((phase @ matrix)/len(sample), v, axes=1)


def continue_bore(mesh, trace, order):
    """Continue the exact cylindrical harmonics inward via the regular I_m kernel."""
    values = harmonic(mesh.theta, trace, order)
    axis = np.linspace(1200., 2590., 55600, endpoint=False)
    if order == 0:
        # In the bore Hs is a pure axial gradient. Remove its integral
        # before continuing the source-free vacuum scalar potential.
        for j, p in enumerate(mesh.packs.values()):
            values[:,j] -= p["turns"]*np.clip((mesh.z-p["start"])/(p["stop"]-p["start"]),0.,1.)
    sampled = CubicSpline(mesh.z, values)(axis)
    k = 2.*np.pi*np.fft.fftfreq(len(axis), .025)
    q = abs(k)*BORE
    if order == 0:
        # The potential jumps by the enclosed ampere-turns over the interval.
        # Remove its slope before the FFT and restore the exact DC field.
        slope = (sampled[-1]-sampled[0])/(axis[-1]-axis[0])
        detrended = sampled-(axis-axis[0])[:,None]*slope
        factor = 1j*k*np.exp(-q)/ive(0,q)
        field = np.fft.ifft(np.fft.fft(detrended,axis=0)*factor[:,None],axis=0).real
        return -1.e3*MU0*(field+slope)
    gain = np.full_like(q, BORE**(-order))
    gain[1:] = (abs(k[1:])/2.)**order*np.exp(-q[1:])/(factorial(order)*ive(order,q[1:]))
    return -1.e3*MU0*order*np.fft.ifft(np.fft.fft(sampled,axis=0)*gain[:,None],axis=0)


def basis_fields(mesh, odd, even):
    z = np.linspace(1360.,2390.,41201)
    keep = slice(6400, 6400+len(z))
    names = NAMES+TRIMS if mesh.auxiliary else NAMES
    shape = len(z), len(names)
    bz, g3, g6 = np.zeros(shape), np.zeros(shape,complex), np.zeros(shape,complex)
    odd_indices = [names.index(tag) for tag in (HP+TRIMS if mesh.auxiliary else HP)]
    even_indices = [NAMES.index(tag) for tag in ROUND+DP]
    bz[:,even_indices] = continue_bore(mesh,even,0)[keep]
    g3[:,odd_indices] = continue_bore(mesh,odd,3)[keep]
    g6[:,even_indices] = continue_bore(mesh,even,6)[keep]
    return dict(z_mm=z,names=np.array(names),bz_T_A=bz,g3_T_mm2_A=g3,g6_T_mm5_A=g6)


def solve_joint(hp2_rad, scale=1., padding=800., shield=True, angular_scale=None, *,
                radial_pitch=None, dense_fringe=False, auxiliary=False):
    """Solve one shared 3-D FE model, returning unit current columns and an audit.

    Complex G = normal + i skew, with Bx = Re(G) Im(w^(m-1)) - Im(G) Re(w^(m-1))
    and By = Re(G) Re(w^(m-1)) + Im(G) Im(w^(m-1)), w = x + i y in mm.
    """
    angular_scale = scale if angular_scale is None else angular_scale
    if not (.4 <= scale <= 1.8 and .4 <= angular_scale <= 1.8 and 400. <= padding <= 3000.
            and np.isfinite(hp2_rad)):
        raise ValueError("Invalid joint mesh settings or clocking")
    mesh = grid(scale,padding,hp2_rad,shield,angular_scale,radial_pitch=radial_pitch,
                dense_fringe=dense_fringe,auxiliary=auxiliary)
    p, _, ma = sector_solve(mesh, True)
    q, a, mb = sector_solve(mesh, False)
    basis = basis_fields(mesh,p,q)
    sample = mesh.sample
    direct = np.zeros(len(basis["names"]))
    for i,key in enumerate(ROUND+DP):
        direct[NAMES.index(key)] = -1.e3*MU0*(np.interp(sample+.5,mesh.z,a[:,i])
                                               -np.interp(sample-.5,mesh.z,a[:,i]))
    meta = dict(scale=scale, padding_mm=padding, angular_scale=angular_scale, shield=shield,
                hp2_rad=hp2_rad, angles_rad=mesh.theta.tolist(), grid_r_theta_z=[len(mesh.r),len(mesh.theta),len(mesh.z)],
                anti=ma, periodic=mb, sample_mm=sample, direct_specimen_Bz_T_per_A=direct.tolist(),
                unknowns=ma["unknowns"]+mb["unknowns"])
    if radial_pitch is not None:
        meta["radial_pitch_mm"] = radial_pitch
    if dense_fringe:
        meta["dense_fringe"] = True
    if auxiliary:
        meta["auxiliary"] = True
    return basis, meta
