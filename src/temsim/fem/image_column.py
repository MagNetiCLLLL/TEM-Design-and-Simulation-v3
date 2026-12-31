"""Physical image-side magnetic transfer module downstream of the OL housing."""
from dataclasses import replace
from functools import lru_cache
from copy import deepcopy
import hashlib
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import betainc

from .projector_field import LENSES, _solve, projector_field
from .projector_geometry import projector_geometry
from .post_objective import apply_trim


SHIFT = 600.
CENTRES = dict(TL11=1830., TL12=2000., HP1=2090., TL21=2130., TL22=2210., HP2=2250., ADL=2290.)
ROUND = ("TL11", "TL12", "TL21", "TL22", "ADL")
JOINT_CENTRES = CENTRES | dict(DP=2332.)
AUX = dict(HX1=1900., HX2=2045.)
BAND_CENTRES = dict(sorted((JOINT_CENTRES | AUX).items(), key=lambda p: p[1]))
DODECA = dict(inner=4., outer=7., half=9., end=12., turns=80)
REVISION = "joint-2026"


def geometry(profile, detector, objective_um=None, selected_area_um=None, *, shield=False, auxiliary=False,
             _live_basis=None):
    """Insert a liner of the same radius after the OL housing. Translate the recording train."""
    g = projector_geometry(profile, detector, objective_um=objective_um, selected_area_um=selected_area_um,
                           _live_basis=_live_basis)
    def move(z):
        return z+SHIFT if z > 1810. else z
    return replace(g, detector_z_mm=move(g.detector_z_mm),
                   _planes=tuple((name, move(z)) for name,z in g._planes)
                           + tuple((BAND_CENTRES if auxiliary else JOINT_CENTRES if shield else CENTRES).items()),
                   stops=tuple((move(a), move(b), r, name) for a,b,r,name in g.stops))


def sections(shield=False):
    """Dimensioned round-lens cross sections in emitter coordinates."""
    spec = dict(gaps={}, iron={}, packs={})
    for tag, key in zip(LENSES, ROUND, strict=True):
        mid = CENTRES[key]
        spec["gaps"][tag] = ([mid-2, mid+2], 4.)
        spec["packs"][tag] = [dict(start=mid-11, stop=mid+11, inner=10., outer=23., turns=300)]
        for side in (-1,1):
            outline = [(2,4),(2,7),(8,9),(12,9),(12,24),(15,24),(15,4)]
            spec["iron"][key+str(side)] = dict(mu_r=3000., zr_mm=[[mid+side*z,r] for z,r in outline])
        spec["iron"][key+"yoke"] = dict(mu_r=3000.,
            zr_mm=[[mid+z,r] for z,r in [(-15,24),(-15,28.5),(15,28.5),(15,24)]])
    if shield:
        mid = CENTRES["TL11"]
        shell = [(-19.5,4.),(-19.5,36.),(19.5,36.),(19.5,4.),
                 (16.5,4.),(16.5,31.),(-16.5,31.),(-16.5,4.)]
        spec["iron"]["TL11shield"] = dict(mu_r=8000., zr_mm=[[mid+z,r] for z,r in shell])
    return spec


@lru_cache(maxsize=3)
def transfer_profiles(pitch=.5, shield=False):
    spec = json.dumps(sections(shield), sort_keys=True)
    z, r, raw, info = _solve(spec, pitch, 170.)
    grid = np.arange(13)*.25
    radial = CubicSpline(r*r, raw, axis=0)(grid**2)
    return tuple(CubicSpline(z-CENTRES[k], radial[:, :, i].T) for i,k in enumerate(ROUND)), info


def extend(field, g, ol, *, coefficients=None, untrimmed=False):
    """Make room after the original housing, preserving the OL field and shifting downstream poles."""
    meta = deepcopy(field.meta)
    meta["projection_shift_mm"] = SHIFT
    h = field.z_mm[1]-field.z_mm[0]
    n = len(field.z_mm)+int(round(SHIFT/h))
    z = np.linspace(g.sample_z_mm, g.detector_z_mm, n)
    bore = np.zeros((len(z), len(field.radii_mm), len(field.names)))
    for j, key in enumerate(field.names):
        shift = 0. if j==0 else SHIFT
        lo, hi = meta["windows_mm"][key]
        use = (z >= lo+shift) & (z < hi+shift)
        sub = (field.z_mm >= lo-1.) & (field.z_mm <= hi+1.)
        bore[use,:,j] = CubicSpline(field.z_mm[sub],field.bz_t_per_a_r[sub,:,j])(z[use]-shift)
        meta["windows_mm"][key] = [lo+shift,hi+shift]
        meta["peak_z_mm"][key] += shift
        if j:
            for pack in meta["packs_mm"][key]:
                pack["start"] += SHIFT
                pack["stop"] += SHIFT
    base = replace(field, z_mm=z, bz_t_per_a_r=bore, bz_t_per_a=bore[:,0,:].copy(), meta=meta)
    meta["basis_sha256"] = hashlib.sha256(base.bz_t_per_a).hexdigest()
    meta["radial_basis_sha256"] = hashlib.sha256(bore).hexdigest()
    if untrimmed:
        if coefficients is not None:
            raise ValueError('Cannot add prescribed harmonics to the physical cartridge')
        return base
    return apply_trim(base, ol, coefficients=coefficients)


def blank(profile, g, ol, step_mm=.05, pitch_mm=.5, *, coefficients=None, untrimmed=False):
    raw = projector_field(profile, g.detector_z_mm-SHIFT, step_mm=step_mm, pitch_mm=pitch_mm)
    return extend(raw,g,ol,coefficients=coefficients,untrimmed=untrimmed)


def local_profiles(z, pitch=.5, shield=False):
    profiles, _ = transfer_profiles(pitch, shield)
    for key, profile in zip(ROUND, profiles, strict=True):
        offset = z-CENTRES[key]
        use = np.flatnonzero(abs(offset) < 19.)
        weight = betainc(6,6,np.clip((19.-abs(offset[use]))/3., 0., 1.))
        yield use, profile(offset[use])*weight[:, None]


def with_transfer(base, ol, drives, pitch=.5, shield=False, *, joint=None):
    """Fold fixed round transfer fields into the fixed OL column for conjugacy fitting only."""
    meta = deepcopy(base.meta)
    bore = base.bz_t_per_a_r.copy()
    if joint is None:
        curves = local_profiles(base.z_mm,pitch,shield)
        info = transfer_profiles(pitch,shield)[1]
    else:
        from .image_bore import round_profiles
        fields, info = joint
        curves = round_profiles(base.z_mm,fields)
    for key, (use,tube) in zip(ROUND,curves,strict=True):
        bore[use, :13, 0] += (drives[key]/ol)*tube
        bore[use, 13:, 0] += (drives[key]/ol)*tube[:, -1:]
    axis = bore[:,0,:].copy()
    meta.update(transfer_fem=deepcopy(info), round_transfer_A=drives,
                basis_sha256=hashlib.sha256(axis).hexdigest(),
                radial_basis_sha256=hashlib.sha256(bore).hexdigest(),
                scope="Fixed OL plus post-field trim and five fixed round FEM transfer excitations. "
                      "Separate downstream projector drives. Three-dimensional hexapoles enter the particle integrator.")
    return replace(base, meta=meta, bz_t_per_a=axis, bz_t_per_a_r=bore)


@lru_cache(maxsize=1)
def dp_profile():
    """On-axis m=6 coefficient for a finite radial impressed field in vacuum.

    Hs has a sin(6 theta) distribution across the radial winding depth.
    Its curl closes through the two linearly tapered axial ends. Integrate
    the radial derivative of the cylindrical Green function over the pack.
    """
    from scipy.special import kvp
    from temsim.magnetic_materials import MU0
    d = DODECA
    z = np.arange(-4000,4000)*.025
    window = np.clip((d["end"]-abs(z))/(d["end"]-d["half"]),0.,1.)
    x, w = np.polynomial.legendre.leggauss(32)
    r = d["inner"] + (x+1.)*.5*(d["outer"]-d["inner"])
    k = 2*np.pi*np.fft.rfftfreq(len(z), .025)
    q = k[1:,None]*r
    gain = np.empty(len(k))
    gain[0] = -.5*r**-6 @ (w*.5)
    gain[1:] = ((k[1:,None]/2)**6/720.*q*kvp(6,q)) @ (w*.5)
    g = -6.e3*MU0*d["turns"]*np.fft.irfft(np.fft.rfft(window)*gain)
    return z,g


def hex_samples(nodes, physical):
    if "joint_sha256" in physical:
        from .image_bore import multipoles
        return multipoles(nodes, physical)
    from .image_hex_fem import hex_profile
    z, g = hex_profile(physical.get("mesh_scale",1.))
    window = betainc(6, 6, np.clip((20.-abs(z))/2.,0.,1.))
    spline = CubicSpline(z,g*window)
    result = np.zeros((len(nodes),7))
    if "DP" in physical["z_mm"]:
        raise ValueError("A dodecapole requires joint FEM data")
    for i,key in enumerate(("HP1","HP2"),1):
        offset = nodes-physical["z_mm"][key]
        active = abs(offset)<20.
        phase = 3*physical["rotation_rad"][key]
        result[active,:3] = i,np.cos(phase),np.sin(phase)
        for k in range(4):
            result[active,3+k] = spline(offset[active],k)*physical["currents_a"][key]
    return result


def assemble(profile, g, ol, entry, step_mm=.05, pitch_mm=.5, *, live_basis=None):
    """Build the installed linear insert from windings, never from a saved field or impulse."""
    from temsim.paths import project_root

    currents = entry["insert_A"]
    phase = entry["hp2_rad"]
    shield = "dp_rad" in entry
    centres = JOINT_CENTRES if shield else CENTRES
    rotations = dict(HP1=0., HP2=phase)
    if shield:
        rotations["DP"] = entry["dp_rad"]
    cartridge = 'cartridge_A' in entry
    if cartridge and ('trim_rad' not in entry or 'post_axis_T' in entry):
        raise ValueError('A wound OL requires the shared mesh without a prescribed trim')
    auxiliary = "trim_rad" in entry
    if auxiliary:
        if not shield or set(entry["trim_rad"]) != set(AUX) or (entry["mode"] != "imaging" and not cartridge):
            raise ValueError("Unexpected imaging trim winding")
        centres = BAND_CENTRES
        rotations.update(entry["trim_rad"])
    powered = entry["mode"] == "imaging" or entry.get("fixed_image_insert", False)
    if "zoom_band" in entry:
        if not (powered and cartridge and auxiliary and type(entry["multipoles_enabled"]) is bool):
            raise ValueError("Invalid zoom corrector configuration")
        powered = entry["multipoles_enabled"]
    manual = "winding_currents_a" in entry and cartridge
    if (set(currents) != set(centres) or not np.isfinite([*rotations.values(), *currents.values()]).all()
            or (not manual and any((currents[k] != 0.) != powered for k in rotations))):
        raise ValueError("Invalid image corrector winding configuration")
    path = project_root()/"configs/physics/image_hex.json"
    spec = dict(z_mm=centres.copy(), currents_a=currents.copy(), rotation_rad=rotations,
                hex_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                round_sha256=hashlib.sha256(json.dumps(sections(shield), sort_keys=True).encode()).hexdigest(),
                scope="Linear FEM. Two finite 3D m=3 fields with longitudinal fringes. "
                      "Five round transfer lenses. Independent open-core solves.")
    if manual:
        from .image_drives import read
        spec["winding_currents_a"] = entry["winding_currents_a"].copy()
        read(spec)
    joint = None
    preview_packet = bore_path = None
    if cartridge and pitch_mm == .5:
        from . import projector_session
        bore_path = projector_session.preview_bore_file(profile, g, step_mm, spec)
        if live_basis is not None:
            preview_packet = projector_session.read_preview_bore(
                bore_path, profile, _verified=live_basis.pop("geometry_inputs", None))
    if shield:
        from .image_bore import basis, SCALE
        if cartridge:
            from . import image_cartridge as mc
            fields,info,local = preview_packet[1] if preview_packet is not None else mc.basis(phase)
            joint = fields,info
            spec.update(cartridge_A=entry['cartridge_A'], local_sha256=info['local_sha256'])
        else:
            joint = basis(phase,entry.get("joint_scale", SCALE),auxiliary)
        spec.update(revision=REVISION, dodecapole=DODECA.copy(), joint_sha256=joint[1]["bore_sha256"],
                    joint_scale=joint[1]["scale"],
                    scope="Joint 3D FEM of shielded TL11, two clocked hexapoles, air-core dodecapole, "
                          "other transfer stages and passive OL iron. Local m=0,3,6 hard-edge transport.")
        if auxiliary:
            spec.update(auxiliary_hexapoles=DODECA.copy())
            spec["scope"] += " Two air-core order-three trims with normal and skew windings."
    coefficients = entry.get("post_axis_T")
    if coefficients is not None:
        if not auxiliary or entry["mode"] != "imaging":
            raise ValueError("Chromatic trim requires the complete imaging insert")
        spec["post_axis_T"] = list(coefficients)
    if preview_packet is not None:
        fixed = preview_packet[0]
    else:
        fixed = blank(profile, g, ol, step_mm, pitch_mm, coefficients=coefficients, untrimmed=cartridge)
        if bore_path is not None and live_basis is None:
            projector_session.write_preview_bore(bore_path, fixed, info)
    if cartridge:
        if live_basis is not None:
            live_basis.update(fields=fields, local=local, bare=fixed.bz_t_per_a_r[:, :, 0].copy())
        fixed = mc.apply(fixed, ol, entry['cartridge_A'], local, _live_basis=live_basis)
        spec['scope'] = 'Joint 3D solution with both main OL packs, the wound cartridge, TL11 shield and full image relay.'
    field = with_transfer(fixed, ol, {k: currents[k] for k in ROUND}, pitch_mm, shield, joint=joint)
    if cartridge:
        field.meta['scope'] = spec['scope']
    field.meta["image_insert"] = spec
    return field, spec
