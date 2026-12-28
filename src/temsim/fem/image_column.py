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


def geometry(profile, detector, objective_um=None, selected_area_um=None):
    """Insert a liner of the same radius after the OL housing. Translate the recording train."""
    g = projector_geometry(profile, detector, objective_um=objective_um, selected_area_um=selected_area_um)
    def move(z):
        return z+SHIFT if z > 1810. else z
    return replace(g, detector_z_mm=move(g.detector_z_mm),
                   _planes=tuple((name, move(z)) for name,z in g._planes)+tuple(CENTRES.items()),
                   stops=tuple((move(a), move(b), r, name) for a,b,r,name in g.stops))


def sections():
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
    return spec


@lru_cache(maxsize=3)
def transfer_profiles(pitch=.5):
    spec = json.dumps(sections(), sort_keys=True)
    z, r, raw, info = _solve(spec, pitch, 170.)
    grid = np.arange(13)*.25
    radial = CubicSpline(r*r, raw, axis=0)(grid**2)
    return tuple(CubicSpline(z-CENTRES[k], radial[:, :, i].T) for i,k in enumerate(ROUND)), info


def extend(field, g, ol):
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
    return apply_trim(base, ol)


def blank(profile, g, ol, step_mm=.05, pitch_mm=.5):
    raw = projector_field(profile, g.detector_z_mm-SHIFT, step_mm=step_mm, pitch_mm=pitch_mm)
    return extend(raw,g,ol)


def local_profiles(z, pitch=.5):
    profiles, _ = transfer_profiles(pitch)
    for key, profile in zip(ROUND, profiles, strict=True):
        offset = z-CENTRES[key]
        use = np.flatnonzero(abs(offset) < 19.)
        weight = betainc(6,6,np.clip((19.-abs(offset[use]))/3., 0., 1.))
        yield use, profile(offset[use])*weight[:, None]


def with_transfer(base, ol, drives, pitch=.5):
    """Fold fixed round transfer fields into the fixed OL column for conjugacy fitting only."""
    meta = deepcopy(base.meta)
    bore = base.bz_t_per_a_r.copy()
    for key, (use,tube) in zip(ROUND,local_profiles(base.z_mm,pitch),strict=True):
        bore[use, :13, 0] += (drives[key]/ol)*tube
        bore[use, 13:, 0] += (drives[key]/ol)*tube[:, -1:]
    axis = bore[:,0,:].copy()
    meta.update(transfer_fem=transfer_profiles(pitch)[1], round_transfer_A=drives,
                basis_sha256=hashlib.sha256(axis).hexdigest(),
                radial_basis_sha256=hashlib.sha256(bore).hexdigest(),
                scope="Fixed OL plus post-field trim and five fixed round FEM transfer excitations. "
                      "Separate downstream projector drives. Three-dimensional hexapoles enter the particle integrator.")
    return replace(base, meta=meta, bz_t_per_a=axis, bz_t_per_a_r=bore)


def hex_samples(nodes, physical):
    from .image_hex_fem import hex_profile
    z, g = hex_profile(physical.get("mesh_scale",1.))
    window = betainc(6, 6, np.clip((20.-abs(z))/2.,0.,1.))
    spline = CubicSpline(z,g*window)
    result = np.zeros((len(nodes),7))
    for i,key in enumerate(("HP1","HP2"),1):
        offset = nodes-physical["z_mm"][key]
        active = abs(offset)<20.
        phase = 3*physical["rotation_rad"][key]
        result[active,:3] = i,np.cos(phase),np.sin(phase)
        for k in range(4):
            result[active,3+k] = spline(offset[active],k)*physical["currents_a"][key]
    return result


def assemble(profile, g, ol, entry, step_mm=.05, pitch_mm=.5):
    """Build the installed linear insert from windings, never from a saved field or impulse."""
    from temsim.paths import project_root

    currents = entry["insert_A"]
    phase = entry["hp2_rad"]
    if (set(currents) != set(CENTRES) or not np.isfinite([phase, *currents.values()]).all()
            or any((currents[k] == 0.) != (entry["mode"] == "diffraction") for k in ("HP1","HP2"))):
        raise ValueError("Invalid image corrector winding configuration")
    path = project_root()/"configs/physics/image_hex.json"
    spec = dict(z_mm=CENTRES.copy(), currents_a=currents.copy(), rotation_rad=dict(HP1=0., HP2=phase),
                hex_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                round_sha256=hashlib.sha256(json.dumps(sections(), sort_keys=True).encode()).hexdigest(),
                scope="Linear FEM. Two finite 3D m=3 fields with longitudinal fringes. "
                      "Five round transfer lenses. Independent open-core solves.")
    fixed = blank(profile, g, ol, step_mm, pitch_mm)
    field = with_transfer(fixed, ol, {k: currents[k] for k in ROUND}, pitch_mm)
    field.meta["image_insert"] = spec
    return field, spec
