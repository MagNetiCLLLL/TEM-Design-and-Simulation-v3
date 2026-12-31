"""Joint 3D FE bore reconstruction and hard-edge transfer in the Normal B insert."""
from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import betainc

from .image_column import BAND_CENTRES, ROUND, AUX
from .image_joint import NAMES, TRIMS, solve_joint

SCALE = .65
PADDING = 800.


def field_digest(fields):
    h = hashlib.sha256()
    for key in ("z_mm","bz_T_A","g3_T_mm2_A","g6_T_mm5_A"):
        h.update(fields[key])
    return h.hexdigest()


@lru_cache(maxsize=2)
def basis(angle, scale=SCALE, auxiliary=False):
    fields, meta = solve_joint(angle, scale, PADDING, shield=True, dense_fringe=True, auxiliary=auxiliary)
    for key in fields:
        fields[key].setflags(write=False)
    return fields, dict(meta, bore_sha256=field_digest(fields))


def round_profiles(z, fields):
    """Continue the m=0 field off axis through r^6 via the Laplace series.

    The 2.5 mm reference cylinder is in vacuum. Use the near-axis expansion
    in the working beam and hold its edge beyond the reference cylinder.
    Compute derivatives before applying the existing round field windows.
    """
    axis = fields["z_mm"]
    rings = np.minimum(np.arange(13)*.25, 2.5)
    for j,key in enumerate(ROUND):
        mid = BAND_CENTRES[key]
        select = abs(axis-mid)<30.
        q = axis[select]-mid
        g = fields["bz_T_A"][select,j]
        # Extend with a smooth taper to suppress periodic end discontinuities.
        g = g*betainc(9,9,np.clip((29.-abs(q))/7.,0.,1.))
        k = np.fft.rfftfreq(len(q),.025)*2.*np.pi
        w = (k[:,None]*rings/2.)**2
        cont = 1.+w*(1.+w*(.25+w/36.))
        bz = np.fft.irfft(np.fft.rfft(g)[:,None]*cont,n=len(g),axis=0)
        use = np.flatnonzero(abs(z-mid)<19.)
        distance = z[use]-mid
        edge = betainc(6,6,np.clip((19.-abs(distance))/3.,0.,1.))
        yield use, CubicSpline(q,bz)(distance)*edge[:,None]


def components(nodes, fields):
    """Complex field and three derivatives for each local multipole basis."""
    z = fields["z_mm"]
    names = tuple(fields["names"])
    if names not in (NAMES, NAMES+TRIMS):
        raise ValueError("Unexpected bore coefficient layout")
    for tag in names[len(ROUND):]:
        hp = tag.startswith("H")
        mid = BAND_CENTRES[tag.removesuffix("skew")]
        col = fields["g3_T_mm2_A" if hp else "g6_T_mm5_A"][:,names.index(tag)]
        near = abs(z-mid)<21.
        q = z[near]-mid
        edge = betainc(6,6,np.clip((20.-abs(q))/2.,0.,1.))
        curve = CubicSpline(q,col[near]*edge)
        i = np.flatnonzero(abs(nodes-mid)<20.)
        yield i,np.column_stack([curve(nodes[i]-mid,k) for k in range(4)])


def multipoles(nodes, spec, fields=None):
    """Both angular quadratures, including variation through the fringes."""
    if fields is None:
        if 'cartridge_A' in spec:
            from .image_cartridge import basis as mounted
            fields, info, _ = mounted(spec['rotation_rad']['HP2'])
            if spec['local_sha256'] != info['local_sha256']:
                raise ValueError('Mismatched cartridge and insert solutions')
        else:
            fields, _ = basis(spec["rotation_rad"]["HP2"],spec["joint_scale"],"auxiliary_hexapoles" in spec)
    if spec["joint_sha256"] != field_digest(fields):
        raise ValueError("The round and multipole fields require the same joint solve")
    currents = spec["currents_a"]
    if "auxiliary_hexapoles" in spec:
        from .image_drives import POLAR, PAIRED, read
        winding = read(spec)
        drives = [winding[key] for key in POLAR+PAIRED]
    else:
        dp = currents["DP"]*np.exp(6j*spec["rotation_rad"]["DP"])
        drives = [currents["HP1"],currents["HP2"],dp.real,dp.imag]
    result = np.zeros((len(nodes),11))
    for j, ((idx,row),current) in enumerate(zip(components(nodes, fields), drives, strict=True)):
        result[idx,0] = (1,2,3,3,4,4,5,5)[j]
        result[idx,1] = 1.
        result[idx,3:7] += row.real*current
        result[idx,7:] += row.imag*current
    return result
