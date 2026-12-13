"""Check half-turn parity upstream of column export on independent corrector FEM grids."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import time

import psutil
import numpy as np


def log(*args):
    print(time.ctime(), *args, flush=True)


def prepare(base, controls):
    from temsim.fem.optical_controls import windings
    import common
    profile = common.read(base)
    from temsim.fem.profiles import input_file, validate_fem_fields
    validate_fem_fields(profile)
    data = common.read(input_file(profile, 'geometry_recipe'))
    excitation = common.read(input_file(profile, 'excitation'))
    currents = data['current_A']
    assert currents == excitation['static_currents_A']
    for name, amp in controls.items():
        for key in windings(currents, name):
            currents[key] = float(amp)
    # Include the complete magnetic assembly from ADL through TL12.
    # Only the two independent winding source supports need lift elements.
    recipe = data['recipe']
    use = []
    for body in recipe['solids']:
        sh = body['shape']
        if sh['kind'] == 'transform':
            use.append(body)
        else:
            assert sh['kind'] == 'revolve'
            z = np.array(sh['section_zr_mm'])[:, 0]
            if z.min() >= 600 and z.max() <= 940:
                use.append(body)
    if len(use) != 60 or len(recipe['solids']) != 110:
        raise ValueError('Check magnetic geometry for the reduced corrector')
    recipe['solids'] = use
    data['geometry_sha256'] = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    for k in currents:
        if k not in ('probe_hp1_hexapole','probe_tl22_lens'):
            currents[k] = 0.
    excitation['static_currents_A'] = currents
    common.write('magnetic-input.json', data)
    common.write('excitation.json', excitation)
    log('corrector materials', len(use), 'inputs', [(k,v) for k,v in currents.items() if v])


def corrector_space(mesh):
    """Keep the full installed mesh. Raise only the corrector region to P2."""
    import ngsolve as ng
    space = ng.H1(mesh, order=1, dirichlet='exterior', order_policy=ng.ORDER_POLICY.VARIABLE)
    pts = np.array([v.point for v in mesh.vertices]) * 1000.
    r = np.hypot(pts[:, 0], pts[:, 1])
    selected = ((r <= 110.) & (pts[:, 2] >= 595.) & (pts[:, 2] <= 945.)).tolist()
    n = 0
    for edge in mesh.edges:
        i, j = edge.vertices
        if selected[i.nr] or selected[j.nr]:
            space.SetOrder(ng.NodeId(ng.EDGE, edge.nr), 2)
            n += 1
    space.UpdateDofTables()
    space.FinalizeUpdate()
    if n == 0 or space.ndof != mesh.nv+n:
        raise ValueError('Check the hierarchical edge space')
    return space


def solve(base, target, level, currents, order, installed=False, scale=None, local_p2=False):
    import common
    import mesh as mesher
    import magnetic
    from temsim.fem.profiles import input_file
    from temsim.fem.optical_controls import windings
    from temsim.physics.hard_edge_lens import window_mask,windowed_field
    import bore
    profile = common.read(base)
    full = common.read(input_file(profile,'geometry_recipe'))
    receipt = common.read(input_file(profile,'table_receipt'))
    config = receipt['hard_edge_lens']
    windows = {w['source']:w for w in config['windows']}
    for name,amp in currents.items():
        for key in windings(full['current_A'], name):
            full['current_A'][key]=float(amp)
    symmetry = bore.round_lens_symmetry(full['recipe'],full['current_A'],common.DEFAULTS['bore'])
    common.DEFAULTS['magnetic'].update(fine_start_local_mm=590.,fine_end_local_mm=955.)
    if installed:
        if level != 2 or scale is not None:
            raise ValueError('Installed mesh requires level 2 at native resolution')
        for label, local in [('mesh', 'mesh2.vol.gz'), ('mesh_recipe','mesh2.json'),
                             ('geometry_recipe','magnetic-input.json'), ('excitation','excitation.json')]:
            path = input_file(profile,label)
            if path.name != local:
                raise ValueError(f'Unexpected installed asset: {path.name}')
            shutil.copyfile(path, target/local)
    else:
        if scale is not None:
            if level != 2 or not .40 <= scale <= 1.:
                raise ValueError('Scale is for the second grid only')
            common.DEFAULTS['magnetic']['fine_size_factor'] = scale
        prepare(base,currents)
        mesher.generate(level)
    log('starting solve', level, order)
    mesh,space,_,_,_,mu,_,_,meta=magnetic.setup(level,1 if local_p2 else order)
    if local_p2:
        if not installed or order != 2:
            raise ValueError('Local P2 requires the installed mesh and order 2')
        space = corrector_space(mesh)
    recipe, drives=common.inputs()
    results={}
    residuals={}
    log('mesh',mesh.nv,mesh.ne,space.ndof)
    selected = {'probe_hp1_hexapole','probe_tl22_lens'}
    for key,u,_ in magnetic.linear_winding_solutions(mesh,space,mu,meta,recipe,drives,order,
                                                   selected=selected,residuals=residuals):
        log('source',key,'linear residual',residuals[key])
        # The installed grid's lift magnitudes are fixed. Scale the complete
        # linear potential and the winding lift by the same current ratio.
        amp = full['current_A'][key]
        u.vec.FV().NumPy()[:] *= amp/drives[key]
        d = {k:(amp if k==key else 0.) for k in drives}
        hp=key=='probe_hp1_hexapole'
        center = 1.300 if hp else 1.166
        mode=2 if hp else 3
        wall_radius=.0028800001*19/20
        lo,hi=center-.070,center+.070
        z,r,a,b=bore.cylinder(mesh,u,lo,hi,wall_radius,.00025,20,32,(recipe,d))
        theta=np.arange(128)*2*np.pi/128
        wall=bore.potential(mesh,u,wall_radius*np.cos(theta),wall_radius*np.sin(theta),z[:,None],(recipe,d))
        filtered=symmetry(z,a,b)
        mask=window_mask(z,[windows[key]],config['shield_planes_from_tip_mm'],config['edge_smoothing_mm'])
        first,last,cut=windowed_field(filtered,z,r,a,mask)
        edge=np.zeros_like(b)
        edge[first:last]=cut
        # A half turn acts on both the argument and the Cartesian field vector.
        s=-1 if hp else 1
        good=.5*(b+s*np.roll(b,len(a)//2,axis=2)*[-1.,-1.,1.])
        null=symmetry(z,a,good)
        null[first:last]=windowed_field(null,z,r,a,mask)[2]
        null[:first]=0.
        null[last:]=0.
        def strength(values):
            v=values[:,1]
            x,y,zv=v.transpose(2,0,1)
            components=np.stack((x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a),zv),axis=-1)
            coef=(components*np.exp(-1j*mode*a)[None,:,None]).mean(axis=1)
            return np.sqrt(2*np.sum(abs(coef)**2,axis=1))*1.e6
        amplitudes={k:strength(v) for k,v in [('raw',b),('filtered',filtered),('window',edge),('null',null)]}
        sel=(amplitudes['window']>1.e-10)
        loc=np.argmax(amplitudes['window'])
        coef={str(n):np.fft.rfft(wall[:,::128//n],axis=1)[:,mode]*2/n for n in (32,64,128)}
        wall_err=np.max(abs(coef['128'][sel]-coef['32'][sel]))
        item=dict(harmonic=mode,z_peak_mm=float(z[loc]*1e3),radius_um=float(r[1]*1e6),
                  wall_peak_A={k:float(np.max(abs(v[sel]))) for k,v in coef.items()},
                  wall_alias_A=float(wall_err),
                  at_peak_uT={k:float(v[loc]) for k,v in amplitudes.items()},
                  zero_check_uT=float(np.max(amplitudes['null'])),residual=residuals[key])
        log('measurement',key,item)
        np.savez_compressed(target/(key+'.npz'),z_mm=z*1e3,wall_A=wall,**amplitudes)
        results[key]=item
    if set(results) != selected:
        raise ValueError('Incomplete winding experiment')
    common.write('audit.json',dict(level=level,order=order,installed=installed,scale=scale,local_p2=local_p2,
                                   nodes=mesh.nv,elements=mesh.ne,ndof=space.ndof,
                                   peak_bytes=getattr(psutil.Process().memory_info(), 'peak_wset', None),
                                   results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('currents',type=Path)
    p.add_argument('level',type=int,choices=(1,2))
    p.add_argument('--order',type=int,choices=(1,2),default=2)
    p.add_argument('--installed',action='store_true')
    p.add_argument('--local-p2',action='store_true')
    p.add_argument('--scale',type=float)
    args=p.parse_args()
    if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    os.environ['TEMSIM_NANOPROBE_FEM_OUTPUT']=str(dest)
    import common
    from temsim.fem.profiles import default_fem_profile
    solve(default_fem_profile(),dest,args.level,common.read(args.currents),args.order,
          installed=args.installed,scale=args.scale,local_p2=args.local_p2)
