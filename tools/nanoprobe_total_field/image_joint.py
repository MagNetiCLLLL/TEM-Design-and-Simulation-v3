"""Common 3-D insert magnetic field, mesh convergence and TL11 leakage comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from temsim.fem.image_column import dp_profile, JOINT_CENTRES, ROUND
from temsim.fem.image_joint import NAMES, solve_joint
from temsim.fem.resources import limit_worker


CASES = dict(
    open=dict(scale=.65, padding=800., shield=False, dense_fringe=True),
    nominal=dict(scale=.65, padding=800., shield=True, dense_fringe=True),
    refined=dict(scale=.90, padding=1250., shield=True, angular_scale=1., radial_pitch=.2, dense_fringe=True),
    reference=dict(scale=.65, padding=800., shield=False, dense_fringe=True),
)


def solve_cases(destination, clock, names):
    """Each case solves on one material map with nine independent right-hand sides."""
    destination.mkdir(parents=True, exist_ok=True)
    for key in names:
        path = destination/(key+".npz")
        if path.exists():
            raise FileExistsError(path)
        settings = CASES[key]
        print(key, clock, settings, flush=True)
        basis, meta = solve_joint(clock, **settings)
        h = hashlib.sha256()
        for name in ("z_mm","bz_T_A","g3_T_mm2_A","g6_T_mm5_A"):
            h.update(basis[name])
        meta["bore_sha256"] = h.hexdigest()
        print(meta["unknowns"], meta["direct_specimen_Bz_T_per_A"], flush=True)
        np.savez_compressed(path,**basis,info=json.dumps(meta))


def drives(entry):
    """Resolve the mechanical DP angle into the two sixth-harmonic windings."""
    mapping = entry["insert_A"].copy()
    phase = 6.*entry["dp_rad"]
    amplitude = mapping["DP"]
    mapping.update(DP=amplitude*np.cos(phase), DPskew=amplitude*np.sin(phase))
    if set(mapping)!=set(NAMES) or not np.isfinite(list(mapping.values())).all():
        raise ValueError("Invalid column excitation vector")
    return np.asarray([mapping[name] for name in NAMES])


def paired(z):
    return dict(real=float(z.real), imag=float(z.imag))


def measurements(basis, info, entries, label):
    z = basis["z_mm"]
    fields = {key:basis[key] for key in ("bz_T_A","g3_T_mm2_A","g6_T_mm5_A")}
    direct = np.array(info["direct_specimen_Bz_T_per_A"])
    sample = info["sample_mm"]
    centre = fields["bz_T_A"][np.argmin(abs(z-sample))]
    report = dict(model=info, on_axis_specimen_interpolated_T_A=centre.tolist(), winding={}, driven=[])
    archive = {}
    for j,name in enumerate(NAMES):
        kind = "bz_T_A" if name in ROUND else ("g3_T_mm2_A" if name.startswith("HP") else "g6_T_mm5_A")
        y = fields[kind][:,j]
        g = trapezoid(y,z)
        row = dict(field=kind, abs_peak=float(abs(y).max()), integrated=paired(g))
        if name.startswith("HP"):
            phi = 0. if name=="HP1" else info["hp2_rad"]
            row["clock_error_rad"] = float(np.angle(g*np.exp(-3j*phi))/3.)
        if name.startswith("DP"):
            local, analytic = dp_profile()
            reference = trapezoid(analytic,local)
            row["vacuum_integrated_T_per_mm4_A"] = float(reference)
            row["relative_magnitude_change_vs_vacuum"] = float(abs(g)/reference-1.)
        report["winding"][name] = row
    for entry in entries:
        if entry["hp2_rad"] != info["hp2_rad"]:
            raise ValueError("The solution and windings must have the same clocking")
        current = drives(entry)
        values = {"mode":entry["mode"], "detector":entry["detector"], "currents_A":current.tolist(),
                  "specimen_Bz_T_by_winding":(direct*current).tolist(),
                  "specimen_Bz_T":float(direct @ current), "continued_Bz_T":float(centre @ current)}
        prefix = "_".join((label,entry["mode"],entry["detector"]))
        for key,data in fields.items():
            result = data @ current
            archive[prefix+"_"+key.replace("_A","")] = result[::4]
            values[key.replace("_A","")+"_driven_peak"] = float(np.max(abs(result)))
        report["driven"].append(values)
    return report,archive


def previous_config(config):
    return config.with_name("normal_projector_3d.json")


def report(source, destination, config):
    entries = json.loads(config.read_text("utf8"))["branches"]
    previous = previous_config(config)
    reference = json.loads(previous.read_text("utf8"))["branches"]
    for entry in reference:
        entry["insert_A"]["DP"] = 0.
        entry["dp_rad"] = 0.
    results = dict(schema="projection-joint-3d-v1",names=list(NAMES),
                   projection_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                   reference_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
                   scope="Common 3D Q1 mesh. All insert windings, both clocked pole sets and passive OL iron. "
                         "Incremental fields only. Specimen Bz from the axial potential over a 1 mm interval. "
                         "Continuous air domain. No optical windows, clipping or reweighting.")
    archive = {}
    for key in CASES:
        with np.load(source/(key+".npz"),allow_pickle=False) as basis:
            info = json.loads(str(basis["info"]))
            if list(basis["names"])!=list(NAMES) or any(info.get(k if k in ("scale","shield","angular_scale","dense_fringe")
                        else k+"_mm")!=v for k,v in CASES[key].items()):
                raise ValueError("Mismatched magnetic calculation")
            applied = reference if key=="reference" else entries
            results[key], curves = measurements(basis,info,applied,key)
            archive.update(curves)
            archive["z_mm"] = basis["z_mm"][::4]
    destination.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(destination/"driven.npz",**archive)
    (destination/"verification.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return results,archive


def draw(results,archive,target):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    ink, muted, teal, copper = "#112b43", "#55718b", "#007c78", "#c86722"
    fig = Figure(figsize=(14.4,9.), facecolor="white")
    fig.text(.059,.928,"Coupled image corrector   /   3D magnetostatic FEM", color=ink,
             fontweight="bold", fontsize=19)
    fig.text(.059,.89,"All insert windings driven together    ·    Passive objective iron    ·    No axial field windows",
             color=muted,fontsize=11)
    top = fig.add_axes([.075,.643,.88,.175])
    left = fig.add_axes([.075,.349,.411,.18])
    right = fig.add_axes([.57,.349,.385,.18])
    detail = fig.add_axes([.075,.071,.411,.16])
    bars = fig.add_axes([.57,.071,.385,.16])
    for ax,title in zip((top,left,right,detail,bars),
                      ("A   Axial field of the five transfer stages", "B   Third harmonic in imaging mode",
                       "C   Sixth harmonic in imaging mode", "D   Specimen leakage in imaging mode",
                       "E   Signed specimen contributions"),strict=True):
        ax.set_title(title,color=ink,fontsize=12,fontweight="bold",loc="left",pad=9)
        ax.tick_params(labelsize=9,colors=ink,length=3)
        ax.set_axisbelow(True)
        ax.grid(alpha=.17)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for b in ax.spines.values():
            b.set_color("#b2c3d0")
    z = archive["z_mm"]
    for mode,colour in (("imaging",ink),("diffraction",copper)):
        curve = archive["nominal_"+mode+"_camera_bz_T"]
        top.plot(z,1000.*curve,color=colour,lw=1.5,label=mode.capitalize())
    top.set_xlim(1790.,2355.)
    top.set_xticks([JOINT_CENTRES[k] for k in ROUND])
    top.set_xlabel("Distance from emitting tip  (mm)",fontsize=10)
    top.set_ylabel("Bz  (mT)")
    top.legend(loc="upper center",frameon=False,fontsize=9,ncol=2)
    for name in ROUND:
        top.text(JOINT_CENTRES[name]+5, .82, name, fontsize=9, color=muted,
                 transform=top.get_xaxis_transform())
    for ax,key,unit,scale,limits in ((left,"g3_T_mm2","G₃  (mT/mm²)",1.e3,(2060.,2280.)),
                                      (right,"g6_T_mm5","G₆  (mT/mm⁵)",1.e3,(2305.,2359.))):
        for name,colour,style in (("nominal",ink,"-"),("refined",copper,"--")):
            y = archive[name+"_imaging_camera_"+key]
            ax.plot(z,scale*abs(y),color=colour,ls=style,lw=1.7,label=name.capitalize())
        ax.set_xlim(*limits)
        ax.set_ylabel(unit)
        ax.set_xlabel("Distance from emitting tip  (mm)",fontsize=10)
        ax.legend(frameon=False,loc="upper center" if ax is left else "lower center",fontsize=9)
    sample = results["nominal"]["model"]["sample_mm"]
    pos = np.arange(6)
    for j,(name,label,colour) in enumerate((("reference","Previous","#96a6b4"),("open","No shield",copper),
                                           ("nominal","Shield",teal),("refined","Refined",ink))):
        y = archive[name+"_imaging_camera_bz_T"]
        detail.plot(z-sample,y*1.e9,color=colour,lw=1.4,label=label)
        row = next(row for row in results[name]["driven"] if row["mode"]=="imaging")
        terms = row["specimen_Bz_T_by_winding"][:5]+[row["specimen_Bz_T"]]
        bars.bar(pos+(j-1.5)*.205,np.array(terms)*1.e9,width=.205,color=colour)
    detail.set_xlim(-5.,5.)
    sub = abs(z-sample)<5.
    limits = np.concatenate([archive[name+"_imaging_camera_bz_T"][sub] for name in CASES])*1.e9
    margin = max(.5,.12*np.ptp(limits))
    detail.set_ylim(limits.min()-margin,limits.max()+3.*margin)
    detail.axvline(0.,color=muted,lw=.8,ls=":")
    detail.set_xlabel("Offset from specimen  (mm)",fontsize=10)
    detail.legend(frameon=False,loc="upper center",ncol=4,fontsize=8,handlelength=1.7,columnspacing=1.)
    bars.set_xticks(pos,[*ROUND,"Sum"])
    bars.axhline(0.,color=muted,lw=.6)
    for ax in (detail,bars):
        ax.set_ylabel("Bz  (nT)")
    fig.savefig(target,dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path,help="Scratch location for the four fresh basis solves")
    parser.add_argument("out",type=Path,help="New report directory")
    parser.add_argument("config",type=Path,help="Commissioned joint projector input")
    args = parser.parse_args()
    limit_worker()
    entries = json.loads(args.config.read_text("utf8"))["branches"]
    clock = entries[0]["hp2_rad"]
    if not all(entry["hp2_rad"]==clock for entry in entries):
        raise ValueError("All branches must use the same physical clocking")
    solve_cases(args.work, clock, ("open","nominal","refined"))
    reference = json.loads(previous_config(args.config).read_text("utf8"))["branches"]
    solve_cases(args.work, reference[0]["hp2_rad"], ("reference",))
    results, archive = report(args.work,args.out,args.config)
    draw(results,archive,args.out/"joint.png")


if __name__=="__main__":
    main()
