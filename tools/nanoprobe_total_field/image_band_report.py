"""Summarise the simultaneous magnetic solution and the measured image-band audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

from temsim.fem.image_column import BAND_CENTRES
from temsim.paths import project_root
if __package__:
    from .image_band_fit import initial, load_basis
else:
    from image_band_fit import initial, load_basis


def read(path):
    return json.loads(path.read_bytes())


def driven(basis, entry):
    """Combine all 13 windings before measuring the specimen-side incremental field."""
    fields,meta = basis
    x,y = initial(entry)
    current = np.r_[x[:4],y[0],x[4:]]
    names = fields["names"].tolist()
    leak = current*np.array(meta["direct_specimen_Bz_T_per_A"])*1.e9
    z = fields["z_mm"]
    curves = dict(z_mm=z, Bz_T=fields["bz_T_A"]@current, G3_T_mm2=fields["g3_T_mm2_A"]@current,
                  G6_T_mm5=fields["g6_T_mm5_A"]@current)
    strengths = {}
    for i,tag in enumerate(names[5:],5):
        coeff = fields["g6_T_mm5_A" if tag.startswith("DP") else "g3_T_mm2_A"]
        strengths[tag] = float(abs(trapezoid(coeff[:,i],z)))
    return dict(model=meta, drives_A=dict(zip(names,current,strict=True)),
                specimen_Bz_nT=float(leak.sum()),by_load_nT=dict(zip(names,leak,strict=True)),
                abs_integral_per_ampere_T_mm_power_2_minus_m=strengths),curves


def style(axes):
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(alpha=.2)


def magnetic(output,bases,entry,mesh,config):
    data = dict(schema="image-band-fields-v1",projection_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                scope="Increment from the insert with passive objective steel. "
                      "Sample field from the unwindowed potential over a 1 mm interval. "
                      "Bore traces sampled at 0.1 mm before transport windows.")
    samples = {}
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(11.6,6.4),layout="constrained")
    fig.suptitle("Projection insert   /   Simultaneous 3D magnetic solution",fontsize=16)
    keys = ("Bz_T","G3_T_mm2","G6_T_mm5")
    ys = ("Bz  (mT)","|G3|  (mT/mm²)","|G6|  (mT/mm⁵)")
    for key,basis,setting in (("nominal",bases[0],entry),("refined",bases[1],entry),
                              ("refit",bases[1],mesh["refit"]["setting"])):
        data[key],curves = driven(basis,setting)
        samples.update({key+"_"+k:a[::4] for k,a in curves.items()})
        print(key,"specimen Bz (nT)",data[key]["specimen_Bz_nT"])
        if key=="refined":
            continue
        for j,(ax,name,ylabel) in enumerate(zip(axes,keys,ys,strict=True)):
            signal = curves[name]
            ax.plot(curves["z_mm"],1000.*(abs(signal) if j else signal),
                    "-" if key=="nominal" else "--",lw=1.7,
                    color="#0b617e" if key=="nominal" else "#ca5726",
                    label="Nominal" if key=="nominal" else "Refined with retuned drives")
            ax.set_ylabel(ylabel)
    for tag,position in BAND_CENTRES.items():
        ax = axes[2 if tag=="DP" else int(tag.startswith("H"))]
        ax.axvline(position,color="#53656b",alpha=.25)
        ax.text(position,.98,tag,ha="center",va="top",transform=ax.get_xaxis_transform(),fontsize=9)
    for ax in axes:
        bottom,top = ax.get_ylim()
        ax.set_ylim(bottom,top+.22*(top-bottom))
    axes[0].set_xlim(min(BAND_CENTRES.values())-42.,max(BAND_CENTRES.values())+42.)
    axes[2].legend(frameon=False,loc="upper left")
    axes[2].set_xlabel("Distance from emitting tip  (mm)")
    style(axes)
    fig.savefig(output/"joint.png",dpi=160)
    plt.close(fig)
    np.savez_compressed(output/"joint.npz",**samples)
    (output/"joint.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def performance(output,audit):
    fig,axes = plt.subplots(2,2,figsize=(11.5,7.3),layout="constrained")
    fig.suptitle("Normal B   /   Object-referred RMS displacement",fontsize=16)
    a,b,c,d = axes.flat
    for i,(key,color,label) in enumerate((("prior","#775480","Previous settings"),
                                         ("focus","#cc6220","Focus only"),("band","#00778a","New relay"))):
        record = audit[key]
        fmt = ("-","--","-")[i]
        a.plot(np.array(record["energy_eV"])-300000.,record["rms_by_energy_pm"],fmt,
               lw=2,color=color,label=label)
        b.plot(record["sweep_mrad"],record["sweep_pm"],fmt+"o",ms=3,lw=1.9,color=color)
        field = record["field_nm"]
        c.plot([float(k) for k in field][1:],[v["rms_pm"] for v in field.values()][1:],fmt+"o",
               ms=4,color=color)
        measures = [record["rms_128_pm"],record["field_12"]["total_pm"],record["field_12"]["additional_pm"]]
        bars = d.bar(np.arange(3)+(i-1)*.27,measures,.255,color=color)
        d.bar_label(bars,fmt="%.1f",fontsize=9,padding=2)
    a.axvline(audit["mean_eV"]-300000.,lw=1,color="0.45",ls=":")
    a.legend(frameon=False,fontsize=9)
    a.set(title="30 mrad   /   128 energy groups",xlabel="Kinetic energy above 300 keV  (eV)")
    b.set(title="On axis   /   12 energy groups",xlabel="Semiangle  (mrad)")
    c.set(title="Additional error at each reference energy, 30 mrad",xlabel="Field radius  (nm)",
          xscale="log",yscale="log")
    d.set(title="Current-weighted comparison, 30 mrad",ylim=(0.,d.get_ylim()[1]*1.09))
    d.set_xticks([0,1,2],["Axis\n128 groups","1.536 nm total\n12 groups","1.536 nm extra\n12 groups"])
    for ax in axes.flat:
        ax.set_ylabel("RMS  (pm)")
    style(axes.flat)
    fig.savefig(output/"correction.png",dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path,help="Directory with correction.json and mesh-fit.json")
    args = parser.parse_args()
    config = project_root()/"configs/physics/normal_projector_band.json"
    entry = next(v for v in read(config)["branches"] if v["mode"]=="imaging")
    bases = [load_basis(args.fields/(key+".npz"),entry["hp2_rad"],auxiliary=True)
             for key in ("nominal","refined")]
    mesh = read(args.output/"mesh-fit.json")
    audit = read(args.output/"correction.json")
    if (mesh["fields"] != [meta["bore_sha256"] for _,meta in bases]
            or mesh["landings_sha256"] != audit["incident_landings_sha256"]
            or audit["band"]["calibration"]["image_corrector"]["joint_sha256"] != mesh["fields"][0]):
        raise ValueError("Mismatched field or illumination records")
    for name in ("joint.json","joint.npz","joint.png","correction.png"):
        if (args.output/name).exists():
            raise FileExistsError(args.output/name)
    magnetic(args.output,bases,entry,mesh,config)
    performance(args.output,audit)


if __name__ == "__main__":
    main()
