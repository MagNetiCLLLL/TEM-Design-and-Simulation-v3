"""Render paired optical checks and the numerical compensation field."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from temsim.fem import post_objective as trim

CASES = [("prior","Previous operating point","#805281"),
         ("shape_only","OL trim only","#cd641e"),
         ("new","Joint retune","#006974")]


def read(path):
    return json.loads(path.read_bytes())


def style(axes):
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.21)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)


def performance(data,checks,output):
    fig,axes = plt.subplots(2,2,figsize=(11.4,7.7))
    fig.subplots_adjust(left=.084,right=.976,top=.825,bottom=.108,hspace=.57,wspace=.29)
    a,b,c,d = axes.flat
    energy = np.array(data["energy_eV"])-300000.
    positions = np.arange(3)
    compared = []
    for i,(key,label,colour) in enumerate(CASES):
        row = data[key]
        ls = ("-",":","--")[i]
        a.plot(energy,row["energy_rms_pm"],label=label,color=colour,ls=ls,lw=2.)
        b.plot(row["angles_mrad"],row["angle_rms_pm"],color=colour,lw=2.,ls=ls,marker="o",ms=3)
        values = [row["axis_pm"],row["1.536"]["total_pm"],row["1.536"]["additional_pm"]]
        bars = c.bar(positions+.27*(i-1),values,.245,color=colour)
        c.bar_label(bars,fmt="%.1f",fontsize=8,padding=2)
        compared.append(max(values))
    a.axvline(data["mean_eV"]-300000.,color=".5",lw=1.)
    a.set(xlabel="Energy above 300 keV (eV)",ylabel="Object RMS (pm)")
    b.set(xlabel="Semiangle (mrad)",ylabel="Object RMS (pm)")
    c.set_xticks(positions,["On axis","1.536 nm total","1.536 nm extra"])
    c.set(ylabel="Object RMS (pm)",ylim=(0.,1.18*max(compared)))
    for i,key in enumerate(("prior","new")):
        terms = checks[key]["contributions_pm_per_eV"]
        values = [abs(terms["OL"]),abs(sum(terms.values())-terms["OL"]),abs(sum(terms.values()))]
        bars = d.bar(positions+.33*(i-.5),values,.31,color=CASES[2*i][2])
        d.bar_label(bars,fmt="%.1f",fontsize=9,padding=2)
    d.set_xticks(positions,["Objective","Relay + projectors","Whole column"])
    d.set(ylabel="Magnitude (pm/eV)",ylim=(0.,d.get_ylim()[1]*1.09))
    for ax,title in zip(axes.flat,("30 mrad across the incident spectrum","128-group on-axis angle sweep",
                                   "30 mrad at the centre and off axis","Paraxial sensitivity scaled to 30 mrad"),
                        strict=True):
        ax.set_title(title,loc="left",pad=10,weight="bold",fontsize=11)
    style(axes)
    fig.text(.02,.947,"Normal B    /    Energy and field dependence",fontsize=17,weight="bold",color="#143049")
    fig.legend(*a.get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.014,.932),frameon=False,ncol=3)
    fig.text(.02,.017,"One current setting per curve. The off-axis increment uses matched rays at the same energy and angle.",
             fontsize=9,color="#485764")
    fig.savefig(output,dpi=155,facecolor="white")
    plt.close(fig)


def field(data,checks,output):
    fig,axes = plt.subplots(2,2,figsize=(11.6,7.6),layout="constrained")
    a,b,c,d = axes.flat
    fig.suptitle("Post-specimen objective    /    Fixed excitation",fontsize=16,weight="bold",color="#143049")
    for key,label,colour in (CASES[0],CASES[2]):
        obj = data[key]["post_objective"]
        z = np.array(obj["z_mm"])-obj["z_mm"][0]
        a.plot(z,obj["after_t"],label=label,color=colour,lw=2)
        b.plot(z,np.array(obj["after_t"])-obj["before_t"],color=colour,lw=2)
    for ax in (a,b):
        ax.set_xlabel("Distance after specimen (mm)")
        ax.axhline(0.,color=".45",lw=.8)
        ax.set_xlim(0.,trim.LENGTH_MM)
        for x in (0.,trim.LENGTH_MM-trim.TRANSITION_MM):
            ax.axvspan(x,x+trim.TRANSITION_MM,color="#6d8499",alpha=.10)
    a.set_ylabel("Total axial field (T)")
    b.set_ylabel("Axial trim field (T)")
    a.legend(frameon=False,fontsize=9)
    z = np.linspace(0.,trim.LENGTH_MM,601)
    r = np.linspace(-trim.RADIUS_MM,trim.RADIUS_MM,301)
    bz = trim.modes(z,abs(r))@np.asarray(obj["axis_coefficients_T"])
    limit = np.max(abs(bz))
    image = c.imshow(bz.T,extent=[0.,trim.LENGTH_MM,r[0],r[-1]],aspect="auto",origin="lower",cmap="RdBu_r",
                     vmin=-limit,vmax=limit)
    c.contour(z,r,bz.T,levels=[-1.,0.,1.],linewidths=.55,colors="0.25")
    c.set(xlabel="Distance after specimen (mm)",ylabel="Signed radius (mm)")
    fig.colorbar(image,ax=c,shrink=.81,label="Trim Bz (T)")
    source = checks["separate_OL_mode_check"]
    nr = [v["radial_elements"] for v in source]
    for k,col,label in (("sampled_peak_error_T","#006974","Sampled bore"),("axis_peak_error_T","#cd641e","Axis")):
        d.loglog(nr,[1.e6*v[k] for v in source],"o-",lw=1.7,label=label,color=col)
    d.set_xticks(nr,[str(n) for n in nr])
    d.minorticks_off()
    d.set(xlabel="Radial elements (4× as many along z)",ylabel="Peak field error (µT)")
    d.legend(frameon=False)
    for ax,title in zip(axes.flat,("Field on axis","Compensation relative to the base OL",
                                   "New trim inside the bore","Separate finite-element check"),
                        strict=True):
        ax.set_title(title,loc="left",pad=9,weight="bold",fontsize=11)
    style(axes)
    fig.savefig(output,dpi=155,facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    folder = parser.parse_args().directory
    study = read(folder/"correction.json")
    checks = read(folder/"convergence.json")
    magnet = read(folder/"joint.json")
    if (study["incident_landings_sha256"]!=checks["landings_sha256"]
            or study["new"]["calibration"]["image_corrector"]["joint_sha256"]!=checks["fields"][0]
            or checks["fields"]!=[magnet[k]["model"]["bore_sha256"] for k in ("nominal","refined")]):
        raise ValueError("Beam or magnetic solve mismatch")
    for fn in ("correction.png","objective.png"):
        if (folder/fn).exists():
            raise FileExistsError(folder/fn)
    performance(study,checks,folder/"correction.png")
    field(study,checks,folder/"objective.png")


if __name__=="__main__":
    main()
