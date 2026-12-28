"""Plot axial fields and magnetic circuit sections from a projector_bh_study directory."""
from pathlib import Path
import argparse
import json

from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np


def plot(source):
    report = json.loads((source / "study.json").read_text(encoding="utf8"))
    destination = source / "projector_bh.png"
    if destination.exists():
        raise FileExistsError(destination)
    with np.load(source / "field_maps.npz") as archive:
        data = dict(archive)
    ink, muted = "#152d44", "#4c6578"
    fig = Figure(figsize=(13, 10.3), facecolor="white")
    fig.text(.078,.944,"Projector fields under nonlinear excitation", fontsize=22, color=ink, weight="bold")
    fig.text(.079,.906,"300 kV    /    DL, IL, P1 and P2    /    Fixed incident objective    /    "
             f"{report['pitch_mm']:.3g} mm nominal mesh",
             fontsize=11.5, color=muted)
    ax = fig.add_axes([.083,.666,.85,.19])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d7e3ed",lw=.65)
    for key, name, color, style in [
        ("linear_T","Linear, installed 400,000×","#798494","--"),
        ("installed_same_current_axis_T","B–H, unchanged currents (out of focus)","#c45324","-"),
        ("compact_axis_T","B–H, compact trial at 400,000×","#006a8b","-")]:
        ax.plot(data["z_mm"],data[key],color=color,ls=style,label=name,lw=2)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    ax.set(xlim=(1745,2460),ylim=(-.07,1.78),ylabel="Axial Bz  (T)",xticks=[1750,1850,1950,2050,2150,2250,2350,2450])
    for name,z in report["compact"]["field"]["peak_z_mm"].items():
        if name == "OL":
            continue
        k = np.abs(data["z_mm"]-z) <= 15.
        ax.text(z,max(data["linear_T"][k].max(),data["compact_axis_T"][k].max())+.083,
                name,ha="center",weight="bold",color=ink)
    ax.tick_params(axis="both",length=0,pad=6,labelcolor=muted)
    ax.spines[["right","top"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#a5b4c3")
    ax.set_xlabel("Axial position from the emitter  (mm)",color=muted)
    for j, key in enumerate(("installed_same_current","compact")):
        row = report[key]
        ax = fig.add_axes([.083,.36-.254*j,.85,.196])
        title = "Installed poles at the original linear currents" if j==0 else "Compact poles after recalibration"
        peak = row["field"]["materials"]["armco_pure_iron"]["peak_T"]
        ax.set_title(title,loc="left",pad=10,weight="bold",color=ink)
        ax.set_title(f"Peak in iron   {peak:.3f} T",loc="right",pad=10,color=muted,fontsize=11)
        zz,rr = data[key+"_z_mm"],data[key+"_r_mm"]
        use = (zz>=2130)&(zz<=2650)
        keep = rr<110.
        z,r = zz[use],rr[keep]
        b = data[key+"_magnitude_T"][keep][:,use]
        psi = data[key+"_psi"][keep][:,use]
        img=ax.pcolormesh(z,r,b,cmap="magma",norm=LogNorm(.003,2.8),shading="gouraud")
        ax.contour(z,r,psi,levels=psi.max()*np.r_[.006,.02,.06,.12,.23,.38,.54,.70,.84,.95],
                   colors="white",linewidths=.62,alpha=.8)
        for value in row["iron"].values():
            coords = np.array(value["zr_mm"])+[row["origin_mm"],0.]
            ax.add_patch(Polygon(coords,closed=True,fc="none",ec="#60f1e6",lw=1.))
        for label in ("P1","P2"):
            pack, = row["packs"][label]
            x = pack["start"]+row["origin_mm"]
            width = pack["stop"]-pack["start"]
            ax.add_patch(Rectangle((x,pack["inner"]),width,pack["outer"]-pack["inner"],
                                   fc="none",ec="#ffda7a",ls="--",lw=1.35))
            amps = row["field"]["current_A"][label]
            ax.text(x+.5*width,94,f"{label}    {amps:.2f} A",ha="center",va="center",fontsize=10.5,color="white")
        ax.set(xlim=(2155,2600),ylim=(0,103),ylabel="Radius  (mm)",yticks=[0,25,50,75,100])
        ax.tick_params(axis="both",length=0,pad=5,labelcolor=muted)
        if j==1:
            ax.set_xlabel("Axial position from the emitter  (mm)",color=muted)
    cb = fig.colorbar(img,cax=fig.add_axes([.083,.028,.40,.012]),orientation="horizontal",
                      extend="min",ticks=[.003,.01,.03,.1,.3,1,2.8])
    cb.outline.set_visible(False)
    cb.minorticks_off()
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}"))
    fig.text(.51,.026,"|B| in T    /    White flux contours    /    Cyan iron    /    Dashed windings",
             color=muted,fontsize=10.)
    fig.savefig(destination,dpi=160,bbox_inches="tight",pad_inches=.23)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    plot(parser.parse_args().directory)
