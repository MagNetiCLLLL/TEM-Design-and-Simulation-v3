"""Simulate a Si [110] TEM exposure at the square camera, preserving individual pixel counts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector_options import add_projector_options, plot_suffix, projector_options
from temsim.fem.resources import limit_worker
from temsim.fem.tem_camera import INSERT_REVISION, digest, exposure, load_camera

INK = "#102237"
NOTE = "#3c566c"
ACCENT = "#007969"


def reflections(frame, meta, radial):
    """Compare CIF vectors and the centre of mass in fixed disks on the native frame."""
    from scipy.interpolate import CubicSpline
    si, pr = meta["specimen"], meta["projection"]
    step = pr["geometry"]["pitch_um"]*.001
    model = CubicSpline(radial["u_rad"],radial["x_mm"]+1j*radial["y_mm"])
    radius = .45/meta["transfer"]["reciprocal_pixel_nm_inv"]
    centre = len(frame)/2
    records = []
    for h,k,l in ((1,-1,1),(2,-2,0),(0,0,4)):
        q = complex(l,(h-k)/np.sqrt(2))/si["lattice_nm"]
        u = abs(q)*si["wavelength_nm"]
        passed = u <= radial["u_rad"][-1]
        item = dict(hkl=[h,k,l],spacing_nm=1./abs(q),angle_mrad=1000*u,
                    transmitted=bool(passed),roi_radius_px=radius)
        records.append(item)
        if not passed:
            continue
        projected = complex(model(u))*q/abs(q)/step
        x,y = projected.real, projected.imag
        col, row = int(centre+x), int(centre+y)
        size = int(np.ceil(radius))+1
        r0,c0 = max(0,row-size),max(0,col-size)
        region = frame[r0:row+size+1,c0:col+size+1]
        yy,xx = np.indices(region.shape)
        offsets = (xx+c0+.5-centre)+1j*(yy+r0+.5-centre)
        mask = abs(offsets-projected)<=radius
        total = int(region[mask].sum())
        item.update(predicted_px=[x,y],electrons=total)
        if total:
            observed = complex(np.average(offsets[mask],weights=region[mask]))
            item.update(centroid_px=[observed.real,observed.imag], error_px=abs(observed-projected))
    return records


def _window(meta, frame=None):
    if meta.get("tem_b"):
        # Centre on the physical camera axis. Include even a single far hit.
        if frame is None:
            return meta["projection"]["geometry"]["pixels"]//2
        mid = len(frame)//2
        rows, cols = np.nonzero(frame)
        if not rows.size:
            return mid
        reach = max(mid-rows.min(), mid-cols.min(), rows.max()+1-mid, cols.max()+1-mid)
        return min(mid, max(8, int(np.ceil(1.16*reach))))
    if meta.get("convergent"):
        if meta["mode"]=="imaging":
            if meta["projection"].get("fine_sensor"):
                return 96
            return int(np.ceil(.50*meta["transfer"]["image_width_nm"]/meta["transfer"]["object_pixel_nm"]))
        return int(np.ceil(1.15*meta["transfer"]["pupil_mrad"]*.001/
                           (meta["transfer"]["reciprocal_pixel_nm_inv"]*meta["specimen"]["wavelength_nm"])))
    if meta["mode"]=="imaging":
        return max(8,int(np.ceil(1.16*meta["specimen"]["illumination_radius_nm"]/
                                meta["transfer"]["object_pixel_nm"])))
    return 380


def _panel(ax, frame, meta, half, *, scale=True, labels=False, linear_range=None):
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib import patheffects
    from matplotlib.patches import Circle
    imaging = meta["mode"]=="imaging"
    mid = len(frame)//2
    half = min(half,mid)
    square = frame[mid-half:mid+half,mid-half:mid+half]
    high = max(2,int(frame.max()))
    extent = [-half,half,-half,half]
    if linear_range is not None:
        pixels = ax.imshow(square, extent=extent, origin="lower", interpolation="nearest",
                           cmap="gray", norm=Normalize(*linear_range, clip=True))
    elif imaging and not meta.get("convergent"):
        pixels = ax.imshow(square, extent=extent, origin="lower", interpolation="nearest",
                           cmap="gray",norm=Normalize(0,high))
    else:
        pixels = ax.imshow(np.ma.masked_less(square,1),extent=extent,origin="lower",
                           interpolation="nearest",cmap="inferno",norm=LogNorm(1,high))
    ax.set_facecolor("#000000")
    ax.set_xticks([])
    ax.set_yticks([])
    for edge in ax.spines.values():
        edge.set_visible(False)
    outline = [patheffects.withStroke(linewidth=2.2,foreground="#061424")]
    if meta.get("tem_b") and not frame.any():
        ax.text(.5,.5,"No camera hits",ha="center",va="center",transform=ax.transAxes,color="white")
        return pixels
    if scale:
        step = meta["transfer"]["object_pixel_nm" if imaging else "reciprocal_pixel_nm_inv"]
        units = "nm" if imaging else "nm⁻¹"
        length = max(v*10.**i for i in range(-4,5) for v in (1,2,5) if v*10.**i <= .55*half*step)
        x,y = -.88*half,-.86*half
        ax.plot([x,x+length/step],[y,y],color="white",lw=2.3,solid_capstyle="butt",path_effects=outline)
        ax.text(x,y+.07*half,f"{length:g} {units}",color="white",fontsize=10,path_effects=outline)
    if labels and not meta.get("convergent"):
        names = ("1 −1 1","2 −2 0","0 0 4")
        anchors = ((.06,.74),(.06,.27),(.78,.87))
        if meta.get("tem_b"):
            iy,ix = np.nonzero(square)
            hits = (ix+.5-half)+1j*(iy+.5-half)
        for row,name,anchor in zip(meta["reflections"],names,anchors,strict=True):
            if not row.get("electrons"):
                continue
            x,y = row["predicted_px"]
            radius = row["roi_radius_px"]
            if meta.get("tem_b") and not np.any(abs(hits-complex(x,y)) <= radius):
                continue
            ax.add_patch(Circle((x,y),radius,fill=False,lw=.95,color="#86eee5"))
            if meta.get("tem_b"):
                ax.annotate(f"({name})",(x,y),xytext=anchor,textcoords="axes fraction",
                            color="#bef5ec",fontsize=10,path_effects=outline,
                            arrowprops=dict(arrowstyle="-",color="#86eee5",lw=.65,shrinkB=5))
                continue
            ax.annotate(f"({name})",(x+radius,y),xytext=(6,2),textcoords="offset points",
                        color="#bef5ec",fontsize=10,va="center",path_effects=outline)
    return pixels


def _optics_label(meta):
    """Keep the distributed module distinct from the equivalent reference."""
    branch = meta["projection"]["calibration"].get("branch")
    if branch == "normal-b-projection-v3":
        revision = meta["projection"]["calibration"]["image_corrector"].get("revision")
        if meta["projection"].get("fine_sensor"):
            return "   ·   2.5 µm sensor pitch"
        if revision == INSERT_REVISION:
            return "   ·   Joint correction" if meta["mode"] == "imaging" else "   ·   Joint relay"
        label = "Distributed hexapoles" if meta["mode"] == "imaging" else "Hexapoles off"
        return "   ·   "+label
    if branch == "normal-b-projection-v2":
        return "   ·   Equivalent model" if meta["mode"] == "imaging" else "   ·   Reference relay"
    return plot_suffix(meta["projection"])


def _heading(fig,meta):
    imaging = meta["mode"]=="imaging"
    name = "TEM image" if imaging else "Electron diffraction"
    if meta.get("convergent"):
        name = "Image plane · convergent probe" if imaging else "Convergent beam diffraction"
    elif meta.get("tem_b"):
        name += " · B Microprobe"
    scale = f"{meta['target']:,.0f}×" if imaging else f"{meta['target']:g} mm camera length"
    fig.text(.04,.919,f"Si [110]   /   {name}",size=18,color=INK,weight="bold")
    fig.text(.96,.922,f"{meta['counts']['detected']:,} camera hits",ha="right",
             size=15,color=ACCENT,weight="bold")
    voltage = meta["specimen"]["energy_eV"]/1000
    model = _optics_label(meta)
    if meta.get("convergent") or meta.get("tem_b"):
        model += (f"   ·   OL aperture Ø {meta['objective_um']:g} µm" if meta["objective_um"]
                  else "   ·   OL aperture out")
    elif not model:
        model = " in the illuminated area"
    fig.text(.04,.858,f"{voltage:g} kV     ·     {scale}     ·     {meta['thickness_nm']:.3f} nm Si"
             f"     ·     {meta['exposure_ms']/1000:g} s     ·     {meta['current_pa']:.4g} pA{model}",
             size=11,color=NOTE)


def _disc_window(frame):
    """Display range in electrons for native pixels inside the direct disk."""
    mid = len(frame)//2
    core = frame[mid-32:mid+32,mid-32:mid+32]
    low, high = np.percentile(core, [.05, 99.95])
    return int(low), max(int(low)+1, int(np.ceil(high)))


def plot_frame(path,frame,meta):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11.1,6.),facecolor="white")
    _heading(fig,meta)
    half = _window(meta,frame)
    ax = fig.add_axes([.034,.095,.388,.718])
    pixels = _panel(ax,frame,meta,half,labels=meta["mode"]=="diffraction")
    cb = fig.colorbar(pixels,cax=fig.add_axes([.437,.115,.012,.68]))
    cb.set_label("Electrons per pixel",color=NOTE,fontsize=10)
    cb.ax.tick_params(labelsize=9,colors=NOTE)
    cb.outline.set_visible(False)
    fig.text(.036,.045,f"Central {2*half} × {2*half} camera pixels",color=NOTE,fontsize=10)
    if meta.get("convergent"):
        imaging = meta["mode"]=="imaging"
        detail = 16 if imaging else 64
        ax = fig.add_axes([.56,.095,.388,.718])
        linear_range = None
        if imaging and meta["projection"].get("fine_sensor"):
            linear_range = (0, int(frame.max()))
            scale = f"25 pm / px   ·   Linear 0–{linear_range[1]:,} e⁻ / px"
        elif imaging:
            scale = f"{1000*meta['transfer']['object_pixel_nm']:.1f} pm / pixel   ·   Log counts"
        else:
            # A log display flattens the overlapping disks. Show the unfiltered
            # central pixels again with an explicitly labelled linear window.
            linear_range = _disc_window(frame)
            step = meta["transfer"]["reciprocal_pixel_nm_inv"]
            scale = f"{step:.3f} nm⁻¹ / px   ·   Linear {linear_range[0]}–{linear_range[1]} e⁻ / px"
        _panel(ax,frame,meta,detail,linear_range=linear_range)
        fig.text(.56,.045,f"Central {2*detail} × {2*detail}   ·   {scale}", color=NOTE,fontsize=10)
    elif meta["mode"]=="imaging":
        detail = max(4,int(.46*half))
        ax = fig.add_axes([.56,.095,.388,.718])
        _panel(ax,frame,meta,detail)
        fig.text(.56,.045,f"Centre detail   ·   {1000*meta['transfer']['object_pixel_nm']:.2f} pm / pixel"
                 f"   ·   {meta['underfocus_nm']:g} nm underfocus",color=NOTE,fontsize=10)
    else:
        x = .57
        fig.text(x,.75,"Si reflections",fontsize=15,weight="bold",color=INK)
        for pos,label in ((x,"Plane"),(.72,"Spacing"),(.875,"Electrons")):
            fig.text(pos,.665,label,color=NOTE,fontsize=11)
        for i,(row,name) in enumerate(zip(meta["reflections"],("(1 −1 1)","(2 −2 0)","(0 0 4)"),strict=True)):
            y = .574-i*.103
            fig.text(x,y,name,color=INK,fontsize=12,weight="bold")
            fig.text(.72,y,f"{row['spacing_nm']:.4f} nm",color=INK,fontsize=11)
            fig.text(.951,y,f"{row['electrons']:,}" if row["transmitted"] else "Blocked",
                     ha="right",color=ACCENT,fontsize=12,weight="bold")
        fig.text(x,.236,"Each circle integrates one reflection within\n"
                 "0.45 nm⁻¹ of its projected position.",color=NOTE,fontsize=10,linespacing=1.45)
        fig.text(x,.091,"Logarithmic display   ·   Direct beam retained\n"
                 "The TIFF stores the original integer counts.",color=NOTE,fontsize=10,linespacing=1.45)
    fig.savefig(path,dpi=165)


def plot_pair(path, frames):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12,6.9),facecolor="white")
    for left,(frame,meta) in zip((.042,.528),frames,strict=True):
        imaging = meta["mode"]=="imaging"
        label = (f"TEM imaging    /    {meta['target']:,.0f}×" if imaging else
                 f"Diffraction    /    {meta['target']:g} mm")
        fig.text(left,.924,label,fontsize=16,color=INK,weight="bold")
        ax = fig.add_axes([left,.121,.431,.7496])
        if not imaging and meta.get("convergent"):
            low, high = _disc_window(frame)
            _panel(ax,frame,meta,64,linear_range=(low,high))
            display = f"Central 128 × 128   ·   Linear {low}–{high} e⁻ / px"
        elif imaging and meta["projection"].get("fine_sensor"):
            _panel(ax,frame,meta,32)
            display = "Central 64 × 64   ·   25 pm / px   ·   Log counts"
        else:
            _panel(ax,frame,meta,_window(meta,frame),labels=not imaging)
            display = "Linear counts" if imaging and not meta.get("convergent") else "Log counts"
            if imaging and meta.get("tem_b"):
                display += f"   ·   {meta['transfer']['object_pixel_nm']:.3g} nm / px"
        fig.text(left,.066,f"{meta['counts']['detected']:,} hits   ·   "+display,fontsize=11,color=NOTE)
    title = "Si [110]   ·   Normal B convergent probe" if frames[0][1].get("convergent") else "Si [110]"
    if frames[0][1].get("tem_b"):
        title += "   ·   B Microprobe   ·   Parallel TEM"
    if frames[0][1]["projection"]["calibration"].get("branch") == "normal-b-projection-v3":
        revision = frames[0][1]["projection"]["calibration"]["image_corrector"].get("revision")
        title += ("   ·   Joint correction" if revision == INSERT_REVISION
                  else "   ·   Distributed hexapoles in imaging only")
    else:
        title += _optics_label(frames[0][1])
    fig.suptitle(title,y=.995,fontsize=12,color=ACCENT)
    fig.savefig(path,dpi=180)


def save_camera(directory, image, events, probability, radial, meta):
    """Write exact values in TIFF and the underlying integer records in NPZ."""
    if meta["mode"]=="diffraction" and not meta.get("convergent"):
        meta["reflections"] = reflections(image,meta,radial)
    np.savez_compressed(directory/"camera.npz",detected=image,probability=probability,**events)
    np.savez_compressed(directory/"transfer.npz",**radial)
    raw = image.astype(np.uint32) if image.max() <= np.iinfo(np.uint32).max else image.astype(np.uint64)
    tifffile.imwrite(directory/"camera.tif",raw,photometric="minisblack",compression="deflate",
                     metadata={"axes":"YX","unit":"electron","mode":meta["mode"],"row_zero":"negative y"})
    plot_frame(directory/"camera.png",image,meta)
    meta["files"] = {name:digest(directory/name) for name in
                     ("camera.npz","camera.tif","camera.png","transfer.npz")}
    (directory/"camera.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--mode",choices=["imaging","diffraction","both"],default="both")
    parser.add_argument("--profile",type=Path,default=default_fem_profile())
    parser.add_argument("--illumination",type=Path,help="Verified Microprobe or Normal B illumination directory")
    parser.add_argument("--exposure-ms",type=float,help="1 ms with Normal B or 10000 ms with Microprobe")
    parser.add_argument("--seed",type=int,default=4721)
    parser.add_argument("--cells",type=int,help="Si periods along [110], default 2 for Normal B or 16 for Microprobe")
    branch = parser.add_mutually_exclusive_group()
    branch.add_argument("--baseline",action="store_true",help="Use the original paraxial branch search")
    branch.add_argument("--previous",action="store_true",help="Use the four-image uncorrected Normal B projector")
    branch.add_argument("--equivalent",action="store_true",help="Replay the earlier equivalent multipole model")
    branch.add_argument("--original-insert",action="store_true",
                        help="Replay the original distributed image corrector and its transfer lens drives")
    branch.add_argument('--prior-chromatic', action='store_true', help='Use the prescribed harmonic objective')
    branch.add_argument("--prior-band", action="store_true", help="Use the earlier field-optimised B relay")
    branch.add_argument("--prior-joint", action="store_true",
                        help="Use the earlier shielded corrector and its original drives")
    parser.add_argument("--pitch-um", type=float, choices=(2.5, 28.),
                        help="Imaging sensor pitch in micrometres. Diffraction retains 28 um.")
    parser.add_argument("--target",type=float,help="Imaging magnification or camera length in mm")
    add_projector_options(parser)
    parser.add_argument("--underfocus-nm",type=float,help="Image underfocus, positive toward Scherzer focus")
    parser.add_argument("--objective-um",type=float,help="Clear diameter of the physical objective aperture")
    args = parser.parse_args(argv)
    optics = projector_options(parser, args)
    if args.mode=="both" and any(x is not None for x in (args.target,args.underfocus_nm,args.objective_um)):
        parser.error("Use a single mode for mode-specific controls")
    if args.mode == "diffraction" and args.pitch_um == 2.5:
        parser.error("The diffraction camera requires the 28 um sensor to retain its field of view")
    if args.output.exists():
        parser.error("Choose a new exposure directory")
    limit_worker()
    profile = load_profile(args.profile)
    validate_active_fem_profile(profile)
    frames = []
    modes = ("imaging","diffraction") if args.mode=="both" else (args.mode,)
    for mode in modes:
        directory = args.output/mode if len(modes)>1 else args.output
        directory.mkdir(parents=True,exist_ok=False)
        save_camera(directory,*exposure(profile,mode,target=args.target,illumination=args.illumination,
                    cells=args.cells,seed=args.seed,exposure_ms=args.exposure_ms,
                    objective_um=args.objective_um,underfocus_nm=args.underfocus_nm,
                    baseline=args.baseline,previous=args.previous,equivalent=args.equivalent,
                    original_insert=args.original_insert, prior_joint=args.prior_joint, prior_band=args.prior_band, prior_chromatic=args.prior_chromatic,
                    pitch_um=args.pitch_um if mode=="imaging" else None, **optics))
        frame,meta = load_camera(directory,profile,repeat_draw=True)
        print(mode,meta["audit"],flush=True)
        if not meta.get("convergent"):
            from temsim.fem.tem_evidence import camera_evidence, evidence_summary
            evidence = camera_evidence(frame, meta, directory=directory)
            (directory/"measurement.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n",
                                                       encoding="utf-8")
            print(evidence_summary(evidence), flush=True)
        frames.append((frame,meta))
    if len(frames)==2:
        if frames[0][1]["exit_wave_sha256"]!=frames[1][1]["exit_wave_sha256"]:
            raise ValueError("The two exposures disagree on the exit wave")
        plot_pair(args.output/"tem_camera_modes.png",frames)


if __name__=="__main__":
    main()
