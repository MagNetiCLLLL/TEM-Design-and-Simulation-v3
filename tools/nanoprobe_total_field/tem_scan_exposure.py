"""Record a multi-position Si [110] TEM scan with 128 independently counted energy components."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from temsim.fem import tem_scan_calibration as calibration, tem_scan_transfer as transfer
from temsim.fem.normal_camera import _waves, source_nodes
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.si110 import _scan_source
from temsim.fem.tem_camera import camera_axes, digest
from temsim.fem.tem_exit import silicon_110_unit
from temsim.fem.tem_field_camera import fine_image
from temsim.fem.tem_scan import (BINS, GRID, Counter, illumination_statistics, population,
                                 save_scan, shifts, verify_scan)
from temsim.fem.tem_transfer import _diffraction_pixels
from temsim.paths import BUNDLED_SI_CIF


N = 640
PITCH = .005
WIDTH = 2400
SPEC = dict(cutoff_mrad=131.,illumination_radius_nm=N*PITCH/2.)
FILENAMES = dict(imaging="camimg.npz",diffraction="camdiff.npz")


def sampling_check(pupil,potential,node,wave,spec,projection,tables,img,diff):
    """Against direct abTEM propagation and the independent single-frame CPU transfer."""
    from temsim.fem.tem_field_camera import fine_map
    exact,cutoff = next(_waves(pupil,spec["energy_eV"],PITCH,[node],potential,spec["cells"]))
    wave_error = float(abs(exact-wave).max())
    mapping = fine_map(tables["imaging"],projection["imaging"]["calibration"],spec,0.,WIDTH,{})
    side = len(img)
    reference = fine_image(exact,mapping,side)[0]
    sample = projection["diffraction"]["geometry"]
    bore = min(s["radius_mm"] for s in sample["stops"] if s["end_mm"]==sample["detector_z_mm"])
    du = spec["wavelength_nm"]/(PITCH*WIDTH)
    diffraction,_ = _diffraction_pixels(exact,tables["diffraction"],du,WIDTH,
                                       sample["pitch_um"]*.001,len(diff),5,bore)
    err = dict(max_exit_amplitude=wave_error,image_l1=float(np.abs(reference-img).sum()),
               diffraction_l1=float(np.abs(diffraction-diff).sum()))
    if max(err.values())>1.e-7:
        raise ValueError(f"CPU single-frame check failed {err}")
    wider = fine_map(tables["imaging"],projection["imaging"]["calibration"],spec,0.,2*WIDTH,{})
    extended = fine_image(exact,wider,side*2)[0]
    c = side//2
    crop = extended[c:c+side,c:c+side]
    err.update(cutoff_mrad=cutoff,doubled_l1_inside=float(abs(crop-reference).sum()),
               doubled_probability_outside=float(extended.sum()-crop.sum()),
               scope="First source node of the central energy, stationary sample. "
                     "The wider window includes angular sampling and wrap-around differences.")
    return err


def simulate_mode(xp,ndi,spec,pupil,info,nodes,fractions,stage,potential,tables,projection,*,check=False):
    """Sum coherent propagation probabilities over source states at one kinetic energy."""
    spec = dict(spec,energy_eV=info["energy_eV"],wavelength_nm=info["wavelength_nm"])
    tr,fresnel,cutoff = transfer.propagators(potential,spec,spec["energy_eV"],xp)
    if cutoff<SPEC["cutoff_mrad"] or tables["diffraction"]["u_rad"][-1]*1000.>.9*cutoff:
        raise ValueError("Wave grid lacks angular margin")
    imap,detail = transfer.imaging_map(xp,tables["imaging"],projection["imaging"],spec,WIDTH)
    dmap = transfer.diffraction_map(xp,tables["diffraction"],projection["diffraction"],spec,WIDTH)
    spectrum,q = transfer.input_wave(xp,pupil,PITCH)
    n = len(stage)
    middle = n//2
    if np.any(stage[middle]):
        raise ValueError("The centre frame must have zero stage shift")
    images = xp.zeros((n+1,imap["cells"],imap["cells"]))
    power = xp.zeros((n+1,imap["cells"]*imap["factor"],imap["cells"]*imap["factor"]))
    diff = xp.zeros((2,dmap["side"],dmap["side"]))
    flux = xp.zeros(n+1)
    error = xp.zeros(())
    support = None
    for j,(node,fraction) in enumerate(zip(nodes,fractions,strict=True)):
        for i,s in enumerate([*stage,stage[middle]]):
            wave = transfer.translated_wave(xp,spectrum,q,node,s,tr,fresnel,vacuum=i==n)
            flux[i] += fraction*xp.sum(abs(wave)**2)
            p,delta = transfer.camera_power(xp,ndi,wave,imap)
            error = xp.maximum(error,xp.abs(delta))
            power[i] += fraction*p
            if i in (middle,n):
                diffraction = transfer.diffract(xp,ndi,wave,dmap)
                diff[int(i==n)] += fraction*diffraction
                if check and not j and i==middle:
                    support = sampling_check(pupil,potential,node,transfer.host(wave),spec,projection,
                                             tables,transfer.host(transfer.integrate(xp,p,imap)),
                                             transfer.host(diffraction))
    for j in range(n+1):
        images[j] = transfer.integrate(xp,power[j],imap)
    detail.update(cutoff_mrad=cutoff,angular_mass_error=float(error),
                  imaging_pupil_mrad=float(tables["imaging"]["u_rad"][-1]*1.e3),
                  diffraction_pupil_mrad=float(tables["diffraction"]["u_rad"][-1]*1.e3))
    if not detail["angular_mass_error"]<3.e-4:
        raise ValueError(f"Angular remapping changes the transmitted norm by {float(error)}")
    return transfer.host(images),transfer.host(diff),transfer.host(flux),detail,support


def source_check(ordinary,finer):
    """Compare incoherent quadratures at the same energy before a dose draw."""
    def describe(before,after):
        mid = len(before)//2
        sl = slice(mid-1,mid+1)
        return dict(centre_2x2_8=float(before[sl,sl].sum()),centre_2x2_32=float(after[sl,sl].sum()),
                    l1=float(abs(before-after).sum()),peak_pixel_change=float(abs(before-after).max()))
    return dict(scope="Group 65 only, centred position. Per-incident-electron probabilities. "
                      "The counted exposures all use eight nodes per group.",
                silicon=describe(ordinary[len(GRID)//2],finer[0]),vacuum=describe(ordinary[-1],finer[-1]))


def quadrature_check(group,energy,images,refined,diffraction,fine_diffraction):
    """Compare probability transport before counting, without fitting any object sites."""
    if (images.shape!=refined.shape or len(images)!=len(GRID)+1 or len(diffraction)!=2
            or diffraction.shape!=fine_diffraction.shape):
        raise ValueError("Unmatched transverse quadrature comparison")
    delta = np.sum(np.abs(images-refined),axis=(1,2))
    change = np.sum(np.abs(diffraction-fine_diffraction),axis=(1,2))

    def ratio(frames):
        # Sum the same central 200 pm square in specimen coordinates after
        # undoing the measured integer detector shifts. Retain the blank gradient.
        centre = frames.shape[1]//2
        total = np.zeros(2)
        for i,(dx,dy) in enumerate(GRID):
            y,x = centre+dy,centre+dx
            total += frames[[i,-1],y-4:y+4,x-4:x+4].sum(axis=(1,2))
        if total[1]<=0.:
            raise ValueError("Missing vacuum reference")
        return float(total[0]/total[1])

    return dict(group_index=group,energy_eV=energy,
                imaging_si_l1_mean=float(delta[:-1].mean()),imaging_si_l1_max=float(delta[:-1].max()),
                imaging_vacuum_l1=float(delta[-1]),diffraction_si_l1=float(change[0]),
                diffraction_vacuum_l1=float(change[1]),central_ratio_8=ratio(images),
                central_ratio_32=ratio(refined),
                scope="Zero-based group. Eight versus 32 source nodes on all 25 positions. "
                      "Central ratio uses a registered 8 by 8 pixel square. Probability check "
                      "before the dose draw, excluded from all images and resolution tests.")


def run(profile,illumination,fields,output,*,gpu,ms,seed,high_statistics=False,prior_chromatic=False):
    """Produce the final counter stack from a fresh trace and independently checked lens samples."""
    tic = time.perf_counter()
    xp,ndi = transfer.backend(gpu)
    report,rays = trial_trace(illumination,profile)
    sample = population(report,high_statistics=high_statistics)
    modes,_,_,_,_,total,metrics = _scan_source(
        rays,silicon_110_unit,17,BINS,N,PITCH,register_peak=True,tem_scan=True)
    summary = illumination_statistics(rays,[mode[1] for mode in modes])
    del rays
    print("Reconstructed",len(modes),"pupils",modes[0][1]["energy_eV"],modes[-1][1]["energy_eV"],flush=True)
    print("Specimen arrivals",sample["specimen_rays"],summary,flush=True)
    centre = BINS//2
    basis,projection,checks = {},{},{}
    for mode in calibration.MODES:
        basis[mode],projection[mode],checks[mode] = calibration.verify(
            profile,report,mode,fields/FILENAMES[mode],modes[centre][1]["energy_eV"],SPEC,
            prior_chromatic=prior_chromatic)
        print("Verified",mode,checks[mode],flush=True)
    active = projection["imaging"]
    stage = shifts(active["calibration"],active["geometry"]["pitch_um"])
    counter = Counter(stage,seed,ms)
    potential,spec = transfer.specimen(N,PITCH)
    channels = []
    for k,(pupil,info,residual,weights) in enumerate(modes):
        energy = info["energy_eV"]
        tables = {m:calibration.interpolate(basis[m],energy) for m in calibration.MODES}
        if k==centre:
            radial = tables["diffraction"]
        nodes,fractions = source_nodes(residual,weights,8)
        if np.max(abs(nodes))+.5+np.max(abs(stage))>=spec["illumination_radius_nm"]:
            raise ValueError("Stage or source translation reaches the specimen edge")
        images,diff,flux,detail,support = simulate_mode(
            xp,ndi,spec,pupil,info,nodes,fractions,stage,potential,tables,projection,check=k==centre)
        wide_check = high_statistics and k in (0,centre,BINS-1)
        if support or wide_check:
            extra,mass = source_nodes(residual,weights,32)
            positions = stage if wide_check else np.zeros((1,2))
            if np.max(abs(extra))+.5+np.max(abs(positions))>=spec["illumination_radius_nm"]:
                raise ValueError("Refined source translation reaches the specimen edge")
            finer,other,_,_,_ = simulate_mode(xp,ndi,spec,pupil,info,extra,mass,positions,potential,tables,projection)
            if wide_check:
                record = quadrature_check(k,energy,images,finer,diff,other)
                checks.setdefault("quadrature_by_energy",[]).append(record)
                finer = finer[[len(stage)//2,-1]]
                print("Source quadrature",record,flush=True)
        if support:
            checks["single_frame"] = support
            checks["source_quadrature"] = source_check(images,finer)
        current = info["current_uA"]*1.e6
        for frame,fraction in zip(images[:-1],flux[:-1],strict=True):
            counter.add(k,current,frame,fraction)
        # Vacuum is invariant under stage translations. Draw independent blanks.
        for _ in stage:
            counter.add(k,current,images[-1],flux[-1])
        counter.add(k,current,diff[0],flux[len(stage)//2])
        counter.add(k,current,diff[1],flux[-1])
        channels.append(dict(info,source_nodes_nm=nodes.tolist(),source_fractions=fractions.tolist(),
                             incident_fraction=info["current_uA"]/total,transfer=detail))
        print(f"Group {k+1}/{BINS}, {energy:.6f} eV, {current:.5f} pA, "
              f"TEM {images[len(stage)//2].sum():.8f}, diffraction {diff[0].sum():.8f}, "
              f"elapsed {time.perf_counter()-tic:.1f} s",flush=True)
    metadata = dict(projection=projection,channels=channels,representative_group=centre,exposure_ms=ms,
                    population=sample,energy_statistics=summary,
                    checks=checks,source_sha256=report["landings_sha256"],field_sha256=report["field_sha256"],
                    axes=camera_axes(profile),emitted=report["emitted"],specimen_rays=report["sample"],
                    specimen=dict(spec,cif_sha256=digest(BUNDLED_SI_CIF)),current_pa=total*1.e6,
                    object_pixel_nm=active["geometry"]["pitch_um"]*1000./abs(active["calibration"]["a"]),
                    registration=metrics["scan_registration"],warnings=metrics["warnings"],
                    backend=f"{xp.__name__} {xp.__version__}, double precision",
                    method="A single registered Normal B probe and physical specimen translations on a "
                           "5 by 5 grid in lab image coordinates. 128 groups of actual specimen energies, "
                           "eight current-weighted residual translations per group. Four-slice elastic Si "
                           "and equal-thickness vacuum. Angular ray coordinates interpolated between FEM "
                           "samples, never the intensity or counts. Independent integer dose per energy "
                           "and position. Diffraction at the centred position, 5 by 5 Gauss pixel quadrature. "
                           "Native 2048-square sensor, zero intensity outside the finite numerical support.",
                    scope="Ideal detector without read noise, saturation or charge sharing. Static crystal, "
                          "no phonons. Quadrature, lateral support and the reconstructed phase space are approximate.")
    save_scan(output,metadata,counter,radial)
    verify_scan(output)
    print("PASS, all camera arrivals recounted",flush=True)


def check_edges(profile,illumination,fields,output,*,high_statistics=False,prior_chromatic=False):
    """Check both extreme group centres with fresh, independent ray propagation."""
    report,rays = trial_trace(illumination,profile)
    sample = population(report,high_statistics=high_statistics)
    groups = calibration.endpoint_groups(rays,BINS)
    del rays
    basis = {mode:fields/FILENAMES[mode] for mode in calibration.MODES}
    checks = dict(schema="normal-b-si-camera-energy-edges-v1",field_sha256=report["field_sha256"],
                  source_sha256=report["landings_sha256"],basis_sha256={m:digest(p) for m,p in basis.items()},
                  groups=BINS,specimen_rays=report["sample"],emitted=report["emitted"],population=sample,
                  group_centre_range_eV=[v["energy_eV"] for v in groups],
                  pixel_tolerance=calibration.PIXEL_TOLERANCE,
                  aperture_tolerance_mrad=calibration.APERTURE_TOLERANCE_MRAD,
                  scope="Direct ray traces at the current-weighted minimum and maximum group centres. "
                        "Zero-based group index. The central check is stored in scan.json. "
                        "Errors compare angular ray maps, not image intensities.",edges=groups)
    for row in groups:
        for mode,path in basis.items():
            _,pr,row[mode] = calibration.verify(profile,report,mode,path,row["energy_eV"],SPEC,
                                                prior_chromatic=prior_chromatic)
            row[mode].update(pixel_um=pr["geometry"]["pitch_um"])
            print("Verified",mode,row[mode],flush=True)
    with output.open("x",encoding="utf8") as stream:
        stream.write(json.dumps(dict(checks,status="PASS"),allow_nan=False,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--calibrate",choices=calibration.MODES)
    action.add_argument("--check-edges",action="store_true",help="Verify the two extreme group centres and write JSON")
    parser.add_argument("--gpu",action="store_true",help="Use CuPy for wave propagation")
    parser.add_argument("--high-statistics",action="store_true",
                        help="Require more than 2,000,000 specimen arrivals")
    parser.add_argument("--prior-chromatic",action="store_true",
                        help="Use the historical isolated post-field for an explicit comparison")
    parser.add_argument("--seed",type=int,default=47210)
    parser.add_argument("--exposure-ms",type=float,default=1.)
    args = parser.parse_args()
    devices = os.getenv("CUDA_VISIBLE_DEVICES")
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    if args.calibrate:
        args.fields.mkdir(exist_ok=True,parents=True)
        calibration.build(profile,args.illumination,args.fields/FILENAMES[args.calibrate],args.calibrate,SPEC,
                          prior_chromatic=args.prior_chromatic,high_statistics=args.high_statistics)
        return
    if args.output is None or args.output.exists():
        parser.error("Specify a fresh output path")
    if args.check_edges:
        check_edges(profile,args.illumination,args.fields,args.output,high_statistics=args.high_statistics,
                    prior_chromatic=args.prior_chromatic)
        return
    if args.gpu:
        if devices is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES",None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = devices
    import abtem
    with abtem.config.set({"fft":"numpy","device":"cpu","precision":"float64","diagnostics.progress_bar":False}):
        run(profile,args.illumination,args.fields,args.output,gpu=args.gpu,ms=args.exposure_ms,seed=args.seed,
            high_statistics=args.high_statistics,prior_chromatic=args.prior_chromatic)


if __name__=="__main__":
    main()
