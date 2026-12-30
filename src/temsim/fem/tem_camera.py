"""Finite illuminated Si [110] area and auditable TEM camera exposures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem.camera_counts import audit_camera, count_camera
from temsim.fem.image_column import REVISION as INSERT_REVISION
from temsim.fem.tem_field_camera import FINE_UM, STANDARD_UM, sensor
from temsim.fem.profiles import input_file
from temsim.fem.relay import reference
from temsim.module_manifest import read_document
from temsim.paths import BUNDLED_SI_CIF, bundled_root


SCHEMA = "temsim-fem-tem-camera-v1"
TEM_B_MAGNIFICATION = 10_000
TEM_B_LENGTH_MM = 50.
# Limit the scattered pupil inside the Si exit-wave bandwidth. Neither opening
# sets the incident Microprobe convergence or changes the C2 foil.
TEM_B_IMAGE_APERTURE_UM = 30.
TEM_B_DIFFRACTION_APERTURE_UM = 100.


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def bundled_illumination():
    return bundled_root() / "docs/nanoprobe/data/tem_illumination"


def illumination_density(rays, report, *, radius_nm=100.):
    """Estimate central current density, retaining the FEM ray weights and losses.

    The illuminated Si patch is smaller than the ray spacing. Use a local
    flat-field estimate with its effective sample size, never the whole beam.
    """
    if report["illumination"]["mode"] != "micro_probe":
        raise ValueError("Use a Microprobe trial for parallel TEM illumination")
    end = np.asarray(rays["end"])
    current = np.asarray(rays["current_uA"])*1.e6
    if (end.shape != (len(current),4) or not np.isfinite(end).all() or np.any(current < 0.)
            or not np.isfinite(current).all() or not np.isfinite(radius_nm) or radius_nm <= 0.):
        raise ValueError("Invalid beam phase space")
    r = np.linalg.norm(end[:,:2],axis=1)*1.e9
    ok = r < radius_nm
    weights = current[ok]
    if not weights.sum() > 0.:
        raise ValueError("The measured beam has no central flux")
    rms = float(np.sqrt(np.average(np.sum(end[ok,2:]**2,axis=1),weights=weights))*1.e3)
    effective = float(weights.sum()**2 / np.dot(weights,weights))
    if effective < 10. or rms > .2:
        raise ValueError("The central beam is too sparsely sampled or divergent for parallel TEM")
    return dict(central_radius_nm=radius_nm, sample_pA=float(current.sum()),
                central_rays=int(ok.sum()), central_pA=float(weights.sum()), effective_rays=effective,
                rms_slope_mrad=rms, density_pA_nm2=float(weights.sum()/(np.pi*radius_nm**2)),
                method="Uniform central flux estimated from weighted FEM Microprobe arrivals. "
                       "Parallel, monochromatic wave at the nominal accelerating voltage.")


def camera_axes(profile):
    parts = read_document(input_file(profile,"recording_manifest"))["parts"]
    part = next(p for p in parts if p["key"]=="camera")
    keys = ("detector_axis_rotation_deg","detector_flip_x","detector_flip_y","detector_orientation_status")
    axes = {k:part[k] for k in keys}
    if any(axes[k] for k in keys[:3]):
        raise ValueError("This camera calculation requires the straight instrument's identity pixel axes")
    return axes


def exposure(profile, mode, *, target=None, illumination=None, cells=None, seed=4721,
             exposure_ms=None, objective_um=None, underfocus_nm=None, nonlinear=False,
             compact=False, baseline=False, previous=False, equivalent=False, original_insert=False,
             prior_joint=False, prior_band=False, prior_chromatic=False, pitch_um=None):
    """A single exposure. Electrons are counted after coherent transfer and pixel integration."""
    from temsim.fem.normal_default import matches_tem_b
    from temsim.fem.projector import solve_projector, trial_trace
    from temsim.fem.tem_angular import BRANCH, angular_table
    from temsim.fem.tem_exit import si110_exit
    from temsim.fem.tem_transfer import sample_projector, transfer_wave, wide_image_map
    imaging = mode == "imaging"
    if mode not in ("imaging","diffraction"):
        raise ValueError("Select TEM imaging or diffraction")
    if sum((previous, baseline, equivalent, original_insert, prior_joint, prior_band, prior_chromatic)) > 1:
        raise ValueError("Choose either the active projector or one historical projection")
    source = Path(illumination) if illumination else bundled_illumination()
    report, rays = trial_trace(source,profile)
    plan = report["illumination"]
    convergent = plan.get("mode") == "nano_probe" and plan.get("geometry") == "split_return"
    tem_b = matches_tem_b(report, profile)
    if plan.get("tem_b") and not tem_b:
        raise ValueError("Inconsistent B Microprobe illumination")
    if cells is None:
        cells = 2 if convergent else 16
    if exposure_ms is None:
        exposure_ms = 1. if convergent else 10000.
    if target is None:
        if tem_b:
            target = TEM_B_MAGNIFICATION if imaging else TEM_B_LENGTH_MM
        else:
            target = (100000. if imaging else 50.) if convergent else (400000. if imaging else 500.)
    if underfocus_nm is None:
        underfocus_nm = 70. if imaging and not convergent else 0.
    if objective_um is None:
        if tem_b:
            objective_um = TEM_B_IMAGE_APERTURE_UM if imaging else TEM_B_DIFFRACTION_APERTURE_UM
        else:
            objective_um = (100. if imaging else 280.) if convergent else (30. if imaging else 0.)
    if (not np.isfinite([target,underfocus_nm,objective_um,exposure_ms]).all() or target<=0
            or exposure_ms<=0 or seed<0 or objective_um<0 or (imaging and not objective_um)
            or (not imaging and underfocus_nm!=0.) or type(cells) is not int or not 1<=cells<=64):
        raise ValueError("Check the camera settings, including objective aperture and focus")
    axes = camera_axes(profile)
    if not convergent:
        density = illumination_density(rays,report)
    print(f"Calibrating TEM {mode} at the camera plane",flush=True)
    tracer, pr = solve_projector(profile,report,mode,"camera",target=target,
                                 objective_um=objective_um or None,nonlinear=nonlinear,compact=compact,
                                 baseline=baseline, previous=previous, equivalent=equivalent,
                                 original_insert=original_insert, prior_joint=prior_joint, prior_band=prior_band, prior_chromatic=prior_chromatic)
    if previous and pr["calibration"].get("branch") != "normal-b-projection-v1":
        raise ValueError("The previous Normal B projection is unavailable for these settings")
    if equivalent and pr["calibration"].get("branch") != "normal-b-projection-v2":
        raise ValueError("The equivalent Normal B projection is unavailable for these settings")
    if original_insert and (pr["calibration"].get("branch") != "normal-b-projection-v3"
                            or pr["calibration"].get("image_corrector", {}).get("revision") is not None):
        raise ValueError("The original Normal B image corrector is unavailable for these settings")
    if prior_joint and (pr["calibration"].get("image_corrector", {}).get("revision") != INSERT_REVISION
                        or pr["calibration"].get("band_optimized")):
        raise ValueError("The prior joint calibration is unavailable for these settings")
    if tem_b and pitch_um not in (None, STANDARD_UM):
        raise ValueError("The parallel B Microprobe uses the standard camera")
    sensor(tracer, pr, STANDARD_UM if (original_insert or tem_b) and pitch_um is None else pitch_um)
    if (not np.isclose(tracer.sample_bz_t,float(rays["axial_field_T"]),rtol=1.e-6,atol=1.e-9)
            or not np.isclose(report["sample_z_mm"],tracer.geometry.sample_z_mm,rtol=0,atol=1.e-7)):
        raise ValueError("Illumination and camera objective fields or specimen positions differ")
    print("Propagating the coherent Si [110] exit wave",flush=True)
    if convergent:
        from temsim.fem.normal_camera import project_normal
        prob, losses, transfer, radial, density, specimen, wave_hash = project_normal(
            tracer, pr, rays, cells, underfocus_nm, digest(BUNDLED_SI_CIF))
        current = density["sample_pA"]
    else:
        wave, specimen = si110_exit(pr["calibration"]["energy_ev"],cells=cells)
        wave_hash = hashlib.sha256(wave.tobytes()).hexdigest()
        current = density["density_pA_nm2"]*specimen["effective_area_nm2"]
        print("Tracking the angular pupil through OL, DL, IL, P1 and P2",flush=True)
        radial = sample_projector(tracer,pr,specimen)
        image_map = None
        if imaging and pr["calibration"].get("branch") == BRANCH:
            radial.update(angular_table(tracer, pr, specimen, radial))
            image_map = wide_image_map(radial, pr["calibration"], specimen, underfocus_nm)
        print("Integrating the projected wave on camera pixels",flush=True)
        prob, losses, transfer = transfer_wave(wave,specimen,pr,radial,underfocus_nm=underfocus_nm, image_map=image_map)
    del tracer
    image, events, stats = count_camera(prob,current_pa=current,exposure_ms=exposure_ms,seed=seed,**losses)
    audit = audit_camera(image,events,stats)
    meta = dict(schema=SCHEMA,reference=reference(profile),source_sha256=report["landings_sha256"],
                source="trial" if illumination else "bundled", source_density=density, axes=axes,
                mode=mode,target=target,exposure_ms=exposure_ms,seed=seed,cells=cells,
                objective_um=objective_um,underfocus_nm=underfocus_nm,current_pa=current,
                thickness_nm=specimen["thickness_nm"],specimen=specimen,projection=pr,transfer=transfer,
                exit_wave_sha256=wave_hash, baseline=baseline, previous=previous, equivalent=equivalent,
                original_insert=original_insert, prior_joint=prior_joint, prior_band=prior_band, prior_chromatic=prior_chromatic, convergent=convergent,
                tem_b=tem_b, counts=stats["counts"],stats=stats,audit=audit,
                scope="Simulated integer camera landings. Static elastic Si, coherent transfer per source state, "
                      "isoplanatic transfer, ideal pixel response with Poisson dose. No phonons, "
                      "readout, saturation, scintillator blur or measured detector calibration.")
    if pr.get("fine_sensor"):
        meta["scope"] = ("Simulated integer camera landings on an ideal 2.5 um pitch 2048-square sensor. "
                         "First-order field dependence, coherent angular transport, static elastic Si, "
                         "exact square-pixel integration and Poisson dose. No readout noise, phonons, "
                         "saturation or scintillator blur. No measured detector response.")
    return image, events, prob, radial, meta


def load_camera(directory, profile, *, repeat_draw=False):
    """Validate the active optics and independently recount every saved landing pixel."""
    import tifffile
    root = Path(directory)
    meta = json.loads((root/"camera.json").read_text(encoding="utf-8"))
    pr = meta["projection"]
    cal, geom = pr["calibration"], pr["geometry"]
    fine = pr.get("fine_sensor", False)
    tem_b = meta.get("tem_b", False)
    if tem_b:
        density = meta["source_density"]
        if (tem_b is not True or meta.get("convergent") or fine or meta.get("source") != "trial"
                or not density["effective_rays"] >= 10. or not 0. <= density["rms_slope_mrad"] <= .2
                or not np.isclose(density["density_pA_nm2"]*meta["specimen"]["effective_area_nm2"],
                                  meta["current_pa"], rtol=1.e-10, atol=0.)
                or (cal.get("branch") == "normal-b-projection-v3" and meta["mode"] == "imaging"
                    and not meta["transfer"].get("angular_model"))):
            raise ValueError("Invalid parallel B Microprobe exposure")
    if (geom.get("pitch_um") != (FINE_UM if fine else STANDARD_UM)
            or (fine and (cal.get("branch") != "normal-b-projection-v3" or meta["mode"] != "imaging"
                          or meta["target"] != 100000. or geom["pixels"] != 2048 or geom["outer_mm"] != 2.56
                          or not meta["transfer"].get("fine_sensor")))):
        raise ValueError("Camera sampling or transfer model does not match the sensor")
    if meta.get("original_insert") and cal.get("branch") != "normal-b-projection-v3":
        raise ValueError("A reference insert requires a physical Normal B corrector")
    if cal.get("branch") == "normal-b-projection-v3":
        insert = cal.get("image_corrector", {})
        currents = insert.get("currents_a", {})
        joint = insert.get("revision") == INSERT_REVISION
        multipoles = ("HP1", "HP2", "DP") if joint else ("HP1", "HP2")
        powered = meta["mode"] == "imaging"
        if tem_b and meta["mode"] == "diffraction" and cal.get("physical_objective"):
            from .diffraction_zoom import validate_diffraction
            validate_diffraction(pr)
        if "zoom" in cal:
            from .projector_zoom import readout
            if tem_b:
                from .camera_adapter import validate_adapter
                if pr.get("illumination_mode") != "micro_probe":
                    raise ValueError("Expected the TEM Microprobe imaging outlet")
                validate_adapter(pr)
            if cal["zoom"] != readout(cal, pr["validation"],
                                      illumination_mode="micro_probe" if tem_b else "nano_probe"):
                raise ValueError("Inconsistent camera magnification preset")
            powered = cal["zoom"]["multipoles_enabled"]
        for key in ("HX1", "HX2"):
            if key in currents and (not np.isfinite([currents[key], insert["z_mm"][key],
                                                     insert["rotation_rad"][key]]).all()
                                    or (meta["mode"] == "diffraction" and currents[key] != 0.)):
                raise ValueError("Inconsistent camera corrector trim")
        if (not (meta.get("convergent") or tem_b) or meta.get("previous") or meta.get("baseline")
                or insert.get("revision") not in (None, INSERT_REVISION)
                or ("original_insert" in meta and meta["original_insert"] == joint)
                or (meta.get("prior_joint") and (not joint or cal.get("band_optimized")))
                or (cal.get("band_optimized") and not joint)
                or (meta.get("prior_band") and (not cal.get("band_optimized") or cal.get("chromatic_trim")))
                or (bool(cal.get("physical_objective")) != ("cartridge_A" in insert))
                or (cal.get("physical_objective") and (meta.get("prior_chromatic") or meta.get("prior_band")
                    or cal.get("chromatic_trim") or not insert.get("local_sha256")))
                or (bool(cal.get("chromatic_trim")) != ("post_axis_T" in insert))
                or (joint and (not insert.get("dodecapole")
                               or not np.isfinite(insert.get("rotation_rad", {}).get("DP", np.nan))))
                or cal.get("cs_corrector") or insert != pr["field"].get("image_insert")
                or any(k not in currents or not np.isfinite(currents[k])
                       or (currents[k] != 0.) != powered
                       for k in multipoles)):
            raise ValueError("Camera exposure and distributed corrector settings disagree")
    aperture = next((2000*s["radius_mm"] for s in geom["stops"]
                     if s["key"]=="objective_aperture"),0.)
    if (meta["schema"]!=SCHEMA or meta["mode"] not in ("imaging","diffraction")
            or (meta.get("prior_joint") and cal.get("branch") != "normal-b-projection-v3")
            or (meta.get("equivalent") and (meta.get("baseline") or meta.get("previous")
                                           or cal.get("branch") != "normal-b-projection-v2"))
            or (meta.get("previous") and (meta.get("baseline")
                                         or cal.get("branch") != "normal-b-projection-v1"))
            or not meta["reference"]==pr["reference"]==reference(profile) or cal["mode"]!=meta["mode"]
            or meta["axes"]!=camera_axes(profile) or pr["validation"]["status"]!="PASS"
            or cal["target"]!=meta["target"] or geom["detector"]!="camera" or cal["detector"]!="camera"
            or abs(aperture-meta["objective_um"])>1.e-7 or meta["specimen"]["vacuum"]
            or meta["specimen"]["cif_sha256"]!=digest(BUNDLED_SI_CIF)
            or meta["cells"]!=meta["specimen"]["cells"] or meta["thickness_nm"]!=meta["specimen"]["thickness_nm"]
            or any(meta[k]!=meta["stats"][k] for k in ("current_pa","exposure_ms","seed","counts"))):
        raise ValueError("Camera, calibration, specimen or exposure identity mismatch")
    if meta["source"]=="bundled" and meta["source_sha256"]!=digest(bundled_illumination()/"landings.npz"):
        raise ValueError("Saved parallel beam differs from the bundled illumination")
    for name in ("camera.png","camera.tif","camera.npz","transfer.npz"):
        if digest(root/name) != meta["files"][name]:
            raise ValueError(f"Camera record changed: {name}")
    with np.load(root/"camera.npz",allow_pickle=False) as raw:
        image = raw["detected"]
        events = {key:raw[key] for key in ("pixel_id","multiplicity","losses")}
        if bool(meta.get("convergent")) != ("channels" in meta["transfer"]):
            raise ValueError("Camera illumination and transfer model disagree")
        if meta.get("convergent"):
            from temsim.fem.normal_camera import audit_normal
            with np.load(root/"transfer.npz", allow_pickle=False) as radial:
                audit_normal(meta, radial, raw["probability"])
        if (image.shape!=(geom["pixels"],)*2 or audit_camera(image,events,meta["stats"])!=meta["audit"]
                or not np.array_equal(tifffile.imread(root/"camera.tif"),image)):
            raise ValueError("The recorded frame, raw events and exported pixels disagree")
        if repeat_draw:
            p = meta["stats"]["probability"]
            again, _, stats = count_camera(raw["probability"],current_pa=meta["current_pa"],
                                       exposure_ms=meta["exposure_ms"],seed=meta["seed"],
                                       **{k:p[k] for k in ("unresolved","blocked","missed")})
            if not np.array_equal(again,image) or stats["counts"] != meta["counts"]:
                raise ValueError("The recorded probability and dose cannot reproduce the frame")
    return image, meta
