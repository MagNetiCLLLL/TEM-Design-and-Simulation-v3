"""Trace the two FEM camera pupils at bracketing kinetic energies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .diffraction import _groups, wavelength_nm
from .normal_default import matches_relay
from .projector import solve_projector, trial_trace
from .tem_angular import angular_table
from .tem_field_camera import fit_field, sensor
from .tem_transfer import sample_projector


# The installed launch phase has a maximum excess kinetic energy under 4.2 eV.
# Abort if any actual energy group leaves this domain.
KNOTS = np.array([300000.,300001.5,300004.25])
MODES = ("imaging","diffraction")
PIXEL_TOLERANCE = 1.e-3
APERTURE_TOLERANCE_MRAD = 1.e-5


def column(profile,report,mode,*,prior_chromatic=False):
    if mode not in MODES or not matches_relay(report,profile) or report["illumination"]["geometry"]!="split_return":
        raise ValueError("This exposure requires the installed Normal B column")
    im = mode=="imaging"
    tr,pr = solve_projector(profile,report,mode,"camera",target=100000. if im else 50.,
                            objective_um=100. if im else 280.,prior_chromatic=prior_chromatic)
    sensor(tr,pr)
    cal = pr["calibration"]
    if not prior_chromatic:
        corrector = cal.get("image_corrector",{})
        if (not cal.get("physical_objective") or not corrector.get("joint_sha256")
                or not corrector.get("cartridge_A") or cal.get("chromatic_trim")):
            raise ValueError("A verified joint physical post-objective solution is required")
    elif cal.get("physical_objective") or (im and not cal.get("chromatic_trim")):
        raise ValueError("The prior setting requires the historical post-objective field")
    if (pr["validation"]["status"]!="PASS" or im and (len(cal["intermediate_planes"]["images"])!=4
            or not pr.get("fine_sensor"))):
        raise ValueError("Camera calibration failed")
    return tr,pr


def trace(tr,pr,energy,spec):
    channel = dict(spec,energy_eV=energy,wavelength_nm=wavelength_nm(energy))
    # The physical imaging stop crosses the 503rd radial sample of a
    # 1638-interval grid as energy changes. One extra interval keeps the
    # same interior nodes across all energies. Still retrace the true edge.
    physical_image = pr["calibration"].get("physical_objective") and pr["calibration"]["mode"]=="imaging"
    spacing = .07995 if physical_image else .08
    table = sample_projector(tr,pr,channel,spacing_mrad=spacing,channel_energy_ev=energy)
    if pr["calibration"]["mode"]=="imaging":
        table.update(angular_table(tr,pr,channel,table))
        fit_field(table,pr["calibration"],channel["wavelength_nm"],0.)
    return table


def interpolate(tables,energy):
    """Quadratic interpolation of real ray coordinates, never detector intensities."""
    if not KNOTS[0] <= energy <= KNOTS[-1] or not np.array_equal(
            [float(t["energy_eV"]) for t in tables],KNOTS):
        raise ValueError("Kinetic energy outside the calibrated interpolation bracket")
    weights = []
    for x in KNOTS:
        other = KNOTS[KNOTS!=x]
        weights.append(np.prod((energy-other)/(x-other)))
    output = dict(tables[0],energy_eV=energy)
    for key in ("u_rad","x_mm","y_mm","polar_u_rad","polar_xy_mm","held_u_rad","held_xy_mm",
                "field_u_rad","field_test_xy_mm","field_jacobian","edge_field_error_mm"):
        if key in output:
            output[key] = sum(c*t[key] for c,t in zip(weights,tables,strict=True))
    return output


def build(profile,illumination,output,mode,spec,*,prior_chromatic=False,high_statistics=False):
    """Save only fresh field samples, tied to one phase space and one optical design."""
    report,rays = trial_trace(illumination,profile)
    del rays
    if high_statistics:
        from .tem_scan import population
        population(report,high_statistics=True)
    tr,pr = column(profile,report,mode,prior_chromatic=prior_chromatic)
    data = {}
    for i,e in enumerate(KNOTS):
        table = trace(tr,pr,e,spec)
        print(mode,"FEM knot",e,table["u_rad"][-1]*1.e3,"mrad",flush=True)
        if i and (table["first_stop"] != data["0_first_stop"] or table["u_rad"].shape!=data["0_u_rad"].shape):
            raise ValueError("Aperture edge or sampling changed across energy")
        data.update({f"{i}_{k}":v for k,v in table.items()})
    data["projection_json"] = json.dumps(pr,allow_nan=False)
    data["spec_json"] = json.dumps(spec,allow_nan=False)
    with Path(output).open("xb") as stream:
        np.savez_compressed(stream,**data)


def read_table(path):
    with np.load(path,allow_pickle=False) as saved:
        data = dict(saved)
    tables = [{k[2:]:v for k,v in data.items() if k.startswith(f"{i}_")} for i in range(len(KNOTS))]
    return tables,json.loads(str(data["projection_json"])),json.loads(str(data["spec_json"]))


def verify(profile,report,mode,path,energy,spec,*,prior_chromatic=False):
    """Repeat on the actual column. Hold an entire energy group out of the fit."""
    tables,reference,original = read_table(path)
    tr,pr = column(profile,report,mode,prior_chromatic=prior_chromatic)
    current = json.loads(json.dumps(pr,allow_nan=False))
    if (current["incident_sha256"]!=reference["incident_sha256"] or current["geometry"]!=reference["geometry"]
            or current["calibration"]!=reference["calibration"] or original!=spec):
        raise ValueError("The beam, projector or field representation changed during the scan")
    actual = trace(tr,pr,energy,spec)
    pred = interpolate(tables,energy)
    pitch = pr["geometry"]["pitch_um"]*.001
    checks = dict(energy_eV=energy,knots_eV=KNOTS.tolist(),axis_error_px=float(np.max(np.hypot(
                  pred["x_mm"]-actual["x_mm"],pred["y_mm"]-actual["y_mm"]))/pitch),
                  aperture_error_mrad=1.e3*abs(pred["u_rad"][-1]-actual["u_rad"][-1]))
    peak = checks["axis_error_px"]
    if mode=="imaging":
        for key in ("polar_xy_mm","held_xy_mm","field_test_xy_mm"):
            error = np.linalg.norm(pred[key]-actual[key],axis=-1)/pitch
            checks[key.removesuffix("_mm")+"_error_px"] = float(error.max())
            peak = max(peak,float(error.max()))
    if not (0. <= peak <= PIXEL_TOLERANCE and 0. <= checks["aperture_error_mrad"] <= APERTURE_TOLERANCE_MRAD):
        raise ValueError(f"Energy interpolation failed {checks}")
    return tables,pr,checks


def endpoint_groups(rays,bins):
    """Match the sorted, current-weighted coherent groups in calculate_probe."""
    w,e = rays["current_uA"],rays["energy_eV"]
    labels = _groups(e,w,None,bins,max_bins=bins)
    if not np.array_equal(np.unique(labels),np.arange(bins)):
        raise ValueError("The energy partition has empty groups")
    rows = []
    for k in (0,bins-1):
        take = labels==k
        mass = float(w[take].sum())
        energy = float((w[take]/mass) @ e[take])
        rows.append(dict(group_index=k,energy_eV=energy,rays=int(take.sum()),current_pA=mass*1.e6,
                         ray_range_eV=[float(e[take].min()),float(e[take].max())]))
    return rows
