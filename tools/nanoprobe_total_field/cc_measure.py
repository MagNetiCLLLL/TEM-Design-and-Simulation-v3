"""Measure signed paraxial Cc and finite-aperture energy sensitivity in Large Angle FEM.

For each energy let z* minimize the mean squared radius after a local
straight extrapolation from the physical specimen surface. The reported
Cc = E0 dz*/dE is positive when increasing kinetic energy moves the best
focus downstream. This kinetic-energy convention includes the relativistic
Lorentz response in the propagation. No energy-dependent gun refit or
emission regression enters the derivative.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import effective_source_mm, restrict_aperture
from temsim.fem.objective_grid import refine_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import column_inputs

if __package__:
    from .large_angle_aperture import incident
    from .relay_fit import stratified_indices
else:
    from large_angle_aperture import incident
    from relay_fit import stratified_indices


RADII_UM = np.array([.5, .25, .125])
ENERGY_EV = 300000.


def _pencil(lever_m):
    """Three shrinking pencils with the same object plane and antipodal angular coverage."""
    if not np.isfinite(lever_m) or lever_m <= 0.:
        raise ValueError("The effective object must be upstream of the gun exit")
    theta = np.arange(4)*np.pi/4.
    direction = np.column_stack((np.cos(theta), np.sin(theta)))
    xy = RADII_UM[:, None, None]*1.e-6*np.vstack((direction, -direction))
    return np.concatenate((xy, xy/lever_m), axis=-1)


def _focus_m(states):
    """Minimum RMS distance to the beam centroid using the surface tangents."""
    centered = states-states.mean(axis=-2, keepdims=True)
    u = centered[..., 2:]
    scale = np.sum(u*u, axis=(-2, -1))
    if np.any(scale <= 0.) or not np.isfinite(centered).all():
        raise ValueError("No finite converging angular support for the focus derivative")
    return -np.sum(centered[..., :2]*u, axis=(-2, -1))/scale


def _derivatives(positions, delta):
    """Input energy order is -delta, -delta/2, 0, delta/2, delta."""
    return (positions[4]-positions[0])/(2.*delta), (positions[3]-positions[1])/delta


def _paraxial(states, delta):
    """Estimate the zero-radius limit and explicitly retain both energy steps."""
    focus = _focus_m(states)
    coarse, fine = _derivatives(focus*ENERGY_EV*1.e3, delta)
    # The eight azimuths cancel odd powers in the radius. Remove the leading
    # quadratic term at two separate pairs of radii to check the small-angle limit.
    def limit(values):
        return (4.*values[1:]-values[:-1])/3.
    c, f = limit(coarse), limit(fine)
    cc = (4.*f-c)/3.
    table = []
    for i, radius in enumerate(RADII_UM):
        slopes = states[2, i, :, 2:]
        angle = np.arctan(np.linalg.norm(slopes-slopes.mean(axis=0), axis=1))
        table.append(dict(exit_radius_um=float(radius), rms_angle_mrad=float(np.sqrt(np.mean(angle**2))*1.e3),
                          focus_offsets_nm=(focus[:, i]*1.e9).tolist(),
                          coarse_cc_mm=float(coarse[i]), fine_cc_mm=float(fine[i])))
    return dict(cc_mm=float(cc[-1]), radius_step_change_mm=float(abs(cc[1]-cc[0])),
                energy_step_change_mm=float(abs(f[-1]-c[-1])),
                paraxial_focus_offset_nm=float(limit(focus[2])[-1]*1.e9), pencils=table)


def _trace(profile, mesh, exits, plan, pencil, delta, *, prepared=None):
    """One full-field batched integration per signed plan, including its two C2 faces."""
    field, diameter = trial_fields(profile, plan) if prepared is None else prepared
    if str(field["field_sha"]) != plan["field_sha256"] or diameter != plan["foil_diameter_um"]:
        raise ValueError("The chromatic pencil must see the same field and stops as the beam")
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    grid = refine_mesh(dict(mesh, radius=mesh["radius"].copy()), plan.get("objective_field"))
    restrict_aperture(grid, foil, diameter)
    initial, energy, *fields = column_inputs(grid, field, exits)
    z = grid["z"]
    n = len(initial)
    states = np.vstack((initial, pencil.reshape(-1, 4)))
    energies = np.r_[energy, np.full(len(states)-n, ENERGY_EV)]
    offsets = delta*np.array([-1., -.5, 0., .5, 1.])
    inner = inner_coefficients(fields[0]) if fields[-1] else np.empty((0, 21, 3))
    end, loss, _ = trace_batch(np.tile(states, (5, 1)), (energies+offsets[:, None]).ravel(),
                                z, grid["radius"], np.array([0, len(z)-1]), *fields, None, inner)
    if np.any(loss < -1):
        raise ValueError("An energy perturbation left the solved field")
    both = (loss.reshape(5, -1) == -1).all(axis=0)
    if not both[n:].all():
        raise ValueError("A paraxial pencil was intercepted")
    out = end.reshape(5, -1, 4)
    return _paraxial(out[:, n:].reshape((5, *pencil.shape)), delta), both[:n], out[:, :n]


def pencil_record(measurement, source, field_sha):
    return dict(measurement, schema="fixed-exit-pencil-v1", effective_object_mm=source,
                field_sha256=field_sha, kinetic_energy_eV=ENERGY_EV,
                energy_offsets_eV=[-.25, -.125, 0., .125, .25],
                convention="Cc = E0 dz*/dE with fixed gun-exit state. Downstream focus shift is positive.")


def measure_pencil(profile, mesh, exits, plan, trial):
    """Run the independent chromatic pencil at the exact field of a GUI replay."""
    source = effective_source_mm(exits)
    pencil = _pencil(mesh["z"][0]-.001*source)
    measured, _, _ = _trace(profile, mesh, exits[:0], plan, pencil, .25,
                            prepared=(trial, plan["foil_diameter_um"]))
    return pencil_record(measured, source, plan["field_sha256"])


def _aperture(states, delta):
    """RMS vector derivative, including lateral drift, on common current strata."""
    coarse, fine = _derivatives(states[..., :2]*1.e9, delta)
    zc, zf = _derivatives(_focus_m(states)*1.e3, delta)

    def rms(v):
        return float(np.sqrt(np.mean(np.sum(v*v, axis=-1))))

    return dict(rms_nm_per_eV=rms(fine), coarse_nm_per_eV=rms(coarse),
                step_change_rms_nm_per_eV=rms(fine-coarse),
                focus_response_mm=float(zf*ENERGY_EV),
                coarse_focus_response_mm=float(zc*ENERGY_EV))


def compare(previous, new_plan, cache, *, samples=512, delta=.25):
    if not np.isfinite(delta) or not 0. < delta < 5.:
        raise ValueError("Use a positive small energy step in eV")
    if type(samples) is not int or samples < 8:
        raise ValueError("Use at least eight current strata")
    profile = load_profile(default_fem_profile())
    trace, old = trial_trace(previous, profile)
    baseline = trace["illumination"]
    new_trace, new = trial_trace(new_plan, profile)
    updated = new_trace["illumination"]
    if (any(plan["mode"] != "nano_probe_large_angle" or plan["geometry"] != "installed"
            or plan.get("split") is not None or plan["round_only"] for plan in (baseline, updated))
            or baseline["c1_diameter_um"] != updated["c1_diameter_um"]
            or baseline["reference"] != updated["reference"]
            or (baseline["count"], baseline["seed"]) != (updated["count"], updated["seed"])
            or updated["cc_correction"]["baseline_field_sha256"] != baseline["field_sha256"]):
        raise ValueError("Require two installed Large Angle plans with common source, gun and C1 stop")
    count, seed = baseline["count"], baseline["seed"]
    mesh, _, rays, _ = incident(profile, cache, count, seed, baseline["c1_diameter_um"])
    exits, ids, weights, parents = rays
    stop = trace["fixed_current_validation"]["c1_stop"]
    with np.load(cache, allow_pickle=False) as data:
        identity = json.loads(str(data["identity"]))
    if (identity["launches"] != stop["source_launches_sha256"]
            or identity["stops"] != stop["stops_sha256"]):
        raise ValueError("Reference launches or aperture stops have changed")
    other_stop = new_trace["fixed_current_validation"]["c1_stop"]
    if any(stop[key] != other_stop[key] for key in ("source_launches_sha256", "stops_sha256")):
        raise ValueError("New launches or gun stops differ from baseline")
    shared, left, right = np.intersect1d(old["ray_ids"], new["ray_ids"], return_indices=True)
    matched = stratified_indices(old["current_uA"][left], samples)
    launch = shared[matched]
    source = effective_source_mm(exits)
    gun_mm = float(mesh["z"][0]*1.e3)
    pencil = _pencil((gun_mm-source)*1.e-3)
    def evaluate(plan, archive, common):
        # Each plan has different angular acceptance. Evaluate its own full
        # population and a second population of identical launch IDs.
        selected = np.r_[common[matched], stratified_indices(archive["current_uA"], samples)]
        rays = archive["ray_ids"][selected]
        index = np.searchsorted(ids, rays)
        if (np.any(index == len(ids)) or not np.array_equal(ids[index], rays)
                or not np.array_equal(weights[rays], archive["current_uA"][selected])
                or not np.array_equal(parents[rays], archive["parent_ids"][selected])):
            raise ValueError("Launch IDs, parents or weights have changed")
        result = _trace(profile, mesh, exits[index], plan, pencil, delta)
        if not np.allclose(result[2][2], archive["end"][selected], rtol=1.e-9, atol=1.e-16):
            raise ValueError("Nominal specimen states differ from the archived trace")
        return result

    before = evaluate(baseline, old, left)
    after = evaluate(updated, new, right)
    keep = (before[1] & after[1])[:samples]
    if keep.sum() < .9*samples:
        raise ValueError("Insufficient common angular support for a matched full-aperture check")
    def result(record):
        live = record[1][samples:]
        if live.sum() < .9*samples:
            raise ValueError("Insufficient angular support after energy perturbations")
        return dict(**record[0], **_aperture(record[2][:, samples:][:, live], delta),
                    common_aperture=_aperture(record[2][:, :samples][:, keep], delta),
                    surviving_strata=int(live.sum()))

    return dict(schema="large-angle-fixed-exit-cc-v1", launches=count, seed=seed,
                launches_sha256=identity["launches"], stops_sha256=identity["stops"],
                old_field=baseline["field_sha256"], new_field=updated["field_sha256"],
                gun_exit_mm=gun_mm, effective_object_mm=source, specimen_mm=float(mesh["z"][-1]*1.e3),
                kinetic_energy_eV=ENERGY_EV, azimuths_per_radius=pencil.shape[1],
                energy_offsets_eV=[-delta, -.5*delta, 0., .5*delta, delta],
                strata=samples, common_strata=int(keep.sum()), distinct_common_ids=len(np.unique(launch[keep])),
                before=result(before), after=result(after),
                convention="Signed Cc = E0 dz*/dE with kinetic energy in eV. Positive means a higher energy "
                           "focuses farther downstream. z* minimizes centroid-referenced mean squared "
                           "radius using the mechanical tangents at the fixed specimen surface.",
                scope="The common virtual object is the median backward projection of gun exits inside "
                      "50 um radius. Cc uses contracting symmetric pencils at E0 and zero-radius, zero-step "
                      "extrapolation. Full-aperture RMS and focus_response_mm use each plan's current "
                      "strata around their individual energies. The separate common_aperture test uses "
                      "identical IDs surviving all five energies in both plans. All tests fix gun-exit "
                      "positions and slopes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Reference Large Angle validation directory")
    parser.add_argument("updated", type=Path, help="New installed Large Angle validation directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--delta", type=float, default=.25)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    limit_worker()
    report = compare(args.previous, args.updated, args.gun_cache, samples=args.samples, delta=args.delta)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    for side in ("before", "after"):
        row = report[side]
        print(side, "Cc (mm)", row["cc_mm"], "RMS (nm/eV)", row["rms_nm_per_eV"], flush=True)


if __name__ == "__main__":
    main()
