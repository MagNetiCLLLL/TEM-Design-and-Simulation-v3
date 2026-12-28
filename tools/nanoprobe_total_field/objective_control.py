"""Separate the effect of the vacuum boundary from downstream current changes.

For the control only, remove the added field and match the paraxial focus
with the two original objective packs in series. The angular magnification
is free to change. No such operation enters the paired wave validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from temsim.fem.illumination import effective_source_mm, restrict_aperture
from temsim.fem.objective_field import START_MM, continuation
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import column_inputs

if __package__:
    from .cc_measure import ENERGY_EV, _pencil, _paraxial
    from .large_angle_aperture import incident
else:
    from cc_measure import ENERGY_EV, _pencil, _paraxial
    from large_angle_aperture import incident


def _direct(nodes, radii, angles, weights):
    """Sample the continuous harmonic addition at every active RK4 node."""
    br, bz = continuation(nodes*1.e3, radii*1.e3, weights)
    theta = np.arange(angles)*(2*np.pi/angles)
    delta = np.empty((*br.shape, angles, 3))
    delta[..., 0] = br[..., None]*np.cos(theta)
    delta[..., 1] = br[..., None]*np.sin(theta)
    delta[..., 2] = bz[..., None]
    return delta


def measure(cache, *, count=524288, seed=98731):
    profile = load_profile(default_fem_profile())
    base = bundled_root() / "docs/nanoprobe/data"
    parent, plan = [load_profile(base / f"large_angle_{name}/proposal.json") for name in ("flux", "objective")]
    if (plan["cc_correction"]["baseline_field_sha256"] != parent["field_sha256"]
            or any(plan["lenses_A"][k] != parent["lenses_A"][k] for k in ("C1", "C2"))
            or any(plan[k] != parent[k] for k in ("foil_diameter_um", "c1_diameter_um"))):
        raise ValueError("Require the current-preserving objective design")
    table, diameter = trial_fields(profile, plan)
    mesh, raw, rays, _ = incident(profile, cache, count, seed, plan["c1_diameter_um"])
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [x for x in rings if x["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, diameter)
    exits = rays[0]
    z = mesh["z"]
    source = effective_source_mm(exits)
    pencil = _pencil(z[0]-.001*source)
    states = np.tile(pencil.reshape(-1, 4), (5, 1))
    energies = ENERGY_EV+np.repeat([-.25, -.125, 0., .125, .25], len(states)//5)
    _, _, magnetic, radii, ep, r2, factor, polar = column_inputs(mesh, table, exits[:0])
    if not polar or np.any(ep):
        raise ValueError("Require magnetic-only transport in the objective bore")
    # Save the pencil before any contribution of either OL pack or its
    # boundary spline. The original stages, including both stops, stay on.
    split = int(np.searchsorted(z, 1.554))
    section = slice(0, 2*split+1)
    upstream, stop, _ = trace_batch(states, energies, z[:split+1], mesh["radius"][:split],
                                    np.array([0, split]), magnetic[section], radii, ep[section], r2,
                                    factor, True, None, inner_coefficients(magnetic[section]))
    if np.any(stop != -1):
        raise ValueError("A paraxial ray was intercepted upstream")
    selected = magnetic[2*split:].copy()
    del magnetic
    sampled = {key: value for key, value in table.items()
               if key not in ("objective_field", "winding_only_T")}
    interpolated = column_inputs(mesh, sampled, exits[:0])[2][2*split:].copy()
    study = WindowStudy(profile, raw)
    plain = study.compose(plan["current_A"])
    winding = column_inputs(mesh, plain, exits[:0])[2][2*split:].copy()
    current = plan["lenses_A"]["OL"]
    # Subtract any other winding fringe before scaling the two series packs.
    others = {k: v for k, v in plan["current_A"].items() if not k.startswith("objective_lens/")}
    background = study.compose(dict.fromkeys(study.currents, 0.) | others)
    rest = column_inputs(mesh, background, exits[:0])[2][2*split:].copy()
    unit = (winding-rest)/current
    nodes = np.sort(np.r_[z[split:], .5*(z[split:-1]+z[split+1:])])
    direct = winding.copy()
    active = nodes >= .001*START_MM
    direct[active] += _direct(nodes[active], radii, winding.shape[2], plan["objective_field"]["wall_delta_T"])

    def evaluate(field):
        end, loss, _ = trace_batch(upstream, energies, z[split:], mesh["radius"][split:],
                                  np.array([0, len(z)-split-1]), field, radii, ep[2*split:], r2, factor,
                                  True, None, inner_coefficients(field))
        if np.any(loss != -1):
            raise ValueError("An objective control pencil left the bore")
        return _paraxial(end.reshape(5, *pencil.shape), .25)

    measured = evaluate(selected)
    target = measured["paraxial_focus_offset_nm"]
    def residual(amps):
        return evaluate(rest+amps*unit)["paraxial_focus_offset_nm"]-target

    nominal = parent["lenses_A"]["OL"]
    matched = brentq(residual, nominal*1.18, nominal*.82, xtol=1.e-12)
    control = evaluate(rest+matched*unit)
    if abs(control["paraxial_focus_offset_nm"]-target) > .001:
        raise ValueError("A focus pole was mistaken for the matched objective current")
    exact = evaluate(direct)
    spline = evaluate(interpolated)
    if not np.allclose(selected, direct, rtol=0., atol=1.e-11):
        raise ValueError("The traced field differs from the direct vacuum solution")
    return dict(schema="objective-focus-control-v1", launches=count, seed=seed,
                field_sha256=plan["field_sha256"], effective_object_mm=source,
                selected=measured, selected_series_A=current, unshaped_matched_focus=control,
                matched_series_A=float(matched), direct_harmonic=exact,
                focus_matched_cc_change_mm=measured["cc_mm"]-control["cc_mm"],
                direct_cc_difference_mm=exact["cc_mm"]-measured["cc_mm"],
                direct_focus_difference_nm=exact["paraxial_focus_offset_nm"]-target,
                combined_grid_spline=spline,
                spline_cc_difference_mm=spline["cc_mm"]-measured["cc_mm"],
                spline_focus_difference_nm=spline["paraxial_focus_offset_nm"]-target,
                scope="Same fixed upstream pencils and all non-objective currents. The control removes "
                      "the boundary and matches only paraxial focus. Its angular magnification can change. "
                      "The accepted field evaluates the harmonic addition at RK4 nodes. The interpolation "
                      "control uses the combined 0.25 mm grid without retuning. Neither control changes "
                      "the accepted field or the full wave.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", required=True, type=Path)
    parser.add_argument("--count", type=int, default=524288)
    parser.add_argument("--seed", type=int, default=98731)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new control report")
    limit_worker()
    result = measure(args.gun_cache, count=args.count, seed=args.seed)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")
    print({k: v for k, v in result.items() if k.endswith(("_mm", "_nm", "_A"))}, flush=True)


if __name__ == "__main__":
    main()
