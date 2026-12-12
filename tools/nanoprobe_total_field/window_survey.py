"""Evaluate Hard-Edge windows on the same source and the same full transport grid."""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import trial_currents
from temsim.fem.resources import limit_worker
from temsim.fem.window_study import WindowStudy

if __package__:
    from .population_trace import evaluate_population, prepare_population
else:
    from population_trace import evaluate_population, prepare_population


# Start with the installed definition. The ramps consume part of the available
# tail. They may never extend into unrecorded parts of an individual response.
WINDOWS = ((.001, 0.), (.0025, 0.), (.0025, .4), (.01, 0.), (.01, 1.), (.05, 0.), (.05, 1.5))
MODES = ("relative_crossovers", "large_angle_crossovers", "microprobe_crossovers")


def field_statistics(table, reference):
    """Separate on-axis focusing from transverse field changes near the axis."""
    z = table["z_m"] * 1000.
    field = table["polar_field_T"]
    delta = field - reference["polar_field_T"]
    bz = field[:, 0, 0, 2]
    return dict(peak_bz_T=float(np.abs(bz).max()),
                integral_bz2_T2_mm=float(np.trapezoid(bz*bz, z)),
                max_axis_delta_T=float(np.max(np.abs(delta[:, 0, 0, 2]))),
                ring_um=float(table["radii_m"][1]*1e6),
                max_transverse_delta_T=float(np.max(np.linalg.norm(delta[:, 1, :, :2], axis=-1))))


def winding_response(study, reference, updates):
    """One control at a time, changing series windings together."""
    values = dict(study.currents, **updates)
    for group in sorted({key.split("/")[0] for key in values}):
        keys = [k for k in values if k.split("/")[0] == group]
        before = values[keys[0]]
        step = .01*before if before else .1
        changed = dict(updates)
        changed.update({key: before+step for key in keys})
        adjusted = study.compose(changed)
        yield dict(lens=group, windings=keys, initial_A=before, delta_A=step,
                   **field_statistics(adjusted, reference))


def survey(profile, trial, count=1024, seed=149, *, gun_cache=None):
    """Reuse gun exits only for downstream windows, leaving the shield fixed."""
    currents = trial_currents(profile, trial) if trial is not None else {}
    mesh, table, *population = prepare_population(profile, angular=True, count=count, seed=seed,
                                                 gun_cache=gun_cache)
    study = WindowStudy(profile, table)
    original = study.compose(currents)
    data = dict(schema="hard-edge-window-survey-v1", baseline=study.summary(),
                overrides_A=currents, emitted=count, seed=seed, trials=[],
                response=list(winding_response(study, original, currents)))
    for residual, smoothing in WINDOWS:
        column = study.compose(currents, residual_fraction=residual, smoothing_mm=smoothing)
        result = evaluate_population(profile, mesh, column, *population)
        run = dict(residual_fraction=residual, smoothing_mm=smoothing,
                   field=field_statistics(column, original), result=result)
        data["trials"].append(run)
        print(residual, smoothing, [result[k]["status"] for k in MODES], result["geometric_probe"])
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--profile", type=Path, default=default_fem_profile())
    cli.add_argument("--relay", type=Path)
    cli.add_argument("--count", type=int, default=1024)
    cli.add_argument("--seed", type=int, default=149)
    cli.add_argument("--gun-cache", type=Path, help="Create or verify a gun exit .npz for this launch")
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    record = survey(load_profile(args.profile), load_profile(args.relay) if args.relay else None,
                    args.count, args.seed, gun_cache=args.gun_cache)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
        stream.write("\n")
