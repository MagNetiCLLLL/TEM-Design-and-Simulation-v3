"""One fresh FEM study. Inputs are the installed fields and current settings only."""
import argparse
import json
from pathlib import Path

from common import read
import numpy as np

from fresh import trace, _write
from pair_statistics import analyze_pairs
from replay import transport_directory
from single_aberrations import fit_orders, prediction_errors, _basis, _solve
from single_fan import N_PHI, run as run_fan
from temsim.fem.optical_controls import load_defaults
from temsim.fem.profiles import default_fem_profile
from temsim.fem.ray_paths import load_fem_ray_paths
from temsim.physics.fei_tip_transport import REST_EV


def _complete(data, radius=0., energy=.30):
    tags, states, ok = data["tags"], data["states"], data["arrived"]
    mask = (tags[:, 0] == radius) & (tags[:, 1] == energy) & (tags[:, 2] >= 0)
    passing = [i for i in np.unique(tags[mask, 2]) if ok[mask & (tags[:, 2] == i)].all()]
    use = mask & np.isin(tags[:, 2], passing)
    if not use.any() or use.sum() != N_PHI*len(passing):
        raise ValueError("No complete angular scan")
    return tags[use], states[use, -1]


def _fan_data(directory, label, field):
    with np.load(directory / f"{label}-planes.npz", allow_pickle=False) as data:
        if str(data["field"]) != field or data["names"][-1] != "specimen":
            raise ValueError("The controlled launches differ from the active field or plane")
        result = {k: data[k] for k in ("tags", "states", "arrived", "passed")}
        if label.startswith("blind"):
            result["azimuth_offset_deg"] = float(data["azimuth_offset_deg"])
        return result


def fit_fans(fan, refined, output, *, blind_folder=None):
    field = read(fan / "field.json")["field"]
    if field != read(refined / "field.json")["field"]:
        raise ValueError("Field changed during the resolution study")
    output.mkdir(parents=True, exist_ok=True)
    native = _fan_data(fan, "native", field)
    fits, tests = {}, {}
    for label, energy in (("apex", .30), ("lowE", .15), ("highE", .60),
                          ("half-column", .30), ("half-gun", .30),
                          ("quarter-column", .30), ("quarter-gun", .30), ("quarter-both", .30)):
        if label.startswith("half-"):
            sample = _fan_data(fan, label, field)
        elif label.startswith("quarter-"):
            sample = _fan_data(refined, label, field)
        else:
            sample = native
        tags, end = _complete(sample, energy=energy)
        fit = fit_orders(end[:, 2:4], end[:, :2]*1e9, tags[:, 2], tags[:, 3], output, label)
        fit["angle_max_mrad"] = float(1000*np.arctan(np.linalg.norm(end[:, 2:4], axis=1)).max())
        fits[label] = fit
        if label in ("apex", "quarter-both"):
            test = "blind" if label == "apex" else "blind-refined"
            folder = fan if label == "apex" else refined
            other = _fan_data(blind_folder or folder, test, field)
            if other["azimuth_offset_deg"] != 180./N_PHI:
                raise ValueError("Test azimuths must be offset from training")
            held_tags, held = _complete(other)
            if np.intersect1d(held_tags[:, 5], tags[:, 5]).size:
                raise ValueError("Training and test radii overlap")
            tests[test] = prediction_errors(end, held)
    _, training = _complete(native)
    for radius, energy in ((.5, .30), (2., .30), (0., .15), (0., .60)):
        _, trial = _complete(native, radius, energy)
        tests[f"r{radius}_e{energy}"] = prediction_errors(training, trial)
    # Estimate the dispersive component from independent monoenergetic runs only.
    def defocus(key):
        return next(row["x_nm"] for row in fits[key]["terms"] if row["term"] == "C1")
    slope = float(np.polyfit([.15, .30, .60], [defocus(k) for k in ("lowE", "apex", "highE")], 1)[0])
    return dict(field=field, fits=fits, tests=tests, c1_nm_per_eV_at_30mrad=slope), training


def beam_test(directory, case, result, training, report):
    """Predict actual intercepts using measured angles, without fitting to the beam."""
    from temsim.fem.live_trace import _check_run
    if result["field_sha256"] != report["field"]:
        raise ValueError("Beam and diagnostic fan must use the same field")
    with np.load(directory/f"{case}-trace.npz") as col, np.load(directory/f"{case}-tip.npz") as gun:
        _check_run(result, gun, col)
        arrived = col["loss"] == -1
        ids = col["ids"][arrived]
        weights = col["weights"][ids]
        end = col["end"][arrived]
        u2 = (gun["launch_phase"][ids, 3:]**2).sum(axis=1)
        energy = REST_EV*u2 / (np.sqrt(1.+u2)+1.)
    x = _basis(training[:, 2:4])[0].reshape(len(training)*2, -1)
    coefficients = _solve(x, training[:, :2].ravel()*1e9)[0]
    basis, _, blocks = _basis(end[:, 2:4])
    residual = basis @ coefficients - end[:, :2]*1e9
    delta = (energy-.30)*report["c1_nm_per_eV_at_30mrad"]
    corrected = residual + basis[:, :, blocks["C1"].start]*delta[:, None]
    def rms(v):
        return float(np.sqrt(np.average((v*v).sum(axis=1), weights=weights)))
    return dict(n=len(end), rms_nm=rms(residual), with_energy_rms_nm=rms(corrected),
                energy_min_eV=float(energy.min()), energy_max_eV=float(energy.max()),
                outside_training_energy_current_fraction=float(np.average(
                    (energy < .15) | (energy > .60), weights=weights)),
                source_sha256=result["source_phase_current_sha256"])


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    manifest = default_fem_profile()
    point = read(manifest)
    directory, fan, refined = root/"beam", root/"fan", root/"refined"
    case = point["case"]
    trace(directory, manifest, transport_directory, load_defaults(manifest, point), None)
    result = read(directory/f"{case}-result.json")
    rays = load_fem_ray_paths(read(directory/"working-point.json"))
    summary = analyze_pairs(directory, case, result, root)
    summary.update(display_count=len(rays.source_ids), display_arrivals=int((rays.groups == 3).sum()),
                   geometric_probe=result["geometric_probe"])
    _write(root/"physical.json", summary)
    run_fan(fan)
    run_fan(refined, refine=True)
    report, training = fit_fans(fan, refined, root)
    report["beam"] = beam_test(directory, case, result, training, report)
    _write(root/"validation.json", report)
    from pair_view import generate
    generate(fan, root/"FEM-pairs.html")
    print(json.dumps(dict(sample=summary["specimen"], validation=report["beam"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory for this emission")
    run(parser.parse_args().output.resolve())
