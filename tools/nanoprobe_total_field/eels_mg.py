"""Independent zero-loss calibration, rigidly shifted high-dispersion exposures and controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temsim.fem import eels_joint, eels_stable, eels_survey, eels_volume, normal_default
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from tools.nanoprobe_total_field.eels_column import EMITTED_COUNTS, run_column
from tools.nanoprobe_total_field.illumination import run_dual_gap

SOURCE_SEED = 62671
VALIDATION = 1_310_720


def measure(output, column, field, *, centre=None, noise=1249, dispersion=eels_stable.HIGH_GAIN):
    print(f"{output.name} | strip centre {centre} eV | {dispersion} um/eV", flush=True)
    eels_joint.expose(output, column, field, dispersion=dispersion, stable_focus=dispersion == eels_stable.HIGH_GAIN,
                      strip_centre_loss_ev=centre, noise_seed=noise)
    r, a = eels_joint.load_result(output)
    print(f"{output.name} | hits {r['detected']:,} | FWHM {r['sensor']['fwhm_ev']} eV", flush=True)
    return r, a


def calibrate(pilot, field, *, beam=None, seed=82671):
    """A new emission fixes the reference before any production detector acquisition."""
    column = pilot.with_name(pilot.name+"-column")
    run_column(column, beam=beam, emitted=normal_default.COUNT, source_seed=seed, vacuum=True, mg_feg=True)
    r, a = measure(pilot, column, field, noise=91843)
    return eels_survey.zero(r, a)


def survey(output, *, beam=None, field=None, emitted=VALIDATION, source_seed=SOURCE_SEED, pilot=None):
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new high-gain acquisition directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    def sibling(name):
        return output.with_name(output.name+"-"+name)

    if field is None:
        field = sibling("field.npz")
        eels_volume.save(field)
    eels_volume.read(field, require_fixed=True)
    if pilot is None:
        pilot = sibling("pilot")
        calibration = calibrate(pilot, field, seed=(source_seed+20000) % 2**31)
    else:
        pilot = Path(pilot)
        pilot_report, pilot_arrays = eels_joint.load_result(pilot)
        if pilot_report["column"].get("mg_relay") != normal_default.mg_relay(load_profile(default_fem_profile())):
            raise ValueError("Pilot exposure belongs to a different illumination relay")
        calibration = eels_survey.zero(pilot_report, pilot_arrays)
    center = calibration["zero_ev"]
    print("Independent zero calibration", calibration, flush=True)
    if beam is None:
        beam = sibling("illumination")
        run_dual_gap(beam, default_fem_profile(), count=emitted, seed=source_seed, mg_feg=True)
    column = sibling("column")
    run_column(column, beam=beam, emitted=emitted, source_seed=source_seed, vacuum=True, mg_feg=True)
    windows = []
    for i, shift in enumerate(eels_survey.OFFSETS):
        path = output if not i else sibling(f"tail{i}")
        measure(path, column, field, centre=center+shift, noise=1249+i)
        windows.append(path)
    eels_survey.publish(windows, pilot)


def controls(directory, field, beam, *, emitted=VALIDATION, source_seed=SOURCE_SEED):
    """New mono projector integration plus two coverage checks using the same full-spread entrance."""
    run_column(directory/"mono-column", beam=beam, emitted=emitted, source_seed=source_seed,
               vacuum=True, mono=True, mg_feg=True)
    measure(directory/"mono", directory/"mono-column", field, centre=0.)
    central = json.loads((directory/"spread"/"result.json").read_text(encoding="utf8"))
    measure(directory/"mono-fixed", directory/"mono-column", field, centre=central["strip_centre_loss_ev"])
    measure(directory/"baseline", directory/"spread-column", field)
    measure(directory/"wide", directory/"spread-column", field, dispersion=1600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "survey", "controls", "all"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--field", type=Path)
    parser.add_argument("--beam", type=Path)
    parser.add_argument("--emitted", type=int, choices=EMITTED_COUNTS, default=VALIDATION)
    parser.add_argument("--source-seed", type=int, default=SOURCE_SEED)
    args = parser.parse_args()
    limit_worker()
    dest = args.directory
    dest.mkdir(parents=True, exist_ok=True)
    field = args.field or dest/"field.npz"
    if args.field is None and args.stage in ("pilot", "all"):
        eels_volume.save(field)
    eels_volume.read(field, require_fixed=True)
    pilot = dest/"spread-pilot"
    beam = args.beam or dest/"spread-illumination"
    options = dict(emitted=args.emitted, source_seed=args.source_seed)
    if args.stage in ("pilot", "all"):
        print(calibrate(pilot, field, beam=args.beam if args.stage == "pilot" else None,
                        seed=(args.source_seed+20000) % 2**31))
    if args.stage in ("survey", "all"):
        survey(dest/"spread", beam=args.beam, field=field, pilot=pilot, **options)
    if args.stage in ("controls", "all"):
        controls(dest, field, beam, **options)


if __name__ == "__main__":
    main()
