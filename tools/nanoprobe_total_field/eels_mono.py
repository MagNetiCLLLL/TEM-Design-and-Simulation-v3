"""Trace Normal B in vacuum with and without energy spread at the same object plane."""

from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Keep the same package imports as the GUI's python -m invocation.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from temsim.fem import eels_joint, eels_mesh, eels_relay, eels_stable, eels_volume, normal_default
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from tools.nanoprobe_total_field.eels_column import (
    EMITTED_COUNTS, _sampling, add_source_flags, continue_trace, source_options,
)


def paired(output, *, beam=None, field=None, emitted=1_048_576, source_seed=39017, cold_feg=False, mg_feg=False):
    """One gun trace, two full projector integrations, one set of magnetic field bases."""
    options = source_options(cold_feg=cold_feg, mg_feg=mg_feg)
    _sampling(emitted, source_seed, **options)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    if field is None:
        field = output / "field.npz"
        eels_volume.save(field)
    eels_volume.read(field, require_fixed=True)
    if beam is None:
        from tools.nanoprobe_total_field.illumination import run_dual_gap

        beam = output / "illumination"
        run_dual_gap(beam, default_fem_profile(), count=emitted, seed=source_seed, **options)
    normal_default.verify(beam, profile, dual_gap=True, emitted=emitted, seed=source_seed, **options)
    _, landings = trial_trace(beam, profile)
    print("Solving the common Normal B projector and verifying the 200x relay", flush=True)
    tracer, projector = eels_relay.calibrate(eels_relay.assembly(profile))
    for mode in ("mono", "spread"):
        print(f"{mode} | fixed 3D field and original launch IDs", flush=True)
        folder = output / (mode + "-column")
        record, a = continue_trace(
            folder, beam, profile, tracer, projector, vacuum=True, mono=(mode == "mono"), **options
        )
        if not eels_mesh.fixed_column(record):
            raise ValueError("Expected the locked illumination and projector meshes")
        # The only unit change is the conversion from metres to millimetres.
        np.testing.assert_array_equal(a["specimen_out_mm"], landings["end"] * [1000, 1000, 1, 1])
        np.testing.assert_array_equal(a["specimen_ids"], landings["ray_ids"])
        np.testing.assert_array_equal(a["specimen_current_uA"], landings["current_uA"])
        np.testing.assert_array_equal(
            a["pre_calibration_ev"] if mode == "mono" else a["specimen_incident_ev"], landings["energy_eV"]
        )
        del a
        eels_joint.expose(
            output / mode, folder, field, dispersion=eels_stable.HIGH_GAIN, stable_focus=True
        )
        report, packet = eels_joint.load_result(output / mode)
        print(f"{mode} | {report['detected']:,} active hits from {emitted:,} launches", flush=True)
        del packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--beam", type=Path, help="Explicit fresh Normal B illumination directory")
    parser.add_argument("--field", type=Path, help="Explicit fresh 3D EELS field on the installed mesh")
    parser.add_argument("--emitted", type=int, choices=EMITTED_COUNTS, default=1_048_576)
    parser.add_argument("--source-seed", type=int, default=39017)
    add_source_flags(parser)
    args = parser.parse_args()
    if args.output.exists() or not 0 <= args.source_seed < 2**31:
        parser.error("Choose a fresh directory and a non-negative 31-bit seed")
    limit_worker()
    paired(**vars(args))


if __name__ == "__main__":
    main()
