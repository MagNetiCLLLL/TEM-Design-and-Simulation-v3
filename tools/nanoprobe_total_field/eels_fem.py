"""Run the post-column entrance and energy selection acceptance experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from temsim.fem.resources import limit_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--voltage-kv", type=float, default=300.0)
    parser.add_argument(
        "--entrance", type=Path, help="NPZ of entrance rows and kinetic energy_ev per electron"
    )
    source = parser.add_argument_group("Synthetic calibration beam only")
    source.add_argument("--count", type=int, default=argparse.SUPPRESS)
    source.add_argument("--spacing-ev", type=float, default=argparse.SUPPRESS)
    source.add_argument("--source-fwhm-ev", type=float, default=argparse.SUPPRESS)
    source.add_argument("--source-sigma-um", type=float, default=argparse.SUPPRESS)
    source.add_argument("--angle-mrad", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--slit-ev", type=float, help="Physical blade window, retracted if omitted")
    parser.add_argument("--centre-ev", type=float, default=0.0)
    parser.add_argument("--refine", action="store_true", help="Halve field mesh and transport step")
    source.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    settings = vars(parser.parse_args())
    path = settings.pop("output")
    entrance = settings.pop("entrance")
    if entrance is not None and set(settings) & {
        "count",
        "spacing_ev",
        "source_fwhm_ev",
        "source_sigma_um",
        "angle_mrad",
        "seed",
    }:
        parser.error("Select an entrance file or synthetic calibration controls separately")
    if path.exists():
        parser.error("Select a new directory for this experiment")
    limit_worker()
    from temsim.fem.eels import load_result, measure, run, save_result

    print("Solving prism and multipole magnets, focusing and measuring detector dispersion…", flush=True)
    report, arrays = run(**settings) if entrance is None else measure(entrance, **settings)
    save_result(path, report, arrays)
    verified, _ = load_result(path)
    print(f"{verified['detected']:,} detector arrivals from {verified['emitted']:,} launches")
    print(verified["status"], verified["reason"])


if __name__ == "__main__":
    main()
