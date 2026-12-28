"""Recompute both fields and the specimen trace for a Nanoprobe Normal working point."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from native_paths import ROOT
from temsim.fem import normal_default
from temsim.fem.profiles import (APERTURE_ELECTRODES, fem_aperture_openings, fem_gun_lens_voltage_kv,
                                 input_file, load_profile, validate_objective_currents)


def prepare_drives(point, settings):
    if isinstance(settings, dict) and "schema" in settings:
        from temsim.fem.relay import trial_currents
        settings = {"current_A": trial_currents(point, settings)}
    if not isinstance(settings, dict) or set(settings) - {"current_A", "gun_lens_voltage_kv", *APERTURE_ELECTRODES}:
        raise ValueError("Use winding currents, the gun-lens voltage and C1/C2/C3 aperture diameters in rebuild settings.")
    if point.get("format") == "fem-rebuild-inputs-v1":
        config = normal_default.settings()
        drives = config["current_A"]
        recipe = load_profile(input_file(point, "geometry_recipe"))["recipe"]
        if drives.keys() != recipe["sources"].keys():
            raise ValueError("The configured currents must cover all installed windings.")
        excitation = dict(mode="Nanoprobe Normal", source_count=normal_default.COUNT, static_currents_A=drives)
        electrode = normal_default.aperture_request(config)
    elif point.get("format") == "nanoprobe-total-field-v1":
        excitation = load_profile(input_file(point, "excitation"))
        drives = excitation["static_currents_A"]
        if drives != point["current_A"] or excitation["source_count"] != 100000:
            raise ValueError("The base winding/source receipt differs from the working point.")
        electrode = load_profile(input_file(point, "electrodes"))["request"]
    else:
        raise ValueError("Choose a native total-field working point or the installed rebuild inputs.")
    overrides = settings.get("current_A", {})
    if not isinstance(overrides, dict) or not set(overrides) <= drives.keys():
        raise ValueError("The current settings include an unknown winding channel.")
    for key, current in overrides.items():
        if isinstance(current, bool) or not isinstance(current, (int, float)) or not math.isfinite(current):
            raise ValueError(f"A finite winding current in amperes is required for {key}.")
        if current and key.startswith(("entrance", "ac/")):
            raise ValueError(f"The native zero-scan model requires zero saddle-coil current for {key}.")
        drives[key] = float(current)
    validate_objective_currents(drives)
    openings = fem_aperture_openings(electrode, settings)
    for key, value in openings.items():
        excitation[key.replace("_um", "_diameter_um")] = value
    # FEM-own electrode excitation; the electrostatic solve reads it from this run's excitation.json.
    excitation["gun_lens_voltage_kv"] = fem_gun_lens_voltage_kv(settings, excitation)
    return excitation, openings


def rebuild(destination, manifest, settings, prepare_only=False):
    working_point = load_profile(manifest)
    excitation, openings = prepare_drives(working_point, settings)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Choose a new or empty destination to keep earlier fields and results.")
    # Exclusive claim also protects two simultaneous launches to the same empty directory.
    with (destination / "excitation.json").open("x", encoding="utf-8") as file:
        json.dump(excitation, file, indent=2, allow_nan=False)
        file.write("\n")
    env = dict(os.environ, TEMSIM_V3_ROOT=str(ROOT),
               TEMSIM_NANOPROBE_FEM_PROFILE=str(manifest),
               TEMSIM_NANOPROBE_FEM_OUTPUT=str(destination), PYTHONUNBUFFERED="1")
    program_dir = Path(__file__).resolve().parent

    def run(tool, *args):
        print("Running", tool, *args, flush=True)
        subprocess.run([sys.executable, str(program_dir / (tool + ".py")), *args],
                       env=env, cwd=destination, check=True)

    run("capture")
    electric_args = [item for key, value in openings.items()
                     for item in ("--" + key.replace("_", "-"), str(value))]
    if prepare_only:
        run("electric", *electric_args, "--prepare-only")
        return
    run("electric", *electric_args)
    run("gun_shield_field", "--output", str(destination), "--level", "2")
    case = "magnetic2-p2"
    run("pole_piece_field", str(destination), "--section-only",
        "--output", str(destination / (case + "-section.npz")))
    run("trial", "gun", case)
    run("trial", "column", case)
    run("report", case)
    run("field_check", "2", "2")
    run("checkpoint", case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--profile", type=Path, default=normal_default.rebuild_manifest(),
                        help="Explicit working point to edit. Defaults to the current config and physical inputs.")
    parser.add_argument("--settings", type=Path, help="JSON signed winding currents and C1/C2/C3 aperture diameters.")
    parser.add_argument("--prepare-only", action="store_true", help="Check geometry, excitation, source and electrode grid without solving.")
    args = parser.parse_args()
    from temsim.fem.resources import limit_worker
    _, memory_budget = limit_worker()
    if os.name == "nt":
        import win32api
        import win32job
        # Children exit when the GUI terminates this controller. Retain the
        # handle until process exit; the solver workers also set local limits.
        job = win32job.CreateJobObject(None, f"NanoprobeRebuild{os.getpid()}")
        policy = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        policy["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | win32job.JOB_OBJECT_LIMIT_JOB_MEMORY
        policy["JobMemoryLimit"] = memory_budget
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, policy)
        win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
        global _worker_job
        _worker_job = job
    try:
        rebuild(args.destination.resolve(), args.profile.resolve(),
                load_profile(args.settings) if args.settings else {}, args.prepare_only)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"FEM rebuild failed: {exc}\n")
    finally:
        if os.name == "nt":
            policy["BasicLimitInformation"]["LimitFlags"] &= ~win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, policy)


if __name__ == "__main__":
    main()
