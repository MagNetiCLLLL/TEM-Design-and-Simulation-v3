"""The installed Hard-Edge FEM operating point shared by the GUI and replay tools.

The immutable field profile describes the installed hardware and tip. The
Normal relay supplies the excitations. Only the preview is a saved trace.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from temsim.paths import bundled_root
from .profiles import load_profile
from .relay import reference, trial_currents

MODE = "nano_probe"
DESIGN = "normal_halo"
COUNT = 100_000
SEED = 1249
APERTURE_UM = 100.
_BASE_SOLUTION = "34c7123124c87691b40ec8bdabb38642e63a8b83ab377e9f714bb708bf835519"


def relay_path() -> Path:
    return bundled_root() / "docs/nanoprobe/data" / DESIGN / "relay.json"


def preview_dir() -> Path:
    return relay_path().parent / "default_100k"


def scan_dir() -> Path:
    return relay_path().parent / "check_100k" / "haadf"


def check_scan_source(illumination, folder, meta):
    """Require the scan to use the same arrivals even when C3 data are stored separately."""
    report = load_profile(illumination / "result.json")
    beam = illumination / "landings.npz"
    scan = folder / "landings.npz"
    if (meta["field_sha256"] != report["field_sha256"] or meta["source_sampling"] != report["source_sampling"]
            or meta["arrivals"] != report["sample"] or meta["emitted"] != report["emitted"]
            or not np.isclose(meta["sample_pA"], report["sample_nA"]*1000, rtol=1.e-10, atol=0)
            or report["landings_sha256"] != hashlib.sha256(beam.read_bytes()).hexdigest()
            or meta["landings_sha256"] != hashlib.sha256(scan.read_bytes()).hexdigest()):
        raise ValueError("The illumination and detector scan use different source records")
    if report["landings_sha256"] != meta["landings_sha256"]:
        with np.load(beam, allow_pickle=False) as expected, np.load(scan, allow_pickle=False) as actual:
            for key in ("ray_ids", "parent_ids", "current_uA", "end", "energy_eV", "axial_field_T"):
                if not np.array_equal(expected[key], actual[key]):
                    raise ValueError(f"HAADF specimen data differ at {key}")


def is_reference_profile(path) -> bool:
    """Never apply the installed relay implicitly to a user-built instrument."""
    installed = bundled_root() / "configs/operating_modes/hard_edge_fem/nanoprobe/working-point.json"
    if path is None or Path(path).resolve() != installed.resolve():
        return False
    try:
        return load_profile(installed).get("solution_sha256") == _BASE_SOLUTION
    except (OSError, ValueError, AttributeError):
        # The profile loader reports damaged or missing instrument files.
        return False


def options(count=COUNT, seed=SEED) -> list[str]:
    return ["--mode", MODE, "--count", str(count), "--seed", str(seed),
            "--aperture-um", str(APERTURE_UM), "--relay", str(relay_path())]


def _currents(profile):
    currents = trial_currents(profile, load_profile(relay_path()))
    for key in ("condenser_lens_1/physical-pack-0", "condenser_lens_2/physical-pack-1"):
        currents[key] = profile["current_A"][key]
    return currents


def matches_relay(report, profile):
    """Recognize the installed Normal drives independently of the output path and seed."""
    plan = report.get("illumination", {})
    return (plan.get("mode") == MODE and plan.get("geometry") == "installed"
            and plan.get("foil_diameter_um") == APERTURE_UM and not plan.get("round_only")
            and profile.get("solution_sha256") == _BASE_SOLUTION
            and plan.get("reference") == reference(profile) and plan.get("current_A") == _currents(profile))


def verify(directory, profile):
    """Check the default preview or a new default trace before showing its data."""
    from temsim.physics.fem_source_sampling import angular_budgets, landing_metrics
    from .illumination import read_lenses
    from .probe_screen import screen

    directory = Path(directory)
    plan = load_profile(directory / "proposal.json")
    report = load_profile(directory / "result.json")
    currents = _currents(profile)
    expected = dict(schema="fem-illumination-v1", mode=MODE, geometry="installed",
                    reference=reference(profile), count=COUNT, seed=SEED, foil_diameter_um=APERTURE_UM,
                    current_A=currents, lenses_A=read_lenses(currents), round_only=False,
                    split=None, focus_calibration=None)
    if (any(plan.get(key) != value for key, value in expected.items())
            or report.get("illumination") != plan or not plan.get("field_sha256")
            or report.get("field_sha256") != plan["field_sha256"]):
        raise ValueError("Default Normal trace does not match the installed relay or field")
    sampling = dict(method="angular_quadrature", runs=[
        dict(emitted=size, seed=SEED+i) for i, size in enumerate(angular_budgets(COUNT))
    ])
    if (report.get("emitted") != COUNT or report.get("source_sampling") != sampling
            or report.get("source_sha256") != profile["source_phase_current_sha256"]
            or report.get("solution_sha256") != profile["solution_sha256"]
            or report.get("electrode_request_sha256") != profile["electrode_request_sha256"]
            or not np.isclose(report["emitted_nA"], profile["source_current_uA"] * 1000, rtol=1e-12)):
        raise ValueError("Wrong Normal emission, angular sampling or source current")
    path = directory / "landings.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != report.get("landings_sha256"):
        raise ValueError("Default Normal landing file does not match the trace")
    with np.load(path, allow_pickle=False) as data:
        ids, weights, parents = data["ray_ids"], data["current_uA"], data["parent_ids"]
        end, energy = data["end"], data["energy_eV"]
        n = report["sample"]
        if (not 0 < n <= report["C2_transmitted"] <= report["gun_exit"] <= COUNT
                or ids.dtype.kind not in "iu" or ids.shape != (n,) or np.any(ids[1:] <= ids[:-1])
                or np.any((ids < 0) | (ids >= COUNT))
                or parents.dtype.kind not in "iu" or parents.shape != (n,)
                or np.any((parents < 0) | (parents >= profile["source_count"]//2))
                or end.shape != (n, 4) or not np.isfinite(end).all()
                or weights.shape != (n,) or not np.isfinite(weights).all() or not (weights > 0).all()
                or not np.isclose(weights.sum() * 1000, report["sample_nA"], atol=0, rtol=1e-12)
                or not np.isclose(weights.sum() * 1e6, report["geometric_probe"]["sample_pA"],
                                  atol=0, rtol=1e-12)):
            raise ValueError("Invalid Normal specimen arrivals or absolute current")
        entrance = data.get("entrance")
        if (entrance is None or entrance.shape != (n, 4) or not np.isfinite(entrance).all()
                or float(data.get("entrance_z_m", 0.)) != .860 or energy.shape != (n,)
                or not np.isfinite(energy).all() or np.any(energy <= 0)):
            raise ValueError("Incomplete Normal pupil or energy data")
        measured = landing_metrics(end, weights, parents, project_focus=False)
        for key in ("d50_nm", "d95_nm", "rms_radius_nm", "alpha95_mrad"):
            if not np.isclose(measured[key], report["geometric_probe"][key], rtol=1e-10, atol=1e-12):
                raise ValueError(f"Normal geometric measurement differs at {key}")
    # A repeatable beam may still miss the independent Si resolution targets.
    if report.get("geometric_screen") != screen(report, MODE):
        raise ValueError("The Si [110] geometric screen does not match these arrivals")
    with np.load(directory / "paths.npz", allow_pickle=False) as paths:
        reached = paths["source_ids"][paths["groups"] == 3]
        if (str(paths["field_sha"]) != plan["field_sha256"] or not len(reached)
                or not np.isin(reached, ids).all()):
            raise ValueError("Default Normal display paths belong to a different trace")
    column = report["relative_crossovers"]
    if (report["gun_crossovers"]["status"] != "PASS" or column["status"] != "PASS"
            or sum(len(row["waist_z_mm"]) for row in column["intervals"].values()) != 4):
        raise ValueError("Default Normal crossover check failed")
    if directory.resolve() != preview_dir().resolve():
        _compare_preview(report, path)
    return report


def _compare_preview(report, path):
    """Compare physics, allowing round-off and different NPZ compression libraries."""
    saved = load_profile(preview_dir() / "result.json")
    for key in ("field_sha256", "gun_exit", "C2_transmitted", "sample", "source_sampling"):
        if report[key] != saved[key]:
            raise ValueError(f"Normal replay differs from the packaged run at {key}")
    for key in ("emitted_nA", "gun_exit_nA", "C2_transmitted_nA", "sample_nA"):
        if not np.isclose(report[key], saved[key], rtol=1e-10, atol=0):
            raise ValueError(f"Normal replay current differs from the packaged run at {key}")
    with np.load(preview_dir() / "landings.npz") as expected, np.load(path) as actual:
        for key in ("ray_ids", "parent_ids"):
            if not np.array_equal(actual[key], expected[key]):
                raise ValueError(f"Normal replay source mismatch at {key}")
        # Positions in m, slopes in radians. Compare each landing before projection.
        for key, atol in (("current_uA", 0.), ("energy_eV", 1e-6), ("entrance", [1e-11, 1e-11, 1e-9, 1e-9]),
                          ("end", [1e-13, 1e-13, 1e-9, 1e-9])):
            if (actual[key].shape != expected[key].shape
                    or not np.allclose(actual[key], expected[key], rtol=1e-10, atol=atol)):
                raise ValueError(f"Normal replay differs from the packaged landings at {key}")
