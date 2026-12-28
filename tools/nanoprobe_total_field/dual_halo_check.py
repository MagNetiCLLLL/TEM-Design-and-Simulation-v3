"""Cross-check the complete default B illumination against an independent transport and gun census."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem import normal_default as nd
from temsim.fem.profiles import default_fem_profile, load_profile

if __package__:
    from .normal_wave import _positions, _save, _sha
else:
    from normal_wave import _positions, _save, _sha


def verify_survivors(exits, arrivals, transport):
    """Join at the source identifier, before any display subsampling or detector losses."""
    ids = arrivals["ray_ids"]
    emitted = exits["source_ids"]
    if (not len(ids) or not len(emitted) or np.any(ids[1:] <= ids[:-1])
            or np.any(emitted[1:] <= emitted[:-1])):
        raise ValueError("Expected ordered, unique gun and specimen IDs")
    index = np.searchsorted(emitted, ids)
    if np.any(index >= len(emitted)) or not np.array_equal(emitted[index], ids):
        raise ValueError("A specimen electron did not pass the gun exit")
    for key in ("current_uA", "parent_ids"):
        if not np.array_equal(exits[key][index], arrivals[key]):
            raise ValueError(f"Gun and specimen differ in {key}")
    keys = ("ray_ids", "parent_ids", "current_uA", "energy_eV", "end", "axial_field_T")
    for key in keys:
        if not np.array_equal(arrivals[key], transport[key]):
            raise ValueError(f"Default and validation transport differ in {key}")
    return dict(gun_exit_matched=len(index), identical_arrays=list(keys))


def check(gui, independent, gun):
    profile = load_profile(default_fem_profile())
    reference = nd.verify(gui, profile, dual_gap=True)
    replay = load_profile(independent / "result.json")
    census = load_profile(gun / "gun.json")
    sampling = replay["source_sampling"]
    same = ("emitted", "gun_exit", "C2_transmitted", "sample", "field_sha256", "sample_z_mm",
            "source_sha256", "solution_sha256", "electrode_request_sha256")
    if (any(replay[k] != reference[k] for k in same)
            or replay["illumination"]["current_A"] != reference["illumination"]["current_A"]
            or replay["illumination"]["foil_diameter_um"] != nd.APERTURE_UM
            or sampling["seed"] != nd.SEED or sampling["azimuths"] != 1
            or replay["landings_sha256"] != _sha(independent/"landings.npz")
            or census["source_phase_current_sha256"] != reference["source_sha256"]
            or census["electrode_request_sha256"] != reference["electrode_request_sha256"]
            or census["exit_archive_sha256"] != _sha(gun/"exit.npz")
            or census["exit"] != reference["gun_beam"]
            or len(_positions(replay)) != 4):
        raise ValueError("Default, independent and gun records are inconsistent")
    with (np.load(gun/"exit.npz") as exits, np.load(gui/"landings.npz") as arrivals,
          np.load(independent/"landings.npz") as alternate):
        audit = verify_survivors(exits, arrivals, alternate)
        if (len(exits["source_ids"]) != reference["gun_exit"]
                or not np.isclose(exits["current_uA"].sum()*1000., replay["gun_exit_nA"],
                                  rtol=1.e-12, atol=0.)):
            raise ValueError("Incorrect gun current or number of gun exits")
    return dict(schema="normal-b-handoff-v1", **{k:reference[k] for k in same}, **audit,
                default_landings_sha256=reference["landings_sha256"],
                independent_landings_sha256=replay["landings_sha256"],
                exit_archive_sha256=census["exit_archive_sha256"],
                source_sampling=reference["source_sampling"], gun_exit_nA=replay["gun_exit_nA"],
                foil_diameter_um=nd.APERTURE_UM, waists_mm=_positions(replay),
                geometric_probe=replay["geometric_probe"], geometric_screen=reference["geometric_screen"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gui", type=Path, help="Default B replay directory")
    parser.add_argument("independent", type=Path, help="Matching single-azimuth normal_transport output")
    parser.add_argument("gun", type=Path, help="Output from gun_diagnostics")
    parser.add_argument("output", type=Path, help="New JSON record")
    args = parser.parse_args()
    report = check(args.gui, args.independent, args.gun)
    _save(args.output, report)
    print("Verified default specimen arrivals", report["geometric_probe"])


if __name__ == "__main__":
    main()
