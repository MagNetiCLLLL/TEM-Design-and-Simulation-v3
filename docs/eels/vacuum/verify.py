"""Recount three vacuum exposures and compare the empty plane with incident rays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from temsim.fem import eels_joint, eels_mesh, eels_vacuum
from temsim.fem.eels_transport import EVENTS
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from tools.nanoprobe_total_field.eels_audit import recount
from tools.nanoprobe_total_field.eels_column import load_column


def check(root):
    column, beam = load_column(root / "column")
    source, rays = trial_trace(root / "column-illumination", load_profile(default_fem_profile()))
    if not eels_vacuum.is_vacuum(column) or column["incident_sha256"] != source["landings_sha256"]:
        raise ValueError("Wrong launch or a specimen is present")
    # Check even electrons that may be stopped after the object plane.
    for key, original in (
        ("specimen_out_mm", rays["end"] * [1000, 1000, 1, 1]),
        ("specimen_incident_ev", rays["energy_eV"]),
        ("specimen_ids", rays["ray_ids"]),
        ("specimen_current_uA", rays["current_uA"]),
    ):
        np.testing.assert_array_equal(beam[key], original)
    result = {
        "populations": {k: column[k] for k in ("emitted", "gun_exit", "C2_transmitted", "sample", "passed_projector")},
        "object_plane_pA": column["sample_pA"],
        "projector_pA": column["passed_projector_pA"],
        "projector_stops": column["blocked"],
        "reference_ev": column["reference_ev"],
        "unchanged_phase_space": True,
        "illumination_mesh": column["illumination_mesh"]["mesh_sha256"],
        "projector_mesh": column["projector"]["mesh"]["mesh_sha256"],
        "runs": {},
    }
    active = None
    for name in ("high", "open", "survey"):
        r, a = eels_joint.load_result(root / name)
        if (
            r["column"] != column or not eels_mesh.fixed_column(column)
            or not eels_mesh.is_fixed(r["field"]) or r["slit_ev"] is not None
            or r["field"]["digest"] != result.setdefault("field", r["field"]["digest"])
        ):
            raise ValueError("Expected matched source, relay and spectrometer field bases")
        for key in ("entrance", "source_ids", "energy_ev", "current_uA", "specimen_out_mm"):
            np.testing.assert_array_equal(beam[key], a[key])
        hit = a["pixel"] >= 0
        if name == "high":
            if r.get("guard_gap_mm") != 0.022:
                raise ValueError("Expected a 22 µm high-dispersion guard")
            active = a, r["drives_a"]
            near_peak = hit & (np.abs(a["loss_axis_ev"][a["pixel"]] - r["sensor"]["peak_ev"]) <= 0.005)
            if near_peak.any():
                result["peak_window_hits"] = int(near_peak.sum())
                result["peak_window_median_reference_minus_incident_ev"] = float(
                    np.median(column["reference_ev"] - a["incident_ev"][near_peak])
                )
        if name == "open":
            previous, currents = active
            if r["drives_a"] != currents or r.get("guard_gap_mm") is not None:
                raise ValueError("Expected unchanged high-dispersion currents with blades withdrawn")
            guarded = previous["pixel"] >= 0
            np.testing.assert_array_equal(a["pixel"][guarded], previous["pixel"][guarded])
            result["extra_hits_with_open_blades"] = int(np.count_nonzero(hit & ~guarded))
            stopped = previous["event"] == EVENTS.index("slit")
            result["formerly_stopped_by_guard"] = {
                status: int(np.sum(stopped & (a["event"] == j))) for j, status in enumerate(EVENTS)
            }
            result["same_pixels_and_readout"] = all(
                np.array_equal(previous[key], a[key]) for key in ("pixel", "counts", "psf_e", "readout_e")
            )
            left_edge = -r["pitch_um"] * r["pixels"] * 0.0005
            result["left_of_active_strip"] = int(np.sum(a["detector_x_mm"] < left_edge))
            result["left_edge_mm"] = left_edge
        current = {
            event: float(a["current_uA"][a["event"] == j].sum() * 1e6)
            for j, event in enumerate(EVENTS)
        }
        np.testing.assert_allclose(sum(current.values()), column["passed_projector_pA"], rtol=1e-12)
        stats = recount(r, a)
        np.testing.assert_allclose(stats["total_pA"], current["detected"], rtol=1e-12)
        result["runs"][name] = dict(
            stats, pA_by_event=current, half_span_ev=r["measurement"]["half_span_ev"],
            peak_ev=r["sensor"]["peak_ev"], dispersion_um_ev=r["dispersion_um_ev"],
            slit_gap_um=r["slit_gap_um"], passed_slit=r["passed_slit"], at_slit=r["at_slit"],
            entered=r["entered"], detector_path_mm=float(a["z_mm"][-1] + a["s_mm"][-1]),
            median_abs_energy_error_ev=r["measurement"].get("median_abs_energy_error_ev"),
        )
        if name == "high":
            with (root / "spectrum.csv").open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(["channel", "calibrated", "reference_minus_kinetic_eV", "hits", "pA",
                                 "psf_e", "read_noise_e", "readout_e"])
                writer.writerows(zip(range(len(a["counts"])), a["calibrated"], a["loss_axis_ev"],
                                     a["counts"], a["weighted_counts"] * 1e6, a["psf_e"], a["noise_e"],
                                     a["readout_e"], strict=True))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    folder = parser.parse_args().root
    report = json.dumps(check(folder), allow_nan=False, indent=2)
    (folder / "verification.json").write_text(report + "\n", encoding="utf8")
    print(report)
