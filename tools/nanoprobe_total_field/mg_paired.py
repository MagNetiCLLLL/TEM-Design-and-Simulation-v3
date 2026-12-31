"""Paired object-plane verification with the original Normal B relay.

Reintegrate the original column on the very same gun exits and physical
stops. Check admission by source ID and current, not just by particle count.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem import illumination_mesh, normal_default
from temsim.fem.illumination import compose_field, restrict_aperture
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.split_condenser import SplitCondenser
from temsim.fem.window_study import WindowStudy
from temsim.physics.fem_column_geometry import foil_intervals
from temsim.physics.fem_source_sampling import landing_metrics
from tools.nanoprobe_total_field.population_trace import _column, _metrics, prepare_population


def check(cache, beam, *, map_file=None):
    profile = load_profile(default_fem_profile())
    report = load_profile(beam / "result.json")
    count, seed = report["emitted"], report["illumination"]["seed"]
    normal_default.verify(beam, profile, dual_gap=True, emitted=count, seed=seed, mg_feg=True)
    lock = illumination_mesh.verify_inputs(profile)
    mesh, table, exits, entering, weights, parents = prepare_population(
        profile, angular=True, count=count, seed=seed, gun_cache=cache, record_gun=True, mg_feg=True)
    illumination_mesh.check_transport(mesh["z"], .5)
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [f for f in rings if f["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, normal_default.APERTURE_UM)
    split = SplitCondenser(profile, table, pitch_mm=normal_default.DUAL_PITCH_MM, return_plate=True)
    old = normal_default.dual_gap_drives(profile)
    field = compose_field(WindowStudy(profile, table), old, split)
    mesh["capture_normal_entrance"] = True
    last = foil_intervals(mesh["z"], foil)[-1]
    planes = np.array([0, last+1, len(mesh["z"])-1])
    end, loss, _ = _column(mesh, field, exits, planes)
    before = _metrics(end, loss, last, entering, weights, parents)
    ids = entering[loss == -1]
    with np.load(beam / "landings.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ray_ids"], ids)
        np.testing.assert_array_equal(f["current_uA"], weights[ids])
        np.testing.assert_array_equal(f["parent_ids"], parents[ids])
        current = landing_metrics(f["end"], f["current_uA"], f["parent_ids"])
        if map_file is not None:
            maps = {}
            for label, xy in (("before", end[loss == -1, :2]), ("after", f["end"][:, :2])):
                weight = weights[ids] / weights[ids].sum()
                centered = (xy - weight @ xy) * 1.e9
                diameter = 2 * np.linalg.norm(centered, axis=1)
                limit = 46. if label == "before" else .72
                edges = np.linspace(-limit, limit, 202)
                maps[label], _, _ = np.histogram2d(*centered.T, bins=edges, weights=weight)
                maps[label + "_edges_nm"] = edges
                bins = np.r_[0., np.geomspace(.001, 200., 1501)]
                maps[label + "_fraction"] = np.cumsum(np.histogram(diameter, bins, weights=weight)[0])
            with map_file.open("xb") as fp:
                np.savez_compressed(fp, **maps, diameter_nm=bins[1:])
    if current != report["geometric_probe"] or before["sample_nA"] != report["sample_nA"]:
        raise ValueError("Object-plane metric or current mismatch")
    return dict(seed=seed, mesh_lock=lock, before_A=old, before=before, after=current,
                common_ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                common_currents_sha256=hashlib.sha256(weights[ids].astype("<f8").tobytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "beam", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--map-file", type=Path)
    args = p.parse_args()
    limit_worker()
    data = check(args.cache, args.beam, map_file=args.map_file)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    print("Identical sample IDs and currents", data["after"]["sample"], data["after"]["sample_pA"], "pA")
