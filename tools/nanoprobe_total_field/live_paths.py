"""Private FEM display worker. Retrace identified particles, never score a population."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from temsim.fem import normal_default as normal
from temsim.fem.illumination import restrict_aperture
from temsim.fem.illumination_mesh import check_transport, verify_inputs
from temsim.fem.profiles import input_file, load_profile
from temsim.fem.projection_state import freeze_projection
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_session import local_basis
from temsim.fem.projector_transport import ProjectorTransport
from temsim.fem.ray_paths import load_illumination_paths
from temsim.fem.resources import limit_worker
from temsim.fem.split_condenser import SplitCondenser
from temsim.fem.window_study import WindowStudy

if __package__:
    from .gun_exit_cache import GunSession
    from .population_trace import GUN_STEP_SCALE, prepare_population
    from .live_column import LiveColumn
else:
    from gun_exit_cache import GunSession
    from population_trace import GUN_STEP_SCALE, prepare_population
    from live_column import LiveColumn


class LivePaths:
    """One immutable source/geometry. All paths are full-grid numerical trajectories."""

    def __init__(self, manifest, incident, projection, gun, basis, sa):
        profile = load_profile(manifest)
        report, arrivals = trial_trace(incident, profile)
        plan = report["illumination"]
        if verify_inputs(profile) != plan["mesh_lock"]:
            raise ValueError("Changed illumination mesh")
        receipt = load_profile(projection / "projection.json")
        if (receipt.get("incident_landings_sha256") != report["landings_sha256"]
                or receipt["incident_sha256"] != report["field_sha256"]):
            raise ValueError("Mismatched launch")
        frozen = freeze_projection(receipt)
        self.amps = frozen["currents_a"]
        with local_basis(basis):
            self.base, _ = solve_projector(
                profile, report, frozen["mode"], frozen["detector"], selected_area_um=sa,
                held_projection=frozen, retain_linear_basis=True)
        self.field, self.divisions = self.base.linear_basis
        self.relay = self.base
        self.current = self.amps
        beam = load_illumination_paths(incident, report)
        self.ids = beam.source_ids[beam.groups == 3]
        ii = np.searchsorted(arrivals["ray_ids"], self.ids)
        if not len(ii) or not np.array_equal(arrivals["ray_ids"][ii], self.ids):
            raise ValueError("Lost display IDs")
        self.original = (arrivals["end"][ii], arrivals["energy_eV"][ii], beam.xy_mm[beam.groups == 3])
        self.plan = plan
        self.fixed = profile, gun
        self.bundle = None
        self.last = (plan["current_A"], self.original)
        check = self.trace(plan["current_A"], self.amps)
        with np.load(projection / "paths.npz", allow_pickle=False) as saved:
            if not all(np.array_equal(check[k], saved[k], equal_nan=True)
                       for k in ("source_ids", "z_mm", "xy_mm", "hit")):
                raise ValueError("Display worker and full projected paths disagree")
        with np.load(incident / "paths.npz", allow_pickle=False) as saved:
            self.column_z = saved["z_mm"]

    def prepare_column(self):
        plan = self.plan
        profile, gun = self.fixed
        regulated = normal.MG_RELAY in (plan.get("relay_id"), plan.get("trimmed_from"))
        mesh, table, exits, entering, *_ = prepare_population(
            profile, angular=True, count=plan["count"], seed=plan["seed"], record_gun=True,
            gun_cache=GunSession(gun, read_only=True), mg_feg=regulated)
        check_transport(mesh["z"], GUN_STEP_SCALE)
        ii = np.searchsorted(entering, self.ids)
        if not np.array_equal(entering[ii], self.ids):
            raise ValueError("Unmatched gun exits")
        request = load_profile(input_file(profile, "electrodes"))["request"]
        foil, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
        restrict_aperture(mesh, foil, plan["foil_diameter_um"])
        study = WindowStudy(profile, table)
        split = SplitCondenser(profile, table, pitch_mm=normal.DUAL_PITCH_MM, session=gun)
        observations = np.searchsorted(mesh["z"]*1000, self.column_z)
        if not np.array_equal(mesh["z"][observations]*1000, self.column_z):
            raise ValueError("Observation planes changed")
        self.bundle = LiveColumn(mesh, exits[ii], observations, study, split, plan["round_only"])
        check = self.column(plan["current_A"])
        if not all(np.array_equal(x, y, equal_nan=True) for x, y in zip(check, self.original, strict=True)):
            raise ValueError("Display worker and full column paths disagree")

    def column(self, currents):
        end, energy, paths = self.bundle.trace(currents)
        prefix = self.original[2][:, :-len(self.column_z)]
        return end, energy, np.concatenate((prefix, paths*1000.), axis=1)

    def trace(self, currents, amps):
        if currents == self.plan["current_A"]:
            beam = self.original
        elif currents == self.last[0]:
            beam = self.last[1]
        else:
            if self.bundle is None:
                raise ValueError("Display IDs require full column transport")
            beam = self.column(currents)
            self.last = currents, beam
        end, energies, upstream = beam
        if amps != self.current:
            if (amps.keys() != self.amps.keys() or amps["OL"] != self.amps["OL"]
                    or not np.isfinite(list(amps.values())).all()):
                raise ValueError("Invalid live projector")
            self.relay = (self.base if amps == self.amps else
                          ProjectorTransport(self.field, self.base.geometry, amps, subdivide=self.divisions))
            self.current = amps
        states = end.copy()
        states[:, :2] *= 1.e3
        result = self.relay.trace(states, energies, keep=len(self.ids), check_turns=True)
        return dict(upstream=upstream, z_mm=result.z_mm, xy_mm=result.xy_mm,
                    hit=result.hit, source_ids=self.ids)


def main():
    folder = Path(sys.argv[1])
    request = json.loads(sys.stdin.readline())
    limit_worker(wait_for_capacity=True)
    session = LivePaths(*(Path(p) for p in request["paths"]), request["sa"])
    print("RELAY_READY", flush=True)
    try:
        session.prepare_column()
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        session.bundle = None
        print(f"Column display unavailable: {exc}", flush=True)
    print("PATHS_READY", int(session.bundle is not None), flush=True)
    for line in sys.stdin:
        cmd = json.loads(line)
        start = time.perf_counter()
        try:
            data = session.trace(cmd["currents"], cmd["amps"])
            path = folder / "rays.npz"
            np.savez(path, **data)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            print("PATHS", cmd["serial"], digest, time.perf_counter()-start, flush=True)
        except (ValueError, ArithmeticError, OSError, KeyError) as exc:
            print("NO_PATHS", cmd["serial"], str(exc), flush=True)


if __name__ == "__main__":
    main()
