"""Screen C1/C2 conjugates on the fixed mesh using a fresh regulated gun.

The paraxial selection preserves the beam radius at the C2 foil with a
small positive current margin. All scores require full-bandwidth propagation.
"""
from pathlib import Path
import json

import numpy as np
from scipy.optimize import brentq

from temsim.fem.illumination import Condenser, _pencil, set_lenses
from tools.nanoprobe_total_field.mg_match import (nf, normal_default, SplitCondenser, compose_field,
    effective_source_mm, input_file, restrict_aperture, illumination_mesh, read_lenses, metrics, trim,
    derivative, step, restore, configuration, COUNT, SEED)


def compare(cache, downstream, dest, targets):
    dest.mkdir(parents=True, exist_ok=False)
    profile = nf.load_profile(nf.default_fem_profile())
    illumination_mesh.verify_inputs(profile)
    mesh, table, *rays = nf.prepare_population(profile, angular=True, count=COUNT, seed=SEED, gun_cache=cache,
                                                record_gun=True, mg_feg=True)
    illumination_mesh.check_transport(mesh["z"], .5)
    rings = nf.load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, normal_default.APERTURE_UM)
    study = nf.WindowStudy(profile, table)
    split = SplitCondenser(profile, table, pitch_mm=normal_default.DUAL_PITCH_MM, return_plate=True)
    base = normal_default.dual_gap_drives(profile, downstream)
    lens = read_lenses(base)
    model = Condenser(study, table, split, effective_source_mm(rays[0]), energy_ev=300000.,
                      foil_mm=500*(foil["start_m"]+foil["stop_m"]),
                      surface_mm=profile["specimen_upper_surface_z_mm"], radius_mm=.05)
    def height(a, b):
        return _pencil(model.z[:model.foil+1], model.strength[:model.foil,:2], np.array([a, b]), model.start)[-1,0]
    fixed = height(lens["C1"], lens["C2"])
    for i, c2 in enumerate(targets):
        c1 = brentq(lambda a: height(a, c2)-fixed*.9995, -7.9, -6.8)
        drives = set_lenses(base, dict(C1=c1, C2=c2))
        print("Candidate", i, c1, c2, flush=True)
        field = compose_field(study, drives, split)
        trace, _, factors, current, _, _ = nf._relay(mesh, table, study, field, rays, drives, inner_solver=nf.InnerFit)
        trace.obs = np.searchsorted(trace.z, [1.448, 1.451, trace.z[-1]])
        fit = nf.Fit(trace, factors, current)
        fit.scale = nf.SCALE.copy()
        x = trim(fit, trace.start.copy())
        for j in range(5):
            print(i, j, metrics(fit, x), flush=True)
            d = configuration(profile, c1, c2, x)
            (dest/f"pair-{i}-{j}.json").write_text(json.dumps(d, indent=2)+"\n", encoding="utf8")
            if j == 4:
                break
            state = derivative(fit, x)
            delta = step(fit, state, 30.30, .022, .02, 1.35)
            delta *= min(1., .6/max(1.e-16, np.max(abs(delta))))
            x = restore(fit, x, state, delta)


if __name__ == "__main__":
    from argparse import ArgumentParser
    p = ArgumentParser(description=__doc__)
    for arg in ("cache", "downstream", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--targets", type=float, nargs="+", default=[-.80, -1.20, -1.55])
    compare(**vars(p.parse_args()))
