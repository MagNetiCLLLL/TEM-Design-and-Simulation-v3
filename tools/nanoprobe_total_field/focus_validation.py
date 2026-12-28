"""Paired nominal and refocused Normal wave measurements and physical through-focus scans."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from temsim.fem.diffraction import _spot as wave_spot
from temsim.fem.profiles import load_profile
from temsim.fem.resources import limit_worker

if __package__:
    from . import focus_figures, normal_column, normal_figures, normal_planes as planes, normal_wave as nw
    from .normal_focus_fit import PRIOR, rms_offset
    from .normal_transport import _objective_delta
else:
    import focus_figures, normal_column, normal_figures, normal_planes as planes, normal_wave as nw
    from normal_focus_fit import PRIOR, rms_offset
    from normal_transport import _objective_delta


def objective(relay):
    currents = load_profile(relay)["current_A"]
    drives = [v for key, v in currents.items() if key.startswith("objective_lens/")]
    if len(drives) != 2 or drives[0] != drives[1]:
        raise ValueError("Both original objective packs must be driven in series")
    return drives[0]


def population(root, shifted=False, *, alternate=False):
    """Use identical IDs, energy, current, entrance coordinates and integration order."""
    origin = root/"relay.json"
    relay = root/"shifted.json" if shifted else origin
    rays, item = nw.pool(root/"after", origin, unrotated=alternate)
    state = planes.prepare(relay)
    if shifted:
        if alternate:
            raise ValueError("Use the full matched population for the OL experiment")
        ends = []
        for entry, run in zip(item["validation"], item["source"]["runs"], strict=True):
            folder = root/"after"/str(entry["seed"])
            record = load_profile(folder/"result.json")
            other = record["shifted"]
            delta = _objective_delta(record["illumination"]["current_A"],
                                     {k:other["current_A"][k] for k in record["illumination"]["current_A"]})
            if (other["field_sha256"] != state.field_sha256 or other["relay_sha256"] != nw._sha(relay)
                    or other["objective_delta_A"] != delta or delta != objective(relay)-objective(origin)
                    or other["sample"] != run["sample"] or other["sample_nA"] != record["sample_nA"]
                    or other["relative_crossovers"]["status"] != "PASS" or len(other["waists_mm"]) != 4):
                raise ValueError("Incorrect series objective or shifted crossover record")
            with np.load(folder/"landings.npz", allow_pickle=False) as raw:
                end = raw["shifted_end"]
                if (float(raw["shifted_axial_field_T"]) != other["axial_field_T"]
                        or not np.isfinite(end).all() or end.shape != (run["sample"], 4)):
                    raise ValueError("Invalid shifted endpoints")
                ends.append(end)
            entry.update(waists_mm=other["waists_mm"], geometric_probe=other["geometric_probe"])
        rays.update(end=np.concatenate(ends), axial_field_T=other["axial_field_T"])
        item.update(field_sha256=state.field_sha256, relay_sha256=nw._sha(relay),
                    ray=nw.geometric_spot(rays["end"], rays["current_uA"], rays["parent_ids"]))
    if (state.field_sha256 != item["field_sha256"]
            or not np.isclose(rays["axial_field_T"], state.nodes([0.])[0, 0, 2], rtol=1.e-13, atol=1.e-14)):
        raise ValueError("Physical observation field does not match the trace")
    reference = PRIOR/("check_after" if alternate else "wave_after")/"report.json"
    if item["source"] != load_profile(reference)["source"]:
        raise ValueError("The beam changed relative to the previous Normal solution")
    item["ol_A"] = objective(relay)
    return rays, item, state


def center(state, rays):
    """Solve d <|r - <r>|²> / dz = 0 in the local field by tangent corrections."""
    w = rays["current_uA"]
    z = rms_offset(rays["end"], w)
    for _ in range(5):
        beam = planes.propagate(state, rays, z)
        dz = rms_offset(beam["end"], w)
        if abs(dz) < 1.e-7:
            return z, beam
        z += dz
    raise ValueError("The geometric RMS focus did not converge")


def scan(root, shifted):
    rays, row, state = population(root, shifted)
    target = load_profile(root/"calibration.json")["target_nm"] if shifted else 0.
    z, _ = center(state, rays)
    print("RMS center", z, flush=True)
    if abs(z-target) > 5.:
        raise ValueError("Physical focus far from target")
    offsets = np.unique(np.r_[np.arange(-100, 101, 5), np.arange(-4., 4.01, .5), -.25, .25])
    positions = np.unique(np.r_[z+offsets, target, 0.])
    checks = planes.audit(state, rays)
    table = planes.scan(state, rays, positions)
    spot = [r["ray"]["rms_radius_nm"] for r in table]
    if positions[int(np.argmin(spot))] != z:
        raise ValueError("Stationary plane is not the smallest RMS waist")
    result = dict(ol_A=row["ol_A"], center_nm=z, target_nm=target, rows=table,
                  checks=checks, source=row["source"], field_sha256=state.field_sha256,
                  landings_sha256=row["landings_sha256"], validation=row["validation"])
    nw._save(root/"analysis"/("shifted.json" if shifted else "reference.json"), result)
    print("Scanned", len(table), "surfaces", flush=True)


def wave(root, case):
    if case == "check":
        return nw.solve(root, "after", alternate=True)
    shifted = case in ("target", "moved")
    rays, row, state = population(root, shifted)
    if case in ("focused", "moved"):
        z, rays = center(state, rays)
    else:
        z = load_profile(root/"calibration.json")["target_nm"] if shifted else 0.
        if z:
            rays = planes.propagate(state, rays, z)
    row.update(dz_nm=z, specimen_z_mm=state.z_m*1.e3, observation_mm=state.z_m*1.e3+z*1.e-6,
               ray=nw.geometric_spot(rays["end"], rays["current_uA"], rays["parent_ids"]))
    return nw.evaluate(root/("wave_"+case), rays, row, case)


def checked(path):
    row = load_profile(path/"report.json")
    archive = path/"wave.npz"
    if row["wave_sha256"] != nw._sha(archive):
        raise ValueError("Modified wave intensity")
    with np.load(archive, allow_pickle=False) as data:
        x, im = data["x_nm"], data["intensity_uA"]
        result = wave_spot(x, im)
        if (any(abs(result[k]-row["wave"][k]) > 1.e-10 for k in ("d50_nm","d95_nm"))
                or abs(im.sum()*1.e6-row["source"]["sample_pA"]) > 1.e-8
                or str(data["field_sha256"]) != row["field_sha256"]
                or str(data["landings_sha256"]) != row["landings_sha256"]):
            raise ValueError("Wave archive does not match the stated results")
    return row


def compare(root):
    folder = root/"analysis"
    previous = checked(PRIOR/"wave_after")
    nominal = checked(root/"wave_after")
    pair = nw.paired(previous, nominal)
    nw._save(folder/"comparison.json", pair)
    normal_figures.draw_comparison(root, previous=PRIOR)
    normal_column.draw(root, previous=PRIOR)


def export_scan(result, output):
    """Keep signed coefficients and RMS residuals in explicitly labelled units."""
    with output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["setting", "OL_A", "z_mm", "from_surface_nm", "from_RMS_focus_nm",
                         "Bz_T", "C10_nm", "C30_um", "C50_mm", "order6_pm", "order7_pm", "order8_pm",
                         "threefold_pm", "sixfold_pm", "rms_radius_pm", "ray_D50_pm", "ray_D95_pm",
                         "ray_alpha95_mrad", "sample_pA"])
        for name in ("reference", "shifted"):
            data = result[name]
            for item in data["rows"]:
                g, ray = item["aberrations"], item["ray"]
                fit = g["polar"]["fits"]["9"]["terms"]
                writer.writerow([name, data["ol_A"], item["z_mm"], item["dz_nm"],
                                 item["dz_nm"]-data["center_nm"], item["axial_field_T"],
                                 fit["C10"]["value_nm"], fit["C30"]["value_nm"]*1.e-3,
                                 fit["C50"]["value_nm"]*1.e-6,
                                 *(g["order_rms_nm"][str(k)]*1.e3 for k in (6, 7, 8)),
                                 g["threefold_rms_nm"]*1.e3, g["sixfold_rms_nm"]*1.e3,
                                 *(ray[k]*1.e3 for k in ("rms_radius_nm", "d50_nm", "d95_nm")),
                                 ray["alpha95_mrad"], ray["sample_pA"]])


def finish(root):
    folder = root/"analysis"
    focused, moved = [checked(root/("wave_"+k)) for k in ("focused","moved")]
    nw.paired(focused, moved)
    nominal, target = [checked(root/("wave_"+k)) for k in ("after","target")]
    nw.paired(nominal, target)
    old, new = [checked(p/"check_after") for p in (PRIOR, root)]
    nw._save(folder/"unrotated.json", nw.paired(old, new))
    result = {k:load_profile(folder/(k+".json")) for k in ("reference", "shifted")}
    for side, fixed, opt in (("reference", nominal, focused), ("shifted", target, moved)):
        case = result[side]
        for measurement in (fixed, opt):
            plane, = [r for r in case["rows"] if r["dz_nm"] == measurement["dz_nm"]]
            if (case["source"] != measurement["source"] or case["field_sha256"] != measurement["field_sha256"]
                    or case["landings_sha256"] != measurement["landings_sha256"]
                    or abs(plane["ray"]["d50_nm"]-measurement["ray"]["d50_nm"]) > 1.e-10
                    or abs(plane["aberrations"]["polar"]["fits"]["9"]["terms"]["C50"]["value_nm"]
                           -measurement["aberrations"]["polar"]["fits"]["9"]["terms"]["C50"]["value_nm"]) > .01):
                raise ValueError("Independent focal measurements do not agree")
        case.update(wave_target=fixed["wave"], wave_rms=opt["wave"])
    result["displacement_nm"] = result["shifted"]["center_nm"]-result["reference"]["center_nm"]
    if abs(result["displacement_nm"]-result["shifted"]["target_nm"]) > .1:
        raise ValueError("Objective displacement outside tolerance")
    nw._save(folder/"focus.json", result)
    export_scan(result, folder/"focus.csv")
    focus_figures.draw(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case", choices=["after","target","focused","moved","check","reference","shifted",
                                         "compare","finish"])
    args = parser.parse_args()
    limit_worker()
    root, case = args.root, args.case
    (root/"analysis").mkdir(exist_ok=True)
    if case in ("reference", "shifted"):
        scan(root, case == "shifted")
    elif case == "compare":
        compare(root)
    elif case == "finish":
        finish(root)
    else:
        wave(root, case)


if __name__ == "__main__":
    main()
