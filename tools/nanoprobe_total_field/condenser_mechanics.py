"""Build independent C1/C2 mechanical previews, STEP parts and matched magnetic checks.

Run from the repository root with PYTHONPATH=src. The destination must be new.
No operating point, pole geometry or excitation file is replaced.
"""

import argparse
from dataclasses import asdict, replace
import json
from math import fsum
from pathlib import Path
import tomllib

from temsim.cad.condenser_design import CartridgeDesign, PATENTS, build_condenser
from temsim.cad.condenser_view import render_html, render_sheet
from temsim.cad.section_step import export_step, section_volume_mm3
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.physics.condenser_geometry_study import Pack, compare, mesh_axes

if __package__:
    from .condenser_geometry_study import study
else:
    from condenser_geometry_study import study


def inputs(profile):
    """Use the verified assembly and winding positions, without reading an earlier study."""
    model = study(profile, meshes=())
    with input_file(profile, "column_manifest").open("rb") as stream:
        column = tomllib.load(stream)
    return column, model


def _steel(parts):
    return {s.key: s.shape["section_zr_mm"] for s in parts if s.material == "soft_magnetic"}


def _comparison(sections, model, pitches):
    packs = [Pack(**pack) for pack in model["packs_mm"]]
    params = {k: model[k] for k in ("exit_mm", "foil_mm", "energy_ev", "operating_points", "window_mm")}
    runs = []
    for pitch in pitches:
        axes = mesh_axes(sections, packs, pitch, 170.)
        results = {}
        for name, steel in sections.items():
            row = compare(axes, steel, packs, model["relative_permeability"], **params)
            results[name] = row
            print(f"{pitch:g} mm | {name} | condition {row['transfer'][0]['condition_number']:.5g}", flush=True)
        runs.append(dict(pitch_mm=pitch, nodes_rz=list(map(len, axes)), results=results))
    return dict(**params, relative_permeability=model["relative_permeability"],
                padding_mm=170., meshes=runs)


def _iron_volume(solids):
    return fsum(section_volume_mm3(s) for s in solids if s.material == "soft_magnetic") / 1000.


def generate(profile, destination, *, pitches=(1., .75)):
    """Write candidate solids and their provenance, with a final receipt after all checks."""
    if destination.exists():
        raise FileExistsError(destination)
    column, model = inputs(profile)
    design = CartridgeDesign()
    cases, margins = build_condenser(column, model, design)
    straight = replace(design, middle_waist_radius=0.)
    control = replace(straight, back_relief_radius=0.)
    solid_back = build_condenser(column, model, control)[0]["split"]
    narrow = replace(design, pole_bore_diameter=19.7)
    narrow_cases, narrow_margins = build_condenser(column, model, narrow)
    comparisons = {"installed": cases["installed"], "solid_back": solid_back,
                   "end_relief_only": build_condenser(column, model, straight)[0]["split"],
                   "bore_19_7": narrow_cases["split"], "candidate": cases["split"]}
    report = dict(schema="temsim-condenser-mechanics-v1",
                  scope="Local 0 to 300 mm. Concept study only. The tube and winding packs are envelopes.",
                  inputs={k: model[k] for k in ("solution_sha256", "geometry_sha256",
                          "electrode_request_sha256", "packs_mm", "trial_gaps_local_mm")},
                  column_sha256=profile["assets"]["column_manifest"]["sha256"],
                  references=PATENTS, design_mm=asdict(design), clearances_mm=margins,
                  narrow_bore_clearances_mm=narrow_margins,
                  iron_volume_cm3={k: _iron_volume(items) for k, items in comparisons.items()},
                  magnetic_check=_comparison({k: _steel(items) for k, items in comparisons.items()},
                                             model, pitches))
    destination.mkdir(parents=True, exist_ok=False)
    report["step"] = export_step(cases["split"], destination/"C1-C2.step")
    (destination/"C1-C2.html").write_text(render_html(cases), encoding="utf-8")
    render_sheet(cases, margins, destination/"C1-C2.png")
    report["parts"] = [asdict(item) for item in cases["split"]]
    with (destination/"C1-C2.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    args = parser.parse_args()
    limit_worker()
    result = generate(load_profile(args.profile), args.destination)
    print("Validated STEP solids", result["step"]["reimported_solid_count"])


if __name__ == "__main__":
    main()
