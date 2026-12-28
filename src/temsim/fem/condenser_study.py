"""Extract verified winding packs, pole contours and linear material for C1/C2."""
from dataclasses import asdict
import tomllib

from temsim.fem.profiles import (
    input_file, load_profile, validate_active_fem_profile, validate_gun_handoff,
)
from temsim.fem.lens_scan_fields import lens_currents
from temsim.physics.condenser_geometry_study import Pack, compare, mesh_axes, variants
from temsim.physics.hard_edge_lens import decay_length_mm

LENSES = ("condenser_lens_1", "condenser_lens_2")
REGIONS = {
    "yoke1": "condenser_lens_1_yoke/body", "yoke2": "condenser_lens_2_yoke/body",
    "end1": "condenser_lens_1_end_plate/body", "end2": "condenser_lens_2_end_plate/body",
    "carrier1": "c1_c2_pole_piece_cartridge/c1_carrier",
    "carrier2": "c1_c2_pole_piece_cartridge/c2_carrier",
    "pole1": "condenser_lens_1_lower_pole/body", "pole2": "condenser_lens_2_upper_pole/body",
}


def study(profile, meshes=((2., 170.), (1., 170.), (.75, 170.), (1., 340.))):
    validate_active_fem_profile(profile)
    exit_mm = validate_gun_handoff(profile)
    geometry = load_profile(input_file(profile, "geometry_recipe"))
    solution = load_profile(input_file(profile, "solution_receipt"))
    electrodes = load_profile(input_file(profile, "electrodes"))
    if (geometry["current_A"] != profile["current_A"]
            or geometry["installed_geometry"] != profile["installed_geometry"]
            or solution["solution_sha256"] != profile["solution_sha256"]
            or electrodes["request_sha256"] != profile["electrode_request_sha256"]):
        raise ValueError("Geometry, solution or electrodes do not match the working point")
    if solution["material_model"] != "linear" or solution["region_relative_permeability"]:
        raise ValueError("Need the same linear iron permeability throughout the projected section")
    mu_r = solution["linear_relative_permeability"]["armco_pure_iron"]
    recipe = geometry["recipe"]
    solids = {geometry["region_names"][int(s["name"][1:])]: s for s in recipe["solids"]}
    installed = {}
    for key, name in REGIONS.items():
        row = solids[name]
        if row["material"] != "armco_pure_iron" or row["shape"]["kind"] != "revolve":
            raise ValueError(f"Cannot project {name} as rotationally symmetric iron")
        installed[key] = row["shape"]["section_zr_mm"]

    packs = []
    for lens in LENSES:
        source, = [v for k, v in recipe["sources"].items() if k.startswith(lens+"/")]
        if source["kind"] != "round" or len(source["intervals"]) != 1:
            raise ValueError("Expected a single round winding per condenser")
        packs.append(Pack(*source["intervals"][0], source["inner"], source["outer"], source["turns"]))

    # Centre the trial gaps at the individual lens references. Do not import
    # any alternative mode currents or substitute an analytical field.
    with input_file(profile, "column_manifest").open("rb") as stream:
        parts = {part["key"]: part for part in tomllib.load(stream)["parts"]}
    gaps = []
    for name in LENSES:
        centre = parts[name]["optical_reference_local_z_mm"]
        half = parts[name]["pole_gap_mm"]/2
        gaps.append((centre-half, centre+half))
    sections = variants(installed, packs, gaps)
    request = electrodes["request"]
    foil = next(r for r in request["rings"] if r["key"] == "condenser_aperture_2")
    bore = min(r for key in ("pole1", "pole2") for _, r in installed[key])
    fringe = decay_length_mm(bore, profile["refinement"]["hard_edge"]["residual_fraction"])
    c1, c2 = [lens_currents(profile)[key] for key in LENSES]
    settings = dict(exit_mm=exit_mm, foil_mm=500*(foil["start_m"]+foil["stop_m"]),
                    window_mm=[gaps[0][0]-fringe, gaps[1][1]+fringe],
                    energy_ev=request["high_tension_v"], operating_points=[[c1, c2], [c1, c2-.5]])
    cases = []
    for pitch, padding in meshes:
        axes = mesh_axes(sections, packs, pitch, padding)
        results = {key: compare(axes, section, packs, mu_r, **settings)
                   for key, section in sections.items()}
        cases.append(dict(pitch_mm=pitch, padding_mm=padding, nodes_rz=list(map(len, axes)), results=results))
    return dict(schema="isolated-condenser-geometry-study-v1",
                scope="Linear axisymmetric design study only. No full-column fields or working points.",
                solution_sha256=profile["solution_sha256"], geometry_sha256=geometry["geometry_sha256"],
                electrode_request_sha256=profile["electrode_request_sha256"],
                relative_permeability=mu_r, packs_mm=[asdict(p) for p in packs],
                sections_local_zr_mm=sections, trial_gaps_local_mm=gaps, **settings, cases=cases)
