"""Match installed gun and column materials and windings to their FEM regions."""

import hashlib
import json

import numpy as np

from native_paths import ROOT
from temsim.cad.catalog import part_solids
from temsim.cad.round_lenses import round_lens_solids
from temsim.cad.stage_holder import is_objective_bridge
from temsim.cad.round_winding import round_winding_envelope
from temsim.module_manifest import read_document
from temsim.multipole_winding import multipole_winding_definition
from temsim.part_materials import material_for_region, material_region_key
from temsim.transverse_winding import transverse_winding_definition


def digest(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()


def hard_edge_solids(row, parts):
    """Omit the lateral mounting port only where the round return was cut for access.

    Use the current uncut section so edits to iron radii and axial spans still
    invalidate an old recipe. Preserve functional bores and multipole geometry.
    """
    if is_objective_bridge(row):
        return round_lens_solids(row, parts)
    return part_solids(row, parts)


def installed_gun_magnetic_regions():
    """Map active gun B-H solids to column-local coordinates from the installed FEG."""
    from temsim.gun_accelerator_geometry import accelerator_outer_annuli
    from temsim.gun_module_length import installed_gun_exit_mm
    from temsim.gun_accelerator_pose import accelerator_axial_offset_mm
    from temsim.magnetic_materials import reference_materials

    gun = read_document(ROOT / "configs/instruments/gun/FEG.toml")
    accelerator = next(p for p in gun["parts"] if p["key"] == "feg_accelerator")
    origin = installed_gun_exit_mm(gun)
    origin -= accelerator_axial_offset_mm(accelerator)
    magnetic_keys = {m["key"] for m in reference_materials()}
    active = {}
    for annulus in accelerator_outer_annuli(accelerator):
        if annulus.material_key not in magnetic_keys:
            continue
        lo, hi = float(annulus.start_mm - origin), float(annulus.stop_mm - origin)
        ri, ro = float(annulus.inner_radius_mm), float(annulus.outer_radius_mm)
        key = accelerator["key"] + "/" + annulus.region
        active[key] = (annulus.material_key, dict(kind="revolve",
                   section_zr_mm=[[lo, ri],[lo, ro],[hi, ro],[hi, ri]]))
    return active


def installed_cad(recipe, region_names, *, refresh=False, column=None):
    """Read installed winding geometry and B-H solids. Refresh only new input recipes."""
    from temsim.gun_module_length import installed_gun_exit_mm
    from temsim.magnetic_materials import reference_materials

    if float(recipe.get("gun_exit_from_tip_mm", 450.0)) != installed_gun_exit_mm():
        raise ValueError("The archived magnetic gun exit differs from the installed module")
    config = ROOT / "configs/instruments"
    if column is None:
        column = read_document(config / "column/C3_ProbeCorrector.toml")
    else:
        from temsim.module_manifest import validate_document
        validate_document(column)
    recording = read_document(config / "project_and_recording_system/NoEnergyFilter.toml")
    offset = column["ports"]["exit"]["local_z_mm"] - recording["ports"]["entrance"]["local_z_mm"]
    column_parts = {row["key"]: row for row in column["parts"]}
    meshes = {region_names[int(s["name"][1:])]: s for s in recipe["solids"]}
    curves = {m["key"]: m for m in reference_materials()}
    curves.update({s["material"]: s["curve"] for s in recipe["solids"]})
    windings = recipe["sources"]
    checked, solids, omitted = set(), set(), []
    for name, (material, shape) in installed_gun_magnetic_regions().items():
        if name not in meshes:
            omitted.append(name)
            continue
        if (meshes[name]["material"] != material or digest(meshes[name]["shape"]) != digest(shape)
                or meshes[name].get("field_region") != name):
            raise ValueError(f"Different magnetic gun geometry or material for {name}")
        solids.add(name)
    for document, shift in ((column, 0.), (recording, offset)):
        parts = {row["key"]: row for row in document["parts"]}
        for key, row in parts.items():
            if row.get("mechanical_profile") == "magnetic_excitation_coil":
                bundle = round_winding_envelope(row, parts)
                owner = row["field_source_key"]
                keys = [k for k in windings if k.split("/")[0] == owner and windings[k]["kind"] == "round"]
                keys.sort(key=lambda k: windings[k]["intervals"][0][0])
                for k, limits, turns in zip(keys, bundle["intervals_mm"], row["winding_interval_turn_counts"], strict=True):
                    w = windings[k]
                    if refresh:
                        new_limits = (np.asarray(limits) + shift).tolist()
                        if not np.allclose(w["intervals"][0], new_limits, atol=1e-8, rtol=0):
                            w["intervals"] = [new_limits]
                        for name, value in (("inner", bundle["inner_diameter_mm"]/2),
                                            ("outer", bundle["outer_diameter_mm"]/2), ("turns", turns)):
                            if not np.isclose(w[name], value, atol=1e-8, rtol=0):
                                w[name] = value
                    np.testing.assert_allclose(w["intervals"][0], np.asarray(limits) + shift, atol=1e-8, rtol=0)
                    np.testing.assert_allclose([w["inner"]*2, w["outer"]*2, w["turns"]],
                                               [bundle["inner_diameter_mm"], bundle["outer_diameter_mm"], turns],
                                               atol=1e-8, rtol=0)
                    checked.add(k)
            for body in hard_edge_solids(row, parts):
                full = key + "/" + body.region
                assignment = (material_for_region(row, body.region)
                              if material_region_key(row, body.region) is not None else None)
                magnetic = assignment["magnetic_response"] == "bh" if assignment else body.material == "soft_magnetic"
                if refresh and not magnetic:
                    if full in meshes:
                        recipe["solids"].remove(meshes.pop(full))
                    continue
                if refresh:
                    material = assignment["material_key"] if assignment else "armco_pure_iron"
                    shape = dict(body.shape)
                    if shift:
                        if shape["kind"] != "revolve":
                            raise ValueError(f"Unsupported translated recording-system solid: {full}")
                        shape["section_zr_mm"] = (np.asarray(shape["section_zr_mm"]) + [shift, 0]).tolist()
                    if full not in meshes:
                        if full not in region_names:
                            region_names.append(full)
                        meshes[full] = {"name": f"s{region_names.index(full)}", "shape": shape}
                        recipe["solids"].append(meshes[full])
                    expected = meshes[full]
                    if shape["kind"] == expected["shape"]["kind"] == "revolve":
                        first = np.asarray(shape["section_zr_mm"])
                        old = np.asarray(expected["shape"]["section_zr_mm"])
                        if first.shape != old.shape or not np.allclose(first, old, atol=1e-8, rtol=0):
                            expected["shape"] = shape
                    else:
                        expected["shape"] = shape
                    expected.update(material=material, curve=curves[material])
                if full not in meshes:
                    if (assignment and assignment["magnetic_response"] == "bh") or (
                            not assignment and body.material == "soft_magnetic"):
                        omitted.append(full)
                    continue
                expected = meshes[full]
                if (assignment and assignment["magnetic_response"] != "bh") or (
                    expected["material"] != (assignment["material_key"] if assignment else "armco_pure_iron")
                ):
                    raise ValueError(f"Different material assignment for {full}")
                shape = body.shape
                if shape["kind"] == "revolve":
                    np.testing.assert_allclose(np.asarray(shape["section_zr_mm"]) + [shift, 0],
                                               expected["shape"]["section_zr_mm"], atol=1e-8, rtol=0)
                elif shift != 0 or digest(shape) != digest(expected["shape"]):
                    raise ValueError(f"Different solid geometry for {full}")
                solids.add(full)
    for key in ("probe_hp1_hexapole", "probe_hp2_hexapole", "probe_hpol_hexapole",
                "probe_hpc_hexapole", "probe_qpol_quadrupole", "beam_deflector", "ac_deflector"):
        dipole = key in ("beam_deflector", "ac_deflector")
        get = transverse_winding_definition if dipole else multipole_winding_definition
        winding = get(column_parts[key], column_parts)
        if key in ("probe_hp1_hexapole", "probe_hp2_hexapole"):
            channels = [(key, winding["coils"])]
        elif dipole:
            channels = [(f"entrance{i}{axis}" if key == "beam_deflector" else f"ac/{i}/{axis}",
                         [c for c in winding["coils"] if c["group"] == axis and c["station_index"] == i])
                        for i in (0, 1) for axis in "xy"]
        else:
            channels = [("qpol" + axis if "qpol" in key else key + "_" + axis,
                         [c for c in winding["coils"] if c["group"] == axis]) for axis in "xy"]
        for channel, paths in channels:
            stored = windings[channel]
            if refresh:
                stored.update(turns=winding["turn_count_per_coil"], coils=paths)
            if stored["turns"] != winding["turn_count_per_coil"] or digest(paths) != digest(stored["coils"]):
                raise ValueError(f"Different winding geometry or turns for {channel}")
            checked.add(channel)
    if refresh:
        # A refreshed recipe follows the installed CAD: drop solids of removed parts.
        for stale in sorted(set(meshes) - solids):
            recipe["solids"].remove(meshes.pop(stale))
    if set(meshes) != solids or set(windings) != checked:
        raise ValueError("Unmatched CAD regions or winding channels")
    return dict(matched_windings=len(checked), matched_solids=len(solids),
                additional_CAD_BH_or_soft_magnetic_regions=sorted(omitted))
