"""Resolved mechanical register. Work one analytic part at a time, without field solves or meshing."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re
import tomllib

from temsim import module_manifest, shared_tip, subassemblies
from temsim.cad.catalog import posed_solids
from temsim.cad.column_checks import check_column
from temsim.cad.fit_trials import holder_checks
from temsim.cad.recording_checks import check_recording
from temsim.cad.source_checks import check_source
from temsim.cad.stage_holder import physical_liner_rows
from temsim.cad.vacuum_tube import PROFILE, SLOT_KEYS
from temsim.component_representation import is_reference_without_material, non_material_role
from temsim.detector.eds_geometry import EDS_DETECTOR_DEFINITION_FIELD, resolve_eds_detector_part_data
from temsim.dimension_audit import audit_document
from temsim.magnetic_geometry import annular_material_intervals_mm
from temsim.manifest_editor import ManifestEditor
from temsim.part_materials import material_catalog, material_region_key, validated_material_regions
from temsim.paths import INSTRUMENT_CONFIG_ROOT


_CHECKS = {"gun": check_source, "beam_blanker": check_source, "column": check_column,
           "project_and_recording_system": check_recording}
_MATERIAL_FIELDS = {"material_class", "aperture_plate_material", "tip_material",
                    "mechanical_cartridge_spacer_material"}
_DIMENSION = re.compile(r"_(?:mm[23]?|um|nm|m|deg|rad|mrad|px|sr|count|counts|turns)$")


def _fields(row):
    """Preserve units and vector/profile arrays, including non-axial filter coordinates."""
    return {name: value for name, value in row.items()
            if (_DIMENSION.search(name) or name in {"model_3d", "winding_wire_gauge",
                                                     "path_reference", "branch_path_only", "tip_particle_model",
                                                     "path_segment", "optical_path_segment",
                                                     "mechanical_part_role", "detector_technology"})
            and value is not None}


def _sources(row):
    return {name: value for name, value in row.items()
            if name.endswith(("_status", "_source", "_source_urls", "_source_url"))}


def _assignment(snapshot):
    return {k: snapshot[k] for k in ("material_key", "label", "magnetic_response",
                                     "relative_permeability", "scope", "linear_source", "source")
            if k in snapshot}


def _native(row, rows, assignments):
    """Aggregate turns without duplicating thousands of wire-centre coordinates in the report."""
    groups = Counter()
    evidence = set()
    seen = set()
    for spec in posed_solids(row, rows):
        region = spec.region
        domain = material_region_key(row, region) if assignments else None
        if domain is not None and domain not in assignments and domain != "terminal_tube":
            domain = "body" if "body" in assignments else None
        if domain in assignments:
            seen.add(domain)
            grade = assignments[domain]["material_key"]
        else:
            grade = ""
        if region.startswith("winding_turn_"):
            region = re.sub(r"_[0-9]{6}$", "_*", region)
        groups[region, spec.material, grade, spec.status, spec.shape["kind"]] += 1
        evidence.update(str(value) for value in spec.evidence if value)
    result = [dict(region=k, material=m, assignment=g, status=s, shape=shape, count=n)
              for (k, m, g, s, shape), n in groups.items()]
    # The terminal tube is constructed later, with the physical liner segments.
    return result, sorted(evidence), sorted(set(assignments)-seen-{"terminal_tube"})


def part_record(row, rows, origin, links=()):
    assigned = validated_material_regions(row)
    groups, evidence, missing = _native(row, rows, assigned)
    profile = row.get("mechanical_profile", "")
    role = non_material_role(row)
    if row["key"] == "sample":
        kind = "specimen_envelope"
    elif is_reference_without_material(row):
        kind = role
    elif role and groups:
        kind = "winding_only"
    elif profile == "magnetic_lens_assembly" and not groups:
        kind = "assembly"
    elif groups:
        kind = "material"
    else:
        kind = "no_independent_solid"
    interval = annular_material_intervals_mm(row, rows.get(row.get("parent_key"), {}))
    return dict(key=row["key"], name=row["name"], parent=row.get("parent_key", ""),
                branch=row.get("branch", ""), profile=profile, role=kind,
                definition=origin, dependencies=list(links), dimensions=_fields(row),
                material_intervals_mm=interval, declared={k: row[k] for k in sorted(_MATERIAL_FIELDS) if k in row},
                assignments={k: _assignment(v) for k, v in assigned.items()}, unmatched=missing,
                cad=groups, cad_sources=evidence, declarations=_sources(row))


def _assembly_record(assembly):
    liners = []
    for index, r in enumerate(physical_liner_rows(assembly), 1):
        # A drift may have several segments with identical keys. Retain every span.
        items = [(spec.region, spec.material) for spec in posed_solids(r, {})]
        if not items:
            raise ValueError(f"No material for liner {r['key']}")
        liners.append(dict(index=index, key=r["key"], start_mm=r["local_start_z_mm"],
                           end_mm=r["local_end_z_mm"], inner_mm=r["mechanical_inner_diameter_mm"],
                           nominal_outer_mm=r["mechanical_outer_diameter_mm"],
                           profile_z_od_mm=r.get(PROFILE, ()), slots=r.get(SLOT_KEYS, ()), regions=items))
    return dict(modules=[Path(f).stem for _, f in assembly.selected_module_paths],
                parts=len(assembly.parts), exit_z_mm=assembly.exit_z_mm, liners=liners)


def _variant(path, support):
    folder = path.parents[3]
    def relative(p):
        return Path(p).resolve().relative_to(folder).as_posix()
    doc = module_manifest.read_document(path)
    raw = shared_tip.raw_document(path)
    owners = {p["key"]: relative(file) for entry, file, child in subassemblies.definitions(raw, path)
              for p in child["parts"]}
    rows = {p["key"]: p for p in doc["parts"]}
    family = doc["module"]["type"]
    checks = _CHECKS[family](path.stem, rows, doc["geometry"])
    if family == "column":
        from temsim.cad.holder_travel import travel_checks

        checks.extend(holder_checks(rows, support))
        checks.extend(travel_checks(rows))
        if "objective_yoke_bridge" in rows:
            from temsim.cad.assembly_step import find_overlaps
            bridge = posed_solids(rows["objective_yoke_bridge"], rows)
            shaft = tuple(s for s in posed_solids(rows["sample_holder"], rows) if s.region == "shaft")
            if not bridge or not shaft:
                raise ValueError("A side-entry bridge check requires both the shaft and the bridge")
            volume = sum(o["volume_mm3"] for o in find_overlaps((*bridge, *shaft)))
            checks.append(dict(key="objective_yoke_bridge", status="error" if volume else "pass",
                               check="holder_bridge", volume_mm3=volume,
                               detail=f"Inserted sample_holder/shaft and magnetic bridge share {volume:.6f} mm³."))
    records = []
    for row in rows.values():
        links = []
        tip = shared_tip.definition_path(path, row)
        if tip:
            links.append(relative(tip))
        if EDS_DETECTOR_DEFINITION_FIELD in row:
            eds = path.parents[2] / "detectors/eds"
            links.append(relative(eds / row[EDS_DETECTOR_DEFINITION_FIELD]))
            row = resolve_eds_detector_part_data(row, root=eds)
        record = part_record(row, rows, owners.get(row["key"], relative(path)), links)
        records.append(record)
        if record["role"] != "specimen_envelope" and any(
                g["material"].lower() == "unspecified" and not g["assignment"] for g in record["cad"]):
            checks.append(dict(key=row["key"], status="review", check="unspecified_material",
                               detail="At least one material region has neither a CAD class nor a saved grade."))
        if record["unmatched"]:
            checks.append(dict(key=row["key"], status="error", check="material_mapping",
                               detail="No matching CAD region for " + ", ".join(record["unmatched"])))
    audit = audit_document(doc, source=relative(path))
    return dict(variant=path.stem, name=doc["module"]["name"], family=family,
                source=relative(path), geometry=doc["geometry"], ports=doc["ports"], parts=records,
                dimension_count=len(audit.records),
                dimension_meanings=dict(Counter(r.semantics.category for r in audit.records)),
                dimension_sources=dict(Counter(r.semantics.source_kind for r in audit.records)),
                checks=checks)


def _summary(data):
    parts = [p for m in data["modules"] for p in m["parts"]]
    grades = Counter(a["material_key"] for p in parts for a in p["assignments"].values())
    checks = Counter(c["status"] for m in data["modules"] for c in m["checks"])
    return dict(roles=dict(Counter(p["role"] for p in parts)),
                dimensions=sum(m["dimension_count"] for m in data["modules"]),
                material_rows=sum(bool(p["assignments"]) for p in parts),
                explicit_domains=dict(grades), checks=dict(checks),
                analytic_solids=sum(g["count"] for p in parts for g in p["cad"]),
                liner_instances=sum(len(a["liners"]) for a in data["assemblies"]))


def inventory(root=INSTRUMENT_CONFIG_ROOT):
    """Resolve all combinations once and inspect each module only once."""
    root = Path(root).resolve()
    def read(name):
        return tomllib.loads((root.parent / name).read_text(encoding="utf-8-sig"))
    assemblies = []
    _, audit = ManifestEditor(root).load_audited_catalog(
        visit_assembly=lambda assembly: assemblies.append(_assembly_record(assembly)))
    grids = read("specimen_supports/catalog.toml")
    catalog = read("instruments/catalog.toml")
    paths = [root / item["file"] for family in _CHECKS
             for item in catalog.get(family + "_variants", ())]
    results = dict(schema="temsim-mechanics-v1", catalog=asdict(audit), assemblies=assemblies,
                   modules=[_variant(p, grids) for p in paths], grid_catalog=grids,
                   tip_reference=read("sources/cold_feg_tip.toml")["geometry"],
                   material_library=[_assignment(a) for a in material_catalog()])
    if sum(len(m["parts"]) for m in results["modules"]) != audit.part_definition_count:
        raise ValueError("The inventory does not match the resolved catalog")
    results["summary"] = _summary(results)
    return results
