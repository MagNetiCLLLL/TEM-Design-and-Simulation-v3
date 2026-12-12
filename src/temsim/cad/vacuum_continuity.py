"""Read-only axial vacuum audit for resolved instrument assemblies.

A conducting boundary belongs to the numerical model. Only independent
material rows can establish a tube-to-tube seating surface. All distances
here are in global millimetres unless explicitly labelled local.
"""
from itertools import pairwise
from math import isfinite

from temsim.cad.aperture_support import validate_aperture_support
from temsim.cad.stage_holder import liner_material_decisions, physical_liner_rows
from temsim.cad.vacuum_tube import CONTINUOUS_TUBE_KEY, PROFILE, SLOTS
from temsim.column.module_assembly import _module_vacuum_segments, module_vacuum_liners
from temsim.component_keys import ENERGY_FILTER_ENTRANCE_APERTURE


_EPS = 1.e-8  # coordinate round-off only, never a manufacturing tolerance


def _same(a, b):
    return abs(a - b) <= _EPS


def _check_chain(label, segments, start, end):
    """Check actual order and coverage before comparing against the declared layout."""
    cursor = start
    for row in segments:
        if not (isfinite(row.start_z_mm) and isfinite(row.end_z_mm)
                and isfinite(row.inner_diameter_mm) and row.inner_diameter_mm > 0
                and row.end_z_mm > row.start_z_mm):
            raise ValueError(f"{label} {row.key} has an invalid span or ID")
        if not _same(row.start_z_mm, cursor):
            kind = "gap" if row.start_z_mm > cursor else "overlap"
            raise ValueError(f"{label} {kind} before {row.key} at {cursor:g} mm")
        cursor = row.end_z_mm
    if not segments or not _same(cursor, end):
        raise ValueError(f"{label} coverage ends at {cursor:g} mm, expected {end:g} mm")


def _check_expected(label, actual, expected, fields):
    if len(actual) != len(expected):
        raise ValueError(f"{label} has {len(actual)} segments, expected {len(expected)}")
    for row, ref in zip(actual, expected, strict=True):
        if row.key != ref.key:
            raise ValueError(f"{label} owner {row.key} differs from {ref.key} at {ref.start_z_mm:g} mm")
        for name in fields:
            if not _same(getattr(row, name), getattr(ref, name)):
                raise ValueError(f"{label} {row.key} {name} differs from its declaration at {ref.start_z_mm:g} mm")


def _spans(assembly):
    """Recover ports from the modules, independently of the observed endpoints."""
    modules = assembly.modules
    if not modules:
        raise ValueError("No modules for the vacuum path")
    if any(a.exit_interface != b.entrance_interface for a, b in pairwise(modules)):
        raise ValueError("Adjacent vacuum module ports have different interface identities")
    cursor = 0.
    spans = []
    for module in modules:
        origin = cursor - module.entrance_z_mm
        end = origin + module.exit_z_mm
        if not (isfinite(end) and end > cursor and _same(end-cursor, module.length_mm)):
            raise ValueError(f"Invalid port length for {module.key}")
        spans.append((module, origin, end))
        cursor = end
    if not _same(cursor, assembly.exit_z_mm):
        raise ValueError("Module exit differs from the installed assembly exit")
    return spans


def _end_face(row, upstream):
    if row is None:
        return None
    # The nominal OD bounds the material profile but need not be the endpoint OD.
    outer = row[PROFILE][-1 if upstream else 0][1] if PROFILE in row else row["mechanical_outer_diameter_mm"]
    return [row["mechanical_inner_diameter_mm"], outer]


def _join(left, right, plane, rows, bores):
    up = next((r for r in rows if _same(r["local_end_z_mm"], plane)), None)
    down = next((r for r in rows if _same(r["local_start_z_mm"], plane)), None)
    before = next((s for s in bores if _same(s.end_z_mm, plane)), None)
    after = next((s for s in bores if _same(s.start_z_mm, plane)), None)
    if before is None or after is None:
        raise ValueError(f"No bore transition at {left.key} to {right.key}")
    a, b = _end_face(up, True), _end_face(down, False)
    overlap = None if a is None or b is None else (min(a[1], b[1])-max(a[0], b[0]))/2
    contact = ("component_boundary" if overlap is None else
               "separated" if overlap < -_EPS else "edge_only" if overlap <= _EPS else "annular_contact")
    return dict(upstream=left.key, downstream=right.key, z_mm=plane,
                upstream_bore_id_mm=before.inner_diameter_mm, downstream_bore_id_mm=after.inner_diameter_mm,
                upstream_id_od_mm=a, downstream_id_od_mm=b, contact=contact,
                radial_overlap_mm=None if overlap is None else round(overlap, 9))


def _tube_checks(assembly, column, tube, result):
    """Check the physical tube interface and external support, separately from the bore."""
    active = {p.key: p for p in assembly.parts if p.module_key == column.key}
    by_key = {k: p.data for k, p in active.items()}
    pole = active["objective_upper_pole"]
    profile = tube[PROFILE]
    inner = tube["mechanical_inner_diameter_mm"]
    if not (_same(profile[-1][0], pole.start_z_mm)
            and _same(profile[-1][1], pole.data["pole_vacuum_connector_outer_diameter_mm"])
            and _same(inner, pole.data["vacuum_inner_diameter_mm"])):
        raise ValueError("Continuous tube and upper objective connector differ in station, ID or OD")
    result["minimum_tube_wall_mm"] = round((min(od for _, od in profile)-inner)/2, 9)
    inside = [s for s in assembly.vacuum_bore_segments
              if s.start_z_mm < profile[-1][0]-_EPS and s.end_z_mm > profile[0][0]+_EPS]
    if any(s.inner_diameter_mm > inner+_EPS for s in inside):
        raise ValueError("Equivalent bore exceeds the enclosing tube ID")
    result["tube_restrictions"] = sorted({s.key for s in inside if s.inner_diameter_mm < inner-_EPS})
    strips = {p.key for p in active.values() if p.data.get("aperture_plate_form") == "perforated_strip"
              and profile[0][0] <= p.center_z_mm < profile[-1][0]}
    slots = tube.get(SLOTS, ())
    if len(slots) != len(strips) or {s["aperture_key"] for s in slots} != strips:
        raise ValueError("Continuous tube entry slots do not match the installed aperture strips")
    result["slot_count"] = len(slots)
    last_slot_z = profile[-1][0] - tube.get("terminal_tube_length_mm", 0.)
    for slot in slots:
        key = slot["aperture_key"]
        dz = slot["module_origin_z_mm"] + slot["translation_local_mm"][2]
        low, high = slot["local_bounds_mm"]
        # Project the installed box onto Z, including any mechanical tilt.
        rotation_z = slot["rotation_local_to_global"][2]
        products = [(a*r, b*r) for a, b, r in zip(low, high, rotation_z, strict=True)]
        start = dz + sum(min(pair) for pair in products)
        stop = dz + sum(max(pair) for pair in products)
        if not profile[0][0] <= start < stop <= last_slot_z:
            raise ValueError(f"Shifted entry slot for {key} crosses a tube end or terminal wall")
        # The support validator accounts for the installed CAD scale and translation.
        if validate_aperture_support(by_key[key], by_key, column.geometry) is None:
            result["unverified_supports"].append(key)


def _inspect(assembly, result):
    spans = _spans(assembly)
    first, origin, _ = spans[0]
    start = origin + float(first.geometry["parts_start_z_mm"]) if first.type == "gun" else 0.
    inlets = [p for p in assembly.parts if p.key == ENERGY_FILTER_ENTRANCE_APERTURE]
    planned = [m.key for m, _, _ in spans for p in m.parts if p.key == ENERGY_FILTER_ENTRANCE_APERTURE]
    if len(inlets) > 1 or [p.module_key for p in inlets] != planned:
        raise ValueError("Missing, duplicate or misplaced energy filter handoff")
    inlet = inlets[0] if inlets else None
    end = assembly.exit_z_mm if inlet is None else inlet.center_z_mm
    if not (isfinite(start) and isfinite(end)):
        raise ValueError("Vacuum path endpoints must be finite")
    start = min(0., start)
    result.update(start_z_mm=start, end_z_mm=end, filter_handoff=inlet is not None)
    bores = assembly.vacuum_bore_segments
    liners = assembly.vacuum_liner_segments
    _check_chain("Bore", bores, start, end)
    _check_chain("Liner", liners, start, end)
    expected_bores, expected_liners = [], []
    for module, origin, _ in spans:
        rows = _module_vacuum_segments(module, origin, assembly.parts)
        expected_bores.extend(rows)
        expected_liners.extend(module_vacuum_liners(module, origin, rows))
    fields = ("start_z_mm", "end_z_mm", "inner_diameter_mm")
    _check_expected("Bore", bores, expected_bores, fields)
    _check_expected("Liner", liners, expected_liners, fields + ("outer_diameter_mm", "wall_thickness_mm"))
    for row in liners:
        if not (row.wall_thickness_mm > 0 and
                _same(row.outer_diameter_mm, row.inner_diameter_mm + 2*row.wall_thickness_mm)):
            raise ValueError(f"Invalid liner thickness for {row.key}")
    result["minimum_bore_id_mm"] = min(s.inner_diameter_mm for s in bores)
    physical = physical_liner_rows(assembly)
    result["physical_liner_count"] = len(physical)
    declared = [s for s, choice in zip(liners, liner_material_decisions(assembly), strict=True)
                if choice["independent_material"]]
    if len(physical) != len(declared):
        raise ValueError("Missing or additional independent liner material")
    for row, segment in zip(physical, declared, strict=True):
        if not (row["key"] == segment.key
                and _same(row["local_start_z_mm"], segment.start_z_mm)
                and _same(row["local_end_z_mm"], segment.end_z_mm)
                and _same(row["mechanical_inner_diameter_mm"], segment.inner_diameter_mm)
                and _same(row["mechanical_outer_diameter_mm"], segment.outer_diameter_mm)):
            raise ValueError(f"Independent liner differs from {segment.key}")
    tubes = [r for r in physical if r["key"] == CONTINUOUS_TUBE_KEY]
    columns = [m for m, _, _ in spans if m.type == "column"]
    if len(columns) != 1 or len(tubes) != 1:
        raise ValueError("Expected one installed column and one continuous C1/C2-to-objective tube")
    _tube_checks(assembly, columns[0], tubes[0], result)
    joins = [_join(a, b, plane, physical, bores) for (a, _, plane), (b, _, _) in pairwise(spans)]
    separated = [j for j in joins if j["contact"] in {"separated", "edge_only"}]
    unknown = [j for j in joins if j["contact"] == "component_boundary"]
    largest = max((-j["radial_overlap_mm"] for j in separated), default=0.)
    result.update(joins=joins, join_count=len(joins), unsupported_join_count=len(separated),
                  component_join_count=len(unknown), max_radial_gap_mm=max(0., largest))
    findings = result["findings"]
    if separated:
        count = len(separated)
        findings.append(f"{count} {'joint lacks' if count == 1 else 'joints lack'} annular face overlap. "
                        f"Maximum radial gap {largest:g} mm.")
    if unknown:
        count = len(unknown)
        findings.append(f"{count} {'joint ends' if count == 1 else 'joints end'} at a component boundary "
                        "without a second tube face.")
    if result["unverified_supports"]:
        findings.append("External support dimensions unavailable for " + ", ".join(result["unverified_supports"]) + ".")
    if inlet is not None:
        findings.append("Straight path ends at the filter inlet. The curved branch is outside this check.")
    result["status"] = "review" if findings else "pass"
    result["detail"] = " ".join(["Continuous axial model.", *findings, "Vacuum sealing is unverified."])


def check_continuity(assembly):
    """Return JSON-safe measurements. A missing support is not proof of a leak."""
    result = dict(status="error", detail="", bore_count=len(assembly.vacuum_bore_segments),
                  liner_count=len(assembly.vacuum_liner_segments), physical_liner_count=0,
                  join_count=0, unsupported_join_count=0, component_join_count=0,
                  max_radial_gap_mm=None, minimum_bore_id_mm=None, minimum_tube_wall_mm=None,
                  start_z_mm=None, end_z_mm=None, filter_handoff=False, slot_count=0,
                  tube_restrictions=[], unverified_supports=[], joins=[], findings=[])
    try:
        _inspect(assembly, result)
    except (ValueError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
        result["detail"] = f"Vacuum geometry error: {exc}"
        result["findings"].append(result["detail"])
    return result
