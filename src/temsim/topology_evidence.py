"""Scoped topology targets and comparisons, never a passed model certificate."""
from hashlib import sha256
from pathlib import Path
from temsim import input_io
import tomllib

from temsim.immutable_json import freeze_json, thaw_json


@input_io.using_state_inputs
def topology_reference(snapshot):
    """Inspect captured labels without restoring state or executing physics."""
    from temsim.paths import OPERATING_MODE_CONFIG_ROOT
    graph = snapshot.graph
    nodes = graph["nodes"]
    root = nodes[graph["root"]["ref"]]["attributes"]
    assembly_ref = root.get("_resolved_assembly", {})
    assembly = nodes[assembly_ref["ref"]]["attributes"] if "ref" in assembly_ref else {}
    selected = {row["tuple"][0]: str(row["tuple"][1]).replace("\\", "/")
                for row in assembly.get("selected_module_paths", {}).get("tuple", ())}
    mode = root.get("illumination_mode")
    scope = dict(snapshot_id=snapshot.digest, implementation=snapshot.implementation,
        selected_modules=selected, mode=mode, model=root.get("simulation_mode"),
        nanoprobe_range=root.get("nanoprobe_range", "normal"),
        qualification="NOT_ESTABLISHED")
    if (selected.get("gun") != "gun/FEG.toml"
            or selected.get("column") != "column/C3_ProbeCorrector.toml"
            or "beam_blanker" in selected or mode not in {"TEM", "STEM"}):
        return freeze_json(dict(scope, status="NO_SCOPED_REFERENCE",
            reason="No approved topology reference for this captured gun, assembly and mode"))
    if mode == "TEM":
        path = Path(OPERATING_MODE_CONFIG_ROOT)/"illumination_targets.toml"
        content = input_io.read_bytes(path)
        reference = tomllib.loads(content.decode("utf-8"))["crossover_baselines"]["feg_c3_probe_corrector_microprobe"]
        if reference.get("authorised") is not True:
            return freeze_json(dict(scope, status="REFERENCE_NOT_AUTHORISED"))
        interpretation = "User-approved relative Microprobe topology"
    else:
        path = Path(OPERATING_MODE_CONFIG_ROOT)/"topology_references.toml"
        content = path.read_bytes()
        from temsim.optics.relative_crossovers import relative_rules
        data = tomllib.loads(content.decode("utf-8"))["feg_c3_probe_corrector_nanoprobe"]
        rules = relative_rules(root.get("nanoprobe_range", "normal") == "large_angle")
        reference = dict(count=sum(count for _,_,_,count in rules),
            intervals=[["between",[left],[right]] for _,left,right,count in rules for _ in range(count)],
            regions=[list(row) for row in rules], interpretation=data["interpretation"])
        interpretation = reference["interpretation"]
    if len(reference["intervals"]) != reference["count"]:
        raise ValueError("Topology reference count and ordered intervals disagree")
    return freeze_json(dict(scope, status="TARGET_ONLY", reference=reference,
        reference_file=str(path), reference_sha256=sha256(content).hexdigest(),
        interpretation=interpretation))


def topology_run(roots, components, *, surface_mm, reference, focus_tolerance_nm=None):
    """Compare captured crossover positions against named hardware intervals."""
    from temsim.optics.beam_path_audit import crossover_intervals
    intermediate = [r for r in roots if r["z_mm"] < surface_mm]
    terminal = [r for r in roots if r["z_mm"] == surface_mm]
    expected = reference.get("reference") if reference.get("status") == "TARGET_ONLY" else None
    components = list(components)
    ordinary = [(key,z) for key,z in components if not key.startswith("crossover:")]
    report = dict(roots=roots, terminal_roots=terminal, component_planes=components,
                  surface_mm=surface_mm, status="EXECUTED_AT_FIXED_SAMPLING", qualification="NOT_ESTABLISHED")
    if expected is not None and expected.get("regions"):
        faces = {key.removeprefix("crossover:"):z for key,z in components if key.startswith("crossover:")}
        rules = expected["regions"]
        if any(k not in faces for _,a,b,_ in rules for k in (a,b)):
            return dict(report, status="UNRESOLVED", reference_match=None,
                        intermediate_count=None, ordered_intervals=[], reason="Missing installed optical faces")
        counts, labels = {}, []
        on_face = False
        for key,a,b,n in rules:
            lo,hi = faces[a],faces[b]
            found = [r for r in intermediate if lo < r["z_mm"] < hi]
            counts[key] = len(found)
            labels.extend([["between",[a],[b]]] * len(found))
            if lo >= hi:
                return dict(report, status="UNRESOLVED", reference_match=None, intermediate_count=None,
                            ordered_intervals=[], reason="Installed optical faces are out of order")
            for root in intermediate:
                on_face |= root["z_mm"] in (lo, hi)
                bracket = root.get("bracket_mm")
                if bracket and root.get("status") != "EXECUTED_AT_FIXED_SAMPLING":
                    on_face |= any(bracket[0] < face < bracket[1] for face in (lo, hi))
        return dict(report, status="UNRESOLVED" if on_face else report["status"],
                    reference_match=None if on_face else all(counts[k]==n for k,_,_,n in rules),
                    counts=counts, intermediate_count=sum(counts.values()), ordered_intervals=labels)
    intervals = thaw_json(freeze_json(crossover_intervals([r["z_mm"] for r in intermediate], ordinary)))
    return dict(report, intermediate_count=len(intermediate), ordered_intervals=intervals,
                reference_match=None if expected is None else intervals == thaw_json(expected["intervals"]))


def compare_topology(left, right):
    if left is None or right is None:
        return dict(status="NOT_REQUESTED")
    if any(row["status"] != "EXECUTED_AT_FIXED_SAMPLING" for row in (left, right)):
        return dict(status="UNRESOLVED", reason="At least one proposed crossover was not executed successfully")
    same = (left["ordered_intervals"] == right["ordered_intervals"]
            and left["intermediate_count"] == right["intermediate_count"])
    target_failed = any(row["reference_match"] is False for row in (left, right))
    return dict(status="MATCH_FOR_CHECKED_AXIS" if same and not target_failed else "UNRESOLVED",
        same_ordered_intervals=same, scoped_reference_failed=target_failed,
        reason="Fixed-sampling root execution and this numerical axis only; axial bracket and other axes still need independent checks")
