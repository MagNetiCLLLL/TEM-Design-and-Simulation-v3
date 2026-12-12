"""Export repeatable corrector fit and vacuum continuity checks of the saved instrument catalog."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import tomllib

from temsim.paths import INSTRUMENT_CONFIG_ROOT


SCHEMA = "temsim-mechanical-qualification-v1"


def source_fingerprints(root=INSTRUMENT_CONFIG_ROOT):
    """Fingerprint saved TOML definitions only. No CAD loads or optical working points."""
    root = Path(root).resolve()
    inputs = {p.relative_to(root).as_posix(): p for p in root.rglob("*.toml")}
    for name in ("subassemblies", "sources", "detectors/eds", "materials"):
        for path in (root.parent / name).rglob("*.toml"):
            inputs["../" + path.relative_to(root.parent).as_posix()] = path
    return {name: sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name, path in sorted(inputs.items())}


def changed_sources(data, root=INSTRUMENT_CONFIG_ROOT):
    """Compare known input directories, never open a path supplied by a report."""
    before = data["sources"]
    after = source_fingerprints(root)
    return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))


def qualify(root=INSTRUMENT_CONFIG_ROOT):
    """Audit resolved assemblies and evaluate each distinct column exactly once."""
    from temsim.cad.corrector_fits import assess_corrector
    from temsim.cad.vacuum_continuity import check_continuity
    from temsim.manifest_editor import ManifestEditor
    from temsim.module_manifest import read_document

    root = Path(root).resolve()
    sources = source_fingerprints(root)
    with (root / "catalog.toml").open("rb") as stream:
        catalog = tomllib.load(stream)
    vacuum, corrector = [], []

    def visit(assembly):
        modules = [Path(path).stem for _, path in assembly.selected_module_paths]
        vacuum.append(dict(modules=modules, **check_continuity(assembly)))

    _, audit = ManifestEditor(root).load_audited_catalog(visit_assembly=visit)
    if len(vacuum) != audit.assembly_count or len({tuple(row["modules"]) for row in vacuum}) != len(vacuum):
        raise ValueError("Missing or duplicate assembly in vacuum audit")
    for entry in catalog["column_variants"]:
        path = root / entry["file"]
        doc = read_document(path)
        rows = {part["key"]: part for part in doc["parts"]}
        corrector.extend(assess_corrector(path.stem, rows, doc["geometry"]))
    vacuum.sort(key=lambda row: row["modules"])
    corrector.sort(key=lambda row: (row["variant"], row["key"], row["peer_key"], row["check"]))
    summary = dict(module_count=audit.module_count, assembly_count=audit.assembly_count,
                   column_count=len(catalog["column_variants"]),
                   corrector=dict(Counter(row["status"] for row in corrector)),
                   vacuum=dict(Counter(row["status"] for row in vacuum)))
    for field in ("join_count", "unsupported_join_count", "component_join_count", "slot_count"):
        summary[field] = sum(row[field] for row in vacuum)
    return dict(schema=SCHEMA, sources=sources, summary=summary, corrector=corrector, vacuum=vacuum)


def _corrector_rows(data):
    for row in data["corrector"]:
        margins = {s["name"]: s["margin_mm"] for s in row["scenarios"]}
        trial = row.get("support_trial", {})
        yield (row["status"], row["variant"], row["key"], row["peer_key"], row["check"],
               row["nominal_mm"], row["margin_mm"], row["engagement_mm"], row["lever_mm"],
               row.get("projection_radius_mm"), margins.get("small"), margins.get("combined"),
               trial.get("margin_mm"), row["detail"], row["scenarios"], trial or None)


def _vacuum_rows(data):
    for row in data["vacuum"]:
        modules = row["modules"]
        yield (row["status"], modules[0], modules[1] if len(modules) == 4 else "None", *modules[-2:],
               row["start_z_mm"], row["end_z_mm"], row["filter_handoff"], row["bore_count"],
               row["liner_count"], row["physical_liner_count"], row["minimum_bore_id_mm"],
               row["minimum_tube_wall_mm"], row["join_count"], row["unsupported_join_count"],
               row["component_join_count"], row["max_radial_gap_mm"], row["slot_count"], row["detail"],
               row["tube_restrictions"], row["unverified_supports"], row["joins"], row["findings"])


def _write(data, folder):
    # Share the existing UTF-8 BOM, formula escaping and nested-cell JSON conventions.
    from temsim.cad.mechanical_report import _table

    _table(folder / "Corrector.csv",
           ("Status", "Variant", "Part", "Peer", "Check", "Nominal mm", "Margin mm", "Engagement mm",
            "Lever mm", "Projection radius mm", "Small margin mm", "Combined margin mm", "Trial margin mm",
            "Detail", "Scenarios", "Support trial"), _corrector_rows(data))
    _table(folder / "Vacuum.csv",
           ("Status", "Gun", "Optional blanker", "Column", "Recording", "Start z mm", "End z mm",
            "Filter handoff", "Bore sections", "Liner sections", "Physical liner sections", "Minimum bore ID mm",
            "Minimum tube wall mm", "Joins", "Unsupported joins", "Component boundaries", "Maximum radial gap mm",
            "Slots", "Detail", "Tube restrictions", "Unverified supports", "Join details", "Findings"),
           _vacuum_rows(data))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    with (folder / "Fits.json.gz").open("xb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as output:
            output.write(payload.encode("utf-8"))


def generate(destination, *, root=INSTRUMENT_CONFIG_ROOT):
    """Publish one complete, fresh three-file set into a new directory."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = qualify(root)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "qualification"
        stage.mkdir()
        _write(data, stage)
        changed = changed_sources(data, root)
        if changed:
            raise RuntimeError("Instrument definitions changed during qualification: " + ", ".join(changed))
        stage.rename(destination)
    return data


def main():
    from temsim.fem.resources import limit_worker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    limit_worker()
    print(generate(args.output)["summary"])


if __name__ == "__main__":
    main()
