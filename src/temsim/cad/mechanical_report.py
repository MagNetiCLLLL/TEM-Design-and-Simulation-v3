"""Build a portable saved-instrument register and independent CAD trial receipts."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import tempfile

from temsim.cad.fit_trials import export_trials
from temsim.cad.inventory import inventory
from temsim.fem.resources import limit_worker
from temsim.module_manifest import read_document
from temsim.paths import INSTRUMENT_CONFIG_ROOT


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _cell(value):
    if isinstance(value, (tuple, list, dict)):
        return _json(value)
    if isinstance(value, str) and value.lstrip().startswith(("=", "@", "+", "-")):
        return "'" + value
    return value


def _table(path, header, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for values in rows:
            writer.writerow([_cell(v) for v in values])


def _parts(data):
    for module in data["modules"]:
        for part in module["parts"]:
            dims = part["dimensions"]
            grades = {k: v["material_key"] for k, v in part["assignments"].items()}
            cad = Counter()
            for group in part["cad"]:
                cad[group["assignment"] or group["material"]] += group["count"]
            yield (module["variant"], part["key"], part["name"], part["parent"], part["role"],
                   part["profile"], part["branch"], dims.get("local_start_z_mm"), dims.get("local_end_z_mm"),
                   dims.get("length_mm"), dims.get("path_reference"), dims.get("path_center_mm"),
                   dims.get("mechanical_outer_diameter_mm"), dims.get("mechanical_inner_diameter_mm"),
                   dims.get("mechanical_bore_diameter_mm"), dims.get("vacuum_inner_diameter_mm"),
                   part["material_intervals_mm"], grades, part["declared"], cad, part["definition"],
                   " | ".join(part["dependencies"]), dims)


def _write(data, dest):
    _table(dest / "Parts.csv",
           ("Variant", "Key", "Part", "Parent", "Role", "Profile", "Branch", "Start z mm", "End z mm",
            "Allocated length mm", "Path reference", "Path centre mm", "Mechanical OD mm", "Mechanical ID mm",
            "Bore mm", "Vacuum ID mm", "Separate material intervals mm", "Assigned grades by region",
            "Declared materials", "CAD solid counts by material", "Definition", "Dependencies", "Resolved fields"),
           _parts(data))
    _table(dest / "Regions.csv", ("Variant", "Key", "Region", "CAD material", "Assigned material",
                                   "Solid count", "Shape", "Evidence class", "CAD references"),
           ((m["variant"], p["key"], g["region"], g["material"], g["assignment"], g["count"],
             g["shape"], g["status"], " | ".join(p["cad_sources"]))
            for m in data["modules"] for p in m["parts"] for g in p["cad"]))
    _table(dest / "Checks.csv", ("Status", "Variant", "Part", "Check", "Value mm", "Volume mm3", "Detail", "Reference"),
           ((level, m["variant"], c["key"], c["check"], c.get("value_mm"), c.get("volume_mm3"), c["detail"],
             c.get("source", "")) for level in ("error", "review", "pass")
            for m in data["modules"] for c in m["checks"] if c["status"] == level))
    _table(dest / "Assemblies.csv", ("Gun", "Optional blanker", "Column", "Recording", "Exit z mm", "Rows",
                                      "Physical liner segments", "Liner sections in absolute mm"),
           ((a["modules"][0], a["modules"][1] if len(a["modules"]) == 4 else "None", *a["modules"][-2:],
             a["exit_z_mm"], a["parts"], len(a["liners"]), a["liners"]) for a in data["assemblies"]))
    (dest / "Inventory.json.gz").write_bytes(gzip.compress(_json(data).encode("utf-8"), mtime=0))


def generate(destination, *, trials=False):
    """Keep a failed or incomplete audit out of the requested output directory."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = inventory()
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "register"
        stage.mkdir()
        if trials:
            from temsim.cad.fit_drawing import draw_trials

            doc = read_document(INSTRUMENT_CONFIG_ROOT / "column/C3_ProbeCorrector.toml")
            rows = {p["key"]: p for p in doc["parts"]}
            report = export_trials(rows, stage)
            draw_trials(rows, report, stage / "Fit-trials.png")
            data["fit_trials"] = report
            (stage / "Fit-trials.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                                  encoding="utf-8")
        _write(data, stage)
        stage.rename(destination)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--trials", action="store_true", help="Export the C3 and objective fit studies")
    args = parser.parse_args()
    limit_worker()
    result = generate(args.destination, trials=args.trials)
    print(result["catalog"], result["summary"])
