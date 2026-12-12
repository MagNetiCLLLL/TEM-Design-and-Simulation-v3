"""Lightweight, read-only browser for the published full-instrument mechanical study."""

import gzip
import json
from zlib import error as ZlibError

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QPushButton, QSplitter, QTableView, QVBoxLayout)

from temsim.paths import bundled_root


_FIT_SECTIONS = {"Corrector fits": "corrector", "Vacuum continuity": "vacuum"}
_FIT_NOTES = {
    "Corrector fits": "Margins use assumed offsets, size errors, tilt and, where applicable, clocking. "
                      "A nonpositive margin needs review. These scenarios do not predict production yield.",
    "Vacuum continuity": "The straight bore ends at the filter inlet when fitted. "
                         "Joint gaps refer to tube faces. Axial continuity does not establish vacuum sealing.",
}


def _fmt(value):
    if value is None:
        return "—"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def _corrector_text(row):
    lines = [row["variant"], row["key"] + " / " + row["peer_key"],
             row["check"].replace("_", " "), "", row["detail"]]
    if row["scenarios"]:
        lines += ["", f'Engagement {_fmt(row["engagement_mm"])} mm, lever arm {_fmt(row["lever_mm"])} mm.',
                  "Limits vary one term at a time. A dash means that varying this term alone "
                  "cannot restore positive clearance."]
    for case in row["scenarios"]:
        lines += ["", f'{case["name"].capitalize()}    Margin {_fmt(case["margin_mm"])} mm',
                  f'Offset {_fmt(case["offset_mm"])} mm, '
                  f'size error {_fmt(case["radial_error_per_surface_mm"])} mm per face.',
                  f'Tilt {_fmt(case["tilt_mrad"])} mrad, tilt loss {_fmt(case["tilt_loss_mm"])} mm.',
                  f'Limits    Offset {_fmt(case["offset_limit_mm"])} mm, '
                  f'size error {_fmt(case["radial_error_limit_per_surface_mm"])} mm per face, '
                  f'tilt {_fmt(case["tilt_limit_mrad"])} mrad.']
        if "clock_limit_deg" in case:
            lines.append(f'Clocking {_fmt(case["clock_error_deg"])}°, limit {_fmt(case["clock_limit_deg"])}°.')
    if trial := row.get("support_trial"):
        lines += ["", "Support trial only",
                  f'Carrier {_fmt(trial["carrier_mm"])} mm, cover {_fmt(trial["cover_mm"])} mm.',
                  f'Bond {_fmt(trial["original_bond_mm"])} → {_fmt(trial["bond_mm"])} mm.',
                  f'Nominal {_fmt(trial["nominal_mm"])} mm, minimum margin {_fmt(trial["margin_mm"])} mm.']
    return "\n".join(lines)


def _vacuum_text(row):
    lines = [" + ".join(row["modules"]), "", row["detail"]]
    if row["status"] == "error":
        return "\n".join(lines)
    lines += ["", f'Global z    {_fmt(row["start_z_mm"])} to {_fmt(row["end_z_mm"])} mm',
              f'Bore segments {row["bore_count"]}, liner segments {row["liner_count"]}, '
              f'independent liners {row["physical_liner_count"]}.',
              f'Minimum bore ID {_fmt(row["minimum_bore_id_mm"])} mm, '
              f'minimum tube wall {_fmt(row["minimum_tube_wall_mm"])} mm.',
              f'Entry slots {row["slot_count"]}.']
    if row["tube_restrictions"]:
        lines.append("Bore restrictions    " + ", ".join(row["tube_restrictions"]))
    lines += ["", f'Joints {row["join_count"]}, without face overlap {row["unsupported_join_count"]}, '
              f'at component boundaries {row["component_join_count"]}.',
              "Negative radial overlap indicates a gap. A dash means a tube face is unavailable."]
    for joint in row["joins"]:
        lines += ["", f'{joint["upstream"]} → {joint["downstream"]}    z {_fmt(joint["z_mm"])} mm',
                  f'{joint["contact"].replace("_", " ").capitalize()}    '
                  f'Radial overlap {_fmt(joint["radial_overlap_mm"])} mm',
                  f'Bore ID {_fmt(joint["upstream_bore_id_mm"])} → {_fmt(joint["downstream_bore_id_mm"])} mm']
    return "\n".join(lines)


def _materials(p):
    names = [a["material_key"] for a in p["assignments"].values()]
    names += [g["assignment"] or g["material"] for g in p["cad"]]
    return ", ".join(dict.fromkeys(names))


def _description(item):
    """Keep allocation, resolved material and optical passage on separate lines."""
    if "scenarios" in item:
        return _corrector_text(item)
    if "joins" in item:
        return _vacuum_text(item)
    if "check" in item:
        c = item["check"]
        text = [c["status"].upper() + "    " + c["check"].replace("_", " "), c["detail"]]
        if "value_mm" in c:
            text.append(f'Value    {_fmt(c["value_mm"])} mm')
        if "source" in c:
            text.append(c["source"])
        return "\n\n".join(text) + "\n\n" + _description(item["part"])
    if "dimensions" in item:
        lines = [item["name"], item["definition"], *item["dependencies"], "",
                 "Material regions", _materials(item) or "No independent material"]
        for region, grade in item["assignments"].items():
            lines.append(f'{region}    {grade["label"]}    {grade["magnetic_response"]}')
        if item["material_intervals_mm"]:
            lines += ["", "Resolved material spans, local mm"]
            lines.extend(f"{_fmt(lo)} to {_fmt(hi)}" for lo, hi in item["material_intervals_mm"])
        lines += ["", "Declared fields"]
        for name, value in item["dimensions"].items():
            lines.append(f"{name.replace('_', ' ')}    {_fmt(value)}")
        lines += ["", "CAD references", *item["cad_sources"]]
        return "\n".join(lines)
    if "existing" in item:
        return "\n".join([item.get("disposition", "Candidate only"), "", "Baseline positive-volume intersections", *[
            f'{pair["pair"][0]}  /  {pair["pair"][1]}    {pair["volume_mm3"]:.3f} mm³'
            for pair in item["existing"]], "", "Changes", *[
            f"{k.replace('_', ' ')}    {_fmt(v)}" for k, v in item["changes"].items()],
            "", f'STEP readback    {item["step"]["reimported_solid_count"]} solids',
            f'Overlaps after modification    {len(item["step"]["overlaps"])}'])
    return json.dumps(item, ensure_ascii=False, indent=2)


def _rows(data, section):
    if section == "Corrector fits":
        for c in data["corrector"]:
            yield (c["status"], c["variant"], c["key"], c["check"], c["nominal_mm"], c["margin_mm"]), c
    elif section == "Vacuum continuity":
        for v in data["vacuum"]:
            # A zero count in a failed check is only a placeholder.
            values = (None,) * 4
            if v["status"] != "error":
                gap = v["max_radial_gap_mm"] if v["join_count"] > v["component_join_count"] else None
                values = v["unsupported_join_count"], gap, v["minimum_bore_id_mm"], v["minimum_tube_wall_mm"]
            yield (v["status"], " + ".join(v["modules"]), *values), v
    elif section == "Assemblies":
        for a in data["assemblies"]:
            yield (" + ".join(a["modules"]), a["exit_z_mm"], a["parts"], len(a["liners"])), a
    elif section == "Materials and supports":
        for grade in data["material_library"]:
            yield (grade["material_key"], grade["magnetic_response"]), grade
        for key in ("grid_catalog", "tip_reference"):
            yield (key, "Reference"), data[key]
    elif section == "Fit trials":
        for name, test in data.get("fit_trials", {}).items():
            yield (name, len(test["existing"]), len(test["step"]["overlaps"])), test
    else:
        for m in data["modules"]:
            name = m["variant"]
            if section == "Modules":
                yield (name, len(m["parts"]), len(m["checks"]), m["dimension_count"]), {
                    k: v for k, v in m.items() if k not in ("parts", "checks")}
                continue
            indexed = {p["key"]: p for p in m["parts"]}
            if section == "CAD regions":
                for p in m["parts"]:
                    for g in p["cad"]:
                        yield (name, p["key"], g["region"], g["count"], g["assignment"] or g["material"]), {
                            "region": g, "definition": p["definition"], "cad_sources": p["cad_sources"]}
            elif section == "Parts":
                for p in m["parts"]:
                    yield (name, p["key"], p["role"], p["dimensions"].get("length_mm", ""), _materials(p)), p
            else:
                for check in m["checks"]:
                    if section == "Open findings" and check["status"] == "pass":
                        continue
                    yield (check["status"], name, check["key"], check["check"], check.get("value_mm", "")), {
                        "check": check, "part": indexed.get(check["key"])}


_HEADERS = {
    "Open findings": ("Status", "Variant", "Part", "Check", "Value mm"),
    "Corrector fits": ("Status", "Variant", "Part", "Check", "Nominal mm", "Min margin mm"),
    "Vacuum continuity": ("Status", "Module selection", "Unseated", "Max gap mm", "Min ID mm", "Min wall mm"),
    "Parts": ("Variant", "Part", "Role", "Z span mm", "Material"),
    "CAD regions": ("Variant", "Part", "Region", "Solids", "Material"),
    "All checks": ("Status", "Variant", "Part", "Check", "Value mm"),
    "Modules": ("Variant", "Rows", "Checks", "Numeric fields"),
    "Assemblies": ("Module selection", "Exit z mm", "Rows", "Liners"),
    "Materials and supports": ("Material or reference", "Response"),
    "Fit trials": ("STEP study", "Before", "After"),
}


class _Table(QAbstractTableModel):
    columns = ()
    entries = ()
    visible = ()

    def load(self, data, section, query):
        entries = [(tuple(map(_fmt, cells)), details) for cells, details in _rows(data, section)]
        if section in _FIT_SECTIONS or section in ("Open findings", "All checks"):
            entries.sort(key=lambda row: ("error", "review", "pass").index(row[0][0]))
        self.entries = []
        for cells, details in entries:
            terms = " ".join(cells)
            if section in _FIT_SECTIONS:
                terms += " " + _description(details)
                terms += " " + " ".join(j["contact"] for j in details.get("joins", []))
            self.entries.append((cells, details, terms.casefold()))
        self.search(query, _HEADERS[section])

    def search(self, query, headers=None):
        self.beginResetModel()
        if headers is not None:
            self.columns = headers
        terms = query.casefold().split()
        self.visible = [entry for entry in self.entries if all(t in entry[2] for t in terms)]
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.visible)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, n, direction, role=Qt.DisplayRole):
        if direction == Qt.Horizontal and 0 <= n < len(self.columns):
            if role == Qt.DisplayRole:
                return self.columns[n]
            if role == Qt.ToolTipRole:
                return {"Unseated": "Tube joints with separated faces or edge-only contact",
                        "Max gap mm": "Largest radial gap between known tube faces",
                        "Min ID mm": "Minimum diameter of the equivalent straight bore",
                        "Min wall mm": "Minimum wall thickness of the continuous column tube",
                        "Min margin mm": "Lowest remaining clearance in the saved scenarios"}.get(self.columns[n])
        return None

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role in (Qt.DisplayRole, Qt.ToolTipRole):
            return self.visible[index.row()][0][index.column()]
        return None


class MechanicalRegister(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Instrument mechanics")
        self.resize(1260, 730)
        self.root = bundled_root() / "docs/mechanical"
        with gzip.open(self.root / "instrument/Inventory.json.gz", "rt", encoding="utf-8") as stream:
            self.report = json.load(stream)
        if self.report["schema"] != "temsim-mechanics-v1":
            raise ValueError("Unknown mechanical register version")
        counts = self.report["catalog"]
        results = self.report["summary"]["checks"]
        layout = QVBoxLayout(self)
        self.inventory_title = (
            f"Saved comparison    |    {counts['module_count']} modules    |    {counts['assembly_count']} assemblies"
            f"    |    {results.get('error', 0)} conflicts    |    {results.get('review', 0)} for review")
        self.title = QLabel()
        self.title.setStyleSheet("font-weight: 600")
        self.note = QLabel()
        for label in (self.title, self.note):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.section = QComboBox()
        self.section.addItems(list(_HEADERS))
        self.query = QLineEdit()
        self.count = QLabel()
        self.raw = QCheckBox("Raw record")
        self.raw.toggled.connect(lambda: self._show_selected(self.table.currentIndex(), None))
        self.folder_button = QPushButton()
        self.folder_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))))
        for widget in (self.section, self.query, self.count, self.raw, self.folder_button):
            bar.addWidget(widget)
        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        self.table = QTableView()
        self.model = _Table(self)
        self.table.setModel(self.model)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        splitter.addWidget(self.table)
        splitter.addWidget(self.details)
        splitter.setSizes([840, 400])
        self.table.selectionModel().currentRowChanged.connect(self._show_selected)
        self.section.currentTextChanged.connect(self._load)
        self.query.textChanged.connect(self._filter)
        self._load()

    def _load_fits(self, section):
        """Read the optional snapshot and check saved inputs only on section entry."""
        from temsim.cad import qualification

        try:
            with gzip.open(self.folder / "Fits.json.gz", "rt", encoding="utf-8") as stream:
                report = json.load(stream)
            if report["schema"] != qualification.SCHEMA:
                raise ValueError("Unsupported qualification schema")
            self.model.load(report, section, self.query.text())
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, ZlibError) as exc:
            self.model.load({_FIT_SECTIONS[section]: []}, section, "")
            self.title.setText("Qualification results unavailable    |    Cannot read Fits.json.gz")
            self.title.setToolTip(str(exc))
            return

        try:
            changed = qualification.changed_sources(report) if isinstance(report.get("sources"), dict) else None
        except OSError:
            changed = None
        if changed is None or not report.get("sources"):
            status = "Source files could not be checked"
        elif changed:
            status = f"Outdated    |    Changed or missing source files    {len(changed)}"
        else:
            status = "Source files match the saved results"
        self.title.setText(f"Saved {section.lower()}    |    {status}    |    Excludes live edits")
        self.title.setToolTip("\n".join(changed or ()))

    def showEvent(self, event):
        # The main window reuses the dialog. Recheck on reopen, preserving the filter.
        super().showEvent(event)
        if self.section.currentText() in _FIT_SECTIONS:
            self._load_fits(self.section.currentText())
            self._reset()

    def _load(self):
        with QSignalBlocker(self.query):
            self.query.clear()
        section = self.section.currentText()
        fits = section in _FIT_SECTIONS
        self.folder = self.root / ("qualification" if fits else "instrument")
        self.folder_button.setText("Open qualification folder" if fits else "Open CSV and STEP folder")
        self.folder_button.setEnabled(self.folder.is_dir())
        if fits:
            self.query.setPlaceholderText("Search rows and details by status, part, joint or module")
            self.note.setText(_FIT_NOTES[section] + " Hard-edge optics ignore assembly openings.")
            self._load_fits(section)
        else:
            self.query.setPlaceholderText("Filter visible columns by word, part key or material")
            self.title.setText(self.inventory_title)
            self.title.setToolTip("")
            self.note.setText("This snapshot excludes live edits. All dimensions are nominal. "
                              "Hard-edge optics ignore assembly openings.")
            self.model.load(self.report, section, "")
        fit_widths = {"Status": 75, "Variant": 150, "Part": 175, "Check": 166, "Nominal mm": 108,
                      "Min margin mm": 130, "Module selection": 330, "Unseated": 86, "Max gap mm": 117,
                      "Min ID mm": 95, "Min wall mm": 107}
        inventory_widths = {"Variant": 190, "Part": 218, "Check": 180, "Module selection": 440,
                            "STEP study": 245, "Material or reference": 260}
        widths = fit_widths if fits else inventory_widths
        for i, title in enumerate(self.model.columns):
            self.table.setColumnWidth(i, widths.get(title, 100))
        self._reset()

    def _filter(self, query):
        self.model.search(query)
        self._reset()

    def _reset(self):
        self.count.setText(f"{self.model.rowCount()} rows")
        self.details.clear()
        if self.model.rowCount():
            self.table.setCurrentIndex(self.model.index(0, 0))

    def _show_selected(self, current, previous):
        if current.isValid():
            data = self.model.visible[current.row()][1]
            self.details.setPlainText(json.dumps(data, ensure_ascii=False, indent=2)
                                      if self.raw.isChecked() else _description(data))
