"""Read-only view of a specimen probe reconstructed from one FEM ray population."""

import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit,
    QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from temsim.fem.profiles import validate_active_fem_profile
from temsim.fem.relay import reference


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_design(meta, profile):
    z = meta.get("sample_z_mm")
    if z is not None and (not _number(z) or abs(z - profile["specimen_upper_surface_z_mm"]) > 1e-7):
        raise ValueError("The saved specimen plane differs from the selected working point.")
    design = meta.get("design")
    if design is None:
        return
    if (not isinstance(design, dict) or design["reference"] != meta["reference"]
            or design["field_sha256"] != meta["field_sha256"]
            or design["excitation"]["static_currents_A"] != meta["current_A"]):
        raise ValueError("The saved design and the probe have different excitations.")
    if design["schema"] == "temsim-c2-plate-design-v1":
        selection, variant = meta["beam_selection"], meta["variant"]
        band = design["passband_eV"] if variant in ("both", "slit") else None
        plate = design["plate"] if variant in ("both", "plate") else None
        if (variant not in ("both", "plate", "slit", "neither")
                or selection["passband_eV"] != band
                or selection["phase_order"] != (plate["order"] if plate else None)
                or selection["position_mm"] != (1000*plate["z_m"] if plate else None)):
            raise ValueError("The source selection or phase plate differs from the saved design.")


def _load_probe(path, profile):
    """Require a common optical reference even when a trial changes winding currents."""
    validate_active_fem_profile(profile)
    with np.load(path, allow_pickle=False) as src:
        meta = json.loads(str(src["metadata_json"].item()))
        if not isinstance(meta, dict) or meta.get("schema") != "temsim-fem-probe-v1":
            raise ValueError("Choose a temsim FEM probe snapshot.")
        if meta.get("reference") != reference(profile):
            raise ValueError("This probe belongs to a different FEM working point or interpolation.")
        field, currents = meta["field_sha256"], meta["current_A"]
        if (not isinstance(field, str) or len(field) != 64 or not all(c in "0123456789abcdef" for c in field)
                or not isinstance(currents, dict)
                or any(k not in profile["current_A"] or not _number(v) for k, v in currents.items())
                or not isinstance(meta["beam_selection"], dict) or not isinstance(meta["case"], str)):
            raise ValueError("Missing or invalid FEM field or source settings.")
        _check_design(meta, profile)
        geo, wave = meta["geometric_probe"], meta["wave"]
        if (not isinstance(geo, dict) or not isinstance(wave, dict)
                or type(wave["reliable"]) is not bool or not isinstance(wave["warnings"], list)
                or any(not isinstance(w, str) for w in wave["warnings"])
                or any(not _number(d["sample_pA"]) or d["sample_pA"] <= 0 for d in (wave, geo))
                or not math.isclose(wave["sample_pA"], geo["sample_pA"], rel_tol=1e-6)):
            raise ValueError("Inconsistent ray and wave current or diagnostics.")
        for data, keys in ((geo, ("rms_radius_nm", "d95_nm", "alpha95_mrad")),
                           (wave, ("fwhm_nm", "d50_nm", "d80_nm", "d95_nm", "alpha95_mrad",
                                   "pupil_edge_mrad", "sampled_edge_mrad"))):
            for key in keys:
                value = data.get(key)
                if value is not None and (not _number(value) or value < 0):
                    raise ValueError(f"Invalid probe metric {key}.")
        # PyQtGraph maps each pixel centre onto an evenly spaced, ascending axis.
        x, q = src["x_nm"], src["q_inv_nm"]
        for axis in (x, q):
            if (axis.ndim != 1 or len(axis) < 2 or axis.dtype.kind not in "fiu"
                    or not np.all(np.isfinite(axis)) or not axis[1] > axis[0]
                    or not np.allclose(np.diff(axis), axis[1]-axis[0], rtol=1e-4, atol=0)):
                raise ValueError("Invalid real or reciprocal sampling axis.")
        intensity, far = src["intensity"], src["far_field"]
        for image, axis in ((intensity, x), (far, q)):
            if (image.shape != (len(axis), len(axis)) or image.dtype.kind not in "fiu"
                    or not np.all(np.isfinite(image)) or np.any(image < 0)
                    or not math.isclose(float(image.sum(dtype=float))*1e6, wave["sample_pA"], rel_tol=1e-6)):
                raise ValueError("Invalid probe image shape or integrated current.")
        amplitude = src.get("representative_amplitude" if "representative_amplitude" in src else "amplitude")
        pupil = src.get("pupil")
        for mode, power in ((amplitude, intensity), (pupil, far)):
            if mode is not None and (mode.shape != power.shape or mode.dtype.kind != "c"
                                     or not np.isfinite(mode).all() or not mode.any()):
                raise ValueError("Invalid complex probe amplitude or pupil.")
    return meta, x, q, intensity, far, amplitude, pupil


def _label():
    label = QLabel()
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


class _ProbeMap(pg.PlotWidget):
    def __init__(self, reciprocal=False):
        super().__init__(background="#080e1b")
        self.setAspectLocked(True)
        for side, name in (("bottom", "x"), ("left", "y")):
            self.setLabel(side, "q" + name if reciprocal else name, units="nm⁻¹" if reciprocal else "nm")
            self.getAxis(side).enableAutoSIPrefix(False)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.addItem(self.image)
        self.colourbar = pg.ColorBarItem(values=(0, 1), colorMap=pg.colormap.get("viridis"), interactive=False)
        self.colourbar.setImageItem(self.image, insert_in=self.getPlotItem())

    def draw(self, axis, data, title, *, log, phase=False):
        if phase:
            # Suppress phase where the complex mode has negligible power.
            modulus = np.abs(data)
            values = np.where(modulus > 1e-4*modulus.max(), np.angle(data), np.nan)
            limits, colour, unit = (-np.pi, np.pi), "CET-C2", "rad"
        else:
            values = data / data.max()
            if log:
                values = 10*np.log10(np.maximum(values, 1.e-6))
            limits, colour, unit = ((-60, 0), "inferno", "dB relative to peak") if log else ((0, 1), "viridis", "fraction of peak")
        self.setTitle(f"{title}  ·  {unit}")
        self.colourbar.setColorMap(pg.colormap.get(colour))
        self.colourbar.setLevels(limits)
        self.image.setImage(values, autoLevels=False, levels=limits)
        step = float(axis[1] - axis[0])
        start, width = float(axis[0]) - step/2, step*len(axis)
        self.image.setRect(QRectF(start, start, width, width))

    def fit_signal(self, axis, image, fwhm=None):
        # Keep the peak visible even if weak peripheral lobes span the FFT cell.
        pixel = float(axis[1] - axis[0])
        if fwhm:
            row, col = np.unravel_index(image.argmax(), image.shape)
            cx, cy = float(axis[col]), float(axis[row])
            span = min(.5*len(axis)*pixel, max(4*fwhm, 8*pixel))
        else:
            y, x = np.nonzero(image >= image.max()*1.e-3)
            span = max(np.ptp(x), np.ptp(y), 8)*.7*pixel
            cx = .5*float(axis[x.min()] + axis[x.max()])
            cy = .5*float(axis[y.min()] + axis[y.max()])
        self.setRange(xRange=(cx-span, cx+span), yRange=(cy-span, cy+span), padding=0)


def _value(data, key):
    return "—" if data.get(key) is None else f"{data[key]:.5g}"


def _selection_text(selection):
    items = []
    if selection.get("description"):
        items.append(str(selection["description"]))
    band = selection.get("passband_eV")
    if isinstance(band, list) and len(band) == 2 and all(_number(v) for v in band):
        items.append(f"Gun exit {band[0]:.12g}–{band[1]:.12g} eV")
    order, z = selection.get("phase_order"), selection.get("position_mm")
    if _number(order) and order > 0:
        location = f" at {z:.7g} mm" if _number(z) else ""
        label = "Order" if "phase plate" in str(selection.get("description", "")).lower() else "Ideal C2 phase plate of order"
        items.append(f"{label} {order}{location}")
    if not items:
        items = [f"{k.replace('_', ' ')} {v}" for k, v in selection.items()]
    return "   ·   ".join(items) or "No filters recorded"


class FEMProbeView(QDialog):
    """Show archived diffraction data without applying its drives or launching a calculation."""

    def __init__(self, profile, default_path, parent=None):
        super().__init__(parent)
        self.profile, self.default_path = profile, Path(default_path)
        self.snapshot = None
        self.setWindowTitle("FEM diffraction probe")
        self.resize(1080, 735)
        layout = QVBoxLayout(self)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.open_file = QPushButton("Open snapshot…")
        self.open_file.clicked.connect(self._choose_snapshot)
        self.installed = QPushButton("Default snapshot")
        self.installed.setEnabled(self.default_path.is_file())
        self.installed.clicked.connect(lambda: self.load_snapshot(self.default_path))
        self.log_scale = QCheckBox("Log probe")
        self.log_scale.setChecked(True)
        self.log_scale.toggled.connect(self._draw)
        self.log_diffraction = QCheckBox("Log diffraction")
        self.log_diffraction.toggled.connect(self._draw)
        self.phase = QCheckBox("Mode phase")
        self.phase.setToolTip("Show the saved coherent probe and pupil phases before source blur. "
                              "Mixed intensities have no single phase.")
        self.phase.toggled.connect(self._draw)
        self.fit = QPushButton("Fit signal")
        self.fit.clicked.connect(self._fit)
        self.full = QPushButton("Full grids")
        self.full.clicked.connect(self._full_grids)
        for widget in (self.open_file, self.installed, self.log_scale, self.log_diffraction,
                       self.phase, self.fit, self.full):
            actions.addWidget(widget)
        actions.addStretch()
        self.status = _label()
        layout.addWidget(self.status)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        page = QWidget()
        content = QVBoxLayout(page)
        self.numbers, self.note = _label(), _label()
        self.numbers.setToolTip(
            "D50, D80 and D95 are current containment diameters. FWHM measures the dominant peak. "
            "Diffraction α95 is the cone half-angle containing 95% of angular power about the mean direction. "
            "The sampled edge estimates the limit of the ray support.")
        content.addWidget(self.numbers)
        plots = QHBoxLayout()
        self.real, self.far = _ProbeMap(), _ProbeMap(reciprocal=True)
        plots.addWidget(self.real, 1)
        plots.addWidget(self.far, 1)
        content.addLayout(plots, 1)
        content.addWidget(self.note)
        self.tabs.addTab(page, "Specimen and diffraction")
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.tabs.addTab(self.details, "Source, currents and diagnostics")
        if self.default_path.is_file():
            self.load_snapshot(self.default_path)
        else:
            self._clear("No saved probe beside this working point. Open a matching probe.npz snapshot.")

    def _clear(self, message):
        self.snapshot = None
        self.status.setText(message)
        self.status.setToolTip("")
        self.tabs.hide()
        self.details.clear()
        self.real.image.clear()
        self.far.image.clear()
        for widget in (self.log_scale, self.log_diffraction, self.phase, self.fit, self.full):
            widget.setEnabled(False)

    def _choose_snapshot(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open FEM diffraction probe", str(self.default_path.parent),
                                              "FEM diffraction snapshots (*.npz)")
        if path:
            self.load_snapshot(Path(path))

    def load_snapshot(self, path):
        self._clear("Loading probe…")
        self.phase.setChecked(False)
        try:
            self.snapshot = _load_probe(path, self.profile)
        except (OSError, ValueError, BadZipFile, TypeError, KeyError, EOFError, OverflowError) as exc:
            self._clear(f"Could not open the probe. {exc}")
            return False
        meta, _, _, _, _, amplitude, pupil = self.snapshot
        geo, wave = meta["geometric_probe"], meta["wave"]
        trial = (meta["field_sha256"] != self.profile["solution_sha256"]
                 or any(self.profile["current_A"][key] != value for key, value in meta["current_A"].items()))
        status = "Trial excitation · not applied" if trial else "Selected working point excitation"
        modes = wave.get("modes")
        count = f"   |   {modes} coherent modes" if _number(modes) and modes > 1 else ""
        self.status.setText(f"{status}   |   Saved case {meta['case']}   |   {wave['sample_pA']:.5g} pA at specimen{count}")
        self.status.setToolTip(str(path))
        edge = ("Pupil edge " + _value(wave, "pupil_edge_mrad") if wave.get("pupil_edge_mrad") is not None
                else "Sampled edge estimate " + _value(wave, "sampled_edge_mrad"))
        count = f"    {geo['sample']:,} arrivals" if type(geo.get("sample")) is int else ""
        self.numbers.setText(
            f"Ray geometry    RMS radius {_value(geo, 'rms_radius_nm')} nm    D95 {_value(geo, 'd95_nm')} nm"
            f"    α95 {_value(geo, 'alpha95_mrad')} mrad{count}\n"
            f"Wave intensity    FWHM {_value(wave, 'fwhm_nm')} nm    D50 {_value(wave, 'd50_nm')} nm"
            f"    D80 {_value(wave, 'd80_nm')} nm    D95 {_value(wave, 'd95_nm')} nm\n"
            f"Diffraction    α95 {_value(wave, 'alpha95_mrad')} mrad    {edge} mrad")
        source = _selection_text(meta["beam_selection"])
        origin = wave.get("origin_xy_nm")
        if isinstance(origin, list) and len(origin) == 2 and all(_number(v) for v in origin):
            self.real.setToolTip(f"Coordinates relative to the saved origin ({origin[0]:.5g}, {origin[1]:.5g}) nm.")
        else:
            self.real.setToolTip("")
        scope = "Approximate reconstruction. Imaging resolution remains unverified."
        if not wave["reliable"]:
            scope = "Provisional result. " + scope
        if wave["warnings"]:
            scope += " " + wave["warnings"][0]
        self.note.setText(scope + "\nBeam selection   " + source)
        self.note.setToolTip("\n".join(wave["warnings"]))
        self.details.setPlainText(f"{path}\n\n" + json.dumps(meta, indent=2, ensure_ascii=False))
        self.tabs.setCurrentIndex(0)
        self.tabs.show()
        self.phase.setEnabled(amplitude is not None or pupil is not None)
        for widget in (self.log_scale, self.log_diffraction, self.fit, self.full):
            widget.setEnabled(True)
        self._draw()
        self._fit()
        return True

    def _draw(self):
        if self.snapshot is None:
            return
        meta, x, q, intensity, far, amplitude, pupil = self.snapshot
        wave = meta["wave"]
        phase = self.phase.isChecked()
        self.log_scale.setEnabled(not phase or amplitude is None)
        self.log_diffraction.setEnabled(not phase or pupil is None)
        if phase and amplitude is not None:
            index = wave.get("representative_mode")
            label = f"Mode {index+1}" if type(index) is int else "Mode"
            self.real.draw(x, amplitude, f"{label} phase before source blur", log=False, phase=True)
        else:
            self.real.draw(x, intensity, "Probe intensity", log=self.log_scale.isChecked())
        if phase and pupil is not None:
            energy = wave.get("representative_energy_eV")
            label = f" at {energy:.12g} eV" if _number(energy) else ""
            self.far.draw(q, pupil, "Pupil phase" + label, log=False, phase=True)
        else:
            self.far.draw(q, far, "Diffraction intensity", log=self.log_diffraction.isChecked())

    def _fit(self):
        meta, x, q, intensity, far, _, _ = self.snapshot
        self.real.fit_signal(x, intensity, meta["wave"].get("fwhm_nm"))
        self.far.fit_signal(q, far)

    def _full_grids(self):
        self.real.autoRange()
        self.far.autoRange()
