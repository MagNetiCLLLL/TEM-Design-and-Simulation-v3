"""Verify completed Murphy–Good vacuum runs and capture the native Qt workbench."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def check_setup(ui, mode, report):
    from temsim.fem import eels_stable, eels_vacuum
    from temsim.physics.mg_emission import METHOD

    column = report["column"]
    flags = ui.arguments()
    high = mode != "wide"
    if (
        not eels_vacuum.is_vacuum(column)
        or eels_vacuum.is_mono(column) != (mode == "mono")
        or column["source_sampling"]["method"] != METHOD
        or "--vacuum" not in flags or "--mg-feg" not in flags or "--cold-feg" in flags
        or ("--mono" in flags) != (mode == "mono")
        or ("--survey" in flags) != (mode == "spread")
        or ("--stable-focus" in flags) != high
        or ui.emitted.currentData() != column["emitted"]
        or ui.source_seed.value() != column["illumination_seed"]
        or ui.dispersion.currentData() != report["target_um_ev"]
        or report["target_um_ev"] != (eels_stable.HIGH_GAIN if high else 1600)
        or report["slit_ev"] is not None
        or bool(column.get("mg_relay")) != ("MG matched" in ui.status.text())
        or ui.flow.values[-1].text() != f"{report['detected']:,}"
    ):
        raise ValueError(f"{mode} settings or displayed population do not match the requested acquisition")
    entrance = column["entrance_z_mm"]
    detector = entrance + next(s for s, label in report["stations"] if label == "EELS")
    if not np.isclose(ui.rays.extent, detector, rtol=0, atol=1e-6) or not any(
        not stopped and len(xy) and z[0] == 0 and np.isclose(z[-1], detector, rtol=0, atol=1e-6)
        for _, z, xy, stopped, _ in ui.rays.paths
    ):
        raise ValueError(f"{mode} has no complete path from the tip to the EELS detector")


def check_spectrum(spec, folder, report, *, weighted=False):
    mode = folder.name
    zero = report.get("zero_calibration", {}).get("zero_ev", 0.0)
    from temsim.fem.eels_archive import open_electrons
    with open_electrons(folder / "electrons.npz") as source, np.load(source, allow_pickle=False) as data:
        pixel = data["pixel"]
        hit = pixel >= 0
        axis = data["loss_axis_ev"] - zero
        counts = np.bincount(pixel[hit], minlength=len(axis))
        if weighted:
            from tools.nanoprobe_total_field.eels_cold import current_profile

            current = np.bincount(pixel[hit], weights=data["current_uA"][hit], minlength=len(axis))
            metrics, response = current_profile(report, data)
            expected = (current * 1e6, response)
            for k, measured in (("fwhm_ev", spec.weighted_width_ev), ("outer_ev", spec.weighted_span_ev)):
                if metrics[k] is None and measured is None:
                    continue
                if measured is None or metrics[k] is None or not np.isclose(measured, metrics[k], atol=1e-12, rtol=0):
                    raise ValueError(f"{mode} weighted {k} disagrees with detector replay")
            if "Weighted ZLP FWHM" not in spec.readout.text() or "pA" not in spec.plot.getAxis("left").labelText:
                raise ValueError(f"{mode} needs a weighted spectrum and a current width label")
        else:
            expected = (counts, data["psf_e"], data["readout_e"])
    if (
        counts.sum() != report["detected"]
        or spec.current.isChecked() != weighted
        or spec.plot.getAxis("bottom").scale != (1000 if mode == "mono" else 1)
        or not np.array_equal(spec.data[0], axis)
        or len(spec.lines[0]) != len(expected)
        or any(not np.array_equal(line.yData, y) for line, y in zip(spec.lines[0], expected))
    ):
        raise ValueError(f"{mode} detector channels, hits or display units disagree")
    lo, hi = spec.plot.viewRange()[0]
    peak = metrics["peak_ev"] if weighted else report["sensor"]["peak_ev"]
    if peak is None or not lo <= peak - zero <= hi or (mode != "mono" and (lo > axis[0] or hi < axis[-1])):
        raise ValueError(f"{mode} spectrum is cropped or missing its calibrated peak")
    if mode == "spread":
        x, raw, psf, readout, current = spec.survey
        tail = (current,) if weighted else (raw, psf, readout)
        if weighted:
            with np.load(folder / "survey.npz", allow_pickle=False) as data:
                if "psf_pA" in data:
                    tail += (data["psf_pA"],)
        left, right = spec.detail.viewRange()[0]
        if (
            not spec.detail.isVisible() or left > axis[-1] or right < x[-1]
            or not x[-1] > axis[-1] or raw.sum() != report["survey"]["retained_hits"]
            or not np.isclose(current.sum(), report["survey"]["retained_pA"], rtol=1e-12, atol=0)
            or len(spec.lines[-1]) != len(tail)
            or any(not np.array_equal(line.yData, y) for line, y in zip(spec.lines[-1], tail))
        ):
            raise ValueError("Extended exposure range or channel totals disagree")


def screenshots(runs, dest):
    # Use the native Windows font engine even in a background capture.
    if os.name == "nt":
        os.environ["QT_QPA_PLATFORM"] = "windows"
    from PySide6.QtCore import Qt
    from temsim.app import create_application
    from temsim.gui.eels_column import EELSColumnDialog

    app = create_application([])
    print("Qt platform", app.platformName(), flush=True)
    dest.mkdir(parents=True, exist_ok=True)

    def refresh():
        for _ in range(10):
            app.processEvents()

    def grab(ui, name):
        labels = [ui.status, ui.metrics]
        if ui.tabs.currentWidget() is ui.spectrum:
            labels.extend((ui.spectrum.readout, ui.spectrum.note))
        for label in labels:
            if not label.isVisible() or label.heightForWidth(label.width()) > label.height() + 1:
                raise ValueError(f"{name} has a clipped label: {label.text()}")
        path = dest / f"{name}.png"
        if not ui.grab().save(str(path)):
            raise OSError(path)
        print(path, flush=True)

    for mode in ("spread", "mono", "baseline", "wide"):
        folder = runs / mode
        if not folder.is_dir():
            print("Skipping absent", folder, flush=True)
            continue
        ui = EELSColumnDialog()
        ui.setAttribute(Qt.WA_DontShowOnScreen)
        ui.resize(1920, 1080)
        ui.show()
        try:
            if not ui.open_result(folder):
                raise ValueError(f"{mode} could not be opened. {ui.intro.text()}")
            report = json.loads((folder / "result.json").read_text(encoding="utf8"))
            check_setup(ui, mode, report)
            print(ui.status.text(), ui.rays.summary.text(), flush=True)
            ui.tabs.setCurrentWidget(ui.rays)
            for expand, label in ((False, "linear"), (True, "expanded")):
                ui.rays.expand.setChecked(expand)
                refresh()
                lo, hi = ui.rays.plot.viewRange()[0]
                if lo > 0 or hi < ui.rays.extent or ui.rays.axis.expanded != expand:
                    raise ValueError(f"{mode} full-column view is cropped or has the wrong transverse scale")
                grab(ui, f"{mode}-{label}")
            ui.tabs.setCurrentWidget(ui.spectrum)
            if mode == "wide":
                ui.spectrum.view.setCurrentIndex(1)  # full detector, including the independent tail check
            refresh()
            check_spectrum(ui.spectrum, folder, report)
            print(ui.spectrum.readout.text(), flush=True)
            grab(ui, f"{mode}-spectrum")
            if mode in ("spread", "mono"):
                ui.spectrum.current.setChecked(True)
                refresh()
                check_spectrum(ui.spectrum, folder, report, weighted=True)
                print(ui.spectrum.readout.text(), flush=True)
                grab(ui, f"{mode}-current")
        finally:
            ui.close()
            ui.deleteLater()
            app.processEvents()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    screenshots(args.runs, args.dest)
