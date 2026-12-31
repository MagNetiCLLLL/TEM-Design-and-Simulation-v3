"""Capture the Qt analysis dialog for a verified exposure with optional axial fits."""
import argparse
from pathlib import Path

from PySide6.QtCore import Qt

from temsim.app import create_application
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.fem_ronchigram import RonchigramDialog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("exposure", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    app = create_application([])
    report = load_profile(args.illumination/"result.json")
    dialog = RonchigramDialog(default_fem_profile(), args.illumination, report, allow_exposure=True)
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    dialog.resize(1400, 890)
    dialog.show()
    app.processEvents()
    dialog.load_folder(args.exposure, exposure=True)
    if dialog.frame is None:
        raise ValueError(dialog.counts.text())
    dialog.controls.setChecked(dialog.selection.count() == 5)
    dialog.axial.setChecked(dialog.distribution.count() == 3)
    dialog.distribution.setCurrentIndex(dialog.distribution.count()-1)
    dialog.ratio.setChecked(True)
    args.output.mkdir(exist_ok=True, parents=True)
    name = "gui-default" if report["source_sampling"]["method"] == "angular_quadrature" else "gui"
    for suffix in ("", "-counts"):
        if suffix:
            dialog.distribution.setCurrentIndex(0)
            dialog.ratio.setChecked(False)
            dialog.stretch.setChecked(True)
        app.processEvents()
        if not dialog.grab().save(str(args.output/(name+suffix+".png"))):
            raise OSError("Could not save the rendered dialog")
    dialog.close()


if __name__ == "__main__":
    main()
