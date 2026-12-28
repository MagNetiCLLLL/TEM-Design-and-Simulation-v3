"""Capture the actual Normal B FEM page from tip to fluorescent screen or imaging camera."""
from __future__ import annotations

import argparse
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.gui.joint_fem_page import JointFEMPage


def capture(incident, projection, output, *, imaging=False):
    """Use the same checks and plotting code as a finished GUI worker."""
    app = QApplication.instance() or QApplication([])
    page = JointFEMPage()
    try:
        page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        page.total_field_manifest = default_fem_profile()
        page.profile = load_profile(page.total_field_manifest)
        validate_active_fem_profile(page.profile)
        mode = page.projector.mode
        if imaging:
            mode.setCurrentIndex(next(i for i in range(mode.count()) if mode.itemData(i) == ("imaging", "camera")))
        receiver = "camera" if imaging else "flu_screen"
        page.resize(1820, 1120)
        page.show()
        page._show_illumination(incident, *page._preset(), projection=projection)
        page._set_job_controls(True)
        if (page.projection is None or page.projection[0]["geometry"]["detector"] != receiver
                or 4 not in page._curves or not page._detail):
            raise ValueError(f"No continuous tip-to-{receiver} paths. Retrace Normal and its projection.")
        for _ in range(3):
            app.processEvents()
            page._fit_rays()
        app.processEvents()
        if not page.grab().save(str(output), "PNG"):
            raise OSError(f"Cannot write {output}")
        print(page.projector.info.text())
        print(f"Saved {output} with {len(page.projection[1].source_ids)} matched display rays")
    finally:
        page.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incident", type=Path, help="Completed default Normal B replay")
    parser.add_argument("projection", type=Path, help="Matching 50 mm screen or 100000x camera projection")
    parser.add_argument("output", type=Path, help="Output PNG")
    parser.add_argument("--imaging", action="store_true", help="Use the imaging camera and retract the screen")
    args = parser.parse_args(argv)
    capture(args.incident.resolve(), args.projection.resolve(), args.output, imaging=args.imaging)


if __name__ == "__main__":
    main()
