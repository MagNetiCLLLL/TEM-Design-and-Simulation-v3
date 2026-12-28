"""Capture the actual Normal B FEM page from tip to inserted fluorescent screen."""
from __future__ import annotations

import argparse
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.gui.joint_fem_page import JointFEMPage


def capture(incident, projection, output):
    """Use the same checks and plotting code as a finished GUI worker."""
    app = QApplication.instance() or QApplication([])
    page = JointFEMPage()
    try:
        page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        page.total_field_manifest = default_fem_profile()
        page.profile = load_profile(page.total_field_manifest)
        validate_active_fem_profile(page.profile)
        page.resize(1820, 1120)
        page.show()
        page._show_illumination(incident, *page._preset(), projection=projection)
        page._set_job_controls(True)
        if (page.projection is None or page.projection[0]["geometry"]["detector"] != "flu_screen"
                or 4 not in page._curves or not page._detail):
            raise ValueError("No continuous tip-to-screen paths. Retrace Normal and its fluorescent screen.")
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
    parser.add_argument("projection", type=Path, help="Matching 50 mm diffraction projection with --detector flu_screen")
    parser.add_argument("output", type=Path, help="Output PNG")
    args = parser.parse_args(argv)
    capture(args.incident.resolve(), args.projection.resolve(), args.output)


if __name__ == "__main__":
    main()
