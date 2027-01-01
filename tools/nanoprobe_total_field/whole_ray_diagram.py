"""Capture a B Nanoprobe Normal or parallel TEM Microprobe from tip to receiver."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QFontMetrics

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.gui.illumination_controls import TEM_B, tem_b_options
from temsim.gui.joint_fem_page import JointFEMPage


def _launch(plan):
    """Reconstruct the GUI options for this launch without starting another trace."""
    mode = plan["mode"]
    if mode == "micro_probe" and plan.get("tem_b") is True:
        options = tem_b_options(count=plan["count"], seed=plan["seed"])
    elif (mode == normal_default.MODE and not plan.get("tem_b")
          and plan["geometry"] == normal_default.DUAL_GAP):
        options = normal_default.dual_gap_options(count=plan["count"], seed=plan["seed"])
    else:
        raise ValueError("Expected a B Nanoprobe Normal or B Microprobe TEM launch")
    return mode, options


def select_receiver(bar, *, imaging=False, diffraction_camera=False):
    """Choose the same projector mode and target as in the interactive GUI."""
    if imaging and diffraction_camera:
        raise ValueError("Select one camera mode")
    option = ("imaging" if imaging else "diffraction", "camera" if imaging or diffraction_camera else "flu_screen")
    mode = bar.mode
    mode.setCurrentIndex(next(i for i in range(mode.count()) if mode.itemData(i) == option))
    return option


def capture_corrector(app, data, output, *, objective=False):
    """Export the calibrated Lens fields view without loading a saved illustration."""
    from temsim.gui.projector_fields import check_fields, ProjectorFieldsDialog

    check_fields(data)
    view = ProjectorFieldsDialog(data)
    try:
        view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        if not view.image_corrector:
            raise ValueError("The projection has no physical image corrector")
        auxiliary = "auxiliary_hexapoles" in view.image_corrector
        view.resize(1510 if auxiliary or objective else 1210, 880 if objective else 770)
        view.show()
        if objective:
            if not view.cartridge:
                raise ValueError("The projection has no physical objective cartridge")
            view.objective.click()
            expected = 4
        else:
            view.insert.click()
            expected = 6 if auxiliary else 4 if "DP" in view.image_corrector["z_mm"] else 3
        for _ in range(3):
            app.processEvents()
            view.canvas.draw()
        if len(view.canvas.figure.axes) != expected:
            raise ValueError("The installed geometry does not match this projection")
        if not view.grab().save(str(output), "PNG"):
            raise OSError(f"Cannot write {output}")
        print(f"Saved {output} with calibrated {'objective cartridge' if objective else 'lens and multipole sections'}")
    finally:
        view.close()


def capture(incident, projection, output, *, imaging=False, diffraction_camera=False,
            image_corrector=None, ol_post_field=None):
    """Use the same checks and plotting code as a finished GUI worker."""
    from temsim.app import create_application

    app = create_application([])
    if not QFontMetrics(app.font()).inFont("A"):
        raise RuntimeError("Qt has no usable UI font. On Windows unset QT_QPA_PLATFORM and use native Qt.")
    paths = [p.resolve() for p in (output, image_corrector, ol_post_field) if p is not None]
    if len(set(paths)) != len(paths):
        raise ValueError("Choose distinct outputs for the ray diagram and field views")
    page = JointFEMPage()
    try:
        page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        page.total_field_manifest = default_fem_profile()
        page.profile = load_profile(page.total_field_manifest)
        validate_active_fem_profile(page.profile)
        mode, receiver = select_receiver(page.projector, imaging=imaging, diffraction_camera=diffraction_camera)
        if imaging or diffraction_camera:
            page.projector.scale.setValue(load_profile(projection / "projection.json")["calibration"]["target"])
        illumination, options = _launch(load_profile(incident / "proposal.json"))
        # This private export page has no user-selected readout. Match the
        # receiver recorded in the trace without changing live GUI defaults.
        if illumination == "micro_probe":
            with QSignalBlocker(page.working_point):
                page.working_point.setCurrentIndex(page.working_point.findData(TEM_B))
        page.readout.setCurrentIndex(page.readout.findData(receiver))
        page.resize(2460, 1160)
        page.show()
        page._show_illumination(incident, illumination, options, projection=projection)
        page._set_job_controls(True)
        if (page.projection is None or page.projection[0]["geometry"]["detector"] != receiver
                or page.projection[0]["calibration"]["mode"] != mode
                or abs(page.ray_paths.z_mm[0]) > 1.e-9 or not {3, 4} <= page._curves.keys()):
            raise ValueError(f"No continuous tip-to-{receiver} paths. Retrace the beam and its projection.")
        survey = page.projection[0].get("zoom_survey")
        if survey is not None and survey.get("illumination_mode", normal_default.MODE) != illumination:
            raise ValueError("The projected field survey does not match the displayed illumination")
        # The Receiver button also requests a separate specimen observation.
        # Show the recorded endpoint census immediately in Position X-Y.
        page.beam_panel.select_z(page.projection[1].z_mm[-1])
        page.beam_panel.tabs.setCurrentIndex(0)
        for width in (2460, 3100, 3840):
            page.resize(width, 1160)
            for _ in range(3):
                app.processEvents()
                page._fit_rays()
            app.processEvents()
            if all(item.label.isVisible() for item in page.plot.plotItem.items
                   if hasattr(item, "aperture_key")):
                break
        else:
            raise ValueError("An aperture caption is hidden in the full column view")
        left, right = page.plot.getViewBox().viewRange()[0]
        if left > 0. or right < page.projection[1].z_mm[-1]:
            raise ValueError("The plotted range clips the tip or receiver")
        calibration = page.projection[0]["calibration"]
        if "zoom" in calibration:
            if (not page.projector.zoom.isVisible()
                    or page.projector.zoom.currentData() != calibration["target"]):
                raise ValueError("The displayed preset does not match the calibrated projection")
        if diffraction_camera and "diffraction_zoom" in calibration:
            if (not page.projector.length.isVisible()
                    or page.projector.length.currentData() != calibration["target"]):
                raise ValueError("The displayed camera length does not match the calibrated projection")
        if page.readout.currentData() != receiver or page.beam_panel.tabs.currentIndex() != 0:
            raise ValueError("The exported beam panel no longer shows the selected receiver census")
        if not page.grab().save(str(output), "PNG"):
            raise OSError(f"Cannot write {output}")
        print(page.projector.info.text())
        print(f"Saved {output} with {len(page.projection[1].source_ids)} matched display rays")
        if image_corrector is not None:
            capture_corrector(app, page.projection[0], image_corrector)
        if ol_post_field is not None:
            capture_corrector(app, page.projection[0], ol_post_field, objective=True)
    finally:
        page.close()
        page.deleteLater()


def main(argv=None):
    # A redirected Windows console can reject the delta symbol in the Qt
    # status label before the remaining field captures are written.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incident", type=Path, help="Completed B Nanoprobe Normal or B Microprobe TEM replay")
    parser.add_argument("projection", type=Path, help="Matching diffraction or camera imaging projection")
    parser.add_argument("output", type=Path, help="Output PNG")
    parser.add_argument("--image-corrector", type=Path, metavar="PNG",
                        help="Additionally export the physical image corrector and signed winding currents")
    parser.add_argument("--ol-post-field", type=Path, metavar="PNG",
                        help="Export calibrated post-specimen hardware, axial profiles and upstream field")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--imaging", action="store_true", help="Image at the camera with the screen retracted")
    camera.add_argument("--diffraction-camera", action="store_true",
                        help="Record diffraction at the camera with the screen retracted")
    args = parser.parse_args(argv)
    capture(args.incident.resolve(), args.projection.resolve(), args.output,
            imaging=args.imaging, diffraction_camera=args.diffraction_camera, image_corrector=args.image_corrector,
            ol_post_field=args.ol_post_field)


if __name__ == "__main__":
    main()
