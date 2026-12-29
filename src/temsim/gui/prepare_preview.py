"""Prepare this installation's first Thin Lens preview without opening a window.

Runs the same capture, particle worker, controller and archive writer as the GUI.
The prepared index is separate from the user's selected and last-used results.
"""
from __future__ import annotations

import sys
from time import monotonic

from PySide6.QtCore import QCoreApplication, QTimer

from temsim.assembly.catalog import AssemblyCatalog
from temsim.automatic_result import AutomaticResult
from temsim.branding import application_result_library_root
from temsim.gui.calculation_controller import CalculationController
from temsim.gui.startup_preview import editor_settings, initialize_thin_editor
from temsim.optics.column import default_state
from temsim.physics.optical_tuning import TUNING_PROFILES


def main():
    app = QCoreApplication.instance() or QCoreApplication(sys.argv)
    store = AutomaticResult(application_result_library_root() / "prepared")
    state = default_state()
    catalog = AssemblyCatalog()
    initialize_thin_editor(state, catalog, catalog.default_selection())
    settings = editor_settings(state)
    from temsim.calculation_manifest import solver_source_identity
    implementation = solver_source_identity()
    jobs = CalculationController(startup_result_store=store)
    profile = TUNING_PROFILES["Preview"]
    started = monotonic()
    last_message = started

    def failed(message):
        print("Preview preparation failed — " + str(message), file=sys.stderr, flush=True)
        app.exit(1)

    def progress(quality, completed, total, label):
        nonlocal last_message
        if monotonic() - last_message >= 15:
            last_message = monotonic()
            print(f"{last_message-started:.0f} s  {label}", flush=True)

    def save(quality, result, elapsed):
        try:
            from temsim.calculation_cache import state_model_signature
            if (result.model_signature != state_model_signature(state)
                    or solver_source_identity() != implementation
                    or editor_settings(state) != settings
                    or not result.simulation.metrics.get("section_full_path")):
                raise ValueError("The default inputs changed or the requested column is incomplete")
            jobs.archive_completed_section(result, editor=settings)
        except Exception as exc:
            failed(exc)

    def finished(info):
        if info["status"] == "failed":
            failed(info.get("error", "Could not write the preview"))
        elif info["status"] == "saved":
            if not info.get("auto_startup_saved"):
                failed(info.get("auto_startup_error", "Could not publish the preview index"))
                return
            print(f"Prepared {info['particle_count']:,} electrons in {monotonic()-started:.1f} s. "
                  f"File {info['path']}", flush=True)
            app.exit(0)

    def start():
        try:
            print(f"Preparing {profile.rays:,} Thin Lens preview electrons on this computer.", flush=True)
            jobs.submit_background(state, profile.quality, profile.rays, profile.step_mm, particle_tuning=True)
        except Exception as exc:
            failed(exc)

    jobs.progress_changed.connect(progress)
    jobs.failed.connect(lambda quality, message: failed(message))
    jobs.result_ready.connect(save)
    jobs.section_archive_changed.connect(finished)
    QTimer.singleShot(0, start)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
