"""Exercise a pair of single-electron jobs on the actual Windows GUI.

Use a fresh scratch directory per method and illumination. Only automatic
ensemble previews in the editors are suppressed. No emission, transport,
projection, data acceptance or plotting operation is replaced.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("thin", "coil", "hard_edge_lens_fem"))
    parser.add_argument("--probe", required=True, choices=("nano_probe", "micro_probe"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--specimen", action="store_true", help="Also check Si in Thin Lens or carbon in Nano FEM")
    parser.add_argument("--benchmark", action="store_true",
                        help="Measure Diffraction exact, replay, interpolation and worker reuse")
    parser.add_argument("--serial-coil", action="store_true", help="Run coil controls sequentially")
    args = parser.parse_args()
    if args.benchmark and args.specimen:
        parser.error("Benchmark and specimen checks require separate runs")
    if sys.platform != "win32":
        parser.error("Use Windows for native Qt screenshots")
    fem = args.method == "hard_edge_lens_fem"
    micro = args.probe == "micro_probe"
    if args.specimen and not (args.method == "thin" or (fem and not micro)):
        parser.error("This additional case requires Thin Lens or Nanoprobe FEM")
    out = args.output.resolve()
    out.mkdir(parents=True)
    os.environ.update(LOCALAPPDATA=str(out), QT_QPA_PLATFORM="windows")

    from PySide6.QtCore import QSettings, Qt
    from temsim.app import create_application
    from temsim.fem import eels_mesh, illumination_mesh, projector_mesh
    from temsim.fem.profiles import default_fem_profile, load_profile
    from temsim.gui.joint_fem_page import JointFEMPage
    from temsim.gui.main_window import MainWindow
    from tools.nanoprobe_total_field.benchmark_live_gui import launch, spin

    eels_mesh.load()
    projector_mesh.load()
    mesh = dict(eels=eels_mesh.MESH_SHA256, projector=projector_mesh.MESH_SHA256,
                column=illumination_mesh.verify_inputs(load_profile(default_fem_profile())))
    errors = []
    with ExitStack() as scope:
        settings = QSettings(str(out/"settings.ini"), QSettings.IniFormat)
        for module in ("main_window", "interactive_calculation", "instrument_configuration_dialog"):
            scope.enter_context(patch(f"temsim.gui.{module}.QSettings", return_value=settings))
        scope.enter_context(patch("temsim.app.application_settings", return_value=settings))
        scope.enter_context(patch("temsim.gui.result_files.application_result_library_root", return_value=out))
        scope.enter_context(patch.object(MainWindow, "_show_error", lambda _, message: errors.append(message)))
        scope.enter_context(patch.object(MainWindow, "schedule_preview", lambda *a, **kw: None))
        app = create_application([])
        # Make the requested selection before starting the real calibration.
        with patch.object(JointFEMPage, "start"):
            window = MainWindow(joint_fem_startup=True)
        scope.callback(app.processEvents)
        scope.callback(window.close)
        window.setAttribute(Qt.WA_DontShowOnScreen, True)
        window.resize(2200, 1270)
        window.show()
        spin(250)
        page = window.fem_page
        workspace = window.workspace
        tab = workspace.single_electron_rays
        emission = tab.emission

        def wait_for(ready):
            deadline = monotonic()+3600
            while not ready():
                spin(100)
                if errors:
                    raise RuntimeError(errors[-1])
                if monotonic() > deadline:
                    raise TimeoutError((page.status.text(), page.projector.info.text(), emission.status.text()))
            spin(150)

        def cleared():
            if (emission.result is not None or tab._trace is not None or tab._planes
                    or any(line.getData()[0] is not None for line in (tab.trajectory, tab.origin, tab.endpoint))):
                raise RuntimeError("The previous electron survived a column change")

        def emit(mode, x, angle, suffix=""):
            workspace.show_single_electron_ray()
            cleared()
            emission.inputs["x_nm"].setValue(x)
            emission.inputs["polar_deg"].setValue(angle)
            spin(150)
            if not emission.emit_button.isVisible() or not emission.emit_button.isEnabled():
                raise RuntimeError("Emission control unavailable")
            button = window._toolbar_preview if mode == "imaging" else emission.emit_button
            button.click()
            wait_for(lambda: emission._work is None)
            ray = emission.result
            if ray is None:
                raise RuntimeError(emission.status.text())
            data = ray.metadata
            if (data["method"], data["illumination"], data["mode"]) != (args.method, args.probe, mode):
                raise ValueError("Wrong column")
            if tab._trace is not ray or not np.array_equal(tab.trajectory.getData()[0], ray.z_mm):
                raise ValueError("The plotted trajectory differs from the worker output")
            xyz = np.column_stack((ray.x_mm, ray.y_mm, ray.z_mm))
            name = f"{args.method}-{args.probe}-{mode}{suffix}"
            if not window.grab().save(str(out/(name+".png"))):
                raise OSError("Could not save the window")
            record = dict(mesh=mesh, knots=len(xyz), start=xyz[0].tolist(), end=xyz[-1].tolist(),
                          sha256=hashlib.sha256(xyz.tobytes()).hexdigest(), metadata=data)
            (out/(name+".json")).write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
            np.savez_compressed(out/(name+".npz"), xyz=xyz)
            print(name, emission.status.text(), flush=True)
            return data

        if args.benchmark:
            from tools.nanoprobe_total_field.benchmark_single_ray import benchmark
            if fem:
                launch(page, micro, None, None)
                wait_for(lambda: page.projection and not window.fem_live_tuning._busy())
                if page.projection[0]["calibration"]["mode"] != "diffraction":
                    raise RuntimeError("The benchmark requires a diffraction calibration")
            else:
                window.set_simulation_mode(args.method)
                window.apply_operating_modes(args.probe, None)
                window.apply_operating_modes(None, "diffraction")
            benchmark(window, args.method, args.probe, out, mesh, parallel_coil=not args.serial_coil)
            return
        if fem:
            launch(page, micro, None, None)
            selector = page.projector.projection
            for mode in ("diffraction", "imaging"):
                selector.setCurrentIndex(selector.findData(mode))
                wait_for(lambda: page.projection and not window.fem_live_tuning._busy()
                         and page.projection[0]["calibration"]["mode"] == mode)
                if page.result["emitted"] != 100_000:
                    raise ValueError("This check expects the standard 100,000-launch working point")
                emit(mode, .2, .1)
            page.column_observation.set_holder(True, 4., 731)
            cleared()
            if args.specimen:
                page.column_observation.set_receiver("camera")
                info = emit("imaging", .2, .1, "-carbon")
                if info["detector"] != "camera" or info["sample"] != "amorphous_carbon":
                    raise ValueError("Sample or readout change lost")
                page.column_observation.set_receiver("flu_screen")
                cleared()
        else:
            window.set_simulation_mode(args.method)
            window.apply_operating_modes(args.probe, None)
            for mode in ("diffraction", "imaging"):
                window.apply_operating_modes(None, mode)
                emit(mode, .1, .01)
            if args.specimen:
                sample = window.state.sample
                sample.inserted, sample.specimen_mode = True, "atomic"
                sample.size_x_nm = sample.size_y_nm = 100.
                sample.cif_path = str(Path(__file__).resolve().parents[2]/"configs/specimens/Si.cif")
                sample.real_inelastic_enabled = True
                for plane in window.state.recording_planes:
                    plane.inserted = plane is window.state.camera
                window.apply_operating_modes(None, "imaging")
                info = emit("imaging", 0., 0., "-silicon")
                if not info.get("material_path_nm", 0.) > 0 or info["detector"] != "camera":
                    raise ValueError("Expected real silicon traversal and a camera hit")
            window.set_simulation_mode("thin" if args.method == "coil" else "coil")
            cleared()
        if errors:
            raise RuntimeError(errors[-1])


if __name__ == "__main__":
    main()
