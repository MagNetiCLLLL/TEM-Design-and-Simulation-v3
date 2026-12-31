"""Native Windows validation of the editor high-accuracy batch dialog."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch


def _launch(value):
    parts = [float(x) for x in value.split(",")]
    if len(parts) == 1:
        parts.extend([0., .3, .01, 0.])
    if len(parts) != 5:
        raise ValueError("Specify x or x,y,energy,polar,azimuth")
    return dict(zip(("x_nm","y_nm","energy_ev","polar_deg","azimuth_deg"),parts))


def specimen_metrics(data, result):
    """Check the full source census and measure the beam about its own chief ray."""
    import numpy as np
    from temsim.editor_batch_gun import digest
    from temsim.physics.beam_statistics import _weighted_quantile, transverse_beam_statistics

    for name in ("electrons", "paths"):
        if digest(data/(name+".npz")) != result[name+"_sha256"]:
            raise ValueError("Batch output digest mismatch")
    with np.load(data/"electrons.npz", allow_pickle=False) as file:
        ids, phase, weights = file["source_id"], file["sample"], file["weight"]
        labels, exits = file["component"], file["gun_exit"]
    count = result["count"]
    if (phase.shape != (count, 6) or any(a.shape != (count,) for a in (ids, labels, weights, exits))
            or len(np.unique(ids)) != count or int(exits.sum()) != result["gun_exits"]):
        raise ValueError("Incomplete source census")
    at_sample = np.isfinite(phase[:, 0])
    if (int(at_sample.sum()) != result["specimen"] or np.any(at_sample & ~exits)
            or not np.isfinite(phase[at_sample]).all()):
        raise ValueError("Unexpected specimen population")
    names, counts = np.unique(labels, return_counts=True)
    expected = {**result["stops"], **result["detectors"]}
    if dict(zip(names, counts)) != {k: v for k, v in expected.items() if v}:
        raise ValueError("Terminal counts do not match the source census")
    if not at_sample.any():
        return None
    x, tx, y, ty = phase[at_sample, :4].T
    w = weights[at_sample]
    stats = transverse_beam_statistics(x, y, tx, ty, weights=w)
    radii = np.hypot(x-stats.mean_x_m, y-stats.mean_y_m)
    return dict(d50_nm=2.e9*_weighted_quantile(radii, w/w.sum(), .5),
                d95_nm=2.e9*stats.radius_95_m, rms_radius_nm=1.e9*stats.radius_rms_m,
                alpha95_mrad=1.e3*stats.convergence_95_rad,
                centre_nm=[1.e9*stats.mean_x_m, 1.e9*stats.mean_y_m],
                chief_slope_mrad=[1.e3*stats.mean_tx_rad, 1.e3*stats.mean_ty_rad],
                effective_samples=float(w.sum()**2 / np.dot(w, w)))


def measure_exact(window, output, positions):
    """Time the native Trace exact button through the first completed plot paint."""
    import numpy as np
    from tools.nanoprobe_total_field.benchmark_live_gui import spin
    from tools.nanoprobe_total_field.benchmark_single_ray import _Paint

    window.workspace.show_single_electron_ray()
    spin(200)
    tab = window.workspace.single_electron_rays
    panel, watch = tab.emission, _Paint(tab)
    timings = []
    for index, position in enumerate(positions):
        for key, value in position.items():
            panel.inputs[key].setValue(value)
        spin(50)
        started = perf_counter()
        watch.start, watch.end = started, None
        panel.exact_button.click()
        if panel._work is None:
            raise RuntimeError(panel.status.text())
        while panel._work or watch.end is None:
            spin(10)
            if panel._work is None and panel.result is None:
                raise RuntimeError(panel.status.text())
            if perf_counter() - started > 1200.:
                raise TimeoutError(panel.status.text())
        result = panel.result
        if result.metadata["emission"] != position:
            raise ValueError("Unexpected or rounded emission settings")
        if result.metadata.get("reused_segments"):
            raise ValueError("This measurement requires a new emission")
        name = f"launch-{index}"
        points = np.column_stack((result.x_mm, result.y_mm, result.z_mm))
        np.savez_compressed(output/(name+".npz"), points=points,
                            metadata=json.dumps(result.metadata), ms=watch.end)
        if not window.grab().save(str(output/(name+".png"))):
            raise OSError("Could not capture the exact-launch window")
        timings.append(dict(**position, ms=watch.end, terminal=result.metadata["component"]))
        print(timings[-1], flush=True)
    (output/"timings.json").write_text(json.dumps(timings,indent=2),encoding="utf8")


def run(method, probe, output, *, gun=None, count=100000, exact=(), keep_gun=False,
        projection="diffraction", camera=False, stationary=False):
    if sys.platform != "win32":
        raise ValueError("Select the native Windows Qt backend for this verification")
    output = Path(output).resolve()
    output.mkdir(parents=True)
    os.environ.update(LOCALAPPDATA=str(output), QT_QPA_PLATFORM="windows")
    import psutil

    peak = 0
    host = psutil.Process()

    def poll_memory():
        nonlocal peak
        total = 0
        for child in (host, *host.children(recursive=True)):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        peak = max(peak,total)

    from PySide6.QtCore import QProcess, QSettings, Qt
    from temsim.app import create_application
    from temsim.gui.batched_rays import batch_request
    from temsim.gui.main_window import MainWindow
    from temsim.gui.joint_fem_page import JointFEMPage
    from temsim.fem import eels_mesh, illumination_mesh, projector_mesh
    from temsim.fem.profiles import default_fem_profile, load_profile
    from tools.nanoprobe_total_field.benchmark_live_gui import spin

    eels_mesh.load()
    projector_mesh.load()
    mesh = dict(eels=eels_mesh.MESH_SHA256,projector=projector_mesh.MESH_SHA256,
                column=illumination_mesh.verify_inputs(load_profile(default_fem_profile())))
    with ExitStack() as scope:
        settings = QSettings(str(output/"settings.ini"),QSettings.IniFormat)
        for module in ("main_window","interactive_calculation","instrument_configuration_dialog"):
            scope.enter_context(patch(f"temsim.gui.{module}.QSettings",return_value=settings))
        scope.enter_context(patch("temsim.app.application_settings",return_value=settings))
        scope.enter_context(patch("temsim.gui.result_files.application_result_library_root",return_value=output))
        # Suppress unrelated startup previews only.
        scope.enter_context(patch.object(MainWindow,"schedule_preview",lambda *a,**kw: None))
        app = create_application([])
        with patch.object(JointFEMPage,"start"):
            window = MainWindow(joint_fem_startup=True)
        scope.callback(app.processEvents)
        scope.callback(window.close)
        window.setAttribute(Qt.WA_DontShowOnScreen,True)
        window.resize(2200,1270)
        window.show()
        spin(250)
        window.set_simulation_mode(method)
        window.apply_operating_modes(probe,None)
        window.apply_operating_modes(None, projection)
        # The receiver is an independent hardware action. Changing a relay
        # never inserts a camera or retracts an upstream detector.
        if stationary:
            window.state.ac_deflector.scan_enabled = False
            window.state.descan_deflector.scan_enabled = False
        if camera:
            for plane in window.state.recording_planes:
                plane.inserted = plane.key == "camera"
            if not window.state.camera.inserted:
                raise RuntimeError("The active column has no inserted camera")
        window.high_rays.setValue(count)
        window.high_step.setValue(.05)
        spin(300)
        if exact:
            return measure_exact(window, output, exact)
        request = batch_request(window)
        if json.loads(request)["context"]["mode"] != projection:
            raise ValueError("The GUI did not switch to the requested projection")
        if json.loads(request)["count"] != count:
            raise ValueError(f"The High-accuracy rays control did not accept {count:,} electrons")
        (output/"job.json").write_bytes(request)
        data = output/"data"
        begin = perf_counter()
        process = None
        if gun is None:
            window.batch_rays_button.click()
            dialog = window.batch_rays_dialog
            assert dialog is not None
        else:
            # Same-method, exact dependency check inside the worker.
            # Use a private QProcess so Qt keeps servicing events during the run.
            process = QProcess(window)
            process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            job_file = Path(__file__).resolve().parents[2]/"src/temsim/editor_batch_job.py"
            process.start(sys.executable,["-u",str(job_file),str(output/"job.json"),str(data),
                                          "--verified-gun",str(Path(gun).resolve())])
            if not process.waitForStarted(30000):
                raise RuntimeError(process.errorString())
            while process.state()!=QProcess.ProcessState.NotRunning:
                spin(150)
                poll_memory()
                line = bytes(process.readAllStandardOutput()).decode("utf8",errors="replace")
                if line:
                    print(line,flush=True,end="")
            print(bytes(process.readAllStandardOutput()).decode("utf8",errors="replace"),flush=True)
            if process.exitCode()!=0:
                raise RuntimeError("Batch worker failed")
            if batch_request(window)!=request:
                raise RuntimeError("The editor changed during validation")
            dialog = window.open_batched_rays(folder=data)
        last = ""
        while dialog.result is None:
            spin(150)
            poll_memory()
            if dialog.status.text()!=last:
                last = dialog.status.text()
                print(last,flush=True)
            if dialog.result is None and not dialog.cancel_button.isEnabled():
                raise RuntimeError(last)
        dialog.resize(2000,960)
        spin(350)
        pixmap = dialog.grab()
        seconds = perf_counter()-begin
        assert pixmap.save(str(output/"batch.png"))
        result = dialog.result
        assert (result["method"],result["illumination"],result["count"])==(method,probe,count)
        assert result["request_sha256"]==hashlib.sha256(request).hexdigest()
        if camera and set(result["detectors"]) != {"camera"}:
            raise ValueError("Unexpected receiver in the camera-only run")
        if gun is None:
            data.mkdir()
            if keep_gun:
                for part in (Path(dialog.scratch.path())/"output").glob("gun*"):
                    shutil.copyfile(part, data/part.name)
            for name in ("paths.npz","electrons.npz","result.json"):
                shutil.copyfile(Path(dialog.scratch.path())/"output"/name,data/name)
        result = dict(result, mesh=mesh, stationary=stationary, reused_gun=bool(gun),gui_seconds=seconds,peak_sampled_rss=peak)
        result["beam_at_specimen"] = specimen_metrics(data, result)
        (output/"measurement.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
        print(dialog.status.text(),dialog.census.text(),flush=True)
        dialog.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",required=True,choices=("thin","coil"))
    parser.add_argument("--probe",required=True,choices=("nano_probe","micro_probe"))
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--verified-gun",type=Path)
    parser.add_argument("--projection", choices=("imaging", "diffraction"), default="diffraction")
    parser.add_argument("--camera", action="store_true", help="Insert the camera and retract other receivers")
    parser.add_argument("--stationary", action="store_true", help="Park the scan and descan for an optical calibration")
    parser.add_argument("--count",type=int,default=100_000)
    parser.add_argument("--exact",nargs="+",type=_launch,metavar="X[,Y,EV,POLAR,AZIMUTH]",
                        help="Measure fresh single-electron launches instead of a population")
    parser.add_argument("--keep-gun",action="store_true",help="Preserve verified gun slices for paired checks")
    a = parser.parse_args()
    run(a.method,a.probe,a.output,gun=a.verified_gun,count=a.count,exact=a.exact,keep_gun=a.keep_gun,
        projection=a.projection, camera=a.camera, stationary=a.stationary)
