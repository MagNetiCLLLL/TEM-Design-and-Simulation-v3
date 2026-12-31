"""Exercise the native FEM live-tuning dock on Windows with 100,000 launches.

Run from the project root, e.g. with --mode nanoprobe --output tmp/run1 --stress.
Use --cold-only to retain a disposable session for an explicit --source run.
Times end when Qt finishes painting a new path packet, before display scanout.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter as now
from unittest.mock import patch

import numpy as np
import psutil
from PySide6.QtCore import QEventLoop, QSettings, QSignalBlocker, Qt, QTemporaryDir, QTimer


def spin(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


@contextmanager
def load_workers(enabled, count):
    """Run at most 12 private workers with a hard lifetime per child."""
    children = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def add(matrix=False):
        if enabled:
            task = "import time\n"
            if matrix:
                task += "import numpy as np\na=np.random.default_rng(1207).normal(size=(512,512))\n"
            task += "end=time.monotonic()+300\nwhile time.monotonic()<end:" + ("b=a@a" if matrix else "pass")
            children.append(subprocess.Popen([sys.executable, "-c", task], env=env,
                                             creationflags=subprocess.CREATE_NO_WINDOW))

    try:
        for _ in range(count):
            add()
        spin(1200)
        yield add
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def copy_units(src, dst):
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        if (f.suffix in (".npz", ".sha256") and not f.name.startswith("states-")
                and f.is_file() and f.resolve().is_relative_to(src.resolve())):
            shutil.copyfile(f, dst / f.name)


def _session_paths(source, identity):
    record = json.loads((source / "session.json").read_text(encoding="utf8"))
    if record["identity"] != identity:
        raise ValueError("Cold session does not match the installed inputs, solver and illumination")
    incident, projection = ((source / record[k]).resolve() for k in ("illumination", "projection"))
    if not all(p.is_relative_to(source) for p in (incident, projection)):
        raise ValueError("Session paths escaped the source directory")
    return incident, projection


def launch(page, micro, source, identity):
    from temsim.fem import normal_default
    from temsim.fem.profiles import default_fem_profile, load_profile
    from temsim.gui.illumination_controls import TEM_B, tem_b_options

    if micro:
        with QSignalBlocker(page.working_point):
            page.working_point.setCurrentIndex(page.working_point.findData(TEM_B))
    if source is None:
        return page.start()
    incident, projection = _session_paths(source, identity)
    for name, owner, key in (("gun", page, "_gun_session"), ("relay", page.projector, "_basis_session")):
        folder = QTemporaryDir()
        if not folder.isValid():
            raise OSError("Cannot create private session")
        copy_units(source / name, Path(folder.path()))
        setattr(owner, key, folder)
        owner.destroyed.connect(folder.remove)
    page._active = True
    page.total_field_manifest = default_fem_profile()
    page.profile = load_profile(page.total_field_manifest)
    page._show_illumination(incident, "micro_probe" if micro else normal_default.MODE,
                            tem_b_options() if micro else normal_default.dual_gap_options(), projection=projection)
    page._set_job_controls(True)


def census(page):
    if not page.projection or page.result["emitted"] != 100_000:
        raise RuntimeError(page.projector.info.text() or page.status.text())
    data, paths = page.projection
    if (page.ray_paths.z_mm[0] != 0 or paths.z_mm[-1] != data["geometry"]["detector_z_mm"]
            or data["geometry"]["detector"] != "flu_screen" or data["specimen_rays"] != page.result["sample"]):
        raise ValueError("Incomplete tip-to-screen trace")
    return dict(emitted=page.result["emitted"], specimen=page.result["sample"], screen=data["detector_rays"],
                screen_pA=data["detector_pA"], projection=data["calibration"]["currents_a"])


def compare(page, first):
    front, (_, back) = first
    with (np.load(page.trial_directory / "landings.npz") as sample,
          np.load(page.projector.output / "paths.npz") as screen):
        keep = front.groups == 3
        if np.any(front.groups == 7) or not keep.any() or not np.array_equal(
                np.isin(front.source_ids, sample["ray_ids"]), keep):
            raise ValueError("Inconsistent specimen IDs")
        ids = front.source_ids[keep]
        i = np.searchsorted(sample["ray_ids"], ids)
        order = np.argsort(screen["all_ids"])
        j = order[np.searchsorted(screen["all_ids"][order], ids)]
        if (not np.array_equal(screen["all_ids"][j], ids)
                or not np.array_equal(screen["all_hit"][j], back.groups[keep] == 4)):
            raise ValueError("Inconsistent detector IDs or hit flags")
        return dict(matched=len(ids), specimen_pm=float(abs(front.xy_mm[keep, -1]-sample["end"][i, :2]*1000).max()*1e9),
                    screen_nm=float(abs(back.xy_mm[keep, -1]-screen["final_mm"][j, :2]).max()*1e6))


def benchmark(args, window, identity, stack, errors):
    import pyqtgraph as pg
    from temsim.gui.fem_live_preview import PathPreview

    micro = args.mode == "microprobe"
    count = 22 if micro else 34
    page, live = window.fem_page, window.fem_live_tuning
    preview = live.preview
    times, entries, frames = {}, [], []
    origin, last = now(), None
    data = dict(identity=identity, stress=args.stress, restored=bool(args.source), seconds=times, entries=entries)

    def stamp(key):
        times.setdefault(key, now()-origin)

    def wait(done, timeout=12, interval=2):
        end = now()+timeout
        while not done():
            spin(interval)
            if errors or now() >= end:
                raise RuntimeError((errors, page.status.text(), live.status.text(), page.projector.info.text()))

    def idle():
        return not (live._busy() or live.running or live.pending or live.timer.isActive())

    prepare, paint = PathPreview.prepare, pg.PlotWidget.paintEvent
    receive = PathPreview._receive

    def note_progress(worker, proc):
        # Peek without consuming bytes or changing the preview protocol.
        if "worker" not in times and proc.canReadLine():
            for line in bytes(proc.peek(8192)).splitlines():
                if line.startswith(b"RELAY_READY"):
                    stamp("relay")
                elif line.startswith(b"Reusing verified column inputs"):
                    stamp("launch")
                elif line.startswith(b"Reusing verified C1/C2 unit fields"):
                    stamp("split")
                elif line.startswith(b"Reusing verified untrimmed projection bore"):
                    stamp("bore")
                elif line.startswith(b"PROJECTOR_CHECKED "):
                    data["early_checks"] = int(line.split()[1])
        return receive(worker, proc)

    def start(worker, *a, **kw):
        stamp("prep")
        return prepare(worker, *a, **kw)

    def draw(widget, event):
        nonlocal last
        t = now()
        paint(widget, event)
        if widget is page.plot and page._preview and page._preview is not last:
            frames.append((now(), now()-t))
            last = page._preview

    stack.enter_context(patch.object(PathPreview, "prepare", start))
    stack.enter_context(patch.object(PathPreview, "_receive", note_progress))
    stack.enter_context(patch.object(pg.PlotWidget, "paintEvent", draw))
    preview.warmed.connect(lambda: stamp("worker"))
    preview.fitted.connect(lambda n: stamp("fits") if n == count else None)
    page.projector.job_finished.connect(lambda ok: stamp("accept") if ok else None)
    window.show()
    launch(page, micro, args.source, identity)
    if not window.live_tuning_dock.isVisible():
        page.live_tuning_toggle.click()
    spin(300)
    wait(idle, 3600, 40)
    spin(150)
    data["initial"] = census(page)
    stamp("capture")
    live.capture.click()
    for i in range(live.choice.count()):
        live.choice.setCurrentIndex(i)
        live.add.click()
    controls = {key[1]: row for key, row in live.rows.items()}
    for row in controls.values():
        h = max(abs(row.reference)*.30, .03)
        row.minimum.setText(str(row.reference-h))
        row.maximum.setText(str(row.reference+h))
    live.live_start.click()
    if not live.armed or len(controls) != count:
        raise RuntimeError(live.status.text())
    wait(lambda: preview.active and not preview.warming and not preview.warm_drives, 400)
    stamp("ready")
    if preview.prepared_count != count:
        raise RuntimeError(f"Only {preview.prepared_count}/{count} interpolation ranges available")
    data["early_checks"] = data.get("early_checks", 0)
    data["ranges"] = sorted(preview.fits)
    if len(data["ranges"]) != count:
        raise ValueError("Unexpected set of interpolation checks")
    data["preparation_s"] = times["worker"] - times["prep"]
    if preview.worker:
        try:
            proc = psutil.Process(preview.worker.processId())
            data["worker_pool_sizes"] = [len(p.cpu_affinity()) for p in (proc, *proc.children())]
        except (psutil.Error, OSError):
            pass
    # Some projection checks run concurrently with column preparation.
    data["remaining_checks_s"] = times["fits"] - times["worker"]
    data["total_s"] = times["fits"] - times["prep"]
    print("Preparation plus checks (s)", times["fits"]-times["prep"], flush=True)
    save(args.output / "timing.json", data)
    if args.cold_only:
        copy_units(Path(page._gun_session.path()), args.output / "gun")
        copy_units(Path(page.projector._basis_session.path()), args.output / "relay")
        save(args.output / "session.json", dict(identity=identity,
             illumination=str(page.trial_directory.relative_to(args.output)),
             projection=str(page.projector.output.relative_to(args.output))))
        return

    companion = None
    if args.concurrent_with:
        # Use a second isolated GUI. Its own 100k confirmation must have
        # entered numerical transport before any measured drag starts here.
        peer = args.output / "companion"
        other = "nanoprobe" if micro else "microprobe"
        companion = subprocess.Popen(
            [sys.executable, "-Bu", str(Path(__file__).resolve()), "--mode", other,
             "--output", str(peer), "--source", str(args.concurrent_with), "--confirm-only"],
            creationflags=subprocess.CREATE_NO_WINDOW)

        def started():
            if companion.poll() is not None:
                raise RuntimeError("Companion GUI stopped before the load test")
            return (peer / "transport.started").exists()

        wait(started, 500, 40)

    def drag(names, ticks, kind=None):
        nonlocal last
        rows = [controls[k] for k in names]
        confirming = live.running
        active = bool(confirming) and live._busy()
        last = page._preview
        frames.clear()
        for row in rows:
            row.slider.setSliderDown(True)
        psutil.cpu_percent()
        t = now()
        for i, x in enumerate(ticks):
            if i:
                spin(12)
            for row in rows:
                row.slider.setValue(row._origin_tick+x)
        release = now()
        for row in rows:
            row.slider.setSliderDown(False)
        wait(lambda: frames and last is live._latest_paths is page._preview and not preview.busy
             and preview.request is None)
        cpu = psutil.cpu_percent()
        packet = last
        front, (_, back) = packet
        expected = {key: row.value.value() if key[1] in names and ticks[-1] else row.reference
                    for key, row in live.rows.items()}
        if preview.values != expected or not np.array_equal(front.source_ids, back.source_ids):
            raise ValueError("Frame differs from the requested settings")
        if kind is not None:
            stamps = np.array([a for a, _ in frames])
            before = int(np.searchsorted(stamps, release, side="right"))
            gaps = np.diff(stamps)*1000
            entries.append(dict(kind=kind, drives=names, ticks=ticks, active=active, cpu=cpu,
                                input_s=t-origin,
                                active_throughout=bool(active and confirming is live.running and live._busy()),
                                amperes=[row.value.value() for row in rows],
                                frames_ms=((stamps-t)*1000).tolist(), paint_ms=[1000*b for _, b in frames],
                                first_ms=(stamps[0]-t)*1000, duration_ms=(release-t)*1000,
                                release_ms=(stamps[-1]-release)*1000, adjacent_ms=gaps.tolist(),
                                continuous_ms=gaps[:max(0, before-1)].tolist(), release_index=before,
                                release_gap_ms=gaps[before-1] if 0 < before < len(stamps) else None,
                                pending=int(sum(front.groups == 7)), clipped=int(sum(front.groups == 6)),
                                hits=int(sum(back.groups == 4))))
            save(args.output / "timing.json", data)
            if entries[-1]["release_gap_ms"] is None:
                raise RuntimeError("No paint pair spans release")
        spin(12)
        return packet

    if args.edge_only:
        groups = [list(controls), ["C1"], ["C2"], ["OL"], ["P2"],
                  ["C1", "C2", "C3", "Mini", "OL", "Image TL11", "P2"], list(controls)]
        with load_workers(args.stress, 12):
            for i, group in enumerate(groups):
                if i in (0, 5):
                    ticks = range(4740, 4239, -25)
                elif i == 6:
                    ticks = range(-2280, -2490, -10)
                else:
                    ticks = range(2, 63, 3)
                drag(group, list(ticks), i)
                drag(group, [0])
        live.stop.click()
        return

    pair = ["C1", "C2"]
    progress = []
    page.status_changed.connect(progress.append)
    if args.confirm_only:
        first = drag(pair, [-2170-16*i for i in range(21)])
        wait(lambda: any("Column 4096/" in line for line in progress), 300, 40)
        start = now()
        (args.output / "transport.started").touch()
        wait(idle, 1200, 40)
        data["transport_s"] = [start, now()]
        data["final"] = census(page)
        if data["initial"]["projection"] != data["final"]["projection"]:
            raise ValueError("Companion projection currents changed")
        data["comparison"] = compare(page, first)
        save(args.output / "timing.json", data)
        return
    with load_workers(args.stress, 12):
        first = drag(pair, [-2170-16*i for i in range(21)], -1)
    wait(lambda: any("Column 4096/" in line for line in progress), 300, 40)
    drag(pair, [0])
    groups = [pair, pair+["C3", "Mini", "OL"], ["DL", "IL", "P1", "P2"],
              ["Image TL11", "Image TL12", "Image HP1", "Image HX1 X"],
              pair+["C3", "OL", "Image TL11", "P2"], ["OL", "DL", "IL", "P1", "P2"],
              ["C2", "Mini", "OL", "Image HP1", "Image HP2"] if micro else ["C2", "ADL", "HPOL Y", "QPOL X"],
              list(controls)]
    shuffled = np.random.default_rng(168).permutation(8)
    with load_workers(args.stress, 10) as add:
        for j, order in enumerate((range(8), reversed(range(8)), shuffled)):
            if j:
                add(matrix=True)
                spin(1100)
            for k in order:
                live.area.ensureWidgetVisible(controls[groups[k][0]])
                spin(30)
                a, b = (1560, -5) if not j and k == 7 else [(1500, 12), (-2170, -16), (4140, -20)][j]
                drag(groups[k], [a+b*i for i in range(21)], j)
                drag(groups[k], [0])
    drag(pair, [-2490])
    wait(idle, 1200, 40)
    data["final"] = census(page)
    if data["final"]["projection"] != data["initial"]["projection"]:
        raise ValueError("Projection currents changed")
    data["comparison"] = compare(page, first)
    if companion is not None:
        wait(lambda: companion.poll() is not None, 1200, 40)
        if companion.returncode:
            raise RuntimeError("Companion GUI confirmation failed")
        other = json.loads((peer / "timing.json").read_text(encoding="utf8"))
        # On Windows perf_counter has a common origin across processes.
        a, b = (x-origin for x in other.pop("transport_s"))
        other["relative_transport_s"] = [a, b]
        data["companion"] = other
        for entry in entries:
            t = entry["input_s"]
            entry["overlap"] = a <= t and t+entry["frames_ms"][-1]*.001 <= b
        if not any(e["active_throughout"] and e["overlap"] for e in entries):
            raise RuntimeError("No simultaneous full confirmations during measured gestures")
    save(args.output / "timing.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("nanoprobe", "microprobe"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory in tmp/ or outside the checkout")
    parser.add_argument("--stress", action="store_true", help="Run up to 12 extra CPU-bound tasks during drags")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cold-only", action="store_true", help="Save a disposable session and stop after checks")
    group.add_argument("--source", type=Path, help="Reopen an explicitly selected --cold-only directory")
    parser.add_argument("--edge-only", action="store_true", help="Measure a near-limit first edit and six follow-ups")
    parser.add_argument("--audit-fields", action="store_true", help="Verify each winding against direct transport")
    peer = parser.add_mutually_exclusive_group()
    peer.add_argument("--concurrent-with", type=Path,
                      help="Also run a full GUI confirmation using the opposite mode's cold directory")
    peer.add_argument("--confirm-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.confirm_only or args.concurrent_with) and (not args.source or args.edge_only or args.audit_fields):
        parser.error("Concurrent confirmations require --source and a regular sweep")
    if args.confirm_only and args.stress:
        parser.error("Only the measuring GUI should start load generators")
    if args.audit_fields and (not args.source or args.edge_only or args.stress):
        parser.error("Use --audit-fields only with --source and without GUI stress options")
    if args.edge_only and args.cold_only:
        parser.error("Choose either --edge-only or --cold-only")
    root = Path(__file__).resolve().parents[2]
    args.output = args.output.resolve()
    if args.output.is_relative_to(root) and not args.output.is_relative_to(root / "tmp"):
        parser.error("Use a fresh directory under tmp/ or outside the checkout")
    if sys.platform != "win32":
        parser.error("This benchmark requires Windows")
    if args.source:
        args.source = args.source.resolve(strict=True)
    args.output.mkdir(parents=True)
    os.environ.update(LOCALAPPDATA=str(args.output), QT_QPA_PLATFORM="windows")
    from temsim.app import create_application
    from temsim.gui.main_window import MainWindow
    from temsim.calculation_manifest import solver_source_identity
    from temsim.fem import eels_mesh, illumination_mesh, projector_mesh
    from temsim.fem.profiles import default_fem_profile, load_profile
    from temsim.gui.joint_fem_page import JointFEMPage

    eels_mesh.load()
    projector_mesh.load()
    identity = dict(mode=args.mode, solver=solver_source_identity(), projector=projector_mesh.MESH_SHA256,
                    eels=eels_mesh.MESH_SHA256, column=illumination_mesh.verify_inputs(load_profile(default_fem_profile())))
    if args.audit_fields:
        from tools.nanoprobe_total_field.audit_live_fields import audit
        inputs = _session_paths(args.source, identity)
        results = audit(args.source, *inputs, args.mode)
        save(args.output / "audit.json", results)
        print("Verified", len(results), "settings", flush=True)
        return
    errors = []
    with ExitStack() as stack:
        settings = QSettings(str(args.output / "bench.ini"), QSettings.IniFormat)
        for module in ("main_window", "interactive_calculation", "instrument_configuration_dialog"):
            stack.enter_context(patch(f"temsim.gui.{module}.QSettings", return_value=settings))
        stack.enter_context(patch.object(MainWindow, "_show_error", lambda _, text: errors.append(text)))
        stack.enter_context(patch("temsim.app.application_settings", return_value=settings))
        stack.enter_context(patch("temsim.gui.result_files.application_result_library_root",
                                  return_value=args.output))
        stack.enter_context(patch.object(sys, "excepthook", lambda typ, err, tb: errors.append(str(err))))
        app = create_application([])
        # Select illumination and connect the clocks before starting the actual FEM job.
        with patch.object(JointFEMPage, "start", lambda page: None):
            window = MainWindow(joint_fem_startup=True)
        stack.callback(app.processEvents)
        stack.callback(window.close)
        window.setAttribute(Qt.WA_DontShowOnScreen, True)
        window.resize(2350, 1320)
        benchmark(args, window, identity, stack, errors)
    if errors:
        raise RuntimeError(errors)
    print(args.output / "timing.json")



if __name__ == "__main__":
    main()
