"""Measure native single-electron GUI response, with a withheld exact launch."""

from pathlib import Path
import hashlib
import json
from time import perf_counter

import numpy as np

from PySide6.QtCore import QObject, QEvent, QTimer
from temsim.gui.single_electron_panel import SingleElectronPanel
from tools.nanoprobe_total_field.benchmark_live_gui import spin


class _Paint(QObject):
    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.start = self.end = None
        self.tab.plot.viewport().installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Paint and self.start is not None and self.tab._trace is not None:
            self.start, tick = None, self.start
            QTimer.singleShot(0, lambda: self.done(tick))
        return False

    def done(self, tick):
        self.end = (perf_counter()-tick)*1000.


def _difference(predicted, exact):
    if (predicted.metadata["component"] != exact.metadata["component"]
            or predicted.metadata["outcome"] != exact.metadata["outcome"]):
        raise ValueError("Endpoint classification mismatch")
    z = np.union1d(predicted.z_mm, exact.z_mm)
    delta = np.hypot(*(np.interp(z, exact.z_mm, a)-np.interp(z, predicted.z_mm, b)
                       for a, b in ((exact.x_mm, predicted.x_mm), (exact.y_mm, predicted.y_mm))))
    k = np.argmin(abs(z-exact.metadata["specimen_z_mm"]))
    return dict(peak_nm=float(delta.max()*1.e6), specimen_nm=float(delta[k]*1.e6),
                detector_nm=float(delta[-1]*1.e6))


def measure_auto_edit(tab, watch):
    """Include the input signal, debounce timer and first paint of the new trajectory."""
    panel = tab.emission
    panel.live.setChecked(True)
    timings = []
    try:
        for x in (.120, .115)*4:
            spin(50)
            assert panel.inputs["x_nm"].value() != x
            watch.start, watch.end = perf_counter(), None
            deadline = watch.start+5.
            panel.inputs["x_nm"].setValue(x)
            while watch.end is None:
                spin(3)
                if panel._work is not None or perf_counter() > deadline:
                    raise RuntimeError("Automatic preview failed to reuse verified controls")
            ray = tab._trace
            assert ray is panel.result and ray.launch["x_nm"] == x
            kind = ray.metadata["cache_kind"]
            assert kind == ("exact" if x == .120 else "interpolated")
            timings.append(dict(x_nm=x, kind=kind, ms=watch.end))
        return timings
    finally:
        panel.live.setChecked(False)


def benchmark(window, method, probe, out, mesh, parallel_coil=True):
    tab = window.workspace.single_electron_rays
    panel = tab.emission
    out = Path(out)
    report = dict(mesh=mesh, method=method, probe=probe, projection="diffraction", events=[])
    if method == "hard_edge_lens_fem":
        data = window.fem_page.result
        report.update(population="column", count=int(data["emitted"]))
    else:
        window.high_rays.setValue(100_000)
        gun = window.state.electron_gun
        print("Gun population", gun.emitter.ray_count, flush=True)
        sample = gun.emit(100_000)
        report.update(population="source", count=len(sample.x_m),
                      launch_sha256=hashlib.sha256(np.column_stack(
                          (sample.x_m, sample.y_m, sample.tx_rad, sample.ty_rad, sample.energy_offset_ev)
                      ).tobytes()).hexdigest())
    assert report["count"] == 100_000
    window.workspace.show_single_electron_ray()
    spin(250)
    watch = _Paint(tab)

    def save():
        (out/"timing.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")

    def set_tip(e, x):
        e.inputs["x_nm"].setValue(x)
        e.inputs["polar_deg"].setValue(.01)
        spin(40)

    def submit(x, exact=False):
        set_tip(panel, x)
        if not panel.emit_button.isVisible() or not panel.emit_button.isEnabled():
            raise RuntimeError("Emission controls unavailable")
        watch.start, watch.end = perf_counter(), None
        start = watch.start
        (panel.exact_button if exact else panel.emit_button).click()
        tick = start
        while panel._work or watch.end is None:
            spin(8)
            if perf_counter()-tick > 30:
                tick = perf_counter()
                print("waiting", round(tick-start, 2), panel.status.text()[:120], flush=True)
            if not panel._work and panel.result is None:
                raise RuntimeError(panel.status.text() + " " + panel._log[-260:])
            if perf_counter()-start > 2400:
                raise TimeoutError(panel.status.text())
        r = panel.result
        assert r is tab._trace and r.launch["x_nm"] == x
        m = r.metadata
        assert (m["method"], m["illumination"], m["mode"]) == (method, probe, "diffraction")
        kind = m.get("cache_kind", "trace")
        record = dict(x_nm=x, kind=kind, ms=watch.end, points=len(r.z_mm), component=m["component"],
                      clearance_mm=m.get("clearance_mm"), reused=m.get("reused_segments", []))
        report["events"].append(record)
        print("measured", record, flush=True)
        save()
        return r

    def dump(ray):
        m = ray.metadata
        dest = out/("tip-" + str(ray.launch["x_nm"]))
        np.savez_compressed(str(dest)+".npz",
                            points=np.column_stack((ray.x_mm, ray.y_mm, ray.z_mm)),
                            metadata=json.dumps(m), launch=json.dumps(ray.launch))

    # Parallel runs use real additional Qt emission panels. Only exact, verified
    # trajectories from the same state and worker protocol enter the main LRU.
    training = [.110, .120, .130]
    held = .115
    aux = []
    extra = {}
    isolate = parallel_coil and method == "coil"
    if isolate:
        for x in (*training[1:], held):
            other = SingleElectronPanel(window)
            other.bind_column(method, window._single_electron_context)
            other.preview_identity = window._single_electron_preview_identity
            set_tip(other, x)
            aux.append(other)
            extra[x] = dict(start=perf_counter())
            other.result_changed.connect(lambda r, x=x: extra[x].update(
                seconds=perf_counter()-extra[x]["start"]) if r is not None else None)
            other.exact_button.click()
    try:
        first = submit(training[0])
        dump(first)
        pid = panel.process.processId()
        if isolate:
            deadline = perf_counter()+2400
            for other in aux:
                while other._work and perf_counter() < deadline:
                    spin(50)
                ray = other.result
                if ray is None:
                    raise RuntimeError(other.status.text())
                x = ray.launch["x_nm"]
                assert other._cache_key == panel._cache_key
                dump(ray)
                if x == held:
                    expected = ray
                    report["withheld_s"] = extra[x]["seconds"]
                else:
                    panel.cache.put(panel._cache_key, ray.launch,
                                    np.column_stack((ray.x_mm, ray.y_mm, ray.z_mm)), ray.metadata)
                print("parallel", x, extra[x]["seconds"], ray.metadata.get("clearance_mm"), flush=True)
        else:
            for x in training[1:]:
                dump(submit(x))
        for _ in range(4):
            replay = submit(training[1])
            assert replay.metadata.get("cache_kind") == "exact"
            prediction = submit(held)
            if prediction.metadata.get("cache_kind") != "interpolated":
                raise RuntimeError("Held point required a full trace")
        report["auto_edit"] = measure_auto_edit(tab, watch)
        print("auto edits", report["auto_edit"], flush=True)
        if not window.grab().save(str(out/"preview.png")):
            raise RuntimeError("Could not save the GUI capture")
        if not isolate:
            expected = submit(held, exact=True)
            report["withheld_s"] = report["events"][-1]["ms"]*.001
            dump(expected)
        report["error"] = _difference(prediction, expected)
        report["same_process"] = bool(pid and pid == panel.process.processId())
        print("errors", report["error"], flush=True)
        save()
        # Identical exact request verifies that the worker retained checkpoints.
        check = submit(held if not isolate else training[0], exact=True)
        report["segment_check"] = _difference(check, expected if not isolate else first)
        assert panel.process.processId() == pid
        assert check.metadata["reused_segments"]
        save()
    finally:
        for other in aux:
            other.shutdown()
        tab.plot.viewport().removeEventFilter(watch)
