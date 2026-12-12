"""Trace a fixed emission plan through three independently excited FEM working points."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import numpy as np

from temsim.fem.profiles import (default_fem_profile, input_file, load_profile,
                                 validate_active_fem_profile, validate_gun_handoff)
from temsim.paths import PACKAGE_ROOT


SCHEMA = "temsim-fem-lens-scan-v1"
_RAY_CACHE_VERSION = 1
_PREVIEW_SAMPLES = 1024


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def scan_request(raw, *, profile=None):
    """Validate the whole request before starting a field solve."""
    from temsim.fem.lens_scan_analysis import make_ray_plan
    from temsim.fem.lens_scan_fields import lens_currents
    from temsim.fem.single_electron import Emission
    from temsim.gun_module_length import installed_gun_exit_mm

    if not isinstance(raw, dict):
        raise ValueError("Expected a lens scan request object")
    lens = raw.get("lens", "objective_lens")
    profile = load_profile(default_fem_profile()) if profile is None else profile
    validate_active_fem_profile(profile)
    currents = lens_currents(profile)
    if lens not in currents:
        raise ValueError(f"Unknown adjustable lens: {lens}")
    center = _finite(raw.get("center_a", currents[lens]), "Centre current")
    delta = _finite(raw.get("delta_a", .05), "Current step")
    angle = _finite(raw.get("angle_deg", .1), "Launch angle")
    energy_step = _finite(raw.get("energy_delta_ev", 0.), "Energy step")
    window = _finite(raw.get("focus_window_mm", 100.), "Focus window")
    mode = raw.get("mode", "focus")
    if mode == "aberration":
        mode = "aberrations"
    if mode not in ("focus", "aberrations"):
        raise ValueError("Choose focus or aberrations")
    if delta <= 0 or not (center - delta < center < center + delta) or not math.isfinite(abs(center) + delta):
        raise ValueError("The current step must produce three distinct finite currents")
    if angle <= 0 or energy_step < 0 or (mode == "focus" and energy_step):
        raise ValueError("Use a positive launch angle and enable energy offsets only in aberration analysis")
    source = {"x_nm": 0., "y_nm": 0., "energy_ev": .3, "polar_deg": 0., "azimuth_deg": 0.}
    source.update(raw.get("emission", {}))
    source = {key: _finite(value, key) for key, value in source.items()}
    request = dict(lens=lens, center_a=center, delta_a=delta, mode=mode, emission=source,
                   angle_deg=angle, energy_delta_ev=energy_step, focus_window_mm=window)
    plan = make_ray_plan(source, angle_deg=angle, mode=mode, energy_delta_ev=energy_step)
    validate_gun_handoff(profile, editor_exit_mm=installed_gun_exit_mm())
    for key in ("original_source", "source_profile", "electric_fem"):
        input_file(profile, key)
    if not 0 < window <= profile["specimen_upper_surface_z_mm"] - profile["gun_exit_z_mm"]:
        raise ValueError("The focus window must lie between the gun exit and specimen")
    cathode = load_profile(input_file(profile, "electrodes"))["request"]["cathode_geometry"]
    for row in plan:
        Emission(**row["emission"]).phase(cathode)
    return request, plan


def _progress(stage, message, point, **details):
    print("PROGRESS " + _json(dict(stage=stage, message=message, point=point, total=3, **details)), flush=True)


def _ray_code_identity():
    # A cached fit includes its analysis, transport and aperture model. Invalidate
    # it when any of these change even if the FEM solution and launch plan agree.
    files = ("fem/lens_scan.py", "fem/single_electron.py", "fem/lens_scan_analysis.py", "fem/lens_scan_fields.py",
             "fem/profiles.py", "physics/fei_tip_transport.py",
             "physics/joint_fem_column.py", "physics/bore_interpolation.py",
             "physics/fem_column_geometry.py", "optics/aberration_basis.py",
             "physics/potential_geometry.py", "physics/unified_particle_contacts.py", "column/state_layout.py")
    return [_digest(PACKAGE_ROOT / file) for file in files]


def _preview(xyz):
    """Decimate display paths only. Calculations receive every transport sample."""
    if len(xyz) <= _PREVIEW_SAMPLES:
        return xyz
    indices = np.linspace(0, len(xyz) - 1, _PREVIEW_SAMPLES, dtype=int)
    return xyz[indices]


def _point(request, plan, current, cache, number, profile, profile_digest):
    from temsim.fem.lens_scan_analysis import analyse_working_point
    from temsim.fem.lens_scan_fields import current_scan_field
    from temsim.fem.single_electron import Emission, trace_electrons

    _progress("field", f"Preparing {request['lens']} field at {current:.10g} A", number)
    receipt = current_scan_field(profile, request["lens"], current)
    electric = profile["electrode_request_sha256"]
    identity = dict(version=_RAY_CACHE_VERSION, lens=request["lens"], current=current,
                    solution=receipt["solution_sha256"], electric=electric,
                    working_point=profile_digest,
                    force_receipt=profile["assets"]["table_receipt"]["sha256"],
                    mesh=receipt["mesh_sha256"], plan=plan, focus_window_mm=request["focus_window_mm"],
                    code=_ray_code_identity())
    key = hashlib.sha256(_json(identity).encode()).hexdigest()
    cache_path = cache / "ray-results" / (key + ".npz")
    if cache_path.is_file():
        try:
            with ZipFile(cache_path) as archive:
                if archive.testzip() is not None:
                    raise ValueError("Damaged trajectory data")
            with np.load(cache_path, allow_pickle=False) as data:
                point = json.loads(str(data["record"].item()))
                if point["cache_key"] != key or set(data.files) != {"record", *(f"ray_{i}" for i in range(len(plan)))}:
                    raise ValueError("Incomplete ray cache")
        except (BadZipFile, CompressionError, ValueError, KeyError, OSError):
            _progress("trace", "Recomputing an unreadable trajectory cache entry", number)
        else:
            _progress("reuse", f"Reusing {len(plan)} traced electrons at {current:.10g} A", number)
            return point, cache_path

    _progress("trace", f"Tracing {len(plan)} electrons at {current:.10g} A", number)
    inputs = [Emission(**row["emission"]) for row in plan]
    last_update = monotonic()

    def stage(message):
        nonlocal last_update
        now = monotonic()
        if now - last_update >= 1:
            _progress("trace", str(message), number)
            last_update = now

    def completed(done, total):
        if done == total or done % max(1, total // 10) == 0:
            _progress("trace", f"Completed {done} of {total} electrons at {current:.10g} A", number,
                      completed_rays=done, total_rays=total)

    traces = trace_electrons(inputs, profile=profile, field=receipt, progress=completed, stage=stage)
    if len(traces) != len(plan):
        raise ValueError("Incomplete FEM emission plan")
    rays = []
    arrays = {}
    for i, (row, (xyz, meta)) in enumerate(zip(plan, traces, strict=True)):
        if meta["field_sha256"] != receipt["solution_sha256"] or meta["electrode_request_sha256"] != electric:
            raise ValueError("A trajectory used different fields from its working point")
        if meta["emission"] != row["emission"]:
            raise ValueError("A trajectory used different gun parameters from the fixed scan plan")
        rays.append(dict(meta, id=row["id"], endpoint_mm=xyz[-1].tolist(), samples=len(xyz)))
        arrays[f"ray_{i}"] = _preview(xyz)
    _progress("analyse", f"Measuring focus and pupil response at {current:.10g} A", number)
    analysis = analyse_working_point(plan, traces, focus_window_mm=request["focus_window_mm"])
    point = dict(current_a=current, solution_sha256=receipt["solution_sha256"], mesh_sha256=receipt["mesh_sha256"],
                 electrode_request_sha256=electric,
                 relative_residual=receipt["relative_residual"], cache_key=key, rays=rays, analysis=analysis)
    if "unit_response" in receipt:
        point["unit_response"] = receipt["unit_response"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_path.parent) as scratch:
        temporary = Path(scratch) / "point.npz"
        np.savez_compressed(temporary, record=_json(point), **arrays)
        temporary.replace(cache_path)
    return point, cache_path


def _compare(points, plan):
    widths = [p["analysis"]["focus"].get("sample_rms_um") for p in points]
    currents = [p["current_a"] for p in points]
    focus_ids = {r["id"] for r in plan if r["energy_group"] == "nominal" and r["role"] in ("center", "focus")}
    valid = []
    for i, (point, width) in enumerate(zip(points, widths, strict=True)):
        survivors = {r["id"] for r in point["rays"] if r["outcome"] == "reached_specimen"}
        if len(focus_ids) == 5 and focus_ids <= survivors and width is not None and math.isfinite(width):
            valid.append(i)
    best = min(valid, key=widths.__getitem__) if len(valid) >= 2 else None
    if best is not None and sum(math.isclose(widths[i], widths[best], rel_tol=1e-12) for i in valid) > 1:
        best = None
    slope = ((widths[2] - widths[0]) / (currents[2] - currents[0])) if {0, 2} <= set(valid) else None
    return dict(status="complete" if len(valid) == 3 else "incomplete",
                preferred_index=best, preferred_current_a=currents[best] if best is not None else None,
                sensitivity_um_per_a=slope, valid_indices=valid, focus_ray_ids=sorted(focus_ids),
                metric="Lowest sampled RMS radius at the specimen about the centroid of the same five transmitted focus rays")


def _publish(path, report, point_files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work)
        paths = {}
        for j, point_file in enumerate(point_files):
            with np.load(point_file, allow_pickle=False) as data:
                for i in range(len(report["ray_plan"])):
                    paths[f"point_{j}_ray_{i}"] = data[f"ray_{i}"]
        numeric = temp / "rays.npz"
        np.savez_compressed(numeric, **paths)
        checksum = _digest(numeric)
        archive = path.with_name(f"{path.stem}-rays-{checksum[:16]}.npz")
        report["trajectory_file"] = archive.name
        report["trajectory_sha256"] = checksum
        report["trajectory_display_samples_max"] = _PREVIEW_SAMPLES
        staged = temp / "report.json"
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if not archive.is_file() or _digest(archive) != checksum:
            numeric.replace(archive)
        staged.replace(path)


def run_scan(raw, output, *, cache_root=None, profile_path=None):
    from numba import get_num_threads, set_num_threads
    from threadpoolctl import threadpool_limits
    from temsim.fem.lens_scan_fields import default_scan_cache, lens_currents

    profile_path = Path(profile_path) if profile_path is not None else default_fem_profile()
    profile = load_profile(profile_path)
    profile_digest = _digest(profile_path)
    request, plan = scan_request(raw, profile=profile)
    center, delta = request["center_a"], request["delta_a"]
    cache = Path(cache_root or default_scan_cache()).resolve()
    currents = [center - delta, center, center + delta]
    previous_threads = get_num_threads()
    set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            by_index = {}
            for number, i in enumerate((1, 0, 2), start=1):
                by_index[i] = _point(request, plan, currents[i], cache, number, profile, profile_digest)
    finally:
        set_num_threads(previous_threads)
    points, point_files = zip(*(by_index[i] for i in range(3)))
    records = [dict(point, offset_a=point["current_a"]-center) for point in points]
    electrodes = load_profile(input_file(profile, "electrodes"))
    aperture_exits = {row["key"]: row["stop_m"] * 1000 for row in electrodes["request"]["rings"]
                      if row["key"] in ("condenser_aperture_2", "condenser_aperture_3")}
    report = dict(schema=SCHEMA, field_model="linear-winding-superposition-v1",
                  reference_solution_sha256=profile["solution_sha256"], lens=request["lens"], mode=request["mode"],
                  baseline_current_a=lens_currents(profile)[request["lens"]], nominal_current_a=center,
                  center_a=center, delta_a=delta, request=request, ray_plan=plan, points=records,
                  aperture_exit_z_mm=aperture_exits, comparison=_compare(records, plan))
    if any("unit_response" in point for point in records):
        report["field_model"] = "linear-superposition-independent-c2-mesh-v1"
        report["field_qualification"] = (
            "The +1 A C2 response uses a separate conforming mesh on the same transport grid. "
            "Mesh convergence has not been established."
        )
        unit = next(point["unit_response"] for point in records if "unit_response" in point)
        diagnostic = unit.get("axial_diagnostic", {})
        if "transport_c1_c2_cosine" in diagnostic:
            report["field_qualification"] += (
                f" C1 and C2 axial field peaks at {diagnostic['transport_c1_peak_mm']:g} and "
                f"{diagnostic['transport_c2_peak_mm']:g} mm from the tip. "
                f"Normalized field overlap {diagnostic['transport_c1_c2_cosine']:.7f}."
            )
    _progress("save", "Saving the scan and trajectory display data", 3)
    _publish(Path(output).resolve(), report, point_files)
    return report


def load_scan_ray(report_path, point_index, ray_id):
    """Read one display trajectory from a portable, checksum-verified scan."""
    path = Path(report_path)
    report = load_profile(path)
    if report.get("schema") != SCHEMA or not 0 <= point_index < len(report["points"]):
        raise ValueError("Invalid FEM scan or working point")
    archive = path.parent / report["trajectory_file"]
    if archive.parent != path.parent or _digest(archive) != report["trajectory_sha256"]:
        raise ValueError("The trajectory archive does not match its scan")
    for i, ray in enumerate(report["points"][point_index]["rays"]):
        if ray["id"] == ray_id:
            with np.load(archive, allow_pickle=False) as data:
                return data[f"point_{point_index}_ray_{i}"], ray
    raise ValueError("Unknown ray in FEM lens scan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="Directory of reusable FEM fields and traced working points")
    parser.add_argument("--profile", type=Path, default=None)
    args = parser.parse_args()
    try:
        run_scan(load_profile(args.request), args.output, cache_root=args.cache, profile_path=args.profile)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Lens scan: {exc}\n")


if __name__ == "__main__":
    main()
