"""Resolve air-core axial fields and measure actual radial waists in a GUI capture.

This diagnostic never propagates test rays. The on-axis half-turn integral is
a scale estimate for paraxial focusing, not a measurement of image planes.
The empirical count uses only the matched paths saved for display. Full
population checks are possible at the specimen and the terminal planes.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.constants import c, e, m_e, mu_0
from scipy.integrate import trapezoid
from scipy.signal import find_peaks


OBJECTIVE = "objective_lens"
PROJECTORS = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
# Separate diagnostics for the gun-to-aperture, transfer, and two high-field
# objective regions. 1320 and 1860 mm are reporting cuts, never field cutoffs.
EDGES = (450., 765., 1320., 1599.2, 1860., 2874.15)


def larmor_factor(kv):
    """Larmor angle in radians per tesla mm at constant kinetic energy."""
    energy = kv * 1.e3 * e
    return 1.e-3 * e / (2. * np.sqrt(energy * (2.*m_e + energy/c**2)))


def setup(probe, currents=None, projection="diffraction"):
    from temsim.column.state_layout import apply_physical_layout_to_state
    from temsim.coil_reference_metadata import OWNER_CURRENT_FIELD
    from temsim.editable_optics import select_optics_mode, set_coil_current
    from temsim.operating_modes import apply_operating_mode_pair, initialize_editor_settings
    from temsim.optics.column import default_state

    state = default_state()
    select_optics_mode(state, "coil")
    if probe == "installed":
        # Explicit pre-calibration reference from the installed manifests.
        for lens in state.lenses:
            if lens.enabled:
                current = state._resolved_assembly.part(lens.key).data.get(OWNER_CURRENT_FIELD)
                if current is not None:
                    set_coil_current(state, lens.key, current)
    else:
        initialize_editor_settings(state)
        apply_operating_mode_pair(state, probe, projection)
    for key, current in (currents or {}).items():
        if key in (*PROJECTORS, OBJECTIVE):
            raise ValueError("Changing the common objective or projector is outside this diagnostic")
        set_coil_current(state, key, current)
    apply_physical_layout_to_state(state)
    return state


def uniform_annulus_bz(pack, z_m):
    """Analytical on-axis check for a uniformly filled annulus, independent of quadrature."""
    a, b, length = pack.inner_radius_m, pack.outer_radius_m, pack.length_m
    offset = z_m - pack.center_z_m - pack.registration.origin_array_m[2]

    def primitive(u):
        return u * np.log((b + np.hypot(b, u)) / (a + np.hypot(a, u)))

    return (mu_0 * pack.ampere_turns / (2. * length * (b - a))
            * (primitive(offset + length/2) - primitive(offset - length/2)))


def integrated_packs(packs, edges_mm):
    """Signed field integral in T mm per bin, exact for the solver's quadrature loops."""
    result = np.zeros(len(edges_mm)-1)
    for pack in packs:
        a, z0, ampere_turns = np.asarray(pack._loops).T
        s = np.asarray(edges_mm)[:, None]*.001 - pack.registration.origin_array_m[2] - z0
        primitive = (s / np.hypot(a, s)) @ (5.e2 * mu_0 * ampere_turns)
        result += np.diff(primitive)
    return result


def field_witness(editable, fixed):
    """Lower estimate of the absolute field integral, allowing any signed series currents.

    For bins with fixed integrals f, editable unit-current integrals A and
    currents i, choose |w| <= 1 perpendicular to every editable winding.
    Integral |B| >= sum(abs(f + A i)) >= w.T (f + A i) = w.T f.
    The linear program only constructs a test function. No electron paths,
    optical settings or discretizations are changed.
    """
    from scipy.optimize import linprog

    basis = np.asarray(editable, dtype=float)
    fixed = np.asarray(fixed, dtype=float)
    if (basis.ndim != 2 or fixed.shape != (len(basis),)
            or not np.isfinite(basis).all() or not np.isfinite(fixed).all()):
        raise ValueError("Expected finite field integrals in matching axial bins")
    if np.linalg.matrix_rank(basis) < basis.shape[1]:
        raise ValueError("Cannot resolve independent editable windings")
    q, _ = np.linalg.qr(basis)
    result = linprog(-fixed, A_eq=q.T, b_eq=np.zeros(q.shape[1]), bounds=(-1., 1.))
    if not result.success:
        raise ValueError("Could not construct a bounded test function")
    w = result.x - q @ (q.T @ result.x)
    w /= max(1., abs(w).max())
    return w


def phase_bounds(owners, factor, intervals, bins=1024):
    from temsim.editor_illumination import DRIVES

    # The phase bound assumes unchanged round-lens geometry and one signed
    # series current per owner. Never silently omit a drive with zero current.
    frozen = (*PROJECTORS, OBJECTIVE)
    if set(owners) != set((*DRIVES, *frozen)):
        return []
    currents = [owners[k].provenance["winding_current_definition"]["current_a"] for k in DRIVES]
    if not all(currents):
        return []
    reports = []
    for lo, hi in intervals:
        edges = np.linspace(lo, hi, bins+1)
        integrals = {k: integrated_packs(v.coils, edges) for k, v in owners.items()}
        fixed = sum(integrals[k] for k in frozen)
        editable = np.column_stack([integrals[k] for k in DRIVES])/currents
        w = field_witness(editable, fixed)
        magnitude = float(w @ fixed)
        reports.append(dict(
            z_mm=[lo, hi], bins=bins, adjustable_currents=len(currents),
            abs_b_integral_lower_estimate_t_mm=magnitude,
            half_turn_scale_lower_estimate=magnitude*factor/np.pi,
            max_weight=float(abs(w).max()),
            max_orthogonality_residual_t_mm_per_a=float(abs(w @ editable).max()),
        ))
    return reports


def axis_fields(state, z_mm):
    """Sample each complete installed round lens from the same field law as the worker."""
    from temsim.physics.copper_coil_field_provider import CopperCoilAssemblyPotential
    from temsim.physics.unified_field_runtime import get_unified_field_runtime

    fields, info, owners = {}, {}, {}
    z_m = np.asarray(z_mm)*.001
    runtime = get_unified_field_runtime(state)
    for row in runtime.snapshot.contributions:
        owner = row.potential
        if not isinstance(owner, CopperCoilAssemblyPotential):
            continue
        owners[row.source_id] = owner
        packs = owner.coils
        if any(np.any(p.registration.origin_array_m[:2]) or
               not np.array_equal(p.registration.rotation_array, np.eye(3)) for p in packs):
            raise ValueError("This axis extraction requires centered, untilted windings")
        b = sum(p.axial_derivatives(z_m-p.registration.origin_array_m[2])[0] for p in packs)
        analytical = sum(uniform_annulus_bz(p, z_m) for p in packs)
        fields[row.source_id] = b
        peak = int(np.argmax(abs(b)))
        settings = owner.provenance["winding_current_definition"]
        info[row.source_id] = dict(
            current_a=float(settings["current_a"]), total_turns=int(settings["total_turn_count"]),
            ampere_turns=float(sum(p.ampere_turns for p in packs)),
            pack_centers_mm=[(p.center_z_m+p.registration.origin_array_m[2])*1.e3 for p in packs],
            pack_ampere_turns=[p.ampere_turns for p in packs],
            peak_t=float(b[peak]), peak_z_mm=float(z_mm[peak]),
            analytical_peak_abs_t=float(abs(analytical).max()),
            max_quadrature_error_t=float(np.max(abs(analytical-b))),
            gun_exit_t=float(np.interp(EDGES[0], z_mm, b)),
            specimen_t=float(np.interp(state.sample.z_mm, z_mm, b)),
            integral_b2_t2_mm=float(trapezoid(b*b, z_mm)),
        )
    return fields, info, owners


def installed_objective(state, z_mm):
    """Rebuild the original uniform OL at the manifest current on a private copy."""
    from copy import copy
    from temsim.editable_optics import _coil_geometry
    from temsim.ideal_coil_segments import FIELD
    from temsim.lens_pose import lens_pose_registration
    from temsim.physics.copper_coil_field_provider import resolve_copper_coil_provider

    trial = copy(state)
    trial.ideal_coil_inputs = dict(state.ideal_coil_inputs)
    trial.ideal_coil_inputs.pop(OBJECTIVE, None)
    trial.lens_field_map_descriptors = dict(state.lens_field_map_descriptors)
    original = trial.lens_field_map_descriptors.get(OBJECTIVE, {})
    trial.lens_field_map_descriptors[OBJECTIVE] = {k: v for k, v in original.items() if k != FIELD}
    _, native, binding, _ = _coil_geometry(trial, OBJECTIVE)
    owner = resolve_copper_coil_provider(
        trial, OBJECTIVE, native, binding, lens_pose_registration(trial, OBJECTIVE)).potential
    z_m = np.asarray(z_mm)*.001
    return sum(p.axial_derivatives(z_m-p.registration.origin_array_m[2], maximum_order=0)[0]
               for p in owner.coils)


def objective_control(z, winding, other, currents, factor, *, installed_reference=None):
    """Count meridional zeros for each OL drive with all other fields fixed.

    The test uses a unit input displacement and zero radial slope at 1320 mm,
    and no beam clipping. Active trials scale both packs and their remote tails.
    The optional installed reference supplies its own field because the original
    uniform packs and a segmented operating point have different shapes.
    """
    from scipy.interpolate import CubicSpline
    from scipy.integrate import solve_ivp

    lo, specimen, hi = EDGES[2:5]
    report = {}
    trials = {label: (current, winding*current) for label, current in currents.items()}
    if installed_reference is not None:
        trials["installed_reference"] = installed_reference
    for label, (current, field) in trials.items():
        total = field+other
        peak = np.max(abs(total[(z >= lo) & (z <= hi)]))
        k = CubicSpline(z, total*factor)

        def derivative(axial, ray):
            return ray[1], -float(k(axial))**2 * ray[0]

        sol = solve_ivp(derivative, (lo, hi), [1., 0.], events=lambda t, y: y[0],
                        method="DOP853", rtol=1.e-9, atol=1.e-12, max_step=.5)
        if not sol.success:
            raise ValueError(sol.message)
        roots = sol.t_events[0]
        report[label] = dict(
            current_a=current, objective_peak_abs_t=float(np.max(abs(field))),
            objective_at_specimen_t=float(np.interp(specimen, z, field)),
            total_at_specimen_t=float(k(specimen)/factor),
            zeros_before_specimen=int(np.sum(roots < specimen)),
            zeros_after_specimen=int(np.sum(roots > specimen)),
            shortest_local_half_turn_mm=float(np.pi/(factor*peak)) if peak else None)
    return dict(z_mm=[lo, specimen, hi], **report)


def diagnose_fields(state, end_mm=EDGES[-1]):
    edges = (*EDGES[:-1], end_mm)
    z = np.unique(np.r_[np.arange(0., 2987.15, .1), EDGES, edges, 2987.15])
    fields, windings, owners = axis_fields(state, z)
    objective = fields[OBJECTIVE]
    projector = sum(fields[key] for key in PROJECTORS)
    illumination = sum(b for k, b in fields.items() if k not in (*PROJECTORS, OBJECTIVE))
    groups = dict(illumination=illumination, objective=objective, projector=projector,
                  fixed=objective+projector, total=illumination+objective+projector)
    factor = larmor_factor(state.beam_voltage_kv)
    intervals = []
    for lo, hi in zip(edges, edges[1:]):
        use = (z >= lo) & (z <= hi)
        phase = {k: float(factor*trapezoid(abs(b[use]), z[use])/np.pi) for k, b in groups.items()}
        peak = float(abs(groups["total"][use]).max())
        intervals.append(dict(z_mm=[lo, hi], half_turn_integral=phase, peak_abs_total_t=peak,
                              shortest_local_half_turn_mm=np.pi/(factor*peak) if peak else None))
    bounds = phase_bounds(owners, factor, [(edges[0], edges[3]), (edges[0], edges[-1])])
    summary = dict(phase_bounds=bounds, beam_kv=state.beam_voltage_kv, rad_per_t_mm=factor, windings=windings,
                   intervals=intervals, specimen_total_t=float(np.interp(state.sample.z_mm, z, groups["total"])))
    from temsim.coil_reference_metadata import OWNER_CURRENT_FIELD
    reference_current = state._resolved_assembly.part(OBJECTIVE).data.get(OWNER_CURRENT_FIELD)
    setting = windings[OBJECTIVE]["current_a"]
    if setting and reference_current is not None:
        summary["objective_control"] = objective_control(
            z, objective/setting, illumination+projector, {"active": setting}, factor,
            installed_reference=(float(reference_current), installed_objective(state, z)))
    # Include z and all five fields separately so opposite changes cannot cancel.
    reference = np.vstack([z, objective, *(fields[key] for key in PROJECTORS)])
    summary["fixed_axis_sha256"] = sha256(reference.astype("<f8", copy=False).tobytes()).hexdigest()
    return summary, dict(z_mm=z, **fields, **groups)


def radial_rms(xy, weights):
    center = np.average(xy, axis=0, weights=weights)
    return np.sqrt(np.average(np.sum((xy-center)**2, axis=-1), axis=0, weights=weights))


def observed_waists(paths, weights, lo, hi):
    """Use one surviving cohort on shared recorded Z rows. Never impute a lost path."""
    indices = [i for i, p in enumerate(paths) if p[0, 2] <= lo and p[-1, 2] >= hi-1.e-8]
    if len(indices) < 2:
        return dict(display_rays=len(indices), measurable=False), None
    records = []
    for i in indices:
        path = paths[i]
        p = path[(path[:, 2] >= lo-1.e-8) & (path[:, 2] <= hi+1.e-8)]
        # The gun handoff or a receiver may be recorded twice.
        p = p[np.r_[np.diff(p[:, 2]) > 1.e-8, True]]
        records.append(p)
    first = records[0][:, 2]
    if any(len(p) != len(first) or abs(p[:, 2]-first).max() > 1.e-8 for p in records):
        raise ValueError("The displayed cohort has no common recorded column grid")
    rms = radial_rms(np.asarray(records)[:, :, :2], weights[indices])
    minima, properties = find_peaks(-rms, prominence=0.)
    prominence = properties["prominences"]
    depth = prominence / (rms[minima]+prominence)
    keep = minima[depth >= .10]
    locations = first[keep]
    edges = [lo, *(v for v in EDGES[:-1] if lo < v < hi), hi]
    counts = np.histogram(locations, bins=edges)[0].tolist()
    report = dict(display_rays=len(indices), measurable=True, shared_records=len(first),
                  edges_mm=edges, minima_per_interval=counts, total=int(len(keep)),
                  counts_at_relative_prominence={str(t): int((depth >= t).sum()) for t in (.01, .1, .5)},
                  max_spacing_between_records_mm=float(np.diff(first).max()),
                  min_spacing_between_waists_mm=float(np.diff(locations).min()) if len(keep)>1 else None,
                  minima_z_mm=locations.tolist())
    return report, (first, rms, keep)


def measure(folder, probe):
    meta = json.loads((folder/"result.json").read_bytes())
    if meta["method"] != "coil" or (probe != "installed" and meta["illumination"] != probe):
        raise ValueError("Expected a matching Ideal Coil census")
    for name in ("paths", "electrons"):
        with (folder/(name+".npz")).open("rb") as source:
            if sha256(source.read()).hexdigest() != meta[name+"_sha256"]:
                raise ValueError(f"Invalid {name} capture")
    with np.load(folder/"paths.npz", allow_pickle=False) as f:
        paths = np.split(f["points"], f["offsets"][1:-1])
        shown, shown_labels = f["source_id"], f["component"]
    with np.load(folder/"electrons.npz", allow_pickle=False) as f:
        ids, sample, weights = f["source_id"], f["sample"], f["weight"]
        labels = f["component"]
    if len(ids) != meta["count"] or len(np.unique(ids)) != len(ids):
        raise ValueError("Incomplete source census")
    mapping = {source_id: index for index, source_id in enumerate(ids)}
    if len(paths) != len(shown) or len(np.unique(shown)) != len(shown) or not all(i in mapping for i in shown):
        raise ValueError("Invalid displayed source IDs")
    display = [mapping[i] for i in shown]
    if not np.array_equal(labels[display], shown_labels):
        raise ValueError("Displayed stops differ from the source census")
    display_weights = weights[display]
    incident = np.isfinite(sample[:, 0])
    if incident.sum() != meta["specimen"]:
        raise ValueError("Specimen counter mismatch")
    detectors = {key: int(np.count_nonzero(labels == key)) for key in meta["detectors"]}
    if detectors != meta["detectors"]:
        raise ValueError("Detector counters differ from the source census")
    report = dict(sha256=meta["paths_sha256"], request_sha256=meta["request_sha256"],
                  emitted=meta["count"], displayed=len(paths), specimen=meta["specimen"], detectors=detectors)
    if incident.any():
        report["specimen_rms_nm"] = float(radial_rms(sample[incident][:, [0, 2]], weights[incident])*1.e9)
    curves = {}
    sections = [("to_specimen", EDGES[0], EDGES[3])]
    if "camera" in detectors:
        end = dict(meta["landmarks"])["camera"]
        sections.extend([("to_camera", EDGES[0], end), ("after_specimen", EDGES[3], end)])
    else:
        sections.append(("through_bf", EDGES[0], EDGES[-1]))
    for label, start, end in sections:
        report[label], curve = observed_waists(paths, display_weights, start, end)
        if curve is not None:
            curves[label] = curve
    return report, curves


def chart(destination, axis, curves, probe):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(14, 7 if curves else 4.5), dpi=155, layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.subplots(2 if curves else 1, sharex=True, squeeze=False)[:, 0]
    z = axis["z_mm"]
    labels = (("total", "Signed total", "#153548"), ("objective", "Objective", "#c44926"),
              ("projector", "DL + IL + P1 + P2", "#9050bb"), ("illumination", "Illumination", "#008d80"))
    for key, label, color in labels:
        panels[0].plot(z, axis[key], label=label, lw=1.6, color=color)
    panels[0].set(title="Ideal Coil   /   "+probe.replace("_", " ").title(), ylabel="On-axis Bz (T)")
    bottom, top = panels[0].get_ylim()
    panels[0].set_ylim(bottom, top+.13*(top-bottom))
    panels[0].legend(ncol=4, loc="upper left", frameon=False)
    end = EDGES[-1]
    receiver = "BF"
    if curves:
        key = next(k for k in ("to_camera", "through_bf", "to_specimen") if k in curves)
        if key == "to_camera":
            end, receiver = curves[key][0][-1], "camera"
        positions, rms, minima = curves[key]
        panels[1].plot(positions, 1.e3*rms, color="#125778", lw=1.1)
        panels[1].scatter(positions[minima], 1.e3*rms[minima], s=7, color="#dc6b21", zorder=4)
        panels[1].set(yscale="log", ylabel="Centred RMS radius (µm)",
                      title=f"Recorded GUI path subset   /   {len(minima)} radial minima after the gun exit")
    for panel in panels:
        panel.set_xlim(0, z[-1])
        panel.spines[["right", "top"]].set_visible(False)
        panel.grid(axis="y", alpha=.2)
        for x in (EDGES[0], EDGES[3], end):
            panel.axvline(x, color="#637882", lw=.8, ls="--")
    panels[-1].set_xlabel(f"Distance from emitting tip (mm)   /   Dashed   Gun exit  ·  specimen  ·  {receiver}")
    fig.savefig(destination/"field.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", choices=("installed", "nano_probe", "micro_probe"), default="nano_probe")
    parser.add_argument("--projection", choices=("imaging", "diffraction"))
    parser.add_argument("--currents", type=Path, help="Explicit map of round illumination keys to amperes")
    parser.add_argument("--data", type=Path, help="Matching batch data folder including result.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    currents = json.loads(args.currents.read_bytes()) if args.currents else None
    from temsim import input_io
    from temsim.editor_batch_gun import restore_job

    meta = json.loads((args.data/"result.json").read_bytes()) if args.data else {}
    mode = args.projection or meta.get("mode", "diffraction")
    if mode != meta.get("mode", mode):
        parser.error("Projection differs from the supplied batch")
    request = args.data.parent/"job.json" if args.data else None
    if request and request.exists():
        raw = request.read_bytes()
        if sha256(raw).hexdigest() != meta["request_sha256"] or args.currents:
            parser.error("Use the matching unmodified GUI capture")
        state = restore_job(json.loads(raw))
    else:
        state = setup(args.probe, currents, mode)
    end = dict(meta.get("landmarks", [])).get("camera", EDGES[-1])
    with input_io.input_scope(state, inherit=False):
        report, axis = diagnose_fields(state, end)
    report.update(profile=args.probe, projection=mode)
    np.savez_compressed(args.output/"axis.npz", **axis)
    curves = {}
    if args.data is not None:
        report["capture"], curves = measure(args.data, args.probe)
        counts = report["capture"]["to_specimen"].get("minima_per_interval")
        print("Recorded RMS minima by interval", counts)
    chart(args.output, axis, curves, args.probe+" / "+mode)
    (args.output/"analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Total axial field at specimen", report["specimen_total_t"], "T")


if __name__ == "__main__":
    main()
