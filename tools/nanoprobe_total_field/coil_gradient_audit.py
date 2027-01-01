"""Compare Ideal Coil currents and gradients and audit a stationary GUI capture.

python -m tools.nanoprobe_total_field.coil_gradient_audit REPORT.json --run RUN \
    --baseline ORIGINAL_TOML_DIRECTORY [--replay-all]

Uniform controls use the captured mechanics, no saved field or reference rays.
The projection replay retains the original integration nodes. Positive clearance
is a minimum at saved nodes only. The production contact solver decides stops.
"""
import argparse
from copy import copy
import json
from pathlib import Path
import tomllib

import numpy as np

from temsim import input_io
from temsim.calculation_manifest import solver_source_snapshot
from temsim.coil_projector import OBJECTIVE, PROJECTORS
from temsim.editor_batch_gun import digest, restore_job
from temsim.editor_batch_job import _plan, _positions, _transport
from temsim.editor_illumination import DRIVES
from temsim.editor_single_ray import _landmarks
from temsim.physics.beam_statistics import _weighted_quantile
from temsim.ideal_coil_segments import FIELD
from tools.nanoprobe_total_field.check_editor_batch_gui import specimen_metrics
from tools.nanoprobe_total_field.diagnose_coil_waists import larmor_factor


KEYS = (*DRIVES, OBJECTIVE, *PROJECTORS)


DIAMETERS = {"d50_mm": .5, "d95_mm": .95, "d99_9_mm": .999, "d100_mm": 1.}


def diameters(xy_mm, weights):
    """Smallest circles around the current centroid enclosing each fraction."""
    xy, w = np.asarray(xy_mm, dtype=float), np.asarray(weights, dtype=float)
    if (w.ndim != 1 or xy.shape != (w.size, 2) or not np.isfinite(xy).all()
            or not np.isfinite(w).all() or np.any(w < 0.) or w.sum() <= 0.):
        raise ValueError("Require finite XY arrivals and nonnegative weights with positive current")
    centre = np.average(xy, axis=0, weights=w)
    r = np.hypot(*(xy-centre).T)
    return dict(centroid_mm=centre.tolist(), **{
        name: 2.*_weighted_quantile(r, w, fraction) for name, fraction in DIAMETERS.items()})


def uniform_control(state, folder, context):
    from temsim.editable_optics import set_coil_current

    source = tomllib.loads((folder/"coil_illumination.toml").read_text(encoding="utf8"))
    relay = tomllib.loads((folder/"coil_projection.toml").read_text(encoding="utf8"))
    currents = {**source[context["illumination"]], **relay["objective"], **relay[context["mode"]]}
    if set(currents) != set(KEYS):
        raise ValueError("Expected eight incident, one objective and four projector drives")
    trial = copy(state)
    trial.ideal_coil_inputs = dict(state.ideal_coil_inputs)
    trial.lens_field_map_descriptors = {
        k: {name: value for name, value in row.items() if name != FIELD}
        for k, row in state.lens_field_map_descriptors.items()}
    for key, current in currents.items():
        if any(state.ideal_coil_inputs.get(key, {}).get(name) for name in ("windings", "pack_currents_a")):
            raise ValueError("This comparison requires unchanged windings and master drives")
        set_coil_current(trial, key, current)
    return trial


def objective_pairs(owner, sample_mm):
    """Check the actual annuli as well as the commanded electrical cells."""
    setting = owner.provenance["winding_current_definition"]
    turns, = (r["interval_turn_counts"] for r in setting["windings"])
    if tuple(turns) != (580, 580):
        raise ValueError("Expected the installed pair of 580-turn packs")

    def paired(rows):
        left, right = [], []
        for center, *data in rows:
            delta = center-sample_mm
            (left if delta < 0. else right).append([abs(delta), *data])
        if (not left or len(left) != len(right) or
                not np.allclose(sorted(left), sorted(right), atol=1.e-9, rtol=1.e-12)):
            raise ValueError("Objective windings or current groups are not mirrored about the specimen")
        return len(left)

    packs = paired(((p.center_z_m+p.registration.origin_array_m[2])*1000., p.inner_radius_m,
                    p.outer_radius_m, p.length_m, p.ampere_turns) for p in owner.coils)
    cells = owner.provenance.get("internal_current_distribution", {}).get("cells", ())
    if cells:
        paired(((r["start_z_mm"]+r["end_z_mm"])*.5, r["end_z_mm"]-r["start_z_mm"],
                r["inner_radius_m"], r["outer_radius_m"], r["turn_count"], r["current_ratio"],
                r["current_a"]) for r in cells)
    return dict(master_current_a=setting["current_a"], physical_turns=list(turns),
                matched_annuli_per_side=packs, current_groups_per_side=len(cells)//2 or 1)


def signed_fields(state, z):
    from temsim.physics.copper_coil_field_provider import CopperCoilAssemblyPotential
    from temsim.physics.unified_field_runtime import get_unified_field_runtime

    runtime = get_unified_field_runtime(state)
    owners = {r.source_id: r.potential for r in runtime.snapshot.contributions
              if isinstance(r.potential, CopperCoilAssemblyPotential)}
    if set(owners) != set(KEYS):
        raise ValueError("Unexpected round winding set")
    fields = np.zeros((len(KEYS), 2, len(z)))
    rows = {}
    for key, row in zip(KEYS, fields, strict=True):
        owner = owners[key]
        definition = owner.provenance["winding_current_definition"]
        for p in owner.coils:
            if np.any(p.registration.origin_array_m[:2]) or not np.array_equal(p.registration.rotation_array, np.eye(3)):
                raise ValueError("Only centered axial windings are supported")
            row += p.axial_derivatives(z*.001-p.registration.origin_array_m[2], maximum_order=1)
        rows[key] = dict(master_current_a=definition["current_a"], turns=definition["total_turn_count"],
                         geometry_sha256=owner.provenance["geometry_fingerprint"],
                         partitioned=FIELD in owner.provenance,
                         net_ampere_turns=sum(p.ampere_turns for p in owner.coils),
                         absolute_ampere_turns=sum(abs(p.ampere_turns) for p in owner.coils),
                         source_annuli=len(owner.coils), window_peak_gradient_t_per_m=float(abs(row[1]).max()))
    return fields, dict(windings=rows, objective=objective_pairs(owners[OBJECTIVE], state.sample.z_mm))


def peaks(z, field, factor):
    # Annulus derivatives use metres. k = factor Bz is in inverse mm.
    b, gradient = field
    power_gradient = 2.*factor**2*b*gradient*.001
    j, h = np.argmax(abs(gradient)), np.argmax(abs(power_gradient))
    return dict(peak_abs_b_t=float(abs(b).max()), peak_abs_gradient_t_per_m=float(abs(gradient[j])),
                gradient_peak_z_mm=float(z[j]), peak_abs_dk2_per_mm3=float(abs(power_gradient[h])),
                dk2_peak_z_mm=float(z[h]))


def profile(z, fields, factor, sample, transition):
    """Add signed fields before evaluating k squared, retaining all cross terms."""
    total = fields.sum(axis=0)
    spec = int(np.argmin(abs(z-sample)))
    report = dict(sample_b_t=float(total[0, spec]), sample_gradient_t_per_m=float(total[1, spec]))
    for label, lo, hi, source in (
            ("before_specimen", z[0], sample, fields[KEYS.index(OBJECTIVE)]),
            ("after_specimen", sample, transition, fields[KEYS.index(OBJECTIVE)]),
            ("relay", transition, z[-1], fields[-len(PROJECTORS):].sum(axis=0))):
        mask = (lo <= z) & (z <= hi)
        report[label] = dict(range_mm=[float(lo), float(hi)],
                             total=peaks(z[mask], total[:, mask], factor),
                             group_only=peaks(z[mask], source[:, mask], factor))
    return report


def uniform_ratio(baseline, active):
    """Return the signed multiplier for the uniform annuli at equal sum |NI|."""
    orientation = active["net_ampere_turns"] or active["master_current_a"]
    return float(np.sign(orientation)*active["absolute_ampere_turns"]/baseline["net_ampere_turns"])


def plot_gradients(path, z, controls, sample, transition):
    """Plot signed group fields on matching axes. Keep observation units explicit."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(14, 7.6), dpi=145, facecolor="white")
    axes = fig.subplots(2, 2, sharex="col", gridspec_kw={"width_ratios": (1., 1.65)})
    fig.subplots_adjust(left=.075, right=.976, top=.79, bottom=.115, hspace=.14, wspace=.19)
    ink = "#172f49"
    fig.text(.045, .932, "How the winding currents shape the field", color=ink,
             fontsize=20, weight="bold")
    styles = [("#728395", "--", 1.5), ("#c56d20", ":", 2.), ("#007a79", "-", 2.1)]
    handles = [Line2D([], [], color=c, ls=ls, lw=width, label=name)
               for (name, _), (c, ls, width) in zip(controls, styles, strict=True)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.038, .912),
               ncol=3, frameon=False, fontsize=11, handlelength=3)
    for col, (title, lo, hi) in enumerate((
            ("Objective winding pair", z[0], transition),
            ("Four projector windings", transition, min(z[-1], 2650.)))):
        mask = (z >= lo) & (z <= hi)
        axes[0, col].set_title(title, loc="left", color=ink, weight="bold", pad=9)
        for row, units in enumerate(("Axial field (T)", "Axial gradient (T/m)")):
            ax = axes[row, col]
            for (_, f), (color, dash, width) in zip(controls, styles, strict=True):
                group = f[KEYS.index(OBJECTIVE)] if col == 0 else f[-len(PROJECTORS):].sum(axis=0)
                ax.plot(z[mask], group[row, mask], color=color, lw=width, ls=dash)
            ax.set_xlim(lo, hi)
            ax.grid(color="#e1e7ec", lw=.65)
            ax.axhline(0., color=ink, lw=.7, alpha=.6)
            ax.set_ylabel(units, color=ink)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#94a6b6")
            ax.tick_params(colors=ink)
            if not col:
                ax.axvline(sample, ls="--", lw=.9, color=ink)
        if not col:
            ax = axes[0, 0]
            ax.text(sample+6., .88, "Specimen", color=ink, transform=ax.get_xaxis_transform())
        axes[1, col].set_xlabel("Distance from emitting tip (mm)", color=ink)
    fig.savefig(path)


def compare_fields(state, reference, *, plot=None):
    sample, camera = state.sample.z_mm, state.camera.z_mm
    # Reporting cuts only. They neither clip field tails nor change any mesh.
    entrance, transition = 1320., 1814.4
    z = np.linspace(entrance, camera, 1+round((camera-entrance)/.05))
    for cut in (sample, transition):
        z[np.isclose(z, cut, rtol=0., atol=1.e-9)] = cut
    factor = larmor_factor(state.beam_voltage_kv)
    old, before = signed_fields(reference, z)
    new, after = signed_fields(state, z)
    ratios = []
    for key in KEYS:
        a, b = before["windings"][key], after["windings"][key]
        if (a["turns"] != b["turns"] or a["geometry_sha256"] != b["geometry_sha256"]
                or a["partitioned"] or not a["master_current_a"]):
            raise ValueError("Require matched geometry, physical turns and nonzero unpartitioned reference")
        ratios.append(uniform_ratio(a, b))
    before["gradients"] = profile(z, old, factor, sample, transition)
    after["gradients"] = profile(z, new, factor, sample, transition)
    matched = old*np.asarray(ratios)[:, None, None]
    uniform = profile(z, matched, factor, sample, transition)
    if plot is not None:
        plot_gradients(plot, z, [("Previous uniform drive", old), ("Uniform drive at matched |NI|", matched),
                                 ("Signed sections", new)], sample, transition)
    control = dict(basis="Same sum of absolute segment ampere-turns per owner, spread over all turns",
                   orientation="Sign of net ampere-turns, using the master sign for exact cancellation",
                   currents_a={key: before["windings"][key]["master_current_a"]*ratio
                               for key, ratio in zip(KEYS, ratios, strict=True)},
                   gradients=uniform)
    return dict(baseline=before, active=after, uniform_at_equal_absolute_ampere_turns=control,
                evaluation_pitch_mm=float(z[1]-z[0]), voltage_kv=state.beam_voltage_kv)


def update_margins(record, geometry, z, x, y, ids, stop):
    """Use only saved physical nodes for the reported clearances."""
    if not len(ids):
        return
    for i, (key, _) in enumerate(geometry.rows):
        low = max(z[0], geometry.axial_lower_m[i]*1000.)
        high = min(stop, geometry.axial_upper_m[i]*1000.)
        if high < low:
            continue
        if not geometry.native[i]:
            raise ValueError("Only axial bores and apertures are supported")
        a, b = np.searchsorted(z, (low-1.e-9, high+1.e-9))
        if b <= a:
            raise ValueError(f"No stored node in {key}")
        cx, cy = geometry.origins_mm[i, :2]
        r = np.hypot(1000.*x[a:b]-cx, 1000.*y[a:b]-cy)
        if not np.isfinite(r).all():
            raise ValueError("Missing camera trajectory")
        j, k = np.unravel_index(r.argmax(), r.shape)
        clearance = float(geometry.radii_mm[i]-r[j, k])
        if i not in record or clearance < record[i]["sampled_clearance_mm"]:
            record[i] = dict(key=key, kind="aperture" if geometry.aperture[i] else "bore",
                             radius_mm=float(geometry.radii_mm[i]), z_mm=float(z[a+j]),
                             sampled_clearance_mm=clearance, id=int(ids[k]))


def projection(state, count, data=None, replay_all=False):
    from temsim.physics.instrument_magnetic import active_column_events
    from temsim.physics.particle_sections import section_limits
    from temsim.physics.unified_particle_contacts import compile_contact_geometry

    camera = state.camera
    plan = _plan(state, state.sample.z_mm, section_limits(state)[1], tuple(active_column_events(state)), count)
    geometry = compile_contact_geometry(plan.unified_runtime.geometry)
    probes = np.zeros((4, 6))
    probes[[0, 1], 1] = [np.tan(.030), -np.tan(.030)]
    probes[[2, 3], 3] = probes[:2, 1]
    probes[:, 4:] = [9.475e-9, state.beam_voltage_kv*1000.]
    _, alive, blocked, labels, z, x, y = _transport(state, plan, probes, False)
    hits = labels == camera.key
    margins = {}
    update_margins(margins, geometry, z, x[:, hits], y[:, hits], np.flatnonzero(hits), camera.z_mm)
    output = dict(tilt_30_mrad=dict(axes=["+X", "-X", "+Y", "-Y"], terminals=labels.tolist(),
                  terminal_z_mm=np.where(alive, z[-1], blocked).tolist(), camera_hits=int(hits.sum()),
                  camera_survivor_margins=list(margins.values())))
    if data is None:
        return output
    sample, ids, weights, terminals, expected = (data[key] for key in
        ("sample", "source_id", "weight", "component", "terminal_mm"))
    incident = np.isfinite(sample[:, 0])
    received = terminals == camera.key
    if (np.any(received & ~incident) or not np.isfinite(expected).all() or
            not np.isfinite(weights).all() or np.any(weights < 0.) or weights[incident].sum() <= 0.
            or np.any(abs(expected[received, 2]-camera.z_mm) > 1.e-7)):
        raise ValueError("Inconsistent camera endpoints")
    lost, counts = np.unique(terminals[incident & ~received], return_counts=True)
    output.update(specimen=int(incident.sum()), camera=int(received.sum()),
                  losses=dict(zip(lost.tolist(), counts.tolist(), strict=True)),
                  current_fraction=float(weights[received].sum()/weights[incident].sum()))
    indices = np.flatnonzero(incident)
    if not replay_all:
        indices = np.flatnonzero(received)
        largest = np.argsort(np.hypot(sample[indices, 1], sample[indices, 3]))[-32:]
        indices = indices[largest]
    margins = {}
    max_delta = 0.
    nodes = None
    total_weight = weights[received].sum()
    # Sample the same camera survivors at the installed projector centres.
    stations = {k: v for k, v in _landmarks(state)
                if k in ("P1", "P2") and state.sample.z_mm < v < camera.z_mm}
    spots = {k: [] for k in stations}
    for start in range(0, len(indices), 8192):
        subset = indices[start:start+8192]
        _, alive, blocked, labels, z, x, y = _transport(state, plan, sample[subset], False)
        ends = _positions(z, x, y, np.where(alive, z[-1], blocked))
        if (not np.array_equal(np.where(alive, "exit", labels), terminals[subset]) or
                not np.allclose(ends, expected[subset], rtol=0., atol=1.e-6)):
            raise ValueError("Projection replay disagrees with GUI endpoints")
        max_delta = max(max_delta, float(np.max(abs(ends-expected[subset]))))
        accepted = received[subset]
        update_margins(margins, geometry, z, x[:, accepted], y[:, accepted], ids[subset[accepted]], camera.z_mm)
        # A finite converging beam can have a waist away from a specimen
        # conjugate. Use radius in both transverse axes to exclude rotation.
        if replay_all and accepted.any() and total_weight > 0.:
            stop = np.searchsorted(z, camera.z_mm+1.e-9)
            if nodes is None:
                nodes = z[:stop].copy()
                moments = np.zeros((3, len(nodes)))
            if not np.array_equal(z[:stop], nodes):
                raise ValueError("Inconsistent recording nodes in projection replay")
            for lens, position in stations.items():
                if not z[0] <= position <= z[-1]:
                    raise ValueError("Projector station lies outside the saved trace")
                xyz = _positions(z, x, y, np.full(len(subset), position))
                spots[lens].append(xyz[accepted, :2])
            w = weights[subset[accepted]]/total_weight
            for mean, coordinates in zip(moments[:2], (x, y), strict=True):
                u = coordinates[:stop, accepted]
                mean += u @ w
                moments[2] += np.einsum("ij,ij,j->i", u, u, w)
    output["replay"] = dict(all_incident=bool(replay_all), replayed=len(indices),
                            max_endpoint_difference_mm=max_delta, max_saved_spacing_mm=float(np.diff(z).max()),
                            camera_survivor_margins=list(margins.values()))
    if nodes is not None:
        from tools.nanoprobe_total_field.check_coil_condenser import measured_minima

        output["replay"]["projector_diameters"] = {
            key: dict(z_mm=stations[key], **diameters(np.concatenate(rows), weights[received]))
            for key, rows in spots.items()}
        variance = moments[2]-moments[0]**2-moments[1]**2
        output["replay"]["camera_cohort_rms_minima"] = measured_minima(nodes, variance)
    return output


def verified_mesh(run):
    from temsim.fem import eels_mesh, illumination_mesh, projector_mesh
    from temsim.fem.profiles import default_fem_profile, load_profile

    eels_mesh.load()
    projector_mesh.load()
    active = dict(eels=eels_mesh.MESH_SHA256, projector=projector_mesh.MESH_SHA256,
                  column=illumination_mesh.verify_inputs(load_profile(default_fem_profile())))
    summary = json.loads((run/"measurement.json").read_bytes())
    if (summary["mesh"] != active or summary["request_sha256"] != digest(run/"job.json")
            or summary["electrons_sha256"] != digest(run/"data/electrons.npz")):
        raise ValueError("Run, capture or installed mesh identity changed")
    return active


def audit(run, baseline, replay_all=False, *, plot=None):
    mesh = verified_mesh(run)
    request = json.loads((run/"job.json").read_bytes())
    result = json.loads((run/"data/result.json").read_bytes())
    context = request["context"]
    if (result["request_sha256"] != digest(run/"job.json") or request["count"] != result["count"]
            or context["method"] != "coil" or request["step_mm"] != .05):
        raise ValueError("Expected a matching Ideal Coil GUI capture at 0.05 mm")
    state = restore_job(request)
    if (state.ac_deflector.scan_enabled or state.descan_deflector.scan_enabled or
            not state.camera.inserted or set(result["detectors"]) != {state.camera.key}):
        raise ValueError("Use a stationary column with only the camera inserted")
    if specimen_metrics(run/"data", result) is None:
        raise ValueError("No specimen arrivals")
    reference = uniform_control(state, baseline, context)
    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        fields = compare_fields(state, reference, plot=plot)
        fields["baseline"]["projection"] = projection(reference, request["count"])
        with np.load(run/"data/electrons.npz", allow_pickle=False) as data:
            fields["active"]["projection"] = projection(state, request["count"], data, replay_all)
    return dict(mesh=mesh, request_sha256=result["request_sha256"], electrons_sha256=result["electrons_sha256"],
                illumination=context["illumination"], projection=context["mode"], **fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path, help="Two original coil TOML files")
    parser.add_argument("--replay-all", action="store_true", help="Replay every incident ID instead of 32 high-angle arrivals")
    parser.add_argument("--plot", type=Path, help="Save the group fields and axial gradient comparison")
    args = parser.parse_args()
    result = audit(args.run, args.baseline, args.replay_all, plot=args.plot)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(result["active"]["projection"])


if __name__ == "__main__":
    main()
