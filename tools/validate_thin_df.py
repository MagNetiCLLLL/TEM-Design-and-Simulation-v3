"""Si [110] STEM scan with the measured Thin Lens pupil and first-hit detectors.

    python -m tools.validate_thin_projection --npz run/incident.npz
    python -m tools.validate_thin_df scatter run/incident.npz run/channels
    python -m tools.validate_thin_df count run/channels run/readout
    python -m tools.validate_thin_df scatter run/incident.npz run/refined --refine-line --seed 4722 --pixels 448
    python -m tools.validate_thin_df count run/refined run/readout/check-line

The scan translates the specimen under one fixed, vacuum-registered beam.
The elastic multislice model uses a static crystal. Shot noise is sampled on
the 2D exit momentum grid before any projection or detector selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy import fft
from scipy.constants import elementary_charge

from temsim.paths import BUNDLED_SI_CIF
from temsim.physics.beam_current import effective_source_current_a
from temsim.physics.recording_clipping import _hit_mask
from temsim.physics.thin_projection import trace_postspecimen
# Pure numerical kernels shared across methods. No FEM excitation, geometry,
# trajectory, probe archive, or projector is read here.
from temsim.fem.diffraction import calculate_probe
from temsim.fem.si110 import _register_vacuum_peak
from temsim.fem.si110_scattering import translation_matrix
from temsim.fem.tem_exit import silicon_110_unit


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def _preview():
    """Use exactly the GUI preview state, including the default AC deflection."""
    from temsim.assembly.catalog import AssemblyCatalog
    from temsim.gui.calculation_request import apply_request_numerics
    from temsim.gui.startup_preview import initialize_thin_editor
    from temsim.optics.column import default_state
    from temsim.physics.optical_tuning import prepare_tuning_snapshot
    catalog = AssemblyCatalog()
    state = default_state()
    initialize_thin_editor(state, catalog, catalog.default_selection())
    apply_request_numerics(state, "Preview", 1024, 1.)
    prepare_tuning_snapshot(state, "Preview", particle_signals=True)
    return state


def specimen_input(records, state):
    """Back-drift the actual incident rays from the centre to the upper face."""
    z = float(records["z_mm"])
    if (state.simulation_mode != "ideal_thin" or state.projector_mode != "diffraction"
            or not np.isclose(z, state.sample.z_mm, rtol=0., atol=1.e-9)
            or float(records["voltage_kv"]) != state.beam_voltage_kv
            or not np.isclose(float(records["current_na"]), 1.e9*effective_source_current_a(state))):
        raise ValueError("Incident trace does not match the thin Normal source or specimen")
    weights = np.asarray(records["weight"], float)
    ids = records["id"]
    if (not np.isfinite(weights).all() or np.any(weights < 0) or not weights.sum()
            or len(np.unique(ids)) != len(weights) or records["alive"].dtype != bool):
        raise ValueError("Require valid source weights, IDs and survival flags")
    keep = records["alive"] & (weights > 0)
    if not keep.any():
        raise ValueError("No positive-current ray reaches the specimen")
    # A bare optical_only run can apply the uncalibrated raster drive. Reject
    # an off-frame beam before vacuum registration would hide the discrepancy.
    scan = state.ac_deflector
    half_frame_nm = .5*scan.scan_pixel_size_nm*(np.array([scan.scan_pixels_x, scan.scan_lines])+1)
    centroid_nm = 1.e9*np.average(np.column_stack((records["x_m"][keep], records["y_m"][keep])),
                                  axis=0, weights=weights[keep])
    if scan.scan_enabled and not np.all(abs(centroid_nm) <= half_frame_nm):
        raise ValueError("Beam centre outside GUI scan field. Regenerate the calibrated preview "
                         "with python -m tools.validate_thin_projection --npz <path>.")
    dz = (state.sample.upper_surface_z_mm-z)*1.e-3
    tx, ty = records["tx_rad"][keep], records["ty_rad"][keep]
    end = np.column_stack((records["x_m"][keep]+tx*dz, records["y_m"][keep]+ty*dz, tx, ty))
    return dict(end=end, current_uA=float(records["current_na"])*1.e-3*weights[keep]/weights.sum(),
                ray_ids=ids[keep], energy_eV=state.beam_voltage_kv*1000.+records["energy_offset_ev"][keep])


def _slab(pixels, pitch_nm, thickness_nm, *, refine=False):
    """Use 13 [110] repeats for a 5 nm slab. Clip the ends, keep the CIF lattice."""
    import abtem
    length = pixels*pitch_nm*10.
    atoms, half = silicon_110_unit(length)
    period = atoms.cell[2, 2]/2.
    repeats = int(round(10.*thickness_nm/period))
    if repeats != 13:
        raise ValueError("The thin Normal check requires the default 5 nm slab")
    slab = atoms*(1, 1, (repeats+1)//2)
    slab = slab[slab.positions[:, 2] < repeats*period]
    slab.positions[:, 2] += (10.*thickness_nm - repeats*period)/2.
    slab.cell[2, 2] = 10.*thickness_nm
    dz = 10.*thickness_nm/(2*repeats)
    if not np.array_equal(np.unique(np.floor(slab.positions[:, 2]/dz)), np.arange(2*repeats)):
        raise ValueError("Unexpected Si [110] depth planes")
    n_slices = (4 if refine else 2)*repeats
    potential = abtem.Potential(
        slab, gpts=(pixels, pixels), slice_thickness=(10.*thickness_nm/n_slices,)*n_slices,
        parametrization="lobato", projection="finite" if refine else "infinite",
        periodic=False, device="cpu").build(lazy=False)
    return potential, half/10.


def _patterns(pupil, energy, potential, pitch, offsets, used, workers):
    """Accelerate each scan block with cached abTEM transmissions and Fresnel steps.

    Arrays below follow abTEM [x, y]. The finite convergence and phase come
    from the measured pupil, including the absolute beam tilt. Validate one
    whole diffraction pattern against direct CPU abTEM propagation per mode.
    """
    import abtem
    from abtem.antialias import AntialiasAperture
    from abtem.multislice import FresnelPropagator
    n = len(pupil)
    spectrum = fft.ifftshift(pupil.T / np.linalg.norm(pupil))
    wave = abtem.Waves(np.zeros_like(pupil), energy=energy, sampling=pitch*10.)
    t = AntialiasAperture().bandlimit(potential.transmission_function(energy)).array
    if t.dtype != np.complex128 or len(set(potential.slice_thickness)) != 1:
        raise ValueError("The propagation requires equal FP64 slices")
    f = FresnelPropagator().get_array(wave, potential.slice_thickness[0])
    q = fft.fftfreq(n, pitch)
    sx, sy = np.meshgrid(q, q, indexing="ij")
    sine = np.hypot(sx, sy)*wave.wavelength/10.
    keep = np.hypot(sx, sy)*(n*pitch) <= min(wave.antialias_cutoff_gpts)*.5
    c = np.sqrt(1.-sine[keep]**2)
    tx, ty = (a[keep]*wave.wavelength/10./c for a in (sx, sy))
    vacuum = abs(spectrum[keep])**2 * abs(f[keep])**(2*len(t))
    raster = np.empty((len(used), len(tx)))
    check = None
    for first in range(0, len(used), 8):
        rows, cols = np.divmod(used[first:first+8], len(offsets))
        px, py = (np.exp(-2j*np.pi*offsets[i, None]*q) for i in (cols, rows))
        arr = fft.fftshift(fft.ifft2(spectrum*px[:, :, None]*py[:, None, :], workers=workers),
                           axes=(-2, -1))
        if not first:
            native = abtem.Waves(np.ascontiguousarray(arr[0].copy()), energy=energy, sampling=pitch*10.)
            actual = native.multislice(potential).diffraction_patterns(max_angle="full", parity="same")
            reference = fft.ifftshift(actual.array)
        for layer in t:
            arr *= layer
            arr = fft.fft2(arr, workers=workers, overwrite_x=True)
            arr *= f
            arr = fft.ifft2(arr, workers=workers, overwrite_x=True)
        power = abs(fft.fft2(arr, workers=workers, overwrite_x=True))**2
        if not first:
            check = float(np.abs(reference-power[0]).sum())
            print(f"Full abTEM pattern L1 error {check:.3g}", flush=True)
            if not np.isfinite(check) or check > 1.e-9:
                raise ValueError("The cached multislice kernel disagrees with CPU abTEM")
        raster[first:first+len(rows)] = power[:, keep]
        if first % 256 == 0:
            print(f"Multislice {first+len(rows):,} of {len(used):,}", flush=True)
    return tx, ty, raster, vacuum, check


def shots(rng, probability, mean, pixels):
    """Independent Poisson thinning to all outgoing bins and the unmodelled flux."""
    if not np.isfinite(probability).all() or probability.min() < 0 or mean <= 0:
        raise ValueError("Require positive input and non-negative exit probabilities")
    total = probability.sum(axis=-1)
    if total.max() > 1.+1.e-9 or total.min() < .95:
        raise ValueError(f"Invalid exit-wave normalization {total.min()} to {total.max()}")
    events = rng.poisson(mean*probability/np.maximum(total[..., None], 1.),
                         size=(pixels, probability.shape[-1]))
    if events.max() > np.iinfo(np.uint32).max:
        raise ValueError("Use a shorter dwell for this dose")
    missing = rng.poisson(mean*np.maximum(1.-total, 0.), size=pixels)
    return events.astype(np.uint32), missing


def scatter(path, destination, *, samples=25, bins=3, pixels=384, pitch_nm=.00475, dwell_us=1.,
            seed=4721, workers=4, refine_line=False):
    """Build the 2D exit channels once. No lens or detector acceptance enters this stage."""
    import abtem
    if (samples < 17 or samples%4 != 1 or pixels%2 or pixels*pitch_nm < 1.6
            or not np.isfinite(dwell_us) or dwell_us <= 0 or workers < 1):
        raise ValueError("Use a 4n+1 raster, an even grid at least 1.6 nm wide and a positive dwell")
    started = monotonic()
    destination.mkdir(parents=True, exist_ok=False)
    with np.load(path, allow_pickle=False) as records:
        state = _preview()
        rays = specimen_input(records, state)
    thickness = (state.sample.z_mm - state.sample.upper_surface_z_mm)*2.e6
    modes = []
    probe = calculate_probe(**rays, axial_field_T=0., pixels=pixels, pitch_nm=pitch_nm,
                            energy_bins=bins, phase_order=4, mode_callback=lambda *a: modes.append(a))
    if any(info["max_phase_step_rad"] >= .9*np.pi for _, info, _, _ in modes):
        raise ValueError("Pupil phase undersampled. Increase the wave grid.")
    modes, registration = _register_vacuum_peak(probe, modes, pitch_nm)
    meta = dict(source_sha256=_digest(path), cif_sha256=_digest(BUNDLED_SI_CIF),
                model="Thin Lens Normal, elastic static Si [110], no frozen phonons or inelastic losses",
                abtem=abtem.__version__, pitch_nm=pitch_nm, pixels=pixels, samples=samples,
                dwell_us=dwell_us, shot_seed=seed, thickness_nm=thickness,
                origin_xy_nm=probe.metrics["origin_xy_nm"], registration=registration,
                voltage_kv=state.beam_voltage_kv, sample_current_uA=float(rays["current_uA"].sum()),
                source_current_uA=1.e6*effective_source_current_a(state),
                specimen_z_mm=state.sample.z_mm, modes=[], probe=probe.metrics)
    rng = np.random.default_rng(seed)
    with abtem.config.set({"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False,
                           "precision": "float64"}):
        potential, half = _slab(pixels, pitch_nm, thickness, refine=refine_line)
        step = 4.*half/(samples-1)
        meta.update(rows=1 if refine_line else samples, projection="finite" if refine_line else "infinite")
        meta.update(half_pair_nm=half, step_nm=step, slice_count=len(potential.slice_thickness))
        np.savez_compressed(destination/"probe.npz", **rays, x_nm=probe.x_nm, intensity=probe.intensity)
        for i, (pupil, info, residual, weights) in enumerate(modes):
            margin = int(np.ceil(abs(residual).max()/step))+2
            if (samples//2+margin)*step+.4 >= pixels*pitch_nm/2.:
                raise ValueError("The translated probe approaches the edge of the crystal")
            mix = translation_matrix(samples, margin, residual, weights, step)
            if refine_line:
                mid = samples//2
                mix = mix[mid*samples:(mid+1)*samples]
            used = np.flatnonzero(mix.getnnz(axis=0))
            offsets = step*(np.arange(samples+2*margin) - (samples//2+margin))
            print(f"Mode {i+1}/{len(modes)}, {info['energy_eV']:.6f} eV, {len(used)} positions", flush=True)
            tx, ty, raster, vacuum, error = _patterns(pupil, info["energy_eV"], potential, pitch_nm,
                                                      offsets, used, workers)
            probability = mix[:, used] @ raster
            del raster
            mean = info["current_uA"]*dwell_us*1.e-12/elementary_charge
            counts, missing = shots(rng, probability, mean, mix.shape[0])
            del probability
            blank, missing_blank = shots(rng, vacuum, mean, mix.shape[0])
            output = destination/f"mode-{i}.npz"
            np.savez_compressed(output, tx=tx, ty=ty, energy_ev=info["energy_eV"],
                                electrons=counts, unresolved=missing, blank=blank, blank_unresolved=missing_blank)
            meta["modes"].append(dict(file=output.name, sha256=_digest(output),
                                      energy_ev=info["energy_eV"], bins=len(tx), current_uA=info["current_uA"],
                                      abtem_check_l1=error))
            print(f"Completed mode {i+1} after {monotonic()-started:.1f} s", flush=True)
    _write(destination/"scan.json", meta)


def line_test(line, step_nm):
    """Contrast at the known sites, not at locations selected to maximise S/N."""
    line = np.asarray(line, dtype=float)
    if (line.ndim != 1 or len(line) < 17 or len(line)%4 != 1
            or np.any(line < 0) or not np.isfinite(line).all() or step_nm <= 0):
        raise ValueError("Expected a 4n+1 profile of nonnegative counts")
    middle = len(line)//2
    sites = np.array([middle//2, middle+middle//2])
    midpoint = line[middle]
    delta = line[sites] - midpoint
    noise = np.sqrt(line[sites]+midpoint)
    snr = np.divide(delta, noise, out=np.zeros(2), where=noise > 0)
    result = dict(site_counts=line[sites].astype(int).tolist(), midpoint=int(midpoint),
                  brighter_by_sigma=snr.tolist(), nominal_distance_pm=middle*step_nm*1e3)
    for name, sign in (("bright", 1), ("dark", -1)):
        # Locate genuine local extrema in each half before comparing against
        # the crystal. No peak fitting, smoothing, image shift or deconvolution.
        trace = sign * line
        left = 1 + np.argmax(trace[1:middle])
        right = middle + 1 + np.argmax(trace[middle+1:-1])
        pair = np.array([left, right])
        peaks = (trace[pair] > trace[pair-1]) & (trace[pair] > trace[pair+1])
        weak = float(line[sites].min() if sign == 1 else line[sites].max())
        contrast = sign*(weak-midpoint)/max(weak, midpoint, 1.)
        passed = np.all(peaks & (abs(pair-sites) <= 1) & (sign*snr >= 5.))
        result[name] = dict(resolved=bool(passed), contrast=float(contrast),
                            extrema_pm=((pair-middle)*step_nm*1e3).tolist() if peaks.all() else None,
                            separation_pm=float((right-left)*step_nm*1e3) if peaks.all() else None)
    return result


def first_hits(state, meta, tx, ty, energy_ev):
    """Fraunhofer channels projected from the fixed pupil's exit point."""
    x, y = np.asarray(meta["origin_xy_nm"])*1.e-9
    hit = trace_postspecimen(state, x, y, tx, ty, energy_ev-state.beam_voltage_kv*1000.,
                             start_z_mm=meta["specimen_z_mm"] + .5e-6*meta["thickness_nm"])
    for plane in state.recording_planes:
        selected = hit["key"] == plane.key
        if np.any(selected) and not (
                plane.inserted and np.all(abs(hit["z_mm"][selected]-plane.z_mm) < 1.e-8)
                and _hit_mask(plane, hit["x_mm"][selected], hit["y_mm"][selected]).all()):
            raise ValueError(f"Invalid {plane.key} intercepts")
    return hit


def accumulate(images, events, unresolved, hit, df_z_mm):
    """Each angular bin contributes to exactly one first stop or free exit."""
    if (events.dtype.kind not in "iu" or np.any(events < 0)
            or unresolved.dtype.kind not in "iu" or np.any(unresolved < 0)
            or events.shape != (len(unresolved), len(hit["key"]))):
        raise ValueError("Need nonnegative integers, one count per dwell per exit channel")
    key = hit["key"]
    for label in np.unique(key):
        images[label or "free_exit"] += events[:, key == label].sum(axis=1, dtype=np.int64)
    images["unresolved"] += unresolved
    images["incident"] += events.sum(axis=1, dtype=np.int64) + unresolved
    images["df_plane"] += events[:, hit["z_mm"] >= df_z_mm-1.e-9].sum(axis=1, dtype=np.int64)


def summary(images, step, dwell_us):
    area = images["incident"].size
    if not np.array_equal(images["incident"], sum(v for k, v in images.items()
                                                 if k not in {"incident", "df_plane"})):
        raise ValueError("First-interception total differs from sampled dose")
    if np.any(images["df_plane"] < images["df"]):
        raise ValueError("DF hits exceed DF-plane arrivals")
    return dict(
        counts={k: int(v.sum()) for k, v in images.items()},
        mean_current_uA={k: float(v.sum()*elementary_charge*1e12/(area*dwell_us)) for k, v in images.items()},
        lines={k: line_test(images[k][len(images[k])//2], step) for k in ("df", "bf", "haadf")})


def count(directory, destination):
    from collections import defaultdict
    from temsim.thin_projector import apply_thin_projector
    if __package__:
        from .validate_thin_projection import insert_test_receiver
    else:
        from validate_thin_projection import insert_test_receiver
    meta = json.loads((directory/"scan.json").read_text(encoding="utf8"))
    state = _preview()
    planes = {p.key: p for p in state.recording_planes}
    if {k for k, p in planes.items() if p.inserted} != {"haadf", "df", "bf"}:
        raise ValueError("Use normal simultaneous HAADF, DF and BF acquisition")
    if (meta["voltage_kv"] != state.beam_voltage_kv or state.simulation_mode != "ideal_thin"
            or state.projector_mode != "diffraction" or meta["specimen_z_mm"] != state.sample.z_mm):
        raise ValueError("Thin Lens projector and scan disagree")
    samples = meta["samples"]
    rows = meta.setdefault("rows", samples)
    meta.setdefault("projection", "infinite")
    step = meta["step_nm"]
    outputs = {kind: defaultdict(lambda: np.zeros(rows*samples, dtype=np.int64))
               for kind in ("silicon", "blank")}
    receivers = {}
    if rows > 1:
        for preset in ("camera_diffraction", "screen_diffraction"):
            alternate = _preview()
            apply_thin_projector(alternate, preset)
            insert_test_receiver(alternate, preset.split("_")[0])
            receivers[preset] = alternate, defaultdict(int)
    for mode in meta["modes"]:
        path = directory/mode["file"]
        if _digest(path) != mode["sha256"]:
            raise ValueError(f"Changed exit channels at {path}")
        with np.load(path, allow_pickle=False) as data:
            hit = first_hits(state, meta, data["tx"], data["ty"], float(data["energy_ev"]))
            events, unresolved = data["electrons"], data["unresolved"]
            accumulate(outputs["silicon"], events, unresolved, hit, planes["df"].z_mm)
            accumulate(outputs["blank"], data["blank"], data["blank_unresolved"], hit, planes["df"].z_mm)
            totals = events.sum(axis=0, dtype=np.int64)
            for alternate, stops in receivers.values():
                key = first_hits(alternate, meta, data["tx"], data["ty"], float(data["energy_ev"]))["key"]
                for label in np.unique(key):
                    stops[label or "free_exit"] += int(totals[key == label].sum())
                stops["unresolved"] += int(unresolved.sum())
    axis = (np.arange(samples)-samples//2)*step
    report = dict(
        scan=meta, frame_us=meta["dwell_us"]*rows*samples,
        scan_axes="x = [001], y = [1 -1 0]. Arrays indexed [y,x]. Zero is the vacuum peak.",
        column_pair_distance_pm=meta["half_pair_nm"]*2000.,
        pupil="Phase order 4 from transmitted Thin Lens rays, current-weighted residual shifts.",
        model="Point exit at the incident centroid. Thin transport of intensity on the angular grid.",
        dose="Poisson counts per elastic exit bin. Unresolved is the numerical flux deficit.",
        accounting="First hit only. Incident and df_plane are inclusive diagnostics, never added to stops.",
        test="Raw [001] row at y=0. Two local extrema within one pixel of the CIF sites and "
             "each nominal site at least 5 Poisson standard errors from the midpoint, same polarity.",
        detectors={k: dict(inserted=p.inserted, z_mm=p.z_mm, inner_diameter_mm=p.inner_diameter_mm,
                           outer_width_mm=p.outer_width_mm, geometry=p.geometry) for k, p in planes.items()})
    raw = dict(axis_nm=axis)
    for name, data in outputs.items():
        for key in (*planes, "column_wall", "free_exit"):
            data.setdefault(key, np.zeros(rows*samples, dtype=np.int64))
        images = {k: v.reshape(rows, samples) for k, v in data.items()}
        report[name] = summary(images, step, meta["dwell_us"])
        raw.update({f"{name}_{k}": v for k, v in images.items()})
    for preset, (alternate, stops) in receivers.items():
        receiver, = [p for p in alternate.recording_planes if p.inserted]
        if sum(stops.values()) != report["silicon"]["counts"]["incident"]:
            raise ValueError("Separate diffraction exposure does not balance")
        for k in (receiver.key, "column_wall", "free_exit", "projection_chamber_dpa_aperture"):
            stops.setdefault(k, 0)
        report[preset] = dict(
            exposure="Separate receiver setting replaying the same silicon exit counts. Do not add frames.",
            receiver=receiver.key, z_mm=receiver.z_mm, counts=dict(stops),
            mean_current_uA={k: v*elementary_charge*1e12/report["frame_us"] for k, v in stops.items()})
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination/"raw-counts.npz", **raw)
    _write(destination/"report.json", report)
    print(json.dumps(report["silicon"], indent=2))
    if rows > 1:
        figure(raw, report, destination/"Si110-DF.png")


def figure(raw, report, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    axis = raw["axis_nm"]*1.e3
    images = raw["silicon_df"], raw["blank_df"]
    scan = report["scan"]
    n = len(axis)
    half = scan["half_pair_nm"]*1.e3
    lim = axis.max()+.5*np.diff(axis)[0]
    fig = Figure(figsize=(13.5, 5.2), facecolor="white")
    grid = fig.add_gridspec(1, 4, width_ratios=(1, 1, .05, 1.44),
                            left=.055, right=.952, top=.77, bottom=.20, wspace=.29)
    low, high = min(im.min() for im in images), max(im.max() for im in images)
    for index, title in enumerate(("Si [110]", "Vacuum control")):
        ax = fig.add_subplot(grid[index])
        im = ax.imshow(images[index]*1e-6, origin="lower", cmap="magma", vmin=low*1e-6, vmax=high*1e-6,
                       extent=(-lim, lim, -lim, lim), interpolation="nearest")
        ax.set_xticks([-100, 0, 100])
        ax.set_yticks([-100, 0, 100])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("x (pm)")
        if index == 0:
            ax.set_ylabel("y (pm)")
        for direction in (-1, 1):
            ax.plot(direction*.95*lim, 0., ">" if direction < 0 else "<", color="cyan", markersize=6)
    fig.colorbar(im, cax=fig.add_subplot(grid[2]), format=FuncFormatter(lambda x, _: f"{x:.2f}"))
    ax = fig.add_subplot(grid[3])
    ax.set_title("Raw DF counts across the central row", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    for x in (-half, half):
        ax.axvline(x, color="#6b7280", lw=1., ls="--")
    ax.grid(axis="y", color="#e4e9f1")
    for image, label, color in zip(images, ("Si [110]", "Vacuum"), ("#00716c", "#8c4795")):
        profile = image[n//2]
        ax.errorbar(axis, profile*1.e-6, yerr=np.sqrt(profile)*1.e-6, fmt="o-", ms=4., lw=1.6,
                    color=color, label=label)
    ax.legend(frameon=False, loc="lower center", ncol=1, fontsize=9)
    ax.set_xlabel("x along [001] (pm)")
    ax.set_xlim(-lim, lim)
    ax.yaxis.set_ticks_position("right")
    ax.tick_params(axis="y", direction="out", pad=3)
    ax.set_xticks([-100, 0, 100])
    fig.text(.055, .915, "Si [110]  /  Dark-field STEM", weight="bold", size=18, color="#142335")
    fig.text(.055, .85, f"Thin Lens Normal    •    {scan['voltage_kv']:.0f} kV    •    "
             f"{scan['thickness_nm']:.1f} nm crystal    •    {n} × {n} dwells, "
             f"{scan['dwell_us']:g} µs each    •    {scan['sample_current_uA']:.4f} µA incident", size=11)
    fig.text(.055, .045, "All intensities in millions of simulated electron hits per pixel. "
             "Dashed lines mark the CIF sites. Error bars show ±1 Poisson standard deviation.",
             size=10, color="#38475b")
    fig.savefig(path, dpi=155)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("scatter")
    p.add_argument("--refine-line", action="store_true",
                   help="Repeat the central row with 52 slices and finite potential projection")
    p.add_argument("path", type=Path)
    p.add_argument("destination", type=Path)
    for name, default in (("samples", 25), ("bins", 3), ("pixels", 384), ("pitch-nm", .00475),
                          ("dwell-us", 1.), ("seed", 4721), ("workers", 4)):
        p.add_argument("--"+name, default=default, type=type(default))
    p.set_defaults(func=scatter)
    p = commands.add_parser("count")
    p.add_argument("directory", type=Path)
    p.add_argument("destination", type=Path)
    p.set_defaults(func=count)
    args = vars(parser.parse_args())
    args.pop("func")(**args)


if __name__ == "__main__":
    main()
