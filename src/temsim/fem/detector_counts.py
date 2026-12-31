"""Track integer electron populations from exit momenta to the annular front surface."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.constants import elementary_charge

SCHEMA = "temsim-fem-si110-detector-v2"
_CATEGORIES = ("incident", "unresolved", "blocked", "missed", "detected")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _population(values):
    """Reject negatives, fractions and counts that could wrap an int64 reduction."""
    if (values.dtype.kind not in "iu" or not values.size or np.min(values) < 0
            or np.sum(values, dtype=float) >= 2**63):
        raise ValueError("Invalid integer electron population")
    return values.astype(np.int64, copy=False)


def sample_electrons(probability, current_ua, dwell_us, rng):
    """Thin a Poisson source into mutually exclusive exit channels and the missing flux."""
    p = np.asarray(probability, float)
    if (p.ndim != 3 or not np.isfinite(p).all() or np.min(p) < 0. or
            not np.isfinite([current_ua, dwell_us]).all() or min(current_ua, dwell_us) <= 0.):
        raise ValueError("Need positive current, dwell and non-negative exit probabilities")
    total = p.sum(axis=-1)
    if np.any(total > 1.+1.e-10):
        raise ValueError("Exit channels exceed the available electron flux")
    mean = current_ua*dwell_us*1.e-12/elementary_charge
    events = rng.poisson(p*mean)
    unresolved = rng.poisson(np.maximum(0., 1.-total)*mean)
    return events, unresolved


def tally(events, unresolved, result):
    """Count only front-face hits. Do not renormalise or average away shot noise."""
    hit, owner = result.hit, result.stop_index
    events, unresolved = _population(events), _population(unresolved)
    if (events.ndim != 3 or unresolved.shape != events.shape[:2] or hit.shape != events.shape[2:]
            or owner.shape != hit.shape or hit.dtype.kind != "b" or owner.dtype.kind != "i"
            or np.any(hit & (owner != -1)) or np.any(owner < -1)):
        raise ValueError("Invalid integer electron population or overlapping terminal outcomes")
    def count(mask):
        return events[..., mask].sum(axis=-1, dtype=np.int64)
    counts = dict(incident=events.sum(axis=-1, dtype=np.int64)+unresolved,
                  unresolved=unresolved, blocked=count(owner >= 0),
                  missed=count((owner == -1) & ~hit), detected=count(hit))
    _check(counts)
    return counts


def _check(arrays):
    data = [_population(arrays[k]) for k in _CATEGORIES]
    if (data[0].ndim != 2 or any(v.shape != data[0].shape for v in data)
            or int(data[0].sum()) != sum(int(v.sum()) for v in data[1:])
            or not np.array_equal(data[0], sum(data[1:]))):
        raise ValueError("Electron counts do not balance at every dwell")


def scan_detector(tracer, projection, modes, *, dwell_us=1000., seed=4721, event_folder=None):
    """Run fixed-current tracking on every occupied momentum radius for each energy."""
    if tracer.geometry.detector != "haadf" or projection["calibration"]["mode"] != "diffraction":
        raise ValueError("The annular scan requires diffraction calibration at the HAADF plane")
    if event_folder is not None:
        event_folder = Path(event_folder)
        event_folder.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(seed)
    arrays, records, axis, angles = {}, [], None, []
    for index,(coordinates, theta, probability, info) in enumerate(modes):
        if axis is None:
            axis = np.asarray(coordinates)
            source = info
        if info["wave"].get("scan_registration") != source["wave"].get("scan_registration"):
            raise ValueError("All energy modes must share one scan origin")
        if (not np.array_equal(axis, coordinates) or probability.shape != (len(axis), len(axis), len(theta))
                or not np.all(np.isfinite(theta)) or np.any(theta < 0) or np.any(np.diff(theta) <= 0)):
            raise ValueError("Invalid exit momenta or inconsistent scan coordinates")
        print(f"Mode {index+1} · tracking {len(theta):,} momentum radii to HAADF", flush=True)
        # Integer shot populations exist before the projector. Equal-radius
        # channels have identical fate for the centred, rotationally symmetric
        # beam, bores and annulus. One azimuth therefore represents each ring.
        events, missing = sample_electrons(probability, info["current_uA"], dwell_us, rng)
        states = np.zeros((len(theta),4))
        states[:,2] = theta*.001
        outcome = tracer.trace(states, info["energy_eV"], canonical=True, keep=0)
        if np.any(outcome.hit & (theta >= .9*info["cutoff_mrad"])):
            raise ValueError("Active detector reaches the multislice bandwidth limit. Refine the wave grid.")
        observed = theta[outcome.hit]
        if len(observed):
            angles.extend([float(observed.min()), float(observed.max())])
        counts = tally(events, missing, outcome)
        for k, values in counts.items():
            arrays[k] = arrays.get(k, 0) + values
        ring_counts = events.sum(axis=(0,1))
        if event_folder is not None:
            path = event_folder/f"mode-{index+1}.npz"
            # Preserve a compact, unnormalised expectation for repeat-dose
            # diagnostics. Keep the full channel spectra at the three fixed
            # contrast sites so the acceptance can be independently reapplied.
            expected = {}
            if len(axis) % 4 == 1:
                quarter = len(axis)//4
                expected["site_probability"] = np.asarray(probability[2*quarter, [quarter, 2*quarter, 3*quarter]], float)
                expected["detected_probability"] = np.sum(probability, axis=-1, where=outcome.hit, dtype=float)
            np.savez_compressed(path, electrons=events,
                                unresolved=missing, canonical_mrad=theta, hit=outcome.hit,
                                stop_index=outcome.stop_index, stop_z_mm=outcome.stop_z_mm,
                                radius_mm=np.hypot(*outcome.final_mm.T),
                                energy_eV=info["energy_eV"], **expected)
        by_stop = []
        for j, (lo, hi, radius, key) in enumerate(tracer.geometry.stops):
            by_stop.append(dict(key=key, start_mm=lo, end_mm=hi, radius_mm=radius,
                                electrons=int(ring_counts[outcome.stop_index==j].sum())))
        records.append(dict(energy_eV=info["energy_eV"], current_uA=info["current_uA"],
                            represented_radii=len(theta), active_radii=int(outcome.hit.sum()),
                            active_mrad=[float(observed.min()), float(observed.max())] if len(observed) else [],
                            cutoff_mrad=info["cutoff_mrad"], stopped_by=by_stop,
                            transmitted_fraction_range=info["transmitted_fraction_range"],
                            counts={k:int(v.sum()) for k,v in counts.items()}))
        if event_folder is not None:
            records[-1]["channel_sha256"] = _digest(path)
    if not records or not np.isclose(sum(m["current_uA"] for m in records)*1.e6,
                                     source["sample_pA"], rtol=1.e-9, atol=0):
        raise ValueError("Missing source modes or inconsistent absolute currents")
    _check(arrays)
    total = {k:int(v.sum()) for k,v in arrays.items()}
    meta = dict(schema=SCHEMA, projection=projection,
                abtem=source["abtem"], thickness_nm=source["thickness_nm"], sample_pA=source["sample_pA"],
                pitch_nm=source["pitch_nm"], pixels=source["pixels"],
                detector_mrad=[min(angles),max(angles)] if angles else [], wave=source["wave"],
                dwell_us=dwell_us, shot_seed=seed, modes=records, counts=total,
                detected_pA=total["detected"]*elementary_charge*1.e18/(len(axis)**2*dwell_us),
                scope="Simulated integer HAADF front-surface hits at unit efficiency. "
                      "Poisson dose, axial point source after scattering, rotationally symmetric bores. "
                      "Unresolved is multislice bandwidth loss. No readout noise, MTF or phonons.")
    if "scan_registration" in source["wave"]:
        meta["scan_registration"] = source["wave"]["scan_registration"]
    return axis, arrays, meta


def load_scan(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata_json"]))
        arrays = {k:archive[k] for k in _CATEGORIES}
        x,y = archive["x_nm"],archive["y_nm"]
    _check(arrays)
    if (not isinstance(meta, dict) or meta.get("schema") != SCHEMA or x.ndim != 1
            or x.dtype.kind not in "iuf" or y.dtype.kind not in "iuf"
            or not np.array_equal(x,y) or not np.isfinite(x).all()
            or len(x)<3 or np.any(x[1:] <= x[:-1]) or arrays["detected"].shape != (len(y),len(x))
            or meta["counts"] != {k:int(v.sum()) for k,v in arrays.items()}
            or not isinstance(meta.get("wave", {}), dict)
            or meta.get("scan_registration") != meta.get("wave", {}).get("scan_registration")
            or meta["projection"]["geometry"]["detector"] != "haadf"
            or meta["projection"]["calibration"]["mode"] != "diffraction"
            or meta["projection"]["validation"]["status"] != "PASS"
            or meta["projection"]["incident_sha256"] != meta["field_sha256"]):
        raise ValueError("Invalid detector count image or calibration")
    if "doublet_evidence" in meta:
        from .si110 import doublet_evidence
        if meta["doublet_evidence"] != doublet_evidence(arrays["detected"]):
            raise ValueError("Invalid legacy doublet measurement")
    return x,y,arrays,meta


def _audit_mode(path, record, geometry, shape):
    # Early v2 archives predate per-mode file digests. Always check the data.
    if "channel_sha256" in record and _digest(path) != record["channel_sha256"]:
        raise ValueError(f"{path.name} differs from the saved channel digest")
    with np.load(path, allow_pickle=False) as raw:
        events = _population(raw["electrons"])
        unresolved = _population(raw["unresolved"])
        theta, energy = raw["canonical_mrad"], raw["energy_eV"]
        hit, owner = raw["hit"], raw["stop_index"]
        radius, z = raw["radius_mm"], raw["stop_z_mm"]
        site_probability = raw.get("site_probability")
        detected_probability = raw.get("detected_probability")
    stops = geometry["stops"]
    cutoff = record["cutoff_mrad"]
    if (theta.ndim != 1 or not theta.size or theta.size != record["represented_radii"]
            or events.shape != (*shape, theta.size) or unresolved.shape != shape
            or any(v.shape != theta.shape for v in (hit, owner, radius, z))
            or hit.dtype.kind != "b" or owner.dtype.kind != "i"
            or any(v.dtype.kind not in "iuf" for v in (theta, radius, z, energy))
            or energy.ndim != 0 or energy != record["energy_eV"] or energy <= 0.
            or not np.isfinite([energy.item(), cutoff, record["current_uA"]]).all()
            or record["current_uA"] <= 0. or cutoff <= 0.
            or not np.isfinite(theta).all() or theta[0] < 0. or theta[-1] > cutoff
            or np.any(theta[1:] <= theta[:-1])):
        raise ValueError(f"Invalid energy, momentum radii or population dimensions in {path.name}")

    reached = owner == -1
    bore = min(s["radius_mm"] for s in stops if s["end_mm"] == geometry["detector_z_mm"])
    if (np.any(owner < -1) or np.any(owner >= len(stops)) or not np.isfinite(z).all()
            or np.any(z[reached] != geometry["detector_z_mm"])
            or not np.isnan(radius[~reached]).all() or not np.isfinite(radius[reached]).all()
            or np.any(radius[reached] < 0.) or np.any(radius[reached] > bore)):
        raise ValueError(f"Invalid terminal planes or radii in {path.name}")
    ring_counts = events.sum(axis=(0, 1))
    by_stop = []
    for j, stop in enumerate(stops):
        mask = owner == j
        if np.any((z[mask] < stop["start_mm"]) | (z[mask] > stop["end_mm"])):
            raise ValueError(f"Electron loss outside its physical stop in {path.name}")
        by_stop.append(dict(stop, electrons=int(ring_counts[mask].sum())))
    if by_stop != record["stopped_by"]:
        raise ValueError(f"Physical stop totals differ in {path.name}")

    # Independently reconstruct the annular mask from the recorded landing
    # radii. Neither the saved hit flags nor tally() determines any pixel.
    active = reached & (radius >= geometry["inner_mm"]) & (radius <= geometry["outer_mm"])
    observed = theta[active]
    bounds = [float(observed[0]), float(observed[-1])] if observed.size else []
    if (not np.array_equal(active, hit) or observed.size != record["active_radii"]
            or bounds != record["active_mrad"] or np.any(observed >= .9*cutoff)):
        raise ValueError(f"Annular hits or angular coverage differ in {path.name}")
    if site_probability is not None or detected_probability is not None:
        quarter = shape[0]//4
        if (shape != (4*quarter+1, 4*quarter+1)
                or site_probability is None or site_probability.shape != (3, theta.size)
                or detected_probability is None or detected_probability.shape != shape
                or any(p.dtype.kind != "f" or not np.isfinite(p).all() or p.min() < 0. or p.max() > 1.+1.e-10
                       for p in (site_probability, detected_probability))
                or np.any(site_probability.sum(axis=1) > 1.+1.e-10)
                or not np.allclose(site_probability[:, active].sum(axis=1, dtype=float),
                                   detected_probability[2*quarter, [quarter, 2*quarter, 3*quarter]],
                                   rtol=1.e-10, atol=0.)):
            raise ValueError(f"Invalid HAADF probabilities or nominal-site acceptance in {path.name}")
    counts = dict(incident=events.sum(axis=-1)+unresolved, unresolved=unresolved,
                  blocked=events.sum(axis=-1, where=~reached),
                  missed=events.sum(axis=-1, where=reached & ~active),
                  detected=events.sum(axis=-1, where=active))
    _check(counts)
    if {k:int(v.sum()) for k,v in counts.items()} != record["counts"]:
        raise ValueError(f"Mode electron totals differ in {path.name}")
    return counts, bounds


def _audit_folder(folder):
    x, y, image, meta = load_scan(folder/"si110.npz")
    sidecar = folder/"si110.json"
    if sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")) != meta:
        raise ValueError("Detector report differs from the embedded scan metadata")
    geometry = meta["projection"]["geometry"]
    calibration = meta["projection"]["calibration"]
    start, end = geometry["sample_z_mm"], geometry["detector_z_mm"]
    inner, outer = geometry["inner_mm"], geometry["outer_mm"]
    if (any(calibration[k] != geometry[k] for k in ("detector", "sample_z_mm", "detector_z_mm")
            if k in calibration) or meta.get("sample_z_mm", start) != start
            or geometry["active_shape"] != "annulus" or not 0. < inner < outer
            or not np.isfinite([start, end, inner, outer, meta["dwell_us"]]).all()
            or meta["dwell_us"] <= 0. or not geometry["stops"]):
        raise ValueError("Invalid detector geometry or exposure")
    covered = start
    for stop in sorted(geometry["stops"], key=lambda s: s["start_mm"]):
        if (not stop["key"] or not start <= stop["start_mm"] < stop["end_mm"] <= end
                or stop["start_mm"] > covered
                or not 0. < stop["radius_mm"] < np.inf):
            raise ValueError("Invalid projector stop")
        covered = max(covered, stop["end_mm"])
    if covered != end:
        raise ValueError("Incomplete projector bore coverage")
    records = meta["modes"]
    channels = folder/"channels"
    paths = [channels/f"mode-{i+1}.npz" for i in range(len(records))]
    if not paths or set(channels.glob("*.npz")) != set(paths):
        raise ValueError("Missing or extra detector channels")

    shape = len(y), len(x)
    arrays = {k:np.zeros(shape, dtype=np.int64) for k in _CATEGORIES}
    angles = []
    for path, record in zip(paths, records, strict=True):
        counts, bounds = _audit_mode(path, record, geometry, shape)
        angles.extend(bounds)
        for k, v in counts.items():
            arrays[k] += v
    _check(arrays)
    for k in _CATEGORIES:
        if not np.array_equal(arrays[k], image[k]):
            raise ValueError(f"Raw electron counts differ from the {k} image")
    totals = {k:int(v.sum()) for k,v in arrays.items()}
    if totals["incident"] != sum(m["counts"]["incident"] for m in records):
        raise ValueError("Inconsistent total incident population")
    current = totals["detected"]*elementary_charge*1.e18/(len(x)*len(y)*meta["dwell_us"])
    if (meta["detector_mrad"] != ([min(angles), max(angles)] if angles else [])
            or not np.isclose(current, meta["detected_pA"], rtol=1.e-12, atol=0.)
            or not np.isclose(sum(r["current_uA"] for r in records)*1.e6, meta["sample_pA"],
                              rtol=1.e-9, atol=0.)):
        raise ValueError("Detector angles or currents do not match the raw channels")
    if "nominal_columns_both_local_maxima" in meta:
        from .si110 import contrast
        if any(meta.get(k) != v for k, v in contrast(arrays["detected"]).items()):
            raise ValueError("Legacy contrast does not match the raw channels")
    return dict(status="PASS", modes=len(paths), pixels=len(x)*len(y), counts=totals, detected_pA=current)


def audit_channels(folder):
    """Recount every dwell of a CLI Si [110] scan from its archived exit channels.

    This verifies the recorded propagation outcomes and count image. It does
    not re-run multislice or integrate the magnetic trajectories again.
    """
    try:
        return _audit_folder(Path(folder))
    except (KeyError, IndexError, TypeError, OSError, EOFError, BadZipFile, OverflowError) as exc:
        raise ValueError(f"Malformed detector archive in {folder}") from exc
