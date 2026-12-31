"""Detector acquisition and independent verification of linked gun-to-EELS data."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np

from .eels import acquire, channels, save_result
from .eels_archive import open_electrons
from .eels_magnets import inputs_sha256
from .eels_sensor import sensor, verify_sensor, _selection
from .eels_trace3d import JointFilter
from .eels_transport import EVENTS
from .eels_volume import DRIVES, LEGACY, VERSION, read
from . import eels_stable, eels_vacuum


SCHEMA = "si110-joint-eels-v1"
VACUUM_SCHEMA = "vacuum-joint-eels-v1"
MONO_SCHEMA = "vacuum-mono-object-eels-v1"


def _schema(column):
    if eels_vacuum.is_mono(column):
        return MONO_SCHEMA
    return VACUUM_SCHEMA if eels_vacuum.is_vacuum(column) else SCHEMA


def paired_drives(meta, reference_ev, dispersion=480.0):
    """Use one set of actual winding currents on both meshes at the selected dispersion."""
    from temsim.paths import project_root

    filename = {480.0: "eels_matched.json", 1600.0: "eels_matched_narrow.json"}[dispersion]
    path = project_root() / "configs/physics" / filename
    profile = json.loads(path.read_text(encoding="utf8"))
    if (
        profile["schema"] != f"eels-paired-{dispersion:g}-v1"
        or profile["target_um_ev"] != dispersion
        or meta["version"] != VERSION
        or profile["inputs_sha256"] != meta["inputs_sha256"]
        or not abs(reference_ev - profile["reference_ev"]) <= 1e-6
        or set(profile["drives_a"]) != set(DRIVES)
    ):
        raise ValueError("Incompatible paired EELS survey profile")
    currents = np.array([profile["drives_a"][key] for key in DRIVES], dtype=float)
    if currents.shape != (len(DRIVES),) or not np.isfinite(currents).all():
        raise ValueError("Invalid EELS winding currents")
    return currents


def _read(folder, stem):
    path = Path(folder) / stem
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    file = path.with_name("electrons.npz")
    with open_electrons(file) as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("EELS data have changed since the exposure")
        f.seek(0)
        with np.load(f, allow_pickle=False) as packet:
            return meta, dict(packet)


def column_data(folder):
    from tools.nanoprobe_total_field.eels_column import load_column

    return load_column(folder)


def _join(column, a, beam, rays):
    # Undo the virtual drift used to specify the entrance conjugate and
    # substitute the actual magnetic trajectory from the camera datum.
    s = rays["s_mm"]
    i = int(np.searchsorted(s, 0.0))
    mask = a["groups"] == 4
    xy = a.pop("xy_mm")
    z = a.pop("z_mm")
    if abs(z[-2] - column["entrance_z_mm"] - s[0]) > 1.0e-6 or not np.allclose(
        xy[mask, -2], rays["xy_mm"][:, 0] * [-1.0, 1.0], atol=1.0e-8, rtol=1.0e-7
    ):
        raise ValueError("The camera hand-off breaks trajectory continuity")
    new = np.full((len(mask), len(z) + i - 1, 2), np.nan)
    new[:, : len(z) - 1] = xy[:, :-1]
    new[mask, len(z) - 2 :] = rays["xy_mm"][:, : i + 1] * [-1.0, 1.0]
    rays.update(
        column_xy_mm=new,
        z_mm=np.r_[z[:-2], column["entrance_z_mm"] + s[: i + 1]],
        s_mm=s[i:],
        xy_mm=rays["xy_mm"][:, i:],
        by_mt=beam.field[2 * i :: 2, 0] * 1000,
        gradient_tm=beam.field[2 * i :: 2, 1] * 1000,
    )
    rays.update(a)


def half_span(axis, readout, valid, peak):
    """Distance between outermost half-height channels, including all islands."""
    if peak is None:
        return None
    top = float(readout[np.argmin(abs(axis - peak))])
    above = np.flatnonzero(valid & (readout >= top * 0.5))
    if top <= 0 or len(above) < 2:
        return None
    return float(axis[above[-1]] - axis[above[0]])


def _measurements(report, a, *, include_span=True):
    hits = a["pixel"] >= 0
    true = report["column"]["reference_ev"] - a["energy_ev"]
    weighted = a["current_uA"]
    out = dict(
        detected_pA=float(1.0e6 * weighted[hits].sum()),
        zero_hits=int(np.sum(hits & (a["loss_ev"] == 0))),
        inelastic_hits=int(np.sum(hits & (a["loss_ev"] > 0))),
        ionisation_hits=int(np.sum(hits & (a["ionisation"] > 0))),
    )
    if report["slit_ev"] is not None:
        out["specimen_band"] = _selection(
            a["loss_ev"], hits, np.isfinite(a["slit_x_mm"]), report["centre_ev"], report["slit_ev"], weighted
        )
    axis = a["loss_axis_ev"]
    if include_span:
        out["half_span_ev"] = half_span(axis, a["readout_e"], a["calibrated"], report["sensor"]["peak_ev"])
    region = (axis >= 12.0) & (axis <= 22.0) & a["calibrated"]
    if region.any() and a["counts"][region].sum():
        ids = np.flatnonzero(region)
        values = a["readout_e"][ids]
        out.update(
            low_loss_counts=int(a["counts"][ids].sum()),
            low_loss_readout=float(values.sum()),
            low_loss_peak_ev=float(axis[ids[np.argmax(values)]]),
        )
    in_range = hits & a["calibrated"][a["pixel"]]
    err = axis[a["pixel"][in_range]] - true[in_range]
    if len(err):
        out["median_abs_energy_error_ev"] = float(np.median(abs(err)))
    return out


def expose(
    folder,
    column_folder,
    field_file,
    *,
    dispersion=240.0,
    slit_ev=None,
    centre_ev=0.0,
    step=0.5,
    corrected=True,
    full_gap=False,
    paired=False,
    experimental_mesh=False,
    standard_focus=False,
    stable_focus=False,
    blade_trim_um=None,
    strip_centre_loss_ev=None,
    noise_seed=1249,
):
    if strip_centre_loss_ev is not None and (not stable_focus or dispersion != eels_stable.HIGH_GAIN):
        raise ValueError("A strip offset requires matched high-gain EELS")
    if stable_focus and (
        experimental_mesh
        or standard_focus
        or paired
        or not corrected
        or step != 0.5
        or dispersion not in (480, eels_stable.HIGH_GAIN)
        or (slit_ev is not None and (dispersion, centre_ev, slit_ev) != (480, 16.7, 3.2))
    ):
        raise ValueError("Use matched fixed-mesh surveys or the 480 µm/eV Si band at 16.7 ± 1.6 eV")
    if dispersion == 12000 and experimental_mesh:
        raise ValueError("The 12000 µm/eV profile requires the fixed operating mesh")
    if standard_focus and (dispersion != 480 or not corrected or paired):
        raise ValueError("Standard blade focus requires the automatic corrected 480 µm/eV setting")
    if paired and (dispersion not in (480.0, 1600.0) or not corrected):
        raise ValueError("Paired excitation requires corrected 480 or 1600 µm/eV optics")
    if full_gap and slit_ev is not None:
        raise ValueError("Full-gap control is incompatible with a selected band")
    if stable_focus and slit_ev is not None and blade_trim_um is None:
        blade_trim_um = eels_stable.BAND_TRIM_UM
    column, a = column_data(column_folder)
    meta, data = read(field_file, require_fixed=not experimental_mesh)
    if slit_ev is not None and dispersion >= 1600.0 and centre_ev - slit_ev / 2 > 14720 / dispersion:
        raise ValueError("Selected window misses the zero-loss strip. Use 480 µm/eV for the Si survey.")
    drives = paired_drives(meta, column["reference_ev"], dispersion) if paired else None
    print("Using fixed paired currents" if paired else "Matching orbit, foci and multipoles", flush=True)
    beam = JointFilter(
        meta,
        data,
        column["reference_ev"],
        dispersion,
        step=step,
        corrected=corrected,
        drives=drives,
        standard_focus=standard_focus,
        stable_focus=stable_focus,
        strip_centre_loss_ev=strip_centre_loss_ev,
    )
    guard = {480.0: 0.4, 1600.0: 0.16, 4800.0: 0.05, 12000.0: 0.022}.get(dispersion)
    if stable_focus and dispersion == eels_stable.HIGH_GAIN:
        guard = eels_stable.GUARD_UM / 1000
    print(f"Propagating {len(a['entrance']):,} unique projector survivors", flush=True)
    r, rays = acquire(
        beam,
        a["entrance"],
        a["energy_ev"],
        slit_ev=slit_ev,
        centre_ev=centre_ev,
        blade_trim_um=blade_trim_um,
        # At 5 um/eV, +/-200 um covers +/-40 eV, wider than the entire
        # low-loss strip. Stop far-dispersed trajectories before the final
        # relay can refocus them onto an unrelated channel.
        guard_gap_mm=guard if slit_ev is None and not full_gap else None,
        keep=int(np.sum(a["groups"] == 4)),
    )
    _join(column, a, beam, rays)
    if paired:
        r["paired"] = True
    if standard_focus:
        r["standard_focus"] = True
    if stable_focus:
        r["stable_focus"] = True
    r.update(
        schema=_schema(column),
        column=column,
        corrected=corrected,
        selector_reference="projector reference kinetic energy minus final electron kinetic energy",
    )
    r["sensor"], extra = sensor(
        r, rays, seed=noise_seed, loss_ev=column["reference_ev"] - rays["energy_ev"], weights=rays["current_uA"]
    )
    rays.update(extra)
    if stable_focus and r["sensor"]["uncalibrated_hits"]:
        raise ValueError("Matched EELS measurement contains hits outside the calibrated interval")
    r["measurement"] = _measurements(r, rays)
    save_result(folder, r, rays)
    return r


def load_result(folder):
    r, a = _read(folder, "result")
    column = r["column"]
    vacuum = eels_vacuum.is_vacuum(column)
    if r["schema"] != _schema(column):
        raise ValueError("EELS exposure does not match the specimen setting")
    if vacuum:
        eels_vacuum.verify(column, a)
    if "cold_feg_inputs_sha256" in a or (column.get("source_sampling") or {}).get("method") not in (
        None, "angular_quadrature"
    ):
        from tools.nanoprobe_total_field.eels_column import verify_source

        verify_source(column, a)
    if column.get("schema") == "normal-b-eels-column-v2":
        from . import eels_mesh, projector_mesh

        if not eels_mesh.fixed_column(column):
            raise ValueError("EELS illumination or projection mesh mismatch")
        projector_mesh.verify_receipt(column["projector"])
    if (
        r["field"]["version"] not in (VERSION, LEGACY)
        or r["field"]["inputs_sha256"] != inputs_sha256()
    ):
        raise ValueError("EELS magnetic circuit changed, please trace again")
    if r.get("target_um_ev") == eels_stable.HIGH_GAIN or "strip_centre_loss_ev" in r:
        eels_stable.verify_strip(r, a)
    pixel, counts = channels(
        a["detector_x_mm"], a["detector_y_mm"], r["pitch_um"] * 0.001, r["pixels"], r["active_height_mm"]
    )
    events = {name: int(np.sum(a["event"] == j)) for j, name in enumerate(EVENTS)}
    n = r["emitted"]
    present = np.isfinite(a["slit_x_mm"])
    match = a["groups"] == 4
    idx = np.flatnonzero(a["projector_stop"] == -1)
    idx = idx[np.argsort(a["specimen_ids"][idx])]
    order = np.argsort(a["source_ids"])
    if (
        n != column["passed_projector"]
        or n != len(pixel)
        or len(np.unique(a["source_ids"])) != n
        or n + sum(column["blocked"].values()) != column["sample"]
        or sum(events.values()) != n
        or not np.array_equal(a["source_ids"][order], a["specimen_ids"][idx])
        or not np.array_equal(a["incident_ev"][order], a["specimen_incident_ev"][idx])
        or not np.array_equal(a["loss_ev"][order], a["specimen_loss_ev"][idx])
        or not np.array_equal(a["current_uA"][order], a["specimen_current_uA"][idx])
        or not np.array_equal(a["path_ids"][match], a["source_ids"][: match.sum()])
        or not np.array_equal(a["column_xy_mm"][match, -1], a["xy_mm"][:, 0] * [-1.0, 1.0])
        or not np.array_equal(a["energy_ev"], a["incident_ev"] - a["loss_ev"])
        or not np.array_equal(a["pixel"], pixel)
        or not np.array_equal(a["counts"], counts)
        or not np.array_equal(a["event"] == 0, pixel >= 0)
        or not np.all(np.diff(a["loss_axis_ev"]) > 0)
        or events != r["events"]
        or counts.sum() != r["detected"]
        or present.sum() != r["at_slit"]
        or present.sum() - events["slit"] != r["passed_slit"]
        or _measurements(r, a, include_span="half_span_ev" in r["measurement"]) != r["measurement"]
    ):
        raise ValueError("The EELS readout disagrees with electron histories")
    verify_sensor(r, a, loss_ev=column["reference_ev"] - a["energy_ev"], weights=a["current_uA"])
    return r, a
