"""Read the selected specimen through the *bound* projection, with no lens solve here."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .profiles import input_file, load_profile, validate_active_fem_profile
from .ronchi_records import load_frame, save_frame, write_json
from .ronchigram import digest
from .column_readout import RECEIVERS
from .projection_state import receiver_transfer_supported

NANO = ("nano_probe", "nano_probe_large_angle")
SCHEMA = "fem-column-receiver-v2"
MODES = ("diffraction", "imaging")


def capture(tracer, receipt):
    """Called by the ordinary projector worker before releasing its fixed-current field."""
    mode = receipt["calibration"]["mode"]
    if mode == "imaging":
        from .column_imaging import transfer
    else:
        from .screen_transfer import transfer

    if (receipt["geometry"]["detector"] not in RECEIVERS or mode not in MODES
            or receipt.get("illumination_mode") not in NANO or not receipt.get("incident_landings_sha256")):
        raise ValueError("A traced Nanoprobe beam and receiver are required")
    print("Recording the active projector transfer to the receiver", flush=True)
    plane = transfer(tracer, receipt)
    return dict(receiver_meta=json.dumps(plane.receipt, allow_nan=False),
                receiver_bz=plane.bz_t, receiver_energies=plane.energies, receiver_samples=plane.samples)


def _bound_plane(folder, receipt, beam):
    from .ronchi_camera import Camera

    path = folder/"paths.npz"
    if (not receiver_transfer_supported(receipt) or receipt["geometry"]["detector"] not in RECEIVERS
            or receipt["calibration"]["mode"] not in MODES
            or receipt.get("illumination_mode") not in NANO
            or receipt["illumination_mode"] != beam["illumination"]["mode"]
            or receipt["incident_sha256"] != beam["field_sha256"]
            or receipt["incident_landings_sha256"] != beam["landings_sha256"]
            or receipt["reference"] != beam["illumination"]["reference"]
            or receipt["specimen_rays"] != beam["sample"] or digest(path) != receipt["path_sha256"]):
        raise ValueError("The projection is disconnected from the current incident beam")
    with np.load(path, allow_pickle=False) as a:
        if "receiver_meta" not in a:
            raise ValueError(receipt.get("receiver_error", "Recalibrate to record the receiver transfer"))
        meta = json.loads(str(a["receiver_meta"]))
        # Fluorescent-screen readout bins are numerical, independent of the physical disk.
        geometry = meta["geometry"]
        if (any(meta.get(k) != receipt[k] for k in ("calibration", "field", "validation",
                                                    "incident_sha256", "incident_landings_sha256"))
                or any(geometry.get(k) != v for k, v in receipt["geometry"].items()
                       if k not in ("pixels", "pitch_um"))):
            raise ValueError("The active lens settings or receiver position changed")
        return Camera(meta, float(a["receiver_bz"]), a["receiver_energies"], a["receiver_samples"])


def settings(specimen, thickness_nm=4., seed=731):
    if specimen == "vacuum":
        return dict(specimen=specimen, thickness_nm=0., seed=None)
    if (specimen != "amorphous_carbon" or not np.isfinite(thickness_nm) or not .5 <= thickness_nm <= 16.
            or type(seed) is not int or seed < 0):
        raise ValueError("Check the specimen and carbon foil parameters")
    return dict(specimen=specimen, thickness_nm=float(thickness_nm), seed=seed)


def _psf(profile, detector):
    from temsim.module_manifest import read_document
    if detector != "flu_screen":
        return None
    parts = read_document(input_file(profile, "recording_manifest"))["parts"]
    part = next(p for p in parts if p["key"] == detector)
    if part.get("point_spread_model") == "gaussian" and not part.get("point_spread_rotation_deg", 0):
        return [part["point_spread_sigma_y_mm"], part["point_spread_sigma_x_mm"]]
    return None


def acquire(output, profile, illumination, projection, specimen, *, exposure_ms=1000., shot_seed=41471,
            scan_nm=(0., 0.), receiver=None):
    """Record one physical plane. No vacuum division, focus offsets, calibration or reference image."""
    from .column_specimen import prepare, channels
    from .projector import trial_trace
    from . import illumination_mesh

    validate_active_fem_profile(profile)
    beam, rays = trial_trace(illumination, profile)
    plan = beam["illumination"]
    if plan.get("mesh_lock") != illumination_mesh.verify_inputs(profile):
        raise ValueError("The installed illumination mesh changed. Retrace the column.")
    receipt = load_profile(projection/"projection.json")
    plane = _bound_plane(projection, receipt, beam)
    if receiver is not None and receiver not in RECEIVERS:
        raise ValueError("Unknown column receiver")
    if receiver is not None and receiver != receipt["geometry"]["detector"]:
        from .column_readout import select
        plane = select(projection, receipt, profile, receiver, plane)
    geometry = plane.receipt["geometry"]
    detector = receiver or receipt["geometry"]["detector"]
    z = _location(receipt, detector)
    if (geometry["detector"] != detector or geometry["detector_z_mm"] != z
            or plane.receipt["calibration"] != receipt["calibration"]
            or plane.receipt["validation"] != receipt["validation"]):
        raise ValueError("The receiving plane is disconnected from the current projection")
    if not np.isclose(plane.bz_t, float(rays["axial_field_T"]), rtol=1.e-6, atol=1.e-9):
        raise ValueError("The objective field differs at the specimen")
    output.mkdir(parents=True, exist_ok=False)
    print("Propagating the current incident wave to the specimen", flush=True)
    mode = receipt["calibration"]["mode"]
    observer = None
    if mode == "imaging":
        from .column_imaging import ImageObserver
        observer = ImageObserver(plane, specimen["thickness_nm"])
    wave = prepare(output, rays, **specimen, refine_on_gain=True, scan_nm=scan_nm, mode_observer=observer)
    if (not np.isclose(wave["sample_pA"], beam["sample_nA"]*1000., rtol=1.e-10, atol=0.)
            or any(wave[k] != v for k, v in specimen.items())):
        raise ValueError("The entrance current or specimen changed")
    print("Integrating the exit wave at the selected receiver", flush=True)
    dose = dict(current_pa=wave["sample_pA"], exposure_ms=exposure_ms, seed=shot_seed)
    if observer is not None:
        image, events, stats = observer.expose(channels(output, wave), **dose)
    else:
        from .screen_transfer import expose
        image, events, stats = expose(plane, channels(output, wave), pitch_nm=wave["pitch_nm"], **dose)
    frame = save_frame(output, 0, image, events, stats, name=detector)
    record = dict(schema=SCHEMA, specimen=specimen, wave=wave, frame=frame, mode=mode, scan_nm=wave["scan_nm"],
                  detector=detector, z_mm=z, pitch_um=geometry["pitch_um"], psf_yx_mm=_psf(profile, detector),
                  length_mm=receipt["validation"]["b_norm_mm"] if mode == "diffraction" else None,
                  magnification=receipt["validation"]["a_norm"] if mode == "imaging" else None,
                  landings_sha256=beam["landings_sha256"], field_sha256=beam["field_sha256"],
                  projection_sha256=receipt["path_sha256"], emitted=beam["emitted"], arrivals=beam["sample"])
    write_json(output/"observation.json", record)
    return record


def _location(receipt, detector):
    geometry = receipt["geometry"]
    if detector == geometry["detector"]:
        return geometry["detector_z_mm"]
    return geometry["planes_mm"][detector]


def read(output, receipt, specimen, *, receiver=None, scan_nm=(0., 0.)):
    """Verify provenance before replacing what the operator sees, including session reuse."""
    from .column_specimen import channels, scan_position

    output = Path(output)
    record = load_profile(output/"observation.json")
    position = scan_position(scan_nm).tolist()
    detector = receiver or receipt["geometry"]["detector"]
    mode = receipt["calibration"]["mode"]
    if (record["schema"] != SCHEMA or record["detector"] not in RECEIVERS
            or receipt["calibration"]["mode"] not in MODES or not receiver_transfer_supported(receipt)
            or receipt.get("illumination_mode") not in NANO
            or record["arrivals"] != receipt["specimen_rays"]
            or record["wave"]["sample_pA"] != record["frame"]["stats"]["current_pa"]
            or record["frame"]["stats"]["receiver"] != record["detector"]
            or record["mode"] != mode or record["scan_nm"] != position or record["wave"]["scan_nm"] != position
            or record["detector"] != detector or record["z_mm"] != _location(receipt, detector)
            or (mode == "diffraction" and record["length_mm"] != receipt["validation"]["b_norm_mm"])
            or (mode == "imaging" and record["magnification"] != receipt["validation"]["a_norm"])
            or record["specimen"] != specimen
            or record["projection_sha256"] != receipt["path_sha256"]
            or record["field_sha256"] != receipt["incident_sha256"]
            or record["landings_sha256"] != receipt["incident_landings_sha256"]
            or any(record["wave"][k] != v for k, v in specimen.items())):
        raise ValueError("This signal does not match the active specimen or projection")
    # A matching TIFF alone is insufficient if the film or an exit wave changed on disk.
    for _ in channels(output, record["wave"]):
        pass
    return record, load_frame(output, record["frame"], name=record["detector"])
