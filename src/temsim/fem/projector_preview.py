"""Transient representative paths. No detector census or calculated result archive."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .projection_state import freeze_projection
from .projector_mesh import verify_receipt
from .projector_options import check_projector_model
from .ray_paths import FEMRayPaths
from .relay import reference


def publish_live_preview(folder, tracer, receipt, ids, states, energies):
    """Continue the exact displayed particle IDs at full precision before bulk transport."""
    # Initial calibration may provision a worker, but only a held command
    # may display a preview. The GUI checks the completed calibration again.
    if not receipt.get("incident_landings_sha256"):
        return
    if not receipt.get("held_projector") and not receipt["calibration"].get("physical_objective"):
        return
    try:
        paths = tracer.trace(states, energies, keep=len(ids), check_turns=True)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        buf = BytesIO()
        np.savez(buf, z_mm=paths.z_mm, xy_mm=paths.xy_mm, source_ids=ids, hit=paths.hit,
                 receipt=json.dumps(dict(receipt, preview_only=True), allow_nan=False))
        payload = buf.getbuffer()
        (folder / "preview.npz").write_bytes(payload)
        (folder / "preview.sha256").write_text(sha256(payload).hexdigest(), encoding="ascii")
        print("LIVE_PREVIEW_READY", flush=True)
    except (OSError, ValueError, RuntimeError, TypeError, ArithmeticError, MemoryError):
        # The full trace still performs all physical checks. The optional
        # display must not interrupt or change its outcome.
        return


def load_live_preview(folder, profile, result, upstream, mode, detector, target, *, model="linear", expected=None):
    """Validate the temporary display packet independently of the later full result."""
    folder = Path(folder)
    payload = (folder / "preview.npz").read_bytes()
    if sha256(payload).hexdigest() != (folder / "preview.sha256").read_text(encoding="ascii"):
        raise ValueError("Damaged live projector preview")
    with np.load(BytesIO(payload), allow_pickle=False) as packet:
        data = json.loads(str(packet["receipt"]))
        z, xy, ids, hit = (packet[k] for k in ("z_mm", "xy_mm", "source_ids", "hit"))
    check_projector_model(data, model)
    verify_receipt(data)
    cal, geometry = data["calibration"], data["geometry"]
    first = expected is None and data.get("held_projector") is False
    if (not data.get("preview_only") or "detector_rays" in data
            or data["reference"] != reference(profile) or data["incident_sha256"] != result["field_sha256"]
            or not result.get("landings_sha256") or data["incident_landings_sha256"] != result["landings_sha256"]
            or data["illumination_mode"] != result["illumination"]["mode"]
            or (cal["mode"], geometry["detector"], cal["target"]) != (mode, detector, target)
            or (first and (data.get("manual_projector") or not cal.get("physical_objective")))
            or (not first and (not data.get("held_projector") or expected is None))
            or (expected is not None and freeze_projection(data) != expected)):
        raise ValueError("Live preview does not match this illumination and held projection")
    source = upstream.groups == 3
    if (not np.array_equal(upstream.source_ids[source], ids) or not len(ids) or z.ndim != 1 or z.size < 2
            or xy.shape != (len(ids), len(z), 2) or hit.shape != ids.shape or hit.dtype.kind != "b"
            or not np.isfinite(xy[hit]).all() or np.isinf(xy).any() or not np.isfinite(z).all()
            or not np.allclose(xy[:, 0], upstream.xy_mm[source, -1], rtol=1.e-6, atol=1.e-8)
            or not np.allclose(z[[0, -1]], [upstream.z_mm[-1], geometry["detector_z_mm"]], atol=1.e-7, rtol=0.)
            or not np.all(np.diff(z) > 0)):
        raise ValueError("Live paths do not match the incident sample at the specimen")
    return data, FEMRayPaths(z, xy, ids, np.where(hit, 4, 5))
