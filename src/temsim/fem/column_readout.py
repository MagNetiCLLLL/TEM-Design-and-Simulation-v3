"""Read a single installed receiver without refocusing the projection system.

The projection reference is a conjugate plane. A separate, retractable receiver
can be read at any installed z. Each observation uses one insertion at a time.
"""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np

from .profiles import input_file

RECEIVERS = ("flu_screen", "camera", "haadf", "df", "bf")
INTEGRATING = ("haadf", "df", "bf")
_DPA = "projection_chamber_dpa_aperture"


def collect(geometry, pixels):
    """Apply the actual active area to probability before drawing any shot noise."""
    if geometry["detector"] == "camera":
        return pixels, 0.
    n = len(pixels)
    half = geometry["pitch_um"]*.0005*n
    if geometry["inner_mm"] == 0. and half*np.sqrt(2.) <= geometry["outer_mm"]:
        return pixels, 0.
    x2 = ((np.arange(n)+.5-n/2)*(2.*half/n))**2
    r2 = x2[:, None]+x2[None, :]
    outside = (r2 < geometry["inner_mm"]**2) | (r2 > geometry["outer_mm"]**2)
    return np.where(outside, 0., pixels), float(pixels[outside].sum())


def _receiver_geometry(geometry, name, parts):
    """The last liner extends through the detector chamber with its installed radius."""
    from temsim.detector.camera import CAMERA_DETECTOR_DEFINITION

    part = parts[name]
    end = geometry.planes_mm[name]
    if (part["signal_collection_surface"] != "upstream_top_surface"
            or part["mechanical_footprint_shape"] !=
            ("square" if name == "camera" else "annulus" if name in ("haadf", "df") else "disk")):
        raise ValueError("Inconsistent receiver surface")
    inner, outer = part["inner_diameter_mm"]/2., part["outer_width_mm"]/2.
    if not 0 <= inner < outer:
        raise ValueError("Invalid receiver radii")
    stops = []
    for lo, hi, radius, key in geometry.stops:
        if lo >= end:
            continue
        if hi == geometry.detector_z_mm and key in ("grounded_liner", "camera_adapter"):
            hi = end
        stops.append((lo, min(hi, end), radius, key))
    return replace(geometry, detector=name, detector_z_mm=end, inner_mm=inner, outer_mm=outer,
                   pixels=CAMERA_DETECTOR_DEFINITION.pixels if name == "camera" else None,
                   stops=tuple(stops))


class _Exit:
    """Share exact canonical pencil states at the DPA exit between receiver planes."""

    def __init__(self, tracer):
        self.tracer = tracer
        self.states = {}
        self.z = next(end for _, end, _, key in tracer.geometry.stops if key == _DPA)
        self.i = int(np.argmin(abs(tracer.z-self.z)))
        if (abs(tracer.z[self.i]-self.z) > 1.e-8 or tracer.cs_index >= self.i
                or np.max(abs(tracer.coeff[2*self.i:])) > 1.e-12
                or tracer.hexes is not None and np.any(tracer.hexes[2*self.i:, 0])):
            raise ValueError("The receiver chamber requires a verified field-free drift")

    def at_dpa(self, states, energy):
        from .projector_transport import _trace, c, REST_EV

        t, i = self.tracer, self.i
        states = np.ascontiguousarray(states, dtype=float)
        key = (float(energy), states.tobytes())
        if key not in self.states:
            checkpoint = np.zeros_like(states)
            factor = np.full(len(states), c*.001/np.sqrt(energy*(energy+2.*REST_EV)))
            _, _, lost, z = _trace(states, factor, True, t.z[:i+1], t.coeff, t.dr, t.radii,
                                    t.owners, np.array([0, i]), 0, checkpoint,
                                    t.cs_index, t.excitation, t.hexes)
            if (lost == -2).any():
                raise ValueError("An angular pencil lost forward momentum before the DPA")
            self.states[key] = checkpoint, lost, z
        return self.states[key]


class _Plane:
    """Continue through each actual downstream liner and receiver at frozen excitation."""

    def __init__(self, exit_field, geometry):
        self.source, self.geometry = exit_field, geometry
        self.sample_bz_t = exit_field.tracer.sample_bz_t
        self.hexes = exit_field.tracer.hexes
        self.z = geometry.boundaries_mm
        self.radii = geometry.radii_mm(self.z)
        self.intervals = [(max(a, exit_field.z), b, r, j)
                          for j, (a, b, r, _) in enumerate(geometry.stops) if b > exit_field.z]
        if not self.intervals or geometry.detector_z_mm <= exit_field.z:
            raise ValueError("Receiver does not follow the projection chamber aperture")

    def trace(self, states, energy, *, canonical, keep):
        from .projector_transport import ProjectionPaths

        if not canonical or keep:
            raise ValueError("Expected canonical transfer pencils")
        p, lost, end_z = self.source.at_dpa(states, energy)
        lost, end_z = lost.copy(), end_z.copy()
        u = p[:, 2:]
        w2 = 1.-(u*u).sum(axis=1)
        if np.any(w2 <= 0.):
            raise ValueError("No forward drift for this receiver pencil")
        slopes = u/np.sqrt(w2[:, None])

        def position(z):
            return p[:, :2]+(z-self.source.z)*slopes

        for start, stop, radius, owner in self.intervals:
            for face in (start, stop):
                clipped = (lost == -1) & ((position(face)**2).sum(axis=1) >= radius**2)
                lost[clipped], end_z[clipped] = owner, face
        end = self.geometry.detector_z_mm
        xy = position(end)
        end_z[lost == -1] = end
        xy[lost != -1] = np.nan
        hit = (lost == -1) & self.geometry.active(*xy.T)
        return ProjectionPaths(np.array([end]), np.empty((0, 1, 2)), xy, lost, hit, end_z)


def capture_all(tracer, receipt, profile):
    """Trace the common angular pencils only once, using exact terminal drifts."""
    from .column_receiver import capture

    try:
        source = _Exit(tracer)
        primary = _Plane(source, tracer.geometry)
    except (ValueError, ArithmeticError) as exc:
        receipt["alternate_receiver_error"] = str(exc)
        return capture(tracer, receipt)
    arrays = capture(primary, receipt)
    try:
        arrays.update(capture_others(tracer, receipt, profile, source=source))
    except (ValueError, ArithmeticError) as exc:
        receipt["alternate_receiver_error"] = str(exc)
    return arrays


def capture_others(tracer, receipt, profile, *, source=None):
    """Record alternate surfaces through the same field without running a lens solver."""
    from temsim.module_manifest import read_document
    from .column_receiver import capture

    parts = {p["key"]: p for p in read_document(input_file(profile, "recording_manifest"))["parts"]}
    if source is None:
        source = _Exit(tracer)
    arrays, errors = {}, {}
    for name in RECEIVERS:
        if name == tracer.geometry.detector:
            continue
        try:
            geometry = _receiver_geometry(tracer.geometry, name, parts)
            instrument = _Plane(source, geometry)
            alternate = dict(receipt, geometry=geometry.summary(), reference_plane=tracer.geometry.detector)
            arrays.update({name+"_"+key: value for key, value in capture(instrument, alternate).items()})
        except (ValueError, ArithmeticError) as exc:
            errors[name] = str(exc)
    if errors:
        receipt["readout_errors"] = errors
    return arrays


def select(folder, receipt, profile, receiver, primary):
    """Choose a physical readout from the verified projection archive."""
    from .ronchi_camera import Camera

    if receiver is None or receiver == receipt["geometry"]["detector"]:
        return primary
    if receiver not in RECEIVERS:
        raise ValueError("Unknown receiver")
    from temsim.module_manifest import read_document
    from .projector_geometry import ProjectorGeometry

    parts = {p["key"]: p for p in read_document(input_file(profile, "recording_manifest"))["parts"]}
    original = receipt["geometry"]
    fixed = ProjectorGeometry(
        original["sample_z_mm"], original["detector"], original["detector_z_mm"], original["inner_mm"],
        original["outer_mm"], original["pixels"], tuple(
            (s["start_mm"], s["end_mm"], s["radius_mm"], s["key"]) for s in original["stops"]),
        tuple(original["planes_mm"].items()))
    expected = _receiver_geometry(fixed, receiver, parts).summary()
    key = receiver+"_receiver_"
    with np.load(folder/"paths.npz", allow_pickle=False) as a:
        if key+"meta" not in a:
            raise ValueError(receipt.get("readout_errors", {}).get(
                receiver, "Recalibrate once to record the independent readout planes."))
        meta = json.loads(str(a[key+"meta"]))
        g = meta["geometry"]
        if (meta.get("reference_plane") != receipt["geometry"]["detector"]
                or any(meta[k] != receipt[k] for k in ("field", "calibration", "validation",
                                                        "incident_sha256", "incident_landings_sha256"))
                or any(g.get(k) != value for k, value in expected.items()
                       if receiver == "camera" or k not in ("pixels", "pitch_um"))
                or float(a[key+"bz"]) != primary.bz_t):
            raise ValueError("Readout geometry or optical settings changed")
        return Camera(meta, float(a[key+"bz"]), a[key+"energies"], a[key+"samples"])
