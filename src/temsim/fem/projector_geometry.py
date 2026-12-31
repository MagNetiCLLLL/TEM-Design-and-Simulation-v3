"""Centred post-specimen hardware for the verified straight FEM column.

Lengths are in mm from the emitter tip. The electrode request preserves the
entire grounded liner inventory, including the section beyond the electric
solve. The DPA and selectable plates impose additional physical apertures.
"""

from dataclasses import dataclass
import math

import numpy as np

from temsim.fem.profiles import input_file, load_profile, validate_active_fem_profile, validate_gun_handoff
from temsim.module_manifest import read_document
from temsim.physics.hard_edge_lens import installed_column_parts


_LENSES = {"DL": "diffraction_lens", "IL": "intermediate_lens",
           "P1": "projector_lens_1", "P2": "projector_lens_2"}
_DPA = "projection_chamber_dpa_aperture"
_RECEIVERS = ("haadf", "flu_screen", "df", "bf", "camera")
_SHAPES = {"haadf": "annulus", "df": "annulus", "bf": "disk", "flu_screen": "disk", "camera": "square"}
_TOL_MM = 1.e-9


@dataclass(frozen=True)
class ProjectorGeometry:
    """One receiver in the beam. Other upstream recording planes are retracted."""

    sample_z_mm: float
    detector: str
    detector_z_mm: float
    inner_mm: float
    outer_mm: float  # Radius for HAADF or fluorescent screen, half-width for the camera.
    pixels: int | None
    stops: tuple[tuple[float, float, float, str], ...]
    _planes: tuple[tuple[str, float], ...]

    @property
    def planes_mm(self):
        return dict(self._planes)

    @property
    def lens_z_mm(self):
        planes = self.planes_mm
        return {label: planes[key] for label, key in _LENSES.items()}

    @property
    def boundaries_mm(self):
        return np.unique([z for start, stop, _, _ in self.stops for z in (start, stop)])

    def radii_mm(self, z_mm):
        """Return the tightest opening on each step. Require all entrance and exit faces."""
        z = np.asarray(z_mm, dtype=float)
        if (z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all() or np.any(np.diff(z) <= 0)
                or abs(z[0]-self.sample_z_mm) > _TOL_MM or abs(z[-1]-self.detector_z_mm) > _TOL_MM):
            raise ValueError("Expected increasing axial positions from the specimen to the selected detector")
        faces = self.boundaries_mm
        indices = np.searchsorted(z, faces - _TOL_MM)
        if np.any(indices >= len(z)) or np.any(abs(z[indices]-faces) > _TOL_MM):
            raise ValueError("The projector grid must include both faces of every bore and aperture")
        radius = np.full(len(z)-1, np.inf)
        for start, end, r, _ in self.stops:
            i, j = indices[np.searchsorted(faces, [start, end])]
            radius[i:j] = np.minimum(radius[i:j], r)
        if not np.isfinite(radius).all():
            raise ValueError("Missing post-specimen bore coverage")
        return radius

    def active(self, x_mm, y_mm):
        """Test centred front-surface hits after transmission through all stops."""
        x, y = np.asarray(x_mm, dtype=float), np.asarray(y_mm, dtype=float)
        if self.detector == "camera":
            return (np.abs(x) <= self.outer_mm) & (np.abs(y) <= self.outer_mm)
        r = np.hypot(x, y)
        return (r >= self.inner_mm) & (r <= self.outer_mm)

    def summary(self):
        return dict(detector=self.detector, detector_z_mm=self.detector_z_mm, sample_z_mm=self.sample_z_mm,
                    active_shape=_SHAPES[self.detector],
                    inner_mm=self.inner_mm, outer_mm=self.outer_mm, pixels=self.pixels,
                    pitch_um=2000*self.outer_mm/self.pixels if self.pixels else None,
                    retracted_upstream=[k for k in _RECEIVERS if self.planes_mm[k] < self.detector_z_mm],
                    lens_z_mm=self.lens_z_mm, planes_mm=self.planes_mm,
                    stops=[dict(start_mm=a, end_mm=b, radius_mm=r, key=k) for a, b, r, k in self.stops])


def _liner(rows, sample, detector):
    """Reduce adjacent equal-radius shells, preserving physical bore changes."""
    stops = []
    end = sample
    for row in sorted(rows, key=lambda item: item["start_m"]):
        lo, hi, r = (round(1000.*row[k], 10) for k in ("start_m", "stop_m", "inner_m"))
        if hi <= sample or lo >= detector:
            continue
        lo, hi = max(lo, sample), min(hi, detector)
        if (not all(math.isfinite(x) for x in (lo, hi, r))
                or abs(lo-end) > _TOL_MM or not hi > lo or r <= 0):
            raise ValueError("Discontinuous or invalid grounded projector liner")
        if stops and stops[-1][2] == r:
            lo = stops.pop()[0]
        stops.append((lo, hi, r, "grounded_liner"))
        end = hi
    if abs(end-detector) > _TOL_MM:
        raise ValueError("Grounded liner does not reach the selected detector")
    return stops


def projector_geometry(profile, detector="camera", *, objective_um=None, selected_area_um=None,
                       _live_basis=None):
    """Read the selected checkpoint. Optional values are clear diameters in µm.

    Both optional plates default to retracted. The projection chamber DPA is
    always inserted. This diagnostic uses centred detectors and an ideal hit
    response before any point-spread, readout or detector efficiency model.
    """
    if detector not in _SHAPES:
        raise ValueError("Choose camera, flu_screen, haadf, df or bf for the straight projector")
    receipt = validate_active_fem_profile(profile)
    origin = validate_gun_handoff(profile)
    column, recording = (read_document(input_file(profile, name))
                         for name in ("column_manifest", "recording_manifest"))
    electrodes = load_profile(input_file(profile, "electrodes"))
    if (electrodes["request_sha256"] != profile["electrode_request_sha256"]
            or column["ports"]["exit"]["interface"] != recording["ports"]["entrance"]["interface"]
            or column["module"]["image_corrector"] or recording["module"]["energy_filter"]):
        raise ValueError("The projector requires matching straight-column manifests and electrodes")
    installed = installed_column_parts(column, recording)
    if _live_basis is not None:
        # Share only inside this single solve. The field recipe uses gun
        # exit coordinates, before the column's local offset is subtracted.
        _live_basis["geometry_inputs"] = receipt, origin, installed
    origin -= float(column["ports"]["entrance"]["local_z_mm"])
    parts = {p["key"]: p for p in installed}
    keys = ("sample", "objective_lens", "objective_aperture", "descan_deflector",
            "image_diffraction_deflector", "objective_stigmator", "selected_area_aperture",
            "diffraction_stigmator", *_LENSES.values(), _DPA, *_RECEIVERS)
    planes = {k: round(origin + float(parts[k].get("optical_reference_local_z_mm",
                                                   parts[k]["local_center_z_mm"])), 10) for k in keys}
    sample = float(profile["specimen_upper_surface_z_mm"])
    surface = parts["sample"]
    target = parts[detector]
    end = planes[detector]
    if (not origin+surface["local_start_z_mm"] <= sample <= origin+surface["local_end_z_mm"]
            or not np.isfinite(list(planes.values())).all()
            or not np.all(np.diff([sample, *(planes[k] for k in _LENSES.values()), planes[_DPA], end]) > 0)
            or target["signal_collection_surface"] != "upstream_top_surface"
            or abs(origin+target["local_start_z_mm"]-end) > _TOL_MM):
        raise ValueError("Inconsistent specimen, lens or recording plane coordinates")
    inner, outer = float(target["inner_diameter_mm"])/2., float(target["outer_width_mm"])/2.
    shape = _SHAPES[detector]
    if (target["mechanical_footprint_shape"] != shape or not 0 <= inner < outer < math.inf
            or (shape == "annulus") != (inner > 0)):
        raise ValueError("Invalid detector shape or active area")
    pixels = None
    if detector == "camera":
        from temsim.detector.camera import CAMERA_DETECTOR_DEFINITION
        pixels = CAMERA_DETECTOR_DEFINITION.pixels

    stops = _liner(electrodes["request"]["grounded_liner"], sample, end)
    for key, diameter in (("objective_aperture", objective_um), ("selected_area_aperture", selected_area_um),
                          (_DPA, 1000.*parts[_DPA]["mechanical_bore_diameter_mm"])):
        if diameter is None:
            continue
        part = parts[key]
        if (isinstance(diameter, bool) or not isinstance(diameter, (float, int))
                or not math.isfinite(diameter) or not 0 < diameter <= 2000*part["maximum_radius_mm"]):
            raise ValueError(f"Invalid {key} diameter in µm")
        half = .5*part["plate_thickness_mm"]
        lo, hi = round(planes[key]-half, 10), round(planes[key]+half, 10)
        if not sample < lo < hi < end:
            raise ValueError(f"Invalid axial extent of {key}")
        stops.append((lo, hi, diameter/2000., key))
    return ProjectorGeometry(sample, detector, end, inner, outer, pixels,
                             tuple(sorted(stops)), tuple(planes.items()))
