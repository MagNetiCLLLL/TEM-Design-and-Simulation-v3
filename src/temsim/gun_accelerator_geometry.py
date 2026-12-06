"""Installed coaxial accelerator material and electrode boundaries in module-local mm."""
from dataclasses import dataclass, replace
import math

FLOATING_SLEEVE = "outer_divider_floating_sleeve_v1"
SEGMENTED_SLEEVE = "outer_divider_segmented_sleeve_v1"
SLEEVE_PROFILES = frozenset({FLOATING_SLEEVE, SEGMENTED_SLEEVE})
SLEEVE_ROLES = frozenset({"floating_tube", "divider_tube"})


@dataclass(frozen=True)
class GunAnnulus:
    region: str
    role: str
    start_mm: float
    stop_mm: float
    inner_radius_mm: float
    outer_radius_mm: float
    material_key: str
    divider_fraction: float | None = None
    relative_permittivity: float | None = None
    potential_rise_v: float | None = None

    def shifted(self, delta_mm):
        return replace(self, start_mm=self.start_mm + delta_mm, stop_mm=self.stop_mm + delta_mm)


def accelerator_outer_annuli(part):
    """Return the full new stack, or an empty tuple for a saved legacy layout.

    The outside electrodes replace the former inner plates. Each axial gap
    has vacuum through the bore, the inner sleeve and peripheral ceramic.

    ``outer_divider_floating_sleeve_v1`` keeps one continuous, isolated sleeve.
    ``outer_divider_segmented_sleeve_v1`` cuts the sleeve at the midpoints
    between neighbouring rings, leaving ``sleeve_segment_gap_mm`` of vacuum at
    each cut. Each segment is wired to its own ring's divider potential, so the
    acceleration is spread over all stages instead of concentrating in two gaps.
    """
    profile = part.get("accelerator_guard_geometry")
    if profile is None:
        return ()
    if profile not in SLEEVE_PROFILES:
        raise ValueError(f"Unknown accelerator guard geometry {profile!r}")
    def length(key):
        value = float(part[key])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite accelerator dimension: {key}")
        return value

    from temsim.part_materials import material_for_region
    assignment = material_for_region(part, "magnetic_sleeve")
    if not assignment or assignment["magnetic_response"] == "vacuum":
        raise ValueError("The floating accelerator sleeve requires an assigned solid material")
    start, stop = length("local_start_z_mm"), length("local_end_z_mm")
    inner, outer = length("bore_diameter_mm") / 2, length("outer_diameter_mm") / 2
    sleeve_outer = length("sleeve_outer_radius_mm")
    ring_inner = length("outer_ring_inner_radius_mm")
    ceramic_inner = length("insulator_inner_radius_mm")
    dielectric = length("insulator_relative_permittivity")
    if not (0 < inner < sleeve_outer < ring_inner <= ceramic_inner < outer and dielectric >= 1):
        raise ValueError("Check the radial clearance of the accelerator sleeve, rings and insulators")
    centers = tuple(float(z) for z in part["stage_centers_z_mm"])
    if len(centers) < 2 or any(not math.isfinite(z) for z in centers):
        raise ValueError("At least two finite accelerator ring positions are required")
    half = length("electrode_thickness_mm") / 2
    if half <= 0 or any(b - a <= 2 * half for a, b in zip(centers, centers[1:])):
        raise ValueError("Accelerator rings need a positive thickness and a clear insulating gap")
    potential = length("exit_anode_potential_kv") * 1000
    if part.get("voltage_start_reference") != "exit_anode" or not 0 <= potential < length("default_high_tension_kv") * 1000:
        raise ValueError("Connect the seven-ring divider to its separate entrance anode")
    sleeve_start, sleeve_stop = length("sleeve_start_local_z_mm"), length("sleeve_stop_local_z_mm")
    if profile == FLOATING_SLEEVE:
        annuli = [GunAnnulus("magnetic_sleeve", "floating_tube", sleeve_start, sleeve_stop,
                             inner, sleeve_outer, assignment["material_key"])]
    else:
        gap = length("sleeve_segment_gap_mm")
        cuts = [(a + b) / 2 for a, b in zip(centers, centers[1:])]
        if gap <= 0 or not sleeve_start < cuts[0] - gap / 2 or not cuts[-1] + gap / 2 < sleeve_stop:
            raise ValueError("Each sleeve segment needs a positive length and a positive insulating gap")
        edges = [sleeve_start] + [x for c in cuts for x in (c - gap / 2, c + gap / 2)] + [sleeve_stop]
        annuli = [GunAnnulus(f"magnetic_sleeve_{i + 1}", "divider_tube", edges[2 * i], edges[2 * i + 1],
                             inner, sleeve_outer, assignment["material_key"],
                             divider_fraction=i / (len(centers) - 1))
                  for i in range(len(centers))]
    annuli += [
        GunAnnulus("exit_anode", "exit_anode", length("exit_anode_start_local_z_mm"),
                   length("exit_anode_stop_local_z_mm"), length("exit_anode_inner_radius_mm"),
                   length("exit_anode_outer_radius_mm"), "electrode", potential_rise_v=potential),
    ]
    for index, z in enumerate(centers):
        if index:
            annuli.append(GunAnnulus(f"insulator_{index + 1}", "dielectric",
                                     centers[index-1] + half, z - half, ceramic_inner, outer,
                                     "alumina_nominal", relative_permittivity=dielectric))
        annuli.append(GunAnnulus(f"outer_ring_{index + 1}", "voltage_ring", z - half, z + half,
                                 ring_inner, outer, "electrode", divider_fraction=index / (len(centers) - 1)))
    for i, a in enumerate(annuli):
        if not (start <= a.start_mm < a.stop_mm <= stop and 0 < a.inner_radius_mm < a.outer_radius_mm <= outer):
            raise ValueError(f"Accelerator region {a.region} does not fit its envelope")
        for b in annuli[:i]:
            radial_contact = min(a.outer_radius_mm, b.outer_radius_mm) - max(a.inner_radius_mm, b.inner_radius_mm)
            axial_contact = min(a.stop_mm, b.stop_mm) - max(a.start_mm, b.start_mm)
            if radial_contact > 0 and axial_contact > 0:
                raise ValueError(f"Accelerator regions overlap: {a.region} and {b.region}")
            if (radial_contact >= 0 and axial_contact >= 0 and SLEEVE_ROLES & {a.role, b.role}
                    and "dielectric" not in (a.role, b.role)):
                raise ValueError("Each sleeve part must be insulated from the other electrodes")
    return tuple(annuli)
