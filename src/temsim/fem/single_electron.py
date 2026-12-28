"""Trace classical electrons emitted independently from the Nanoprobe tip through solved material fields."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from temsim.fem.profiles import (default_fem_profile, gun_inputs, input_file, load_profile,
                              validate_active_fem_profile, validate_gun_handoff)
from temsim.fem.objective_grid import refined_z
from temsim.physics.fei_tip_transport import REST_EV, momentum_energy, transport
from temsim.physics.fem_column_geometry import column_grid, column_stops
from temsim.physics.bore_interpolation import column_samples
from temsim.physics.joint_fem_column import RoundFlux, electric_coefficients, trace_column


@dataclass(frozen=True)
class Emission:
    x_nm: float
    y_nm: float
    energy_ev: float
    polar_deg: float
    azimuth_deg: float

    def phase(self, cathode):
        values = asdict(self).values()
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Emission parameters must be finite numbers")
        if self.energy_ev <= 0 or not 0 <= self.polar_deg < 90:
            raise ValueError("Set a positive initial kinetic energy and an outward polar angle in [0, 90) degrees")
        radius = cathode["apex_radius_nm"]
        radial = math.hypot(self.x_nm, self.y_nm)
        if radial > cathode["emission_support_radius_nm"]:
            raise ValueError(f"The emission point must lie within the {cathode['emission_support_radius_nm']:.6g} nm emitting radius")
        height = math.sqrt(radius**2 - radial**2)
        position = np.array([self.x_nm, self.y_nm, -radial**2 / (radius + height)]) * 1e-9
        normal = np.array([self.x_nm, self.y_nm, height]) / radius
        tangent = np.array([1., 0., 0.]) - normal[0] * normal
        tangent /= np.linalg.norm(tangent)
        polar, azimuth = np.radians([self.polar_deg, self.azimuth_deg % 360.])
        direction = (np.cos(polar) * normal + np.sin(polar) *
                     (np.cos(azimuth) * tangent + np.sin(azimuth) * np.cross(normal, tangent)))
        ratio = self.energy_ev / REST_EV
        return np.r_[position, np.sqrt(ratio * (ratio + 2.)) * direction]


def _potential(voltage, r2, ez, positions):
    """Evaluate the column's bilinear potential at each (x, y, z)."""
    x, y, z = positions.T
    s = x*x + y*y
    i = np.clip(np.searchsorted(r2, s, side="right") - 1, 0, len(r2) - 2)
    j = np.clip(np.searchsorted(ez, z, side="right") - 1, 0, len(ez) - 2)
    f = (z - ez[j]) / (ez[j+1] - ez[j])
    v0 = voltage[i, j] * (1-f) + voltage[i, j+1] * f
    v1 = voltage[i+1, j] * (1-f) + voltage[i+1, j+1] * f
    return v0 + (v1 - v0) * (s - r2[i]) / (r2[i+1] - r2[i])


def _column(electric, table, gun_ends, grid, stops, owners, *, stage, finished):
    """Build each field block once and advance every surviving launch through it."""
    knots, scales = table["z_m"], table["radii_m"]
    samples = column_samples(table, table["winding_only_T"]) if "objective_field" in table else column_samples(table)
    if grid[0] < knots[0] or grid[-1] > knots[-1] or not np.allclose(gun_ends[:, 2], grid[0], rtol=0, atol=1e-14):
        raise ValueError("The gun exit, column grid and magnetic field do not meet")
    # Derivatives specify exactly the same not-a-knot spline as the full bundle.
    # Computing them one radial shell at a time bounds peak working memory.
    slopes = np.empty_like(samples, dtype=np.float64)
    flux = RoundFlux(knots, scales, samples)
    for i in range(len(scales)):
        slopes[:, i] = CubicSpline(knots, samples[:, i])(knots, 1)
    ez, r = electric["z"], electric["r"]
    r = r[:np.searchsorted(r, .004) + 2]
    r2 = r*r
    voltage = electric["voltage"][:len(r)] - 300000.
    energy0 = np.array([momentum_energy(*end[3:6]) for end in gun_ends])
    state = np.column_stack((gun_ends[:, :2], gun_ends[:, 3:5] / gun_ends[:, 5, None]))
    last = gun_ends[:, :3].copy()
    phi0 = _potential(voltage, r2, ez, last)
    pieces = [[] for _ in gun_ends]
    hit = [None] * len(gun_ends)
    active = np.arange(len(gun_ends))
    for start in range(0, len(grid)-1, 256):
        z = grid[start:start+257]
        if stage is not None and start % 2048 == 0:
            stage(f"Tracking {len(active)} electrons through the column at Z = {z[0]*1000:.1f} mm")
        nodes = np.empty(2 * len(z) - 1)
        nodes[::2], nodes[1::2] = z, .5 * (z[:-1] + z[1:])
        lo = max(0, int(np.searchsorted(knots, z[0])) - 1)
        hi = min(len(knots), int(np.searchsorted(knots, z[-1])) + 2)
        field = CubicHermiteSpline(knots[lo:hi], samples[lo:hi], slopes[lo:hi])(nodes)
        flux.apply(nodes, field)
        if "objective_field" in table:
            from temsim.fem.objective_field import add_at_nodes
            add_at_nodes(table, nodes, field)
        j = np.searchsorted(ez, nodes, side="right") - 1
        if np.any(j < 0) or np.any(j >= len(ez)-1):
            raise ValueError("Particle left the solved electrostatic volume")
        dz = ez[j+1] - ez[j]
        ep = electric_coefficients(voltage, r2, j, (nodes-ez[j])/dz, dz)
        energy = energy0[active] + _potential(voltage, r2, ez, last[active]) - phi0[active]
        contact = np.full((len(active), 3), np.nan)
        # At tens of micrometres one float32 spacing can exceed the 1 pm symmetry limit.
        end, losses, xy = trace_column(state[active], energy, z, stops[start:start+len(z)-1],
                                       np.arange(len(z)), field, scales, np.ascontiguousarray(ep),
                                       r2, -c, True, contact, precise_paths=True)
        if np.any(losses < -1):
            raise ValueError("The electron left the validated column field before a physical contact")
        for i, ray in enumerate(active):
            loss = losses[i]
            count = len(z) if loss < 0 else loss + 1
            # The preceding block or the gun already recorded its last node.
            path = np.column_stack((xy[i, 1:count], z[1:count]))
            pieces[ray].append(path)
            if loss < 0:
                state[ray] = end[i]
                last[ray] = (end[i, 0], end[i, 1], z[-1])
                path[-1] = last[ray]
            else:
                if not np.isfinite(contact[i]).all():
                    raise ValueError("The physical contact lies outside the magnetic field support")
                last[ray] = contact[i]
                pieces[ray].append(contact[i:i+1])
                hit[ray] = str(owners[start+loss])
        active = active[losses == -1]
        completed = int(np.count_nonzero(losses >= 0))
        if completed:
            finished(completed)
        if not len(active):
            break
    if len(active):
        finished(len(active))
    energies = energy0 + _potential(voltage, r2, ez, last) - phi0
    return [(np.vstack(pieces[i]), hit[i], energies[i], state[i, 2:].tolist() if hit[i] is None else None)
            for i in range(len(gun_ends))]


def trace_electrons(emissions, *, profile=None, field=None, progress=None, stage=None,
                    diagnostic=None, illumination=None):
    """Trace the requested independent launches using one solved field and common column grid.

    Returned (xyz in mm, metadata) pairs retain input order. Specimen slopes are the
    mechanical dx/dz, dy/dz state at the specimen upper surface, in the laboratory frame.
    A lens-current field may rescale the independently solved winding contributions.
    progress(completed, total) counts physical endpoints. stage(message) reports
    transport within the gun and column while launches are still in flight.
    """
    from temsim.fem.lens_scan_fields import load_bore_table, retune_table
    from temsim.gun_module_length import installed_gun_exit_mm

    emissions = list(emissions)
    if not emissions:
        raise ValueError("Provide at least one electron launch")
    completed_count = 0

    def finished(count):
        nonlocal completed_count
        completed_count += count
        if progress is not None:
            progress(completed_count, len(emissions))

    point = load_profile(default_fem_profile()) if profile is None else profile
    validate_active_fem_profile(point)
    gun_exit_m = validate_gun_handoff(point, editor_exit_mm=installed_gun_exit_mm()) * .001
    request = load_profile(input_file(point, "electrodes"))["request"]
    cathode = request["cathode_geometry"]
    phases = [emission.phase(cathode) for emission in emissions]
    # FEI time transport's absorbing cathode has this physical surface.
    if cathode["apex_radius_nm"] != 100. or cathode["cone_half_angle_deg"] != 5.:
        raise ValueError("The gun transport and solved cathode surfaces differ")
    source_profile = load_profile(input_file(point, "source_profile"))
    electric_sha = point["electrode_request_sha256"]
    if source_profile["electric_request_sha256"] != electric_sha:
        raise ValueError("The gun stops and electrostatic FEM request differ")
    field_meta = {"working_point": point["case"], "specimen_z_mm": point["specimen_upper_surface_z_mm"]}

    def load_table(kind):
        if illumination is not None:
            if field is not None or diagnostic not in (None, "rotated"):
                raise ValueError("Incompatible illumination and field controls")
            from temsim.fem.symmetry import rotate_table
            trial, diameter = illumination
            field_meta["foil_diameter_um"] = diameter
            original = trial if kind == "column" else load_bore_table(point, kind)
            table = dict(original, field_sha=trial["field_sha"])
            if diagnostic:
                field_meta["symmetry_control"] = diagnostic
                return rotate_table(table)
            return table
        if diagnostic is not None:
            if field is not None:
                raise ValueError("Select either a winding scan or a symmetry diagnostic")
            from temsim.fem.symmetry import diagnostic_table
            field_meta["symmetry_control"] = diagnostic
            return diagnostic_table(point, kind, diagnostic)
        return load_bore_table(point, kind) if field is None else retune_table(point, field, kind)

    gun = load_table("gun")
    field_sha = str(gun["field_sha"])
    if field is not None:
        field_meta.update(lens=field["lens"], current_A=field["current_a"])
    paths, owners, energies, sample_slopes = [], [], [], [None] * len(emissions)
    entering, gun_ends = [], []
    with np.load(input_file(point, "electric_fem"), allow_pickle=False) as electric:
        if str(electric["sha"]) != electric_sha:
            raise ValueError("The electrostatic field and selected gun differ")
        ef, bf, metal = gun_inputs(source_profile, electric, gun)
        if illumination is not None and "c1_diameter_um" in illumination[0]:
            from temsim.fem.large_angle import c1_insert
            c1, = (r for r in request["rings"] if r["key"] == "C1_aperture")
            diameter = illumination[0]["c1_diameter_um"]
            metal, _ = c1_insert(metal, c1, diameter)
            field_meta["c1_diameter_um"] = diameter
        gun_steps = np.empty((100001, 3))
        for index, phase in enumerate(phases):
            if stage is not None and (index % 8 == 0 or index == len(phases)-1):
                stage(f"Tracing gun emission {index+1}/{len(phases)}")
            gun_steps.fill(np.nan)
            ev, ends, _ = transport(phase[None, :], ef, bf, metal, np.empty(0), 0, .5,
                                    gun_exit_m=gun_exit_m, step_positions=gun_steps)
            event, end = int(ev[0]), ends[0]
            if event < -2 or not np.isfinite(end[:7]).all():
                raise ValueError(f"Gun transport failed for launch {index+1} (event {event})")
            paths.append(gun_steps[np.isfinite(gun_steps[:, 2])])
            energies.append(momentum_energy(*end[3:6]))
            if event == -1:
                if end[5] <= 0:
                    raise ValueError("The gun exit is not a forward column entry")
                entering.append(index)
                gun_ends.append(end)
                owners.append(None)
            else:
                owners.append("emitter_tip" if event == -2 else source_profile["gun_stops"][event]["key"])
                finished(1)
        if entering:
            del gun, ef, bf, gun_steps
            table = load_table("column")
            if str(table["field_sha"]) != field_sha:
                raise ValueError("The gun and column force tables come from different FEM solutions")
            with np.load(input_file(point, "original_source"), allow_pickle=False) as tracker:
                grid = column_grid(tracker["z"], gun_exit_m, magnetic_z_m=table["z_m"])
            grid = refined_z(grid, table.get("objective_field"))
            if not np.isclose(grid[-1] * 1000, point["specimen_upper_surface_z_mm"], atol=1e-7, rtol=0):
                raise ValueError("The column endpoint and specimen upper surface differ")
            stops, keys, ids = column_stops(grid, request)
            if illumination is not None:
                from temsim.fem.illumination import restrict_aperture
                foil, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
                restrict_aperture(dict(z=grid, radius=stops), foil, illumination[1])
            completed = _column(electric, table, np.array(gun_ends), grid, stops, keys[ids], stage=stage, finished=finished)
            for index, (rest, owner, energy, sample_slope) in zip(entering, completed, strict=True):
                paths[index] = np.vstack((paths[index], rest))
                owners[index], energies[index], sample_slopes[index] = owner, energy, sample_slope
    results = []
    for emission, positions, owner, energy, slope in zip(emissions, paths, owners, energies, sample_slopes, strict=True):
        if not np.isfinite(energy) or not np.isfinite(positions).all():
            raise ValueError("Nonfinite single-electron result")
        meta = dict(field_meta, emission=asdict(emission),
                    outcome="reached_specimen" if owner is None else "intercepted",
                    component="specimen_upper_surface" if owner is None else owner,
                    initial_energy_ev=emission.energy_ev, final_energy_ev=float(energy),
                    field_sha256=field_sha, electrode_request_sha256=electric_sha,
                    specimen_slope_xy=slope)
        positions *= 1000.
        results.append((positions, meta))
    return results


def trace_electron(emission, *, profile=None, proposal=None):
    """Trace one launch in the reference or the selected population's reconstructed field."""
    illumination = None
    if proposal is not None:
        from temsim.fem.symmetry import trial_fields
        if profile is None:
            profile = load_profile(default_fem_profile())
        illumination = trial_fields(profile, load_profile(proposal))
    return trace_electrons([emission], profile=profile, illumination=illumination)[0]


def main():
    from numba import set_num_threads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--proposal", type=Path, help="Reuse the illumination field and aperture from proposal.json")
    args = parser.parse_args()
    try:
        emission = Emission(**json.loads(args.request.read_text(encoding="utf-8")))
        set_num_threads(1)
        profile = load_profile(args.profile) if args.profile else None
        xyz, metadata = trace_electron(emission, profile=profile, proposal=args.proposal)
        with NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(temporary, x_mm=xyz[:, 0], y_mm=xyz[:, 1], z_mm=xyz[:, 2],
                                metadata_json=json.dumps(metadata, allow_nan=False))
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Single electron: {exc}\n")


if __name__ == "__main__":
    main()
