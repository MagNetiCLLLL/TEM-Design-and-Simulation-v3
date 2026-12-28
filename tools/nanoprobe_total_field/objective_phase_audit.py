"""Audit phase integrability in the archived inverse-designed objective.

Hold the field, source, stops, focus and wave model fixed. Subdivide only
the existing RK4 steps beyond 1593 mm. An independent backward paraxial
trajectory in the same axisymmetric field tests canonical angular momentum.
This is a transport diagnostic. It never adjusts the transmitted beam.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import restrict_aperture
from temsim.fem.large_angle_wave import reconstruct
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.paths import bundled_root
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import column_inputs

if __package__:
    from .large_angle_aperture import incident
    from .relay_fit import stratified_indices
else:
    from large_angle_aperture import incident
    from relay_fit import stratified_indices


def _backward(z, inner, cell, factor):
    """Recover the spurious transverse intercept from the linearized Lorentz ODE.

    Write w = x+i y, t = w', k = charge/momentum, b = Br/r on axis.
    In an axisymmetric field, t' = i k (b w - Bz t). Canonical angular
    momentum per momentum is Im(conj(w)t) + k Bz |w|²/2. It is conserved
    if b = -Bz'/2. Start on axis at the specimen. Divide the returned
    angular momentum error by the reference slope to express it in pm.
    """
    bz = inner[:, 0, 2]
    b = inner[:, 2, 0]/(2*cell)
    if (np.max(np.abs(inner[:, 1, 1]-inner[:, 2, 0])) > 1.e-10 or
            np.max(np.abs(inner[:, [1, 2], [0, 1]])) > 1.e-10):
        raise ValueError("The objective transfer must be axisymmetric to first order")
    k = factor/np.sqrt(300000.*(300000.+2*REST_EV))
    slope = .033
    w, t = 0j, slope+0j

    def acceleration(x, v, i):
        return 1j*k*(b[i]*x-bz[i]*v)

    for j, step in enumerate(np.diff(z[::-1])):
        a = -1-2*j
        k1 = acceleration(w, t, a)
        t2 = t+.5*step*k1
        k2 = acceleration(w+.5*step*t, t2, a-1)
        t3 = t+.5*step*k2
        k3 = acceleration(w+.5*step*t2, t3, a-1)
        t4 = t+step*k3
        k4 = acceleration(w+step*t3, t4, a-2)
        w += step*(t+2*t2+2*t3+t4)/6
        t += step*(k1+2*k2+2*k3+k4)/6
    return float(1.e12*((w.conjugate()*t).imag+.5*k*bz[0]*abs(w)**2)/slope)


def _tail(mesh, split, n, ez):
    grid = mesh["z"][split:]
    z = np.empty(n*(len(grid)-1)+1)
    z[::n] = grid
    for i in range(1, n):
        z[i::n] = grid[:-1]+(i/n)*np.diff(grid)
    nodes = np.sort(np.r_[z, .5*(z[:-1]+z[1:])])
    j = np.searchsorted(ez, nodes, side="right")-1
    if j.min() < 0 or j.max() >= len(ez)-1:
        raise ValueError("The objective lies beyond the electric mesh")
    dz = ez[j+1]-ez[j]
    return dict(mesh, z=z, radius=np.repeat(mesh["radius"][split:], n), electric_index=j,
                electric_dz=dz, electric_fraction=(nodes-ez[j])/dz)


def _transport(initial, energy, z, radius, field, scales, ep, r2, factor, polar):
    if not polar or np.any(ep):
        raise ValueError("Expected magnetic-only transport over the archived polar field")
    inner = inner_coefficients(field)
    result, loss, _ = trace_batch(initial, energy, z, radius, np.array([0, len(z)-1]),
                                  field, scales, ep, r2, factor, polar, None, inner)
    if np.any(loss != -1):
        raise ValueError("A selected arrival did not reach the requested plane")
    return result, inner


def _start(mesh, table, split, exits):
    initial, energy, field, scales, ep, r2, factor, polar = column_inputs(mesh, table, exits)
    first = slice(None, 2*split+1)
    end, _ = _transport(initial, energy, mesh["z"][:split+1], mesh["radius"][:split],
                        field[first], scales, ep[first], r2, factor, polar)
    return end, energy


def measure(cache, strata=8192):
    profile = load_profile(default_fem_profile())
    data = bundled_root() / "docs/nanoprobe/data/large_angle_objective/validation"
    record = load_profile(data / "result.json")
    plan = record["illumination"]
    archive = data / "landings.npz"
    if (hashlib.sha256(archive.read_bytes()).hexdigest() != record["landings_sha256"]
            or "objective_field" not in plan or plan["field_sha256"] != record["field_sha256"]):
        raise ValueError("Expected the archived inverse-designed objective and matching landings")
    with np.load(archive, allow_pickle=False) as npz:
        rays = dict(npz)
    if not 1024 <= strata <= len(rays["end"]):
        raise ValueError("Use at least 1024 strata and at most the archived population")
    selected = stratified_indices(rays["current_uA"], strata)
    unique, repeat = np.unique(selected, return_inverse=True)
    launched = rays["ray_ids"][unique]
    mesh, _, source, _ = incident(profile, cache, plan["count"], plan["seed"], plan["c1_diameter_um"])
    exits, ids, weights, parents = source
    index = np.searchsorted(ids, launched)
    if (np.any(index >= len(ids)) or not np.array_equal(ids[index], launched)
            or not np.array_equal(weights[launched], rays["current_uA"][unique])
            or not np.array_equal(parents[launched], rays["parent_ids"][unique])):
        raise ValueError("Gun launches, weights or parents differ from archived rays")
    table, diameter = trial_fields(profile, plan)
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, diameter)
    split = int(np.searchsorted(mesh["z"], 1.593))
    start, energy = _start(mesh, table, split, exits[index])
    if not np.array_equal(energy, rays["energy_eV"][unique]):
        raise ValueError("Recomputed trajectories have changed energy")
    with np.load(input_file(profile, "electric_fem")) as src:
        ez = src["z"]
    rows = []
    for n in (1, 2, 4, 8):
        tail = _tail(mesh, split, n, ez)
        z = tail["z"]
        _, _, field, scales, ep, r2, factor, polar = column_inputs(tail, table, exits[:0])
        end, inner = _transport(start, energy, z, tail["radius"], field, scales, ep, r2, factor, polar)
        absolute_change = np.linalg.norm(end[:, :2]-rays["end"][unique, :2], axis=1)
        if n == 1 and not np.allclose(end, rays["end"][unique], atol=1.e-16, rtol=1.e-10):
            raise ValueError("Replayed original specimen states do not match the archive")
        # Equal-current strata represent only the phase and geometry sensitivity.
        # No absolute probe current or diameters are inferred from this subsample.
        sample = dict(end=end[repeat], energy_eV=energy[repeat], current_uA=np.ones(strata),
                      entrance=rays["entrance"][selected], axial_field_T=field[-1, 0, 0, 2])
        wave, _ = reconstruct(sample, energy_bins=7)
        centered = sample["end"]-np.mean(sample["end"], axis=0)
        slope = centered[:, 2:]
        focus = -np.sum(slope*centered[:, :2])/np.sum(slope*slope)
        row = dict(subdivisions=n, steps=len(z)-1, max_step_um=float(np.diff(z).max()*1.e6),
                   phase_residual_rms_pm=wave["phase_residual_rms_nm"]*1.e3,
                   backward_drift_pm=_backward(z, inner, scales[1], factor),
                   geometric_focus_offset_nm=float(1.e9*focus),
                   max_landing_change_pm=float(absolute_change.max()*1.e12),
                   warnings=wave["warnings"])
        rows.append(row)
        print(row, flush=True)
    return dict(schema="objective-phase-audit-v1", field_sha256=plan["field_sha256"],
                landings_sha256=record["landings_sha256"], launches=plan["count"], seed=plan["seed"],
                start_mm=float(1.e3*mesh["z"][split]), specimen_mm=float(1.e3*mesh["z"][-1]),
                equal_current_strata=strata, distinct_launches=len(unique), energy_bins=7,
                full_archive_phase_residual_rms_pm=record["wave_probe"]["phase_residual_rms_nm"]*1.e3,
                checks=rows, scope="Only the last RK4 steps change. The fixed-field phase-gradient "
                "residual uses matched equal-current strata and seven energy groups. Focus is a "
                "geometric diagnostic with no refocusing. Backward drift uses independent linearized "
                "300 keV transport from the axis, normalized to 33 mrad. Its sign refers to reverse "
                "integration. No new full-beam diameters are inferred from these controls.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", required=True, type=Path)
    parser.add_argument("--strata", type=int, default=8192)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    limit_worker()
    result = measure(args.gun_cache, args.strata)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
