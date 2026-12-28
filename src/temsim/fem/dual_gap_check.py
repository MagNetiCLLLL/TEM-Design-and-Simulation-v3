"""Native linear C1/C2 FEM tests with both coils and all iron in each solve.

Measure at fixed mechanical stations, without hard edges or normalization of
currents. Profiles use equal spacing, independent of pole and winding mesh cuts.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.condenser_study import study
from temsim.physics.condenser_geometry_study import Pack, mesh_axes, solve_pair_maps

BASE = "installed"
CONTROL = "without_plate"
DESIGN = "split_return"
GRIDS = ((1., 170.), (.75, 170.), (.5, 170.), (.5, 340.), (.375, 340.))


def _width(z, field):
    """FWHM of the contiguous lobe containing the largest absolute sample."""
    amplitude = abs(field)
    i = np.argmax(amplitude)
    half = amplitude[i] / 2
    left = np.flatnonzero(amplitude[:i] < half)
    right = np.flatnonzero(amplitude[i:] < half)
    if not left.size or not right.size:
        raise ValueError("Cannot bracket both sides of the main lobe")
    j, k = left[-1], i + right[0]
    return (np.interp(half, amplitude[[k, k-1]], z[[k, k-1]])
            - np.interp(half, amplitude[j:j+2], z[j:j+2]))


def measure(maps, z_mm, stations):
    """Columns of the response matrix correspond to C1 and C2 drives."""
    axial = [CubicSpline(f.z_m * 1000., f.bz_t[0] * 1000., extrapolate=False) for f in maps]
    profiles = np.array([f(z_mm) for f in axial])
    if not np.isfinite(profiles).all() or not np.all(np.linalg.norm(profiles, axis=1)):
        raise ValueError("Missing on-axis response")
    matrix = np.array([f(stations) for f in axial]).T
    peaks = np.argmax(abs(profiles), axis=1)
    norms = np.linalg.norm(profiles, axis=1)
    sv = np.linalg.svd(profiles, compute_uv=False)
    result = dict(peak_local_mm=z_mm[peaks].tolist(),
                  peak_mT_per_A=profiles[np.arange(2), peaks].tolist(),
                  fwhm_mm=[_width(z_mm, curve) for curve in profiles],
                  axial_cosine=float(profiles[0] @ profiles[1] / np.prod(norms)),
                  axial_condition=float(sv[0] / sv[-1]),
                  centre_mT_per_A=matrix.tolist(),
                  residuals=[f.relative_residual for f in maps])
    return result, profiles


def contact_check(profile, *, clearances_um=(0., 20., 50., 100.), pitch=.5):
    """Sensitivity to an uninterrupted air film at the inner edge of the return.

    Every case shares all of the thin radial mesh lines. The old pole gaps,
    two end contacts and outer yoke joints remain unchanged.
    """
    data = study(profile, meshes=())
    sections = data["sections_local_zr_mm"]
    packs = [Pack(**row) for row in data["packs_mm"]]
    stations = np.mean(data["trial_gaps_local_mm"], axis=1)
    variants = {}
    plate = np.array(sections[DESIGN]["midplate"])
    seat = plate[:, 1].min()
    for um in clearances_um:
        r = seat + .001*um
        if not seat <= r < plate[:, 1].max():
            raise ValueError("Impossible radial return clearance")
        altered = plate.copy()
        altered[plate[:, 1] == seat, 1] = r
        variants[um] = dict(sections[DESIGN], midplate=altered.tolist())
    axes = mesh_axes({**sections, **variants}, packs, pitch, 170.)
    rows = []
    for um, iron in variants.items():
        fields = solve_pair_maps(axes, iron, packs, data["relative_permeability"])
        response, _ = measure(fields, np.linspace(0., 300., 6001), stations)
        mat = np.asarray(response["centre_mT_per_A"])
        rows.append(dict(radial_clearance_um=um, centre_mT_per_A=mat.tolist(),
                         cross_fraction_per_drive=abs(mat[[1, 0], [0, 1]]/np.diag(mat)).tolist(),
                         residuals=response["residuals"]))
    return dict(schema="radial-return-clearance-v1", pitch_mm=pitch, exterior_mm=170.,
                location="Midplate to middle carrier, continuous annular air film",
                nodes_rz=list(map(len, axes)), cases=rows)


def verify(profile, *, grids=GRIDS):
    """Compare shared hardware, B without its radial return, and complete B.

    Invert the baseline 0.5 mm calibration once. Keep these currents fixed on
    the last, independently remeshed domain and solve two combined load cases.
    """
    data = study(profile, meshes=())
    sections = data["sections_local_zr_mm"]
    packs = [Pack(**row) for row in data["packs_mm"]]
    mu = data["relative_permeability"]
    gaps = np.array(data["trial_gaps_local_mm"])
    stations = gaps.mean(axis=1)
    variants = {BASE: sections[BASE],
                CONTROL: {k: v for k, v in sections[DESIGN].items() if k != "midplate"},
                DESIGN: sections[DESIGN]}
    z = np.linspace(0., 300., 6001)
    records, curves, maps = [], {}, {}
    for pitch, padding in grids:
        axes = mesh_axes(sections, packs, pitch, padding)
        dims = list(map(len, axes))
        run = dict(pitch_mm=pitch, exterior_mm=padding, nodes_rz=dims,
                   triangles=2*(dims[0]-1)*(dims[1]-1), results={})
        for name, iron in variants.items():
            fields = solve_pair_maps(axes, iron, packs, mu)
            row, lines = measure(fields, z, stations)
            if name == DESIGN:
                mat = np.array(row["centre_mT_per_A"])
                row["centre_condition"] = float(np.linalg.cond(mat))
                row["cross_fraction_per_drive"] = abs(mat[[1, 0], [0, 1]] / np.diag(mat)).tolist()
            run["results"][name] = row
            if (pitch, padding) == (.5, 170.):
                maps[name], curves[name] = fields, lines
        records.append(run)
    if not maps or tuple(grids[-1]) == (.5, 170.):
        raise ValueError("Verify the 0.5 mm / 170 mm run against a separate final mesh")
    nominal = next(row["results"][DESIGN] for row in records
                   if row["pitch_mm"] == .5 and row["exterior_mm"] == 170.)
    reference = np.array(nominal["centre_mT_per_A"])
    final = np.array(records[-1]["results"][DESIGN]["centre_mT_per_A"])
    targets = np.eye(2) * 10.
    drives = np.linalg.solve(reference, targets.T).T
    # Use two fresh right-hand sides. Do not multiply the calibration
    # matrix back into its own inverse to claim zero crosstalk.
    direct = solve_pair_maps(axes, variants[DESIGN], packs, mu, excitations=drives)
    observed = np.array([CubicSpline(f.z_m*1000., 1000.*f.bz_t[0])(stations) for f in direct])
    cross = abs(observed[[0, 1], [1, 0]])/10.
    reference_change = abs(np.diag(final)/np.diag(reference) - 1.)
    check = dict(target_mT=targets.tolist(), drives_A=drives.tolist(),
                 direct_centre_mT=observed.tolist(), residuals=[f.relative_residual for f in direct],
                 cross_fraction=cross.tolist(), primary_relative_change=reference_change.tolist(),
                 superposition_max_error_mT=float(np.max(abs(observed - drives @ final.T))))
    limits = dict(max_centre_condition=3., max_cross_fraction=.01, max_primary_relative_change=.01,
                  max_compensated_error_mT=.1, max_residual=1e-7, max_superposition_error_mT=1.e-7)
    passed = (all(r["results"][DESIGN]["centre_condition"] < limits["max_centre_condition"]
                  and max(r["results"][DESIGN]["cross_fraction_per_drive"]) < limits["max_cross_fraction"]
                  and max(r["results"][DESIGN]["residuals"]) < limits["max_residual"] for r in records)
              and max(reference_change) < limits["max_primary_relative_change"]
              and np.max(abs(observed - targets)) < limits["max_compensated_error_mT"]
              and max(check["residuals"]) < limits["max_residual"]
              and check["superposition_max_error_mT"] < limits["max_superposition_error_mT"])
    summary = dict(schema="native-c12-controls-v1", status="PASS" if passed else "FAIL",
                   model="RZ P1 A-phi, constant permeability, zero contact reluctance, no thermal feedback",
                   scope="C1/C2 subassembly in air. Unwindowed fields. No downstream optical criterion.",
                   geometry_sha256=data["geometry_sha256"], packs_mm=data["packs_mm"],
                   relative_permeability=mu, gaps_local_mm=gaps.tolist(), z_offset_from_tip_mm=data["exit_mm"],
                   stations_local_mm=stations.tolist(), matrix_rows="stations", matrix_columns="coil currents",
                   axial_sample_mm=[float(z[0]), float(z[-1]), float(z[1]-z[0])],
                   calibration_pitch_and_padding_mm=[.5, 170.], final_pitch_and_padding_mm=list(grids[-1]),
                   limits=limits, runs=records, holdout=check)
    return summary, data, z, curves, maps
