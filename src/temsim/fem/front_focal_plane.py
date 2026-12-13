"""Objective front focus and the independent incident RMS waist, both from the tip.

For a point at z_f the incident radius at a field-free reference z0 is
(z0-z_f)*slope. The Larmor slope at the specimen is therefore zero for
z_f = z0 + D/C, with C and D from the lower row of the objective transfer.
The specimen may be immersed. The local kinetic rotation about the axis
does not enter this radial collimation condition.

The second measurement uses the same IDs and currents as the specimen
statistics. In the field-free gap after Mini, dx/dz and dy/dz are constant
kinetic momentum ratios. Fit them independently for each particle using
the recorded drift positions. Continue those straight lines without the
objective and minimise the current-weighted centroid-relative mean r².
Neither the specimen slopes nor a count of crossovers enters this estimate.
"""

from hashlib import file_digest

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.profiles import input_file, load_profile
from temsim.physics.condenser_response import _transport
from temsim.physics.fem_source_sampling import larmor_factor


def _unresolved(reason):
    return dict(status="UNRESOLVED", z_mm=None, waist_z_mm=None, reason=str(reason))


def specimen_field_T(column, specimen_m):
    """Signed on-axis Bz at the specimen using the transport spline, without extrapolation."""
    if column is None or "polar_field_T" not in column or "z_m" not in column:
        return None
    z = np.asarray(column["z_m"], float)
    field = column["polar_field_T"]
    if (z.ndim != 1 or len(z) < 2 or not z[0] <= specimen_m <= z[-1]
            or field.ndim != 4 or field.shape[0] != len(z) or field.shape[-1] != 3
            or not field.shape[1] or not field.shape[2]):
        raise ValueError("Invalid polar field table or specimen plane outside the sampled field")
    if "radii_m" in column:
        radii = column["radii_m"]
        if radii.shape != (field.shape[1],) or radii[0] != 0:
            raise ValueError("The polar field table must include the optical axis")
    return float(CubicSpline(z, field[:, 0, 0, 2], extrapolate=False)(specimen_m))


def _focus(z_m, bz_t, reference_m, specimen_m, energy_eV):
    """Integrate the same cubic axial field used by the polar transport."""
    if (not np.isfinite(energy_eV) or energy_eV <= 0 or
            not z_m[0] <= reference_m < specimen_m <= z_m[-1]):
        raise ValueError("Invalid objective interval or reference energy")
    factor = larmor_factor(energy_eV)
    spline = CubicSpline(z_m, bz_t, extrapolate=False)
    grid = np.r_[reference_m, z_m[(z_m > reference_m) & (z_m < specimen_m)], specimen_m]

    def propagate(n):
        nodes = np.r_[np.linspace(grid[:-1], grid[1:], n, endpoint=False).T.ravel(), grid[-1]]
        k = factor * spline((nodes[1:] + nodes[:-1]) * .5)
        return _transport(nodes, k)[-1, 1]

    coarse = propagate(8)
    fine = propagate(16)
    cc, d = (4*fine - coarse) / 3
    if (not np.isfinite([cc, d]).all() or abs(cc) <= abs(fine[0] - coarse[0])
            or abs(cc)*(specimen_m-reference_m) <= 64*np.finfo(float).eps or not fine[0]):
        raise ValueError("The objective has no resolved finite front focus")
    return dict(z_mm=float(1000*(reference_m + d/cc)),
                integration_change_mm=float(1000*abs(d/cc - fine[1]/fine[0])),
                larmor_C_per_m=float(cc), larmor_D=float(d))


def _incident_waist(z_m, paths_m, weights):
    if (len(z_m) < 3 or weights.ndim != 1 or len(weights) < 3
            or paths_m.shape != (len(weights), len(z_m), 2)
            or paths_m.dtype.kind != "f" or not np.isfinite(paths_m).all()
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("Need at least three weighted arrivals and three common incident drift planes")
    w = weights / weights.sum()
    points = paths_m.astype(float, copy=False)
    z0 = z_m.mean()
    dz = z_m - z0
    xy = points.mean(axis=1)
    centered = points - xy[:, None, :]
    slopes = np.einsum("ijk,j->ik", centered, dz) / (dz @ dz)
    residual = np.max(abs(centered - slopes[:, None, :]*dz[None, :, None]))
    # Reject curved or quantisation-limited tracks before extrapolating them.
    resolution = np.finfo(paths_m.dtype).eps * np.max(abs(points))
    if residual > 16*resolution:
        raise ValueError("Pre-objective tracks are inconsistent with field-free drift")
    xy = xy - w @ xy
    slopes -= w @ slopes
    slope2 = w @ np.sum(slopes**2, axis=1)
    uncertainty = (resolution + residual) * np.sum(abs(dz)) / (dz @ dz)
    if not np.isfinite(slope2) or slope2 <= uncertainty**2:
        raise ValueError("Insufficient incident angular variation to locate the RMS waist")
    offset = -(w @ np.sum(xy*slopes, axis=1)) / slope2
    waist = z0 + offset
    rms = np.sqrt(w @ np.sum((xy + offset*slopes)**2, axis=1))
    return dict(waist_z_mm=float(waist*1000), waist_rms_radius_nm=float(rms*1e9),
                extrapolated=not z_m[0] <= waist <= z_m[-1], particles=len(w),
                effective_rays=float(1/(w @ w)), drift_planes=len(z_m),
                drift_fit_max_residual_nm=float(residual*1e9),
                drift_interval_mm=[float(z_m[0]*1000), float(z_m[-1]*1000)])


def _gap(receipt, z, sample):
    """Use disjoint solved winding supports, including the radial edge terms."""
    rows = receipt["hard_edge_lens"]["contributions"]
    starts, stops = [], []
    for key, row in rows.items():
        if "column" not in row:
            continue
        a, b = row["column"]["start"], row["column"]["stop"]
        if not 0 <= a < b <= len(z):
            raise ValueError("Invalid magnetic support")
        if key.split("/")[0] == "objective_lens":
            starts.append(a)
        elif z[a] <= sample:
            stops.append(b)
    if not starts or not stops or min(starts) - max(stops) < 3 or z[min(starts)] >= sample:
        raise ValueError("No isolated pre-objective drift in the solved column")
    return max(stops), min(starts)


def incident_observations(receipt, knots, z):
    """Select the same pre-objective drift planes on the tracking grid for every replay."""
    knots, z = np.asarray(knots), np.asarray(z)
    if any(axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
           or np.any(axis[1:] <= axis[:-1]) for axis in (knots, z)):
        raise ValueError("Expected increasing magnetic knots and column tracking coordinates")
    lo, hi = _gap(receipt, knots, z[-1])
    planes = np.searchsorted(z, np.linspace(knots[lo], knots[hi-1], 21))
    return np.unique(np.r_[0, planes, len(z)-1])


def measure_front_focal_plane(z_m, xy_m, weights, *, column, receipt, electric, energy_eV, original=None):
    """Use the actual polar table and the complete specimen cohort. Inputs are SI except eV."""
    z = np.asarray(column["z_m"], float)
    history = np.asarray(z_m, float)
    rays = np.asarray(xy_m)
    current = np.asarray(weights, float)
    if (any(a.ndim != 1 or len(a) < 3 or not np.isfinite(a).all() or np.any(np.diff(a) <= 0)
            for a in (z, history)) or rays.shape != (current.size, len(history), 2)):
        raise ValueError("Invalid axial sampling or missing ray history")
    sample = history[-1]
    lo, hi = _gap(receipt, z, sample)
    field = column["polar_field_T"]
    radii = column["radii_m"]
    if (field.ndim != 4 or field.shape[:2] != (len(z), len(radii)) or field.shape[-1] != 3
            or radii[0] != 0 or not np.isfinite(radii).all() or np.any(np.diff(radii) <= 0)
            or np.any(field[lo:hi]) or not np.isfinite(field[hi:]).all()):
        raise ValueError("Incomplete polar table or nonzero magnetic field in the incident drift")
    if original is not None and (not np.array_equal(z, original["z_m"])
            or not np.array_equal(radii, original["radii_m"])
            or not np.array_equal(field[lo:], original["polar_field_T"][lo:])):
        raise ValueError("The custom transport changed the objective or its incident drift field")
    # Stay well inside the zero support, away from the spline fringes.
    left, right = np.linspace(z[lo], z[hi-1], 5)[[1, 3]]
    take = (history >= left) & (history <= right)
    ez, er, voltage = electric["z"], electric["r"], electric["voltage"]
    if any(axis.ndim != 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0) for axis in (ez, er)):
        raise ValueError("Invalid electrostatic grid")
    a = np.searchsorted(ez, left) - 1
    b = np.searchsorted(ez, sample, side="right")
    nr = np.searchsorted(er, radii[-1]) + 1
    if (a < 0 or b >= len(ez) or nr > len(er) or voltage.shape != (len(er), len(ez))
            or not np.allclose(voltage[:nr, a:b+1], energy_eV, rtol=0, atol=1e-8)):
        raise ValueError("A constant-potential objective and incident drift are required")
    if (not np.allclose(field[hi:, 0, :, :2], 0., atol=1.e-12)
            or not np.allclose(field[hi:, :, :, 2], field[hi:, :, :1, 2], rtol=1.e-10, atol=1.e-12)):
        raise ValueError("The objective must have a round axial field")
    waist = _incident_waist(history[take], rays[:, take], current)
    focus = _focus(z, field[:, 0, 0, 2], history[take].mean(), sample, energy_eV)
    return dict(status="MEASURED", **focus, **waist, nominal_energy_eV=float(energy_eV),
                specimen_z_mm=float(sample*1000), field_sha256=str(column["field_sha"]),
                method="Paraxial Larmor transfer to the specimen at nominal energy. The incident RMS waist "
                       "is the free continuation of the landed rays fitted before the objective. An extrapolated "
                       "waist is not an observed minimum inside the lens.")


def native_front_focal_plane(base, name, trace, weights):
    """Analyse a native trace only with its own checksum-verified field tables."""
    try:
        receipt = load_profile(base / (name + "-bore.json"))
        electrode = load_profile(base / "electrostatic.json")
        magnetic = base / (name + "-column.npz")
        potential = base / "electrostatic.npz"
        for path, expected in ((magnetic, receipt["column_table_sha256"]), (potential, electrode["file_sha256"])):
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Field table checksum mismatch")
        with np.load(magnetic) as column, np.load(potential) as electric:
            if (not str(column["field_sha"]) == str(trace["field_sha"]) == receipt["solution_sha256"]
                    or not str(electric["sha"]) == str(trace["electric_sha"]) == electrode["request_sha256"]):
                raise ValueError("The trajectory and field tables do not match")
            live = trace["loss"] == -1
            history = trace["z"]
            if "incident_indices" in trace:
                # Only copy the common drift sample, even when the stored
                # trajectory contains thousands of additional display planes.
                idx = np.asarray(trace["incident_indices"])
                if (idx.ndim != 1 or idx.dtype.kind not in "iu" or len(idx) < 5
                        or idx[0] != 0 or idx[-1] != len(history)-1 or np.any(idx[1:] <= idx[:-1])):
                    raise ValueError("Invalid incident observation indices")
                history = history[idx]
                if "grid" in trace:
                    grid = trace["grid"]
                    if "integration_substeps" in trace:
                        # The audit refines integration only. Validate the
                        # refinement, then check the identical native planes.
                        substeps = np.asarray(trace["integration_substeps"])
                        if substeps.shape != () or substeps.dtype.kind not in "iu" or int(substeps) not in (1, 2):
                            raise ValueError("Invalid column integration refinement")
                        if int(substeps) == 2:
                            native = grid[::2]
                            if (len(grid) % 2 != 1 or not np.all(np.diff(grid) > 0)
                                    or not np.array_equal(grid[1::2], (native[:-1] + native[1:]) * .5)):
                                raise ValueError("Column integration grid is not a uniform bisection")
                            grid = native
                    expected = incident_observations(receipt, column["z_m"], grid)
                    if not np.array_equal(history, grid[expected]):
                        raise ValueError("Incident observations differ from the selected drift planes")
                paths = trace["xy"][np.ix_(live, idx)]
            else:
                paths = trace["xy"][live]
            return measure_front_focal_plane(history, paths, weights[trace["ids"][live]],
                                            column=column, receipt=receipt, electric=electric,
                                            energy_eV=electrode["request"]["high_tension_v"])
    except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        return _unresolved(exc)


def population_front_focal_plane(profile, column, request, z_m, xy_m, weights, *, custom=False):
    """Use the trial field itself. For a custom integrator also verify the archived objective."""
    try:
        if "polar_field_T" not in column or len(weights) < 3:
            raise ValueError("Need a polar field and at least three specimen arrivals")
        receipt = load_profile(input_file(profile, "table_receipt"))
        with np.load(input_file(profile, "electric_fem")) as electric:
            if str(electric["sha"]) != profile["electrode_request_sha256"]:
                raise ValueError("Mismatched electrostatic solution")
            kwargs = dict(column=column, receipt=receipt, electric=electric, energy_eV=request["high_tension_v"])
            if custom:
                with np.load(input_file(profile, "column_table")) as original:
                    return measure_front_focal_plane(z_m, xy_m, weights, original=original, **kwargs)
            return measure_front_focal_plane(z_m, xy_m, weights, **kwargs)
    except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        return _unresolved(exc)


def archived_front_focal_plane(profile):
    """Older display paths qualify only when they include every verified landing ID."""
    from temsim.fem.lens_scan_fields import load_bore_table
    from temsim.fem.profiles import validate_active_fem_profile
    from temsim.fem.ray_paths import load_fem_ray_paths

    try:
        validate_active_fem_profile(profile)
        rays = load_fem_ray_paths(profile)
        landed = rays.groups == 3
        result = load_profile(input_file(profile, "result"))
        with np.load(input_file(profile, "specimen_data")) as data:
            if (np.count_nonzero(landed) != result["sample"]
                    or not np.array_equal(rays.source_ids[landed], data["source_ids"])
                    or not np.isclose(data["specimen_z_mm"], rays.z_mm[-1], atol=1.e-7, rtol=0)
                    or not np.allclose(rays.xy_mm[landed, -1]*1.e3, data["xy_um"], rtol=5.e-7, atol=1.e-12)
                    or not np.isclose(data["current_nA"].sum(), result["sample_nA"], rtol=1e-10, atol=0)):
                raise ValueError("The archived paths do not cover the full specimen current")
            weights = data["current_nA"]
        return population_front_focal_plane(
            profile, load_bore_table(profile, "column"), load_profile(input_file(profile, "electrodes"))["request"],
            rays.z_mm*.001, rays.xy_mm[landed]*.001, weights)
    except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        return _unresolved(exc)
