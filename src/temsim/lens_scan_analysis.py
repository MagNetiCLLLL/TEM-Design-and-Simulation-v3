"""Finite-pupil diagnostics of tip-emitted FEM test rays at a fixed specimen plane."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from temsim.optics.aberration_basis import CARTESIAN_NAMES, POWERS, polynomial_basis


def make_ray_plan(emission, angle_deg=1., mode="focus", energy_delta_ev=0.):
    """Use identical launch conditions for each current, with independent holdout rays."""
    if mode not in ("focus", "aberration", "aberrations"):
        raise ValueError("Choose focus or aberrations for the ray plan")
    source = {key: float(value) for key, value in emission.items()}
    source.setdefault("polar_deg", 0.)
    source.setdefault("azimuth_deg", 0.)
    energy = source["energy_ev"]
    if (not all(np.isfinite(list(source.values()))) or not np.isfinite(angle_deg)
            or not 0 < angle_deg < 90 or not 0 <= source["polar_deg"] < 90
            or not np.isfinite(energy_delta_ev) or not 0 <= energy_delta_ev < energy):
        raise ValueError("Use finite outward launch directions, a positive ring angle and positive energies")
    polar, az = np.deg2rad([source["polar_deg"], source["azimuth_deg"]])
    axis = np.array([np.sin(polar)*np.cos(az), np.sin(polar)*np.sin(az), np.cos(polar)])
    tx = np.array([1., 0., 0.]) - axis[0]*axis
    tx /= np.linalg.norm(tx)
    ty = np.cross(axis, tx)
    # Rotated holdout azimuths and an unseen radius independently probe interpolation.
    rings = [(1., 4, 0.)] if mode == "focus" else [
        (.30, 8, 0.), (.65, 8, 11.25), (1., 8, 0.), (.8, 8, 22.5)]
    levels = [("nominal", energy)]
    if energy_delta_ev > 0:
        levels += [("low", energy-energy_delta_ev), ("high", energy+energy_delta_ev)]
    plan = []
    for group, kinetic in levels:
        base = dict(source, energy_ev=kinetic)
        plan.append(dict(id=f"{group}:center", role="center", energy_group=group, emission=base))
        for ring, (fraction, count, offset) in enumerate(rings):
            delta = np.deg2rad(angle_deg*fraction)
            for j in range(count):
                bearing = np.deg2rad(offset + j*360/count)
                direction = np.cos(delta)*axis + np.sin(delta)*(np.cos(bearing)*tx + np.sin(bearing)*ty)
                if direction[2] <= 0:
                    raise ValueError("The angular fan crosses the cathode tangent plane; reduce the ring or central angle")
                p = np.rad2deg(np.arctan2(np.linalg.norm(direction[:2]), direction[2]))
                a = np.rad2deg(np.arctan2(direction[1], direction[0])) % 360
                role = "holdout" if ring == 3 else "train"
                if fraction == 1. and j % (count//4) == 0:
                    role = "focus"
                plan.append(dict(id=f"{group}:r{ring}:a{j}", role=role, energy_group=group,
                                 emission=dict(base, polar_deg=float(p), azimuth_deg=float(a))))
    return plan


def _minimum_width(z, offsets):
    """Exact constrained minimum of the RMS along the piecewise-linear sampled paths."""
    step = np.diff(offsets, axis=0)
    norm2 = np.sum(step*step, axis=(1, 2))
    dot = np.sum(step*offsets[:-1], axis=(1, 2))
    fraction = np.clip(np.divide(-dot, norm2, out=np.zeros_like(dot), where=norm2 > 0), 0., 1.)
    candidates = offsets[:-1] + fraction[:, None, None]*step
    variance = np.mean(np.sum(candidates*candidates, axis=2), axis=1)
    i = int(np.argmin(variance))
    best = float(z[i] + fraction[i]*(z[i+1] - z[i]))
    tol = 32*np.finfo(float).eps*max(1., abs(z[-1]))
    location = "upstream limit" if best <= z[0]+tol else "specimen" if best >= z[-1]-tol else "interior"
    return best, float(np.sqrt(variance[i])*1000), location


def _focus(rays, window):
    focus = dict(status="unavailable", reason="", sample_z_mm=None, sample_rms_um=None, waist_z_mm=None,
                 waist_rms_um=None, waist_location=None, curve_z_mm=[], curve_rms_um=[], principal_waists=[])
    fan = [(path, meta) for item, path, meta in rays if item["role"] in ("center", "focus")]
    if fan and "specimen_z_mm" in fan[0][1]:
        focus["sample_z_mm"] = float(fan[0][1]["specimen_z_mm"])
    focus["upstream_window_mm"] = float(window)
    if len(fan) != 5 or any(info["outcome"] != "reached_specimen" for _, info in fan):
        focus["reason"] = "The centre and both diametric pairs must reach the specimen."
        return focus
    surface = float(fan[0][0][-1, 2])
    lo = surface-window
    tails = []
    for path, _ in fan:
        # Earlier gun trajectories can turn around. Only the final forward segment enters this fit.
        below = np.flatnonzero(path[:, 2] < lo)
        tail = path[below[-1]:] if below.size else path
        if (not np.isclose(tail[-1, 2], surface, rtol=0, atol=1e-9) or tail[0, 2] > lo
                or len(tail) < 2 or np.any(np.diff(tail[:, 2]) <= 0)):
            focus["reason"] = "The five rays do not cover the same forward focus window."
            return focus
        tails.append(tail)
    z = np.unique(np.concatenate(([lo, surface], *[p[:, 2] for p in tails])))
    z = z[(z >= lo) & (z <= surface)]
    xy = np.stack([np.column_stack([np.interp(z, p[:, 2], p[:, axis]) for axis in (0, 1)])
                   for p in tails], axis=1)
    offsets = xy - xy.mean(axis=1, keepdims=True)
    widths = np.sqrt(np.mean(np.sum(offsets**2, axis=2), axis=1))*1000
    best, rms, boundary = _minimum_width(z, offsets)
    # The nominal quartet is ordered at 0, 90, 180 and 270 degrees in the local launch tangent plane.
    paired = .5*(xy[-1, [1, 2]]-xy[-1, [3, 4]])
    midpoints = .5*(xy[-1, [1, 2]]+xy[-1, [3, 4]])-xy[-1, 0]
    focus["sample_half_separation_xy_um"] = (paired*1000).tolist()
    focus["sample_pair_midpoint_offsets_xy_um"] = (midpoints*1000).tolist()
    # Keep detector axes fixed throughout the search, including across crossings of the two widths.
    _, singular, axes = np.linalg.svd(offsets[-1], full_matrices=False)
    if singular[0] > 0 and singular[0]-singular[1] > 1e-6*singular[0]:
        for direction in axes:
            wz, w, which = _minimum_width(z, (offsets @ direction)[..., None])
            focus["principal_waists"].append(dict(direction_deg=float(np.rad2deg(np.arctan2(*direction[::-1]))%180),
                                                  z_mm=wz, rms_um=w, location=which))
    # Retain the actual minimum even when thinning long integration grids for the chart.
    ii = np.unique(np.linspace(0, len(z)-1, min(401, len(z)), dtype=int))
    chart_z = np.unique(np.r_[z[ii], best])
    chart_rms = np.interp(chart_z, z, widths)
    chart_rms[chart_z == best] = rms
    focus.update(status="ok", sample_z_mm=surface, sample_rms_um=float(widths[-1]), waist_z_mm=best,
                 waist_rms_um=rms, waist_location=boundary, curve_z_mm=chart_z.tolist(), curve_rms_um=chart_rms.tolist())
    return focus


_COUNT = CARTESIAN_NAMES.index("C5")  # Include all Cartesian terms through third-order transverse errors.
_CS = CARTESIAN_NAMES.index("C3")


def _design(pupil, scale):
    normalized = pupil/scale
    gradient = -polynomial_basis(normalized, gradient=True)[:, :, :_COUNT]
    # Preserve the non-gradient linear image rotation as a nuisance term, separately from twofold astigmatism.
    skew = np.column_stack((-normalized[:, 1], normalized[:, 0]))
    return np.concatenate((gradient, skew[:, :, None]), axis=2).reshape(-1, _COUNT+1)


def _projected_direction(meta):
    slopes = np.asarray(meta["specimen_slope_xy"], dtype=float)
    if slopes.shape != (2,) or not np.isfinite(slopes).all():
        raise ValueError("Missing outgoing direction at the specimen")
    return slopes / np.sqrt(1. + slopes @ slopes)


def _empty_fit(status, reason):
    return dict(status=status, reason=reason, cs_mm=None, defocus_mm=None, a1_mm=None, a1_axis_deg=None,
                holdout_rms_um=None, condition=None, pupil_mrad=None)


@dataclass
class _PupilFit:
    energy_ev: float
    chief: np.ndarray
    hull_planes: np.ndarray
    radius: float
    solution: np.ndarray
    inverse: np.ndarray
    error_mm: float

    def inscribed_radius(self, origin):
        return float(np.min(-(self.hull_planes[:, :2] @ (origin-self.chief) + self.hull_planes[:, 2])))

    def defocus_at(self, origin, step):
        # Evaluate all energy fits at the same physical lab directions. The
        # centred four-point stencil differentiates this cubic ray map exactly.
        derivatives = []
        for axis in range(2):
            offset = np.eye(2)[axis]*step
            directions = origin-self.chief + np.array([-2*offset, -offset, offset, 2*offset])
            samples = _design(directions, self.radius)[axis::2]
            derivatives.append((samples[0]-8*samples[1]+8*samples[2]-samples[3])/(12*step))
        row = -.5*(derivatives[0]+derivatives[1])
        return float(row @ self.solution), float(self.error_mm*np.linalg.norm(row @ self.inverse))


def _aberrations(rays):
    if not any(item["role"] == "holdout" for item, _, _ in rays):
        return _empty_fit("not requested", "Select a multi-ring aberration scan."), None
    if any(meta["outcome"] != "reached_specimen" for _, _, meta in rays):
        return _empty_fit("unavailable", "A planned pupil ray was intercepted; reduce the emission angle."), None
    center = next((row for row in rays if row[0]["role"] == "center"), None)
    if center is None:
        return _empty_fit("unavailable", "The reference electron is missing."), None
    directions, xy, hold = [], [], []
    try:
        chief = _projected_direction(center[2])
        for item, path, meta in rays:
            if item["role"] == "center":
                continue
            directions.append(_projected_direction(meta)-chief)
            xy.append(path[-1, :2]-center[1][-1, :2])
            hold.append(item["role"] == "holdout")
    except (KeyError, ValueError):
        return _empty_fit("unavailable", "The specimen-plane mechanical angles are unavailable."), None
    u, xy, hold = np.asarray(directions), np.asarray(xy), np.array(hold)
    train = u[~hold]
    scale = float(np.max(np.linalg.norm(train, axis=1)))
    if scale < 1e-12:
        return _empty_fit("unavailable", "The measured angular pupil is too small for a fit."), None
    try:
        hull = ConvexHull(train)
    except QhullError:
        return _empty_fit("unavailable", "The test rays do not span a two-dimensional angular pupil."), None
    # The halfspaces have unit normals in measured direction-cosine coordinates.
    common_radius = float(np.min(-hull.equations[:, 2]))
    inside = u[hold] @ hull.equations[:, :2].T + hull.equations[:, 2]
    if common_radius <= 0 or np.any(inside > scale*1e-8):
        return _empty_fit("unavailable", "The chief ray and independent validation angles must lie inside the fitted pupil."), None
    design, test = _design(train, scale), _design(u[hold], scale)
    response, validation = xy[~hold].ravel(), xy[hold].ravel()
    solution, _, rank, singular = np.linalg.lstsq(design, response, rcond=1e-10)
    if rank != design.shape[1] or singular[0]/singular[-1] > 1e7:
        return _empty_fit("unavailable", "The measured pupil cannot separate the requested aberration terms."), None
    coeff = solution[:_COUNT]/scale**(POWERS[:_COUNT]-1)
    pred = test @ solution
    err = float(np.sqrt(np.mean((pred-validation)**2)))
    # Compare held-out positions with an independently refitted model that omits spherical aberration.
    keep = np.arange(design.shape[1]) != _CS
    reduced = np.linalg.lstsq(design[:, keep], response, rcond=1e-10)[0]
    reduced_pred = test[:, keep] @ reduced
    reduced_error = float(np.sqrt(np.mean((reduced_pred-validation)**2)))
    signal = float(np.sqrt(np.mean((pred-reduced_pred)**2)))
    floor = np.finfo(float).eps*max(float(np.abs(response).max()), 1.)*32
    resolved = signal > max(floor, err) and reduced_error > err
    report = _empty_fit("ok" if resolved else "unavailable",
                        "" if resolved else "The independent rays do not resolve the spherical term above the fit residual.")
    inverse = np.linalg.pinv(design)
    a1 = float(np.hypot(*coeff[1:3]))
    a1_floor = max(floor, err)*np.linalg.norm(inverse[1:3])/scale
    axis = float(np.rad2deg(np.arctan2(coeff[2], coeff[1]))/2)
    train_xy = train+chief
    chief_z = np.sqrt(max(0., 1.-chief @ chief))
    train_z = np.sqrt(np.maximum(0., 1.-np.sum(train_xy*train_xy, axis=1)))
    chord = np.linalg.norm(np.column_stack((train, train_z-chief_z)), axis=1)
    semiangle = 2.*np.arcsin(min(1., float(chord.max())/2.))
    report.update(cs_mm=float(coeff[_CS]) if resolved else None, defocus_mm=float(coeff[0]),
                  a1_mm=a1, a1_axis_deg=axis if a1 > a1_floor else None,
                  holdout_rms_um=err*1000, condition=float(singular[0]/singular[-1]), pupil_mrad=semiangle*1000,
                  pupil_coordinate_radius=scale,
                  training_rays=int(np.sum(~hold)), validation_rays=int(np.sum(hold)),
                  common_disk_mrad=common_radius*1000, rotation_mm=float(solution[-1]/scale),
                  spherical_signal_um=signal*1000, without_spherical_rms_um=reduced_error*1000,
                  reference="Tip point source; specimen surface; transverse mechanical direction cosines relative to chief ray.")
    fit = _PupilFit(float(center[2]["final_energy_ev"]), chief, hull.equations, scale, solution,
                    inverse, max(floor, err))
    return report, fit


def _chromatic(groups):
    result = dict(status="not requested", reason="An energy bracket was not requested.", cc_mm=None)
    if "low" not in groups or "high" not in groups:
        return result
    fits = [groups[g] for g in ("low", "nominal", "high")]
    result.update(status="unavailable", reason="All three energies need a two-dimensional calibrated pupil and independent validation.")
    if any(fit is None for fit in fits):
        return result
    origin = fits[1].chief
    radius = min(fit.inscribed_radius(origin) for fit in fits)
    if radius <= 1e-12:
        result["reason"] = "The three measured pupils do not enclose the nominal chief direction."
        return result
    energies = np.asarray([fit.energy_ev for fit in fits])
    defocus, errors = np.asarray([fit.defocus_at(origin, radius/4) for fit in fits]).T
    delta = np.diff(energies)/energies[1]
    if energies[0] <= 0 or min(delta) <= 0:
        result["reason"] = "The terminal energies do not bracket the reference."
        return result
    slopes = np.diff(defocus)/delta
    slope_error = (errors[:-1]+errors[1:])/delta
    result.update(reference_energy_ev=float(energies[1]), energy_steps_ev=np.diff(energies).tolist(),
                  common_pupil_mrad=float(radius*1000), one_sided_cc_mm=slopes.tolist(),
                  common_chief_direction_cosines=origin.tolist(), common_defocus_mm=defocus.tolist())
    if np.any(np.abs(slopes) <= slope_error) or np.sign(slopes[0]) != np.sign(slopes[1]):
        result["reason"] = "The change of defocus with energy is unresolved by the held-out rays."
    elif abs(slopes[0]-slopes[1]) > .2*max(abs(slopes)) + sum(slope_error):
        result["reason"] = "The two energy differences give inconsistent chromatic slopes. Reduce the energy increment."
    else:
        result.update(status="ok", cc_mm=float((slopes[0]*delta[1]+slopes[1]*delta[0])/sum(delta)),
                      reason="Effective full-column change of geometric defocus per relative final energy, at fixed hardware.")
    return result


def analyse_working_point(plan, traces, *, focus_window_mm=10.):
    """Measure only common transmitted probes; preserve every planned loss in the report."""
    if not np.isfinite(focus_window_mm) or focus_window_mm <= 0 or not plan:
        raise ValueError("Provide a positive focus window and a nonempty emission plan")
    rows = []
    for item, (path, meta) in zip(plan, traces, strict=True):
        path = np.asarray(path)
        if path.ndim != 2 or path.shape[1] != 3 or not len(path) or not np.isfinite(path).all():
            raise ValueError("Expected finite XYZ positions in millimetres")
        if "emission" in meta and meta["emission"] != item["emission"]:
            raise ValueError("The traced launch and planned emission differ")
        rows.append((item, path, meta))
    groups = {group:[row for row in rows if row[0]["energy_group"] == group]
              for group in dict.fromkeys(row[0]["energy_group"] for row in rows)}
    nominal = groups["nominal"]
    loss = Counter(meta["component"] for _, _, meta in rows if meta["outcome"] != "reached_specimen")
    fits = {name:_aberrations(rays) for name, rays in groups.items()}
    return dict(emitted=len(rows), reached=len(rows)-sum(loss.values()), loss_counts=dict(loss),
                focus=_focus(nominal, focus_window_mm), aberrations=fits["nominal"][0],
                chromatic=_chromatic({group:fit[1] for group, fit in fits.items()}))
