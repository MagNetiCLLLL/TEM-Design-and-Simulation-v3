"""One-sided field measurements for an active, visible FEM transport job.

All samples are in vacuum, at fixed transverse positions in the tip frame.
Use the worker's prepared field tables and the same interpolation routines as
the two integrators. This module never launches or replays a particle.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c

from temsim.fem.profiles import gun_inputs, load_profile
from temsim.fem.transport_geometry import gun_transport_geometry
from temsim.physics.bore_interpolation import identify_column, inner_coefficients
from temsim.physics.fei_tip_transport import REST_EV, bfield, field_at
from temsim.physics.hard_edge_lens import decay_length_mm
from temsim.physics.joint_fem_column import axis_slopes, column_inputs, polar_field


_PROBES_UM = ((0., 0.), (50., 0.), (-50., 0.), (0., 50.), (0., -50.))


def _sites(edge, start, stop, residual, smoothing, inset):
    # Coincident packs and multipoles share a measurement of the total field.
    sites = {(start, "handoff", "boundary"): ["gun_exit"]}
    for window in edge["windows"]:
        a, b = window["gap_from_tip_mm"]
        length = decay_length_mm(window["bore_radius_mm"], residual)
        for side, mm, sign in (("entry", a-length, 1.), ("exit", b+length, -1.)):
            offsets = [("boundary", 0.)]
            if inset:
                offsets += [("ramp_mid", inset/2), ("ramp_inner", inset)]
            elif smoothing:
                offsets += [("ramp_mid", -smoothing/2), ("ramp_outer", -smoothing)]
            for location, offset in offsets:
                z = (mm + sign*offset)*1.e-3
                if start < z < stop:
                    sites.setdefault((z, side, location), []).append(window["source"])
    return sorted(sites.items())


def _column_values(z, table, ef):
    """Query column_inputs on a sparse observation grid with no particle rows."""
    nodes = np.empty(len(z)*2 - 1)
    nodes[::2], nodes[1::2] = z, .5*(z[:-1]+z[1:])
    r, ez, voltage = ef[:3]
    j = np.searchsorted(ez, nodes, side="right") - 1
    if np.any(j < 0) or np.any(j >= len(ez)-1):
        raise ValueError("A field inspection point is outside the electric table.")
    dz = ez[j+1] - ez[j]
    mesh = dict(z=z, electric_r=r, electric_v=voltage, electric_index=j,
                electric_dz=dz, electric_fraction=(nodes-ez[j])/dz,
                reference_factor=c/(2*np.sqrt(300000.*(300000.+2*REST_EV))))
    _, _, field, scales, ep, r2, _, polar = column_inputs(mesh, table, np.empty((0, 6)))
    if not polar:
        raise ValueError("A joint field inspection needs a polar column table.")
    inner = inner_coefficients(field)
    slopes = axis_slopes(field) if not len(inner) else np.empty((0, 2, 3))
    out = np.empty((len(z), len(_PROBES_UM), 6))
    for i, (x_um, y_um) in enumerate(_PROBES_UM):
        x, y = x_um*1.e-6, y_um*1.e-6
        s = x*x + y*y
        ring = np.searchsorted(r2, s, side="right") - 1
        if ring < 0 or ring >= len(r2)-1 or np.sqrt(s) > scales[-1]:
            raise ValueError("Transverse probe outside the active bore field.")
        # Same potential derivative in r², including the sign of E, as derivative().
        _, dv, ez0, dez = ep[::2, ring].T
        out[:, i, 3:] = np.column_stack((-2*x*dv, -2*y*dv, ez0 + (s-r2[ring])*dez))
        for k in range(len(z)):
            out[k, i, :3] = polar_field(x, y, np.sqrt(s), 2*k, field, scales, slopes, inner)
    return out


def _gun_values(z, ef, bf):
    out = np.empty((len(z), len(_PROBES_UM), 6))
    for i, (x_um, y_um) in enumerate(_PROBES_UM):
        x, y = x_um*1.e-6, y_um*1.e-6
        for k, zz in enumerate(z):
            out[k, i, :3] = bfield(x, y, zz, bf)
            out[k, i, 3:] = field_at(x, y, zz, ef)[1:]
    return out


def _limits(values, h):
    """Extrapolate from h, 2h, 3h, 4h on one side, never across a break."""
    a, b, c1, d = values
    b, c1, d = b-a, c1-a, d-a
    return a - 6*b + 4*c1 - d, (57*b - 42*c1 + 11*d)/(6*h)


def _edge_peak(pieces):
    """Measure finite-width gradients separately from the limit mismatch.

    At fixed x,y the interpolant is at most cubic in z on each magnetic cell.
    RoundFlux adds a spline and a spline derivative. The near-axis expansion
    and transverse blending are linear in field samples. Recover the polynomial
    on each clipped cell from four equally spaced values. Never join a gun
    cell to a column cell in this derivative.
    """
    positions, gradients = [], []
    max_spacing = 0.
    for points, vectors in pieces:
        span = points[:, -1] - points[:, 0]
        # Newton forward differences with abscissa measured in thirds of a cell.
        d1 = np.diff(vectors, axis=1)
        d2 = np.diff(d1, axis=1)
        d3 = np.diff(d2, axis=1)
        t = np.linspace(0., 3., 17)[None, :, None, None]
        grad = (d1[:, :1] + (t-.5)*d2[:, :1] + (.5*t*t - t + 1./3.)*d3)
        grad *= 3./span[:, None, None, None]
        gradients.append(grad)
        positions.append(np.linspace(points[:, 0], points[:, -1], 17, axis=1))
        max_spacing = max(max_spacing, float(span.max()/16))
    grad = np.concatenate(gradients)
    pos = np.concatenate(positions)
    norm = np.linalg.norm(grad, axis=-1)
    result = []
    for k in range(len(_PROBES_UM)):
        j, p = np.unravel_index(norm[:, :, k].argmax(), pos.shape)
        peak = float(norm[j, p, k])
        result.append(dict(B_peak_T_per_m=peak, B_peak_z_mm=float(pos[j, p])*1e3,
                           B_peak_dz_T_per_m=grad[j, p, k].tolist(),
                           B_peak_error_T_per_m=peak-float(norm[:, ::2, k].max()),
                           B_peak_spacing_um=max_spacing*1e6))
    return result


def _measurement(left, right, h):
    """Use the finer stencil and report sensitivity to doubling its distance."""
    fine = (_limits(left[:4], -h), _limits(right[:4], h))
    coarse = (_limits(left[[1, 3, 4, 5]], -2*h), _limits(right[[1, 3, 4, 5]], 2*h))
    result = {}
    for field, unit, comp, order in (("B", "T", slice(0, 3), 0),
                                     ("E", "V_per_m", slice(3, 6), 0),
                                     ("dB", "T_per_m", slice(0, 3), 1),
                                     ("dE", "V_per_m2", slice(3, 6), 1)):
        l, r = (side[order][comp] for side in fine)
        cl, cr = (side[order][comp] for side in coarse)
        result[field+"_left_"+unit] = l.tolist()
        result[field+"_right_"+unit] = r.tolist()
        result[field+"_jump_"+unit] = float(np.linalg.norm(r-l))
        result[field+"_jump_error_"+unit] = float(np.linalg.norm(cl-l) + np.linalg.norm(cr-r))
    return result


def _plan(sites, gun_z, col_z, electric_z, start, stop, guards):
    knots = np.unique(np.r_[gun_z[gun_z <= start], col_z[col_z >= start], electric_z, start, stop])
    plans = []
    for (z, side, location), sources in sites:
        lo = max(z-.001, gun_z[0], electric_z[0], start if side != "handoff" else -np.inf)
        hi = min(z+.001, col_z[-1], stop, electric_z[-1])
        for a, b in guards:
            if b <= z:
                lo = max(lo, b+1.e-12)
            elif a >= z:
                hi = min(hi, a-1.e-12)
            else:
                raise ValueError("A requested field interface intersects a solid at the probe radius.")
        # Keep both the h and 2h one-sided stencils in the nearest open cells.
        distances = abs(knots-z)
        h = .1*min(.000125, float(distances[distances > 1.e-12].min()), z-lo, hi-z)
        if h < 1.e-12:
            raise ValueError("Insufficient vacuum extent for a two-sided field diagnostic.")
        delta = h*np.array([1., 2., 3., 4., 6., 8.])
        pieces = []
        intervals = [(False, col_z, z if side == "handoff" else lo, hi)]
        if side == "handoff":
            intervals.insert(0, (True, gun_z, lo, z))
        for gun, grid, a, b in intervals:
            edges = np.r_[a, grid[(grid > a+1.e-12) & (grid < b-1.e-12)], b]
            pieces.append((gun, np.linspace(edges[:-1], edges[1:], 4, axis=1)))
        info = dict(interface=side, location=location, sources=sources, z_mm=float(z*1e3),
                    h_um=float(h*1e6), band_mm=[float(lo*1e3), float(hi*1e3)])
        plans.append((info, h, z-delta, z+delta, pieces))
    return plans


def field_interfaces(base, point, residual_fraction=None, smoothing_mm=None, inset_mm=0.):
    """Return JSON-safe field and axial derivative records for one live worker."""
    case = point["case"]
    receipt = load_profile(base / f"{case}-bore.json")
    edge = receipt["hard_edge_lens"]
    residual = float(edge["residual_fraction"] if residual_fraction is None else residual_fraction)
    smoothing = float(edge["edge_smoothing_mm"] if smoothing_mm is None else smoothing_mm)
    if min(smoothing, inset_mm) < 0 or not np.isfinite(smoothing+inset_mm):
        raise ValueError("Invalid field transition width.")
    request = load_profile(base / "electrostatic.json")["request"]
    geometry = gun_transport_geometry(request)
    start = float(geometry["gun_exit_m"])
    stop = float(point["specimen_upper_surface_z_mm"])*.001
    guards = [(s["start_m"], s["stop_m"]) for s in geometry["gun_stops"] + request["rings"]
              + request["grounded_liner"] if s["inner_m"] <= .00005]
    sites = _sites(edge, start, stop, residual, smoothing, inset_mm)
    with np.load(base / "electrostatic.npz", allow_pickle=False) as el, \
            np.load(base / f"{case}-gun.npz", allow_pickle=False) as gun, \
            np.load(base / f"{case}-column.npz", allow_pickle=False) as col:
        if (str(el["sha"]) != point["electrode_request_sha256"] or
                any(str(tab["field_sha"]) != point["solution_sha256"] for tab in (gun, col))):
            raise ValueError("The interface fields and active transport identities differ.")
        ef, bf, _ = gun_inputs(geometry, el, gun)
        table = identify_column(col, receipt["column_table_sha256"])
        plans = _plan(sites, gun["z_m"], table["z_m"], ef[1], start, stop, guards)
        queries = {True: [], False: []}
        for info, _, left, right, pieces in plans:
            queries[info["interface"] == "handoff"].append(left)
            queries[False].append(right)
            for upstream, points in pieces:
                queries[upstream].append(points.ravel())
        grids = {key: np.unique(np.concatenate(items)) for key, items in queries.items()}
        values = {True: _gun_values(grids[True], ef, bf), False: _column_values(grids[False], table, ef)}
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite field probe.")

    def at(upstream, z):
        return values[upstream][np.searchsorted(grids[upstream], z)]

    rows = []
    for info, h, left, right, pieces in plans:
        l, r = at(info["interface"] == "handoff", left), at(False, right)
        peaks = _edge_peak([(p, at(up, p)[..., :3]) for up, p in pieces])
        for i, (x, y) in enumerate(_PROBES_UM):
            rows.append(dict(**info, x_um=x, y_um=y, **peaks[i], **_measurement(l[:, i], r[:, i], h)))
    summary = dict(interfaces=sum(info["location"] == "boundary" for info, *_ in plans),
                   probes=len(_PROBES_UM), rows=len(rows), peak_B=max(rows, key=lambda r: r["B_peak_T_per_m"]))
    for name, key in (("B", "T"), ("E", "V_per_m"), ("dB", "T_per_m"), ("dE", "V_per_m2")):
        summary["max_"+name+"_jump"] = max(rows, key=lambda r: r[name+"_jump_"+key])
    return dict(schema="temsim-field-interfaces-v1", summary=summary, rows=rows,
                residual_fraction=residual, edge_smoothing_mm=smoothing, inset_mm=inset_mm,
                notes="SI Cartesian vectors at fixed x,y. Jump is the norm of two one-sided cubic limits. "
                      "Jump error is sensitivity to doubling stencil spacing. Peaks sample the total axial "
                      "gradient norm in band_mm. Peak error compares 16 and 8 subdivisions per cell. "
                      "Neither estimate bounds discretization or physical modeling errors.")
