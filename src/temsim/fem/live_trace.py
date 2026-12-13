"""Inspect one physical launch from the current desktop FEM calculation.

Only the workstation's active result is accepted by the API. Coordinates in
the two worker archives are in metres and momentum is in units of m_e c.
The worker records its actual phase space at the indicated column stations.
"""
from __future__ import annotations

import math
import struct
import zipfile

import numpy as np

from temsim.physics.fei_tip_transport import REST_EV


GROUPS = ("gun", "c2", "downstream", "sample")


def nearby_tracks(rays, run_id, z_mm, ordinate_um, *, angle, radial, group="all"):
    """Locate the closest representative polylines in the displayed projection."""
    if group not in (*GROUPS, "all"):
        raise ValueError("Choose all, gun, c2, downstream or sample.")
    z = rays.z_mm
    if not z[0] <= z_mm <= z[-1]:
        raise ValueError("Requested z is outside the recorded diagram.")
    j = int(np.searchsorted(z, z_mm))
    i = j if z[j] == z_mm else j - 1
    fraction = 0. if i == j else (z_mm - z[i]) / (z[j] - z[i])
    xy = np.asarray(rays.xy_mm[:, [i, j], :], dtype=float) * 1000.
    if radial:
        v = np.hypot(xy[..., 0], xy[..., 1])
    else:
        a = math.radians(angle)
        v = xy[..., 0] * math.cos(a) + xy[..., 1] * math.sin(a)
    # Interpolate the displayed endpoints (also in R-Z). Never bridge NaN gaps.
    hits = []
    for source, category, pair in zip(rays.source_ids, rays.groups, v):
        name = GROUPS[int(category)]
        if group not in ("all", name) or not np.isfinite(pair).all():
            continue
        value = float(pair[0] + fraction * (pair[1] - pair[0]))
        hits.append(dict(source_id=int(source), class_name=name, ordinate_um=value,
                         distance_um=abs(value-ordinate_um)))
    hits.sort(key=lambda hit: (hit["distance_um"], hit["source_id"]))
    return dict(run_id=run_id, z_mm=z_mm, target_um=ordinate_um, group=group,
                projection="R-Z" if radial else f"{angle:g} deg", candidates=len(hits),
                nearest=hits[:10])


def _transverse_motion(x, y, tx, ty):
    """Resolve the actual transverse slope into radial and azimuthal parts."""
    r = math.hypot(x, y)
    if not r:
        return dict(azimuth_deg=None, dr_dz_um_mm=None, r_dphi_dz_um_mm=None,
                    dx_radial_um_mm=None, dx_rotation_um_mm=None)
    radial = 1000. * (x*tx + y*ty) / r
    tangential = 1000. * (x*ty - y*tx) / r
    return dict(azimuth_deg=math.degrees(math.atan2(y, x)),
                dr_dz_um_mm=radial, r_dphi_dz_um_mm=tangential,
                dx_radial_um_mm=radial*x/r, dx_rotation_um_mm=-tangential*y/r)


def displayed_tracks(rays, run_id, group="all", count=10):
    """Rank the GUI's representatives by cylindrical radius, independent of projection."""
    if group not in (*GROUPS, "all") or not 1 <= count <= 250:
        raise ValueError("Choose all, gun, c2, downstream or sample and a count from 1 to 250.")
    tracks = []
    for source, category, xy in zip(rays.source_ids, rays.groups, rays.xy_mm):
        name = GROUPS[int(category)]
        if group not in ("all", name):
            continue
        radius = np.hypot(xy[:, 0], xy[:, 1])
        if not np.isfinite(radius).any():
            continue
        i = int(np.nanargmax(radius))
        tracks.append(dict(source_id=int(source), class_name=name,
                           peak_r_um=float(radius[i]) * 1000, peak_z_mm=float(rays.z_mm[i])))
    tracks.sort(key=lambda item: (-item["peak_r_um"], item["source_id"]))
    return dict(run_id=run_id, group=group, displayed_count=len(tracks), tracks=tracks[:count])


def _member(archive, key):
    """Locate C-order worker data, including the local ZIP64 header."""
    member = archive.zip.getinfo(key + ".npy")
    if member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1:
        raise ValueError("Expected uncompressed numerical data from a live run.")
    # Open an independent descriptor so the NumPy ZIP reader keeps its own cursor.
    with open(archive.zip.filename, "rb") as stream:
        stream.seek(member.header_offset)
        signature, name_len, extra_len = struct.unpack("<4s22xHH", stream.read(30))
        if signature != b"PK\x03\x04":
            raise ValueError("Invalid trajectory member.")
        stream.seek(name_len + extra_len, 1)
        start = stream.tell()
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        if version not in reader:
            raise ValueError("Unsupported trajectory header.")
        shape, fortran, dtype = reader[version](stream)
        if fortran or dtype.kind not in "fiu" or not shape:
            raise ValueError("Unexpected particle array.")
        if stream.tell() - start + math.prod(shape) * dtype.itemsize != member.file_size:
            raise ValueError("Truncated electron data.")
        return stream.tell(), shape, dtype


def _row(archive, key, index):
    """Read a single row without inflating any preceding trajectories."""
    offset, shape, dtype = _member(archive, key)
    if not 0 <= index < shape[0]:
        raise ValueError("Unexpected source ID.")
    size = math.prod(shape[1:]) * dtype.itemsize
    with open(archive.zip.filename, "rb") as stream:
        stream.seek(offset + index * size)
        return np.frombuffer(stream.read(size), dtype=dtype).reshape(shape[1:])


def _station_slice(archive, key, rows, indices, width):
    """Gather a few planes without unpacking full gun or column histories."""
    offset, shape, dtype = _member(archive, key)
    if len(shape) != 3 or shape[2] < width:
        raise ValueError("Unexpected station array.")
    data = np.memmap(archive.zip.filename, mode="r", dtype=dtype, shape=shape, offset=offset)
    return np.asarray(data[rows[:, None], indices, :width])


def _energy(u):
    u2 = float(np.dot(u, u))
    return REST_EV * u2 / (math.sqrt(1. + u2) + 1.)


def _position(xyz):
    x, y, z = map(float, xyz)
    return dict(x_um=x*1e6, y_um=y*1e6, z_mm=z*1e3, r_um=math.hypot(x, y)*1e6)


def _angles(slopes):
    tx, ty = map(float, slopes)
    return dict(dx_dz=tx, dy_dz=ty, angle_x_mrad=1000*math.atan(tx),
                angle_y_mrad=1000*math.atan(ty), polar_mrad=1000*math.atan(math.hypot(tx, ty)))


def _planes(archive, row, gun_end):
    names, z = archive["plane_names"], archive["plane_z"]
    data = _row(archive, "plane_states", row)
    if data.shape != (len(z), 5) or len(names) != len(z) or names[0] != "gun_exit" or gun_end[5] <= 0:
        raise ValueError("Missing forward gun-to-column handoff.")
    # Compare the two solvers' states, not positions inferred from the display polyline.
    xy, slopes, kinetic = gun_end[:2], gun_end[3:5]/gun_end[5], _energy(gun_end[3:6])
    handoff = dict(z_mm=float(z[0])*1e3, delta_z_nm=float(z[0]-gun_end[2])*1e9,
                   delta_xy_nm=float(np.linalg.norm(data[0, :2] - xy))*1e9,
                   delta_slope_mrad=float(np.linalg.norm(data[0, 2:4] - slopes))*1000,
                   delta_energy_eV=float(data[0, 4] - kinetic))
    if not np.allclose([*data[0], z[0]], [*xy, *slopes, kinetic, gun_end[2]], rtol=1e-12, atol=1e-14):
        raise ValueError("Gun and column state records do not meet.")
    planes = []
    magnetic = _row(archive, "plane_B_T", row) if "plane_B_T" in archive else None
    if magnetic is not None and magnetic.shape != (len(z), 3):
        raise ValueError("Incomplete local magnetic field record.")
    for j, (name, zz, state) in enumerate(zip(names, z, data)):
        if np.isnan(state).all():
            break
        if not np.isfinite(state).all():
            raise ValueError("Incomplete electron observation.")
        record = dict(plane=str(name), **_position([*state[:2], zz]),
                      **_angles(state[2:4]), kinetic_eV=float(state[4]),
                      **_transverse_motion(*map(float, state[:4])))
        if magnetic is not None:
            if not np.isfinite(magnetic[j]).all():
                raise ValueError("Incomplete local magnetic field vector.")
            record.update(zip(("Bx_T", "By_T", "Bz_T"), map(float, magnetic[j])))
        planes.append(record)
    return planes, handoff


def _observation_points(z, xy):
    valid = np.isfinite(xy).all(axis=1)
    return np.column_stack((xy[valid], z[valid]))


def _check_run(result, *archives):
    for archive in archives:
        if (str(archive["source_sha"]) != result["source_phase_current_sha256"]
                or str(archive["field_sha"]) != result["field_sha256"]
                or str(archive["electric_sha"]) != result["electrode_request_sha256"]):
            raise ValueError("The electron records do not belong to this Ray Diagram.")


def _gun_motion(gun, source_id, launch, end, survived):
    """Resolve the measured momentum in the local polar basis at each accepted node."""
    if "gun_station_states" not in gun:
        raise ValueError("No gun stations in this run. Generate a fresh emission.")
    targets = gun["gun_station_z_m"]
    data = _row(gun, "gun_station_states", source_id)
    if (data.shape != (len(targets), 14) or not np.array_equal(data[0, :6], launch[:6])
            or survived and not np.array_equal(data[-1, :6], end[:6])):
        raise ValueError("The recorded gun stations do not match the emitted electron.")
    rows = []
    for z, row in zip(targets, data):
        if np.isnan(row).all():
            continue
        if not np.isfinite(row).all():
            raise ValueError("Incomplete gun measurement.")
        x, y, _, ux, uy, uz, ex, ey, ez, bx, by, bz, phi, t = map(float, row)
        r = math.hypot(x, y)
        ur = (x*ux + y*uy)/r if r else None
        rows.append(dict(target_z_mm=float(z)*1000, **_position(row[:3]), time_ns=t*1e9,
                         ux_mc=ux, uy_mc=uy, uz_mc=uz, ur_mc=ur, Lz_nm_mc=1.e9*(x*uy-y*ux),
                         dr_dz_um_mm=1000*ur/uz if r and uz else None,
                         kinetic_eV=_energy(row[3:6]), phi_V=phi,
                         Ex_V_m=ex, Ey_V_m=ey, Ez_V_m=ez,
                         Er_V_m=(x*ex+y*ey)/r if r else None,
                         Bx_T=bx, By_T=by, Bz_T=bz))
    return rows


def gun_exit_populations(directory, case, result):
    """Summarize the live gun-exit states by their subsequent fate in the column."""
    with np.load(directory / f"{case}-tip.npz", allow_pickle=False) as gun, \
            np.load(directory / f"{case}-trace.npz", allow_pickle=False) as column:
        _check_run(result, gun, column)
        ids = column["ids"]
        if not np.array_equal(ids, np.flatnonzero(gun["events"] == -1)):
            raise ValueError("Different gun and column cohorts.")
        x, y, z, ux, uy, uz = gun["ends"][ids, :6].T
        current = column["weights"][ids] * 1.e6
        loss, last = column["loss"], int(column["last_foil"])
    if not len(ids) or np.any(uz <= 0.) or not np.isfinite(current).all() or np.any(current < 0):
        raise ValueError("No valid forward gun population.")
    r = np.hypot(x, y)
    slope = np.divide((x*ux+y*uy)*1000., r*uz, out=np.full_like(r, np.nan), where=r>0)
    def distribution(mask, values):
        valid = mask & (current > 0.) & np.isfinite(values)
        if not valid.any():
            return None
        order = np.argsort(values[valid])
        total = np.cumsum(current[valid][order])
        return values[valid][order[np.searchsorted(total, np.array([.05, .5, .95])*total[-1])]].tolist()
    populations = {}
    for name, group in (("all", np.ones(len(ids), dtype=bool)), ("by_c2", (loss >= 0) & (loss <= last)),
                        ("after_c2", loss > last), ("specimen", loss == -1)):
        populations[name] = dict(count=int(group.sum()), current_pA=float(current[group].sum()),
                                 outward_pA=float(current[group & (slope > 0)].sum()),
                                 r_um=distribution(group, r*1e6),
                                 dr_dz_um_mm=distribution(group, slope))
    return dict(run_id=directory.name, z_mm=float(z[0])*1000, percentiles=[5, 50, 95],
                weighting="particle current", populations=populations)


def inspect_electron(directory, case, result, source_id, *, include_gun=False):
    """Return the measured launch, station states and one continuous display path."""
    if not 0 <= source_id < result["emitted"]:
        raise ValueError(f"Use an electron ID between 0 and {result['emitted'] - 1}.")
    with np.load(directory / f"{case}-tip.npz", allow_pickle=False) as gun, \
            np.load(directory / f"{case}-trace.npz", allow_pickle=False) as column:
        _check_run(result, gun, column)
        if "launch_phase" not in gun or "plane_states" not in column:
            raise ValueError("This run lacks single-electron records. Use run and wait.")
        launch = _row(gun, "launch_phase", source_id)
        u = launch[3:6]
        direction = u / np.linalg.norm(u)
        if not np.isfinite(direction).all():
            raise ValueError("Invalid launch momentum.")
        weight = float(_row(column, "weights", source_id))*1e6
        event = int(_row(gun, "events", source_id))
        end = _row(gun, "ends", source_id)
        emission = dict(position_nm=(launch[:3]*1e9).tolist(), u_mc=u.tolist(),
                        direction=direction.tolist(),
                        polar_deg=math.degrees(math.atan2(math.hypot(*u[:2]), u[2])),
                        azimuth_deg=math.degrees(math.atan2(u[1], u[0])))
        report = dict(run_id=directory.name, source_id=source_id,
                      parent_pair_id=int(_row(gun, "parent_ids", source_id)),
                      current_pA=weight, energy_eV=_energy(u), emission=emission,
                      gun_end=dict(**_position(end[:3]), u_mc=end[3:6].tolist(),
                                   kinetic_eV=_energy(end[3:6]), time_ns=float(end[6])*1e9,
                                   peak_energy_error_eV=float(end[7])),
                      handoff=None, planes=[])
        if include_gun:
            report["gun_motion"] = _gun_motion(gun, source_id, launch, end, event == -1)
        gun_path = _observation_points(gun["z"], _row(gun, "paths", source_id))
        # Use exact endpoints once, even for an early gun loss between observation planes.
        pieces = [launch[None, :3], gun_path[(gun_path[:, 2] > launch[2]) & (gun_path[:, 2] < end[2])]]
        if event != -1:
            if event < -2:
                raise ValueError("An unresolved gun integration cannot be identified as a physical stop.")
            stop_key = "cathode_return" if event == -2 else str(gun["stop_keys"][event])
            category, stop = "gun", end[:3]
            report["stop_method"] = "gun_surface_intersection"
        else:
            ids = column["ids"]
            row = int(np.searchsorted(ids, source_id))
            if row >= len(ids) or ids[row] != source_id:
                raise ValueError("Missing column row for this gun survivor.")
            report["planes"], report["handoff"] = _planes(column, row, end)
            pieces.append(end[None, :3])
            loss = int(_row(column, "loss", row))
            if loss == -1:
                category, stop_key = "sample", "specimen"
                final = _row(column, "end", row)
                stop = np.r_[final[:2], float(column["sample_z_m"])]
                report.update(stop_method="specimen_surface", stop_angles=_angles(final[2:4]))
            else:
                if loss < 0:
                    raise ValueError("Invalid column stop.")
                category = "c2" if loss <= int(column["last_foil"]) else "downstream"
                stop_key = str(column["keys"][column["owner"][loss]])
                stop = _row(column, "contacts", row)
                report.update(stop_method="aperture_step_chord",
                              bore_radius_um=float(column["radius"][loss])*1e6,
                              stop_angles=_angles(_row(column, "contact_slopes", row)))
            path = _observation_points(column["z"], _row(column, "xy", row))
            pieces.append(path[(path[:, 2] > end[2]+1e-14) & (path[:, 2] < stop[2]-1e-14)])
        if not np.isfinite(stop).all():
            raise ValueError("The terminal point was not recorded.")
        pieces.append(stop[None, :])
        xyz_mm = np.vstack(pieces)*1000
        report.update(class_name=category, stop_key=stop_key, observations=len(xyz_mm),
                      **{"stop_"+k: value for k, value in _position(stop).items()})
        return report, xyz_mm[:, 2], xyz_mm[:, :2]
