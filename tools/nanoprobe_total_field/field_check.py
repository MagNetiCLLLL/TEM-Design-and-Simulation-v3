"""Cross-check direct tetrahedral and independently interpolated bore fields."""

from common import DEFAULTS, OUT, inputs, read, sha, write
from magnetic import setup
from magnetic_coordinates import exit_from_tip_mm, gun_continuation_end
from scipy.constants import mu_0
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from temsim.physics.bore_interpolation import column_samples, identify_column, inner_coefficients
from temsim.physics.joint_fem_column import RoundFlux, axis_slopes, polar_field
from temsim.physics.fei_tip_transport import bfield
from numba import njit
import numpy as np
import sys


@njit(cache=True)
def flown_fields(xy, plane, table):
    values = np.empty((len(xy), 3))
    for i in range(len(xy)):
        values[i] = bfield(xy[i, 0], xy[i, 1], plane, table)
    return values


def transport_handoff(gun_path, column_path, exit_m, exits):
    """Compare the two tracking interpolators on the same surviving electrons."""
    from temsim.fem.profiles import gun_polar_input

    with np.load(gun_path) as gun, np.load(column_path) as column:
        if str(gun["field_sha"]) != str(column["field_sha"]):
            raise ValueError("The transport tables use different magnetic solutions")
        gun_table = gun_polar_input(gun)
        z_col = column["z_m"]
        j = int(np.argmin(abs(z_col - exit_m)))
        if abs(z_col[j] - exit_m) > 1e-14:
            raise ValueError("Missing gun exit plane in the column-local grid")
        radii = column["radii_m"]
        samples = column_samples(identify_column(column, sha(column_path)))
        ring = samples[j:j+1].copy()
        RoundFlux(z_col, radii, samples).apply(z_col[j:j+1], ring)
    slopes = axis_slopes(ring)
    inner = inner_coefficients(ring)
    join = [
        np.linalg.norm(np.array(bfield(x, y, exit_m, gun_table))
                       - polar_field(x, y, np.hypot(x, y), 0, ring, radii, slopes, inner))
        for x, y in exits
    ]
    return dict(handoff_count=len(join), max_gun_column_handoff_difference_T=float(max(join, default=0.)),
                handoff_gun_table_sha256=sha(gun_path), handoff_column_table_sha256=sha(column_path))


def verify_winding_tables(name, receipt):
    """Check archived component support and reconstruct both tracking tables."""
    from temsim.physics.hard_edge_lens import window_mask, window_support

    edge = receipt["hard_edge_lens"]
    divergence_free = edge.get("windowing") == "divergence-free-vector-potential-v1"
    path = OUT / (name + "-windings.npz")
    if sha(path) != edge["basis_sha256"]:
        raise ValueError("Winding basis checksum mismatch")
    windows = {row["source"]: row for row in edge["windows"]}
    if windows.keys() != edge["contributions"].keys():
        raise ValueError("The independent windings and hard-edge windows differ")
    with np.load(path, allow_pickle=False) as basis:
        for kind in ("gun", "column"):
            with np.load(OUT / f"{name}-{kind}.npz", allow_pickle=False) as table:
                field = table["polar_field_T"]
                z = table["z_m"]
            reconstructed = np.zeros_like(field)
            for source, metadata in edge["contributions"].items():
                mask = window_mask(z, [windows[source]], edge["shield_planes_from_tip_mm"],
                                   edge["edge_smoothing_mm"])
                item = metadata.get(kind)
                if divergence_free:
                    # The windowed vector potential adds a radial edge field where the
                    # window changes, including the nodes just outside a hard edge.
                    support = window_support(mask, z) if np.any(mask) else None
                    if support is None:
                        if item is not None:
                            raise ValueError(f"Unexpected {kind} contribution outside the window of {source}")
                        continue
                    lo, hi, slope = support
                    allowed = (mask[lo:hi] != 0) | (slope[lo:hi] != 0)
                else:
                    indices = np.flatnonzero(mask)
                    if not len(indices):
                        if item is not None:
                            raise ValueError(f"Unexpected {kind} contribution outside the window of {source}")
                        continue
                    lo, hi = int(indices[0]), int(indices[-1]) + 1
                    allowed = mask[lo:hi] != 0
                if item is None or (item["start"], item["stop"]) != (lo, hi):
                    raise ValueError(f"Incorrect {kind} contribution bounds for {source}")
                values = basis[item["key"]]
                if np.any(values[~allowed]):
                    raise ValueError(f"{kind} winding {source} leaks past a shield plane")
                reconstructed[lo:hi] += values
            np.testing.assert_array_equal(reconstructed, field)


def inspect(level, order):
    name = f"magnetic{level}-p{order}"
    mesh, _, u, H, _, mu, _, _, metadata = setup(level, order)
    path = OUT / (name + ".sol")
    if sha(path) != read(OUT / (name + ".json"))["solution_sha256"]:
        raise ValueError("FEM solution changed")
    u.Load(str(path))
    raw = mu_0 * mu * H
    recipe, _ = inputs()
    exit_m = exit_from_tip_mm(recipe) * 0.001
    shift = exit_m - 0.45
    table_receipt = read(OUT / (name + "-bore.json"))
    edge = table_receipt.get("hard_edge_lens")
    suffix = ""
    if edge and edge.get("decomposition") == "linear-winding-superposition-v1":
        verify_winding_tables(name, table_receipt)
        # The direct full-field probes verify the native tables. The clipped
        # tracking tables were independently reconstructed from the basis above.
        suffix, edge = "-native", None
    column_path = OUT / (name + "-column" + suffix + ".npz")
    with np.load(column_path) as f:
        z, r, b = f["z_m"], f["radii_m"], column_samples(identify_column(f, sha(column_path)))

    def hard_edge(z_m):
        """The exported tables carry the hard-edge windows; compare like with like."""
        if not edge:
            return np.ones(np.shape(z_m))
        from temsim.physics.hard_edge_lens import window_mask
        return window_mask(z_m, edge["windows"], edge["shield_planes_from_tip_mm"], edge["edge_smoothing_mm"])
    if "column_vacuum_continuation_radius_mm" in table_receipt:
        from bore import column_wall_points

        rr = table_receipt["column_vacuum_continuation_radius_mm"] * 0.001
        pages = np.unique(
            np.clip(
                z.searchsorted(
                    np.r_[np.arange(0.48, 1.56, 0.04), np.arange(1.533, 1.600, 0.00025)]
                    + shift
                ),
                0,
                len(z) - 1,
            )
        )
        angles = np.arange(b.shape[2]) * (2 * np.pi / b.shape[2])
        positions, geometry = column_wall_points(
            mesh, metadata, recipe, z[pages], angles, rr, r[-1]
        )
        exact = raw(positions).reshape(len(pages), len(angles), 3)
        symmetry = table_receipt.get("round_lens_symmetry")
        if symmetry:
            # The exported table carries the round-lens symmetry; compare like with like.
            from temsim.physics.bore_symmetry import symmetrize
            windows = [tuple(w) for w in symmetry["multipole_windows_m"]]
            exact = symmetrize(z[pages], angles, exact[:, None], windows, axis_at_index0=False)[:, 0]
        exact = exact * hard_edge(z[pages])[:, None, None]
        field_error = np.linalg.norm(b[pages, -1] - exact, axis=-1)
        if not np.allclose(b[pages, -1], exact, rtol=1e-9, atol=1e-12):
            raise ValueError(
                "The exported objective bore endpoint differs from the native vacuum-sided FEM field"
            )
        write(
            name + "-column-interface-check.json",
            dict(
                tested_plane_count=len(pages),
                tested_gas_side_wall_points=int(field_error.size),
                p95_error_T=float(np.quantile(field_error, 0.95)),
                max_error_T=float(field_error.max()),
                **geometry,
            ),
        )
    planes = (
        np.unique(np.r_[np.arange(0.451, 1.599, 0.002), 0.7651, 1.14454, 1.31175])
        + shift
    )
    offsets = np.array([[0, 0], [0.00010, 0], [0, -0.00020], [-0.0007, 0.00015]])
    xyz = np.empty((len(planes), len(offsets), 3))
    xyz[:, :, :2] = offsets
    xyz[:, :, 2] = planes[:, None]
    # Use the same interpolation as the actual column Lorentz force, including
    # off-grid planes and periodic interpolation of signed field components.
    rings = RoundFlux(z, r, b).apply(planes, CubicSpline(z, b, axis=0)(planes))
    inner = inner_coefficients(rings)
    slopes = axis_slopes(rings)
    interp = np.array(
        [
            polar_field(x, y, np.hypot(x, y), i, rings, r, slopes, inner)
            for i in range(len(planes))
            for x, y in offsets
        ]
    )
    x, y, z = xyz.reshape(-1, 3).T
    native = raw(mesh(x, y, z - exit_m, tol=1e-11))
    np.savetxt(
        OUT / (name + "-native-vs-bore.csv"),
        np.column_stack([z * 1000, x * 1000, y * 1000, native, interp]),
        delimiter=",",
        header="z_mm,x_mm,y_mm,native_Bx_T,native_By_T,native_Bz_T,bore_Bx_T,bore_By_T,bore_Bz_T",
        comments="",
    )
    # Re-evaluate the gun interpolation on actual flown positions, including survivors
    # and intercepted primaries, without launching any extra particles.
    from bore import cylinder
    from temsim.fem.profiles import gun_polar_input

    cfg = DEFAULTS["bore"]
    radius = table_receipt.get("inner_vacuum_continuation_radius_mm", 12.0) * 0.001
    zg, rg, ag, bg = cylinder(
        mesh,
        u,
        -0.03,
        gun_continuation_end(exit_m, cfg["gun_axial_pitch_mm"] / 1000),
        radius,
        cfg["gun_axial_pitch_mm"] / 1000,
        cfg["gun_radial_nodes"],
        cfg["gun_azimuth_nodes"],
    )
    reference = RegularGridInterpolator(
        (zg, rg, np.r_[ag, 2 * np.pi]), np.concatenate([bg, bg[:, :, :1]], axis=2)
    )
    with np.load(OUT / (name + "-gun" + suffix + ".npz")) as gun:
        gun_table = gun_polar_input(gun)
    with np.load(OUT / (name + "-tip.npz")) as traced:
        gun_paths = traced["paths"]
        obs = traced["z"]
        events, ends = traced["events"], traced["ends"]
        exits = ends[events == -1, :2]
    gun_ids = np.flatnonzero(events == -1)
    with np.load(OUT / (name + "-trace.npz")) as column:
        np.testing.assert_array_equal(column["ids"], gun_ids)
        specimen_ids = gun_ids[column["loss"] == -1]
    survivors = {"gun_exit": gun_ids, "specimen_upper_surface": specimen_ids}
    survivor_errors = {key: [] for key in survivors}
    survivor_worst = {key: {} for key in survivors}
    errors = []
    native_outer_errors = []
    unregistered_outer = []
    from bore import sleeve_intervals, sleeve_solids, within

    shield_data = sleeve_solids(recipe)
    if shield_data:
        iron = mesh.MaterialCF(
            {k: 1 for s in shield_data for k in metadata["named_regions"][s["field_region"]]},
            default=0,
        )
        sleeve_inner, sleeve_outer, sleeve_parts = sleeve_intervals(shield_data, exit_m)
    exterior_rows = []
    max_error_location = {}
    for j, plane in enumerate(obs):
        xy = gun_paths[:, j].astype(float)
        valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
        if not valid.size:
            continue
        original_sample = valid[
            np.linspace(0, len(valid) - 1, min(len(valid), 192), dtype=int)
        ]
        particle_ids = np.union1d(
            original_sample, np.intersect1d(gun_ids, valid, assume_unique=True)
        )
        baseline = np.searchsorted(particle_ids, original_sample)
        xy = xy[particle_ids]
        xx, yy = xy.T
        distance = np.linalg.norm(xy, axis=1)
        inside = distance <= radius
        desired = np.empty((len(xy), 3))
        if np.any(inside):
            desired[inside] = reference(
                np.column_stack(
                    [
                        np.full(inside.sum(), plane),
                        distance[inside],
                        np.arctan2(yy[inside], xx[inside]) % (2 * np.pi),
                    ]
                )
            )
        if np.any(~inside):
            xo, yo = xx[~inside], yy[~inside]
            ro = distance[~inside]
            az = np.arctan2(yo, xo)

            def points(rad, zz=plane):
                return mesh(rad * np.cos(az), rad * np.sin(az), zz - exit_m, tol=1e-11)

            initial = points(ro)
            unregistered = raw(initial)
            registered_r = ro.copy()
            initial_iron = np.zeros_like(ro, dtype=bool)
            nominal_iron = np.zeros_like(ro, dtype=bool)
            axial_native = plane
            if shield_data:
                initial_iron = iron(initial).ravel() > 0
                if within(plane, sleeve_parts, 1e-13):
                    nominal_iron = (ro > sleeve_inner + 1e-12) & (
                        ro < sleeve_outer - 1e-12
                    )
                    wall = ro <= sleeve_inner + 1e-12
                    if np.any(wall):
                        # The particles hit the smooth installed cylinder. The radial
                        # FEM triangulation inscribes a slightly smaller bore. Apply
                        # the same gas-domain coordinate registration as at export.
                        lower = np.full_like(ro, radius)
                        upper = np.full_like(
                            ro,
                            sleeve_inner
                            + min(0.0001, (sleeve_outer - sleeve_inner) / 2),
                        )
                        if np.any(iron(points(lower))) or not np.all(
                            iron(points(upper))
                        ):
                            raise ValueError(
                                "The independently located bore side failed to bracket the sleeve"
                            )
                        for _ in range(16):
                            middle = (lower + upper) / 2
                            in_iron = iron(points(middle)).ravel() > 0
                            upper = np.where(in_iron, middle, upper)
                            lower = np.where(in_iron, lower, middle)
                        fraction = np.clip(
                            (ro[wall] - radius) / (sleeve_inner - radius), 0, 1
                        )
                        registered_r[wall] = radius + fraction * (
                            lower[wall] - 1e-8 - radius
                        )
                elif any(np.isclose(plane, lo, atol=1e-13, rtol=0) for lo, _ in sleeve_parts):
                    axial_native = plane - 1e-8
                elif any(np.isclose(plane, hi, atol=1e-13, rtol=0) for _, hi in sleeve_parts):
                    axial_native = plane + 1e-8
            registered = points(registered_r, axial_native)
            if shield_data and np.any((iron(registered).ravel() > 0) != nominal_iron):
                raise ValueError(
                    "Gun verification found inconsistent reference material sides"
                )
            desired[~inside] = raw(registered)
        desired = desired * hard_edge(plane)
        tracked = flown_fields(xy, plane, gun_table)
        difference = np.linalg.norm(desired - tracked, axis=1)

        def location(worst):
            return dict(
                primary_index=int(particle_ids[worst]),
                terminal_event=int(events[particle_ids[worst]]),
                z_from_tip_mm=float(plane * 1000),
                radius_mm=float(distance[worst] * 1000),
                x_mm=float(xx[worst] * 1000),
                y_mm=float(yy[worst] * 1000),
                comparison=(
                    "interior vacuum continuation"
                    if inside[worst]
                    else "same-side native FEM"
                ),
                reference_B_T=desired[worst].tolist(),
                tracking_B_T=tracked[worst].tolist(),
                difference_T=float(difference[worst]),
            )

        worst = baseline[np.argmax(difference[baseline])]
        if difference[worst] > max_error_location.get("difference_T", -1.0):
            max_error_location = location(worst)
        for key, ids in survivors.items():
            indices = np.flatnonzero(np.isin(particle_ids, ids, assume_unique=True))
            if indices.size:
                subset = difference[indices]
                survivor_errors[key].append(subset)
                worst = indices[np.argmax(subset)]
                if difference[worst] > survivor_worst[key].get("difference_T", -1.0):
                    survivor_worst[key] = location(worst)
        errors.extend(difference[baseline])
        native_outer_errors.extend(difference[~inside])
        if np.any(~inside):
            unregistered_outer.extend(
                np.linalg.norm(unregistered - tracked[~inside], axis=1)
            )
            for slot, idx in enumerate(particle_ids[~inside]):
                exterior_rows.append(
                    [
                        idx,
                        events[idx],
                        plane * 1000,
                        xo[slot] * 1000,
                        yo[slot] * 1000,
                        ro[slot] * 1000,
                        registered_r[slot] * 1000,
                        int(initial_iron[slot]),
                        int(nominal_iron[slot]),
                        np.linalg.norm(unregistered[slot]),
                        np.linalg.norm(desired[~inside][slot]),
                        np.linalg.norm(tracked[~inside][slot]),
                        unregistered_outer[-len(ro) + slot],
                        difference[~inside][slot],
                    ]
                )
    # The native gun table above checks interpolation against the full FEM.
    # A particle crosses from the clipped gun table into the clipped column.
    handoff = transport_handoff(OUT / (name + "-gun.npz"), OUT / (name + "-column.npz"), exit_m, exits)
    write(
        name + "-gun-interpolation-check.json",
        dict(
            sampled_positions=len(errors),
            vacuum_continuation_radius_mm=radius * 1000,
            direct_native_outer_positions=len(native_outer_errors),
            unregistered_native_max_difference_T=float(
                max(unregistered_outer, default=0)
            ),
            unregistered_in_iron_count=sum(int(row[7]) for row in exterior_rows),
            nominal_in_iron_count=sum(int(row[8]) for row in exterior_rows),
            max_outer_native_difference_T=float(max(native_outer_errors, default=0.0)),
            p95_absolute_difference_T=float(np.quantile(errors, 0.95)),
            max_absolute_difference_T=float(max(errors)),
            max_error_location=max_error_location,
            all_logged_surviving_primary_positions={
                key: dict(
                    primaries=len(ids),
                    positions=sum(len(v) for v in survivor_errors[key]),
                    p95_absolute_difference_T=(
                        float(np.quantile(np.concatenate(survivor_errors[key]), 0.95))
                        if survivor_errors[key]
                        else None
                    ),
                    max_error_location=survivor_worst[key],
                )
                for key, ids in survivors.items()
            },
            **handoff,
        ),
    )
    np.savetxt(
        OUT / (name + "-gun-outer-interpolation.csv"),
        np.asarray(exterior_rows),
        delimiter=",",
        header="source_id,event,z_tip_mm,x_mm,y_mm,nominal_r_mm,registered_r_mm,unregistered_in_iron,nominal_in_iron,unregistered_native_T,gas_side_native_T,tracked_T,unregistered_error_T,registered_error_T",
        comments="",
    )


if __name__ == "__main__":
    inspect(*map(int, sys.argv[1:3]))
