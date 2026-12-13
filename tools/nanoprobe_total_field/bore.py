"""Continue the solved three-dimensional potential through the current-free bore.

All azimuthal modes on the FEM boundary enter the continuation. Endcaps also
come from the field solution. The bore potential obeys the vacuum Laplace
equation. Optional symmetry constraints act on the exported transport fields.
"""

from common import DEFAULTS, OUT, inputs, read, refinement_arguments, sha, write
from magnetic import linear_winding_solutions, setup
from magnetic_coordinates import exit_from_tip_mm, gun_continuation_end
from temsim.fem.profiles import gun_sample_z_m

import numpy as np
from scipy.constants import mu_0
from scipy.fft import dst, idst, rfft, irfft
from scipy.interpolate import RegularGridInterpolator


def potential(mesh, u, x, y, z, excitation=None):
    x, y, z = np.broadcast_arrays(x, y, z)
    recipe, currents = inputs() if excitation is None else excitation
    local_z = z.ravel() - exit_from_tip_mm(recipe) * 0.001
    value = u(mesh(x.ravel(), y.ravel(), local_z, tol=1e-11)).ravel().copy()
    for key, source in recipe["sources"].items():
        if source["kind"] != "round":
            continue
        ((lo, hi),) = np.asarray(source["intervals"]) * 0.001
        value -= (
            currents[key] * source["turns"] * np.clip((local_z - lo) / (hi - lo), 0, 1)
        )
    if not np.isfinite(value).all():
        raise ValueError("Outside magnetic FEM domain")
    return value.reshape(x.shape)


def cylinder(mesh, u, lo, hi, radius, dz, nr, na, excitation=None, *, axial_only=False):
    z = np.linspace(lo, hi, round((hi - lo) / dz) + 1)
    dz = z[1] - z[0]
    r = np.linspace(0, radius, nr)
    dr = r[1]
    a = np.arange(na) * 2 * np.pi / na
    wall = potential(mesh, u, radius * np.cos(a), radius * np.sin(a), z[:, None], excitation)
    caps = potential(
        mesh, u, r[:, None] * np.cos(a), r[:, None] * np.sin(a), z[[0, -1], None, None], excitation
    )
    if axial_only:
        # Only the azimuthal mean contributes to Bz on axis. Reduce the
        # boundary before allocating the high-resolution radial system.
        wall = wall.mean(axis=1, keepdims=True)
        caps = caps.mean(axis=2, keepdims=True)
        na = 1
    # Separation in theta and z diagonalizes the discrete vacuum problem.
    # Each remaining radial problem is tridiagonal, including the m=0 axis limit.
    side = dst(rfft(wall[1:-1], axis=1), type=1, axis=0)
    cap = rfft(caps, axis=2)
    modes = np.arange(na // 2 + 1)
    kz2 = (2 * np.sin(np.pi * np.arange(1, len(z) - 1) / (2 * (len(z) - 1))) / dz) ** 2
    phase = np.pi * np.arange(1, len(z) - 1) / (len(z) - 1)
    c0 = 2 * np.sin(phase) / dz**2
    c1 = c0 * (-1.0) ** np.arange(len(phase))
    rhs = (
        c0[:, None, None] * cap[0, None, :-1, :]
        + c1[:, None, None] * cap[1, None, :-1, :]
    )
    cp = np.empty(rhs.shape, dtype=float)
    for i in range(nr - 1):
        if i == 0:
            upper = np.where(modes == 0, -4 / dr**2, 0.0)
            diag = np.where(modes == 0, 4 / dr**2 + kz2[:, None], 1.0)
            rhs[:, i, 1:] = 0
        else:
            lower = -(1 - 0.5 / i) / dr**2
            upper = -(1 + 0.5 / i) / dr**2
            diag = (
                2 / dr**2 + kz2[:, None] + (modes / r[i]) ** 2 - lower * cp[:, i - 1, :]
            )
            rhs[:, i, :] -= lower * rhs[:, i - 1, :]
        if i == nr - 2:
            rhs[:, i, :] -= upper * side
        cp[:, i, :] = upper / diag
        rhs[:, i, :] /= diag
    for i in range(nr - 3, -1, -1):
        rhs[:, i, :] -= cp[:, i, :] * rhs[:, i + 1, :]
    v = np.empty((len(z), nr, na))
    v[[0, -1]] = caps
    v[1:-1, :-1] = irfft(idst(rhs, type=1, axis=0), n=na, axis=2)
    v[:, -1] = wall
    del rhs, cp
    if axial_only:
        return z, -mu_0 * np.gradient(v[:, 0, 0], dz, edge_order=2)
    br = -mu_0 * np.gradient(v, dr, axis=1, edge_order=2)
    bt = -mu_0 * irfft(1j * modes * rfft(v, axis=2), n=na, axis=2)
    bt[:, 1:, :] /= r[None, 1:, None]
    cart = np.empty(v.shape + (3,))
    cart[..., 0] = br * np.cos(a) - bt * np.sin(a)
    cart[..., 1] = br * np.sin(a) + bt * np.cos(a)
    cart[..., 2] = -mu_0 * np.gradient(v, dz, axis=0, edge_order=2)
    # At r=0 the gradient is Cartesian and has a unique value. The m=1
    # potential derivative gives this value, including any transverse offset.
    m1 = rfft(v[:, 1:3], axis=2)[:, :, 1] * 2 / na
    deriv = (8 * m1[:, 0] - m1[:, 1]) / (6 * dr)
    cart[:, 0, :, 0] = -mu_0 * deriv.real[:, None]
    cart[:, 0, :, 1] = mu_0 * deriv.imag[:, None]
    cart[:, 0, :, 2] = cart[:, 0, :1, 2]
    return z, r, a, cart


def gun_radii_for_sleeve(inner_m, outer_m):
    """Keep both active material interfaces on the exported radial grid."""
    if not 0 < inner_m < outer_m or not np.isfinite(outer_m):
        raise ValueError("Gun sleeve radii must be finite, ordered and positive")
    base = np.linspace(0, 0.012, 49)
    extra = [
        radius
        for radius in (inner_m, outer_m)
        if radius < base[-1]
        and not np.any(np.isclose(base, radius, atol=1e-13, rtol=0))
    ]
    return np.sort(np.r_[base, extra]) if extra else base


SLEEVE_REGION = "feg_accelerator/magnetic_sleeve"


def sleeve_solids(recipe):
    """The accelerator sleeve: one continuous solid or its divider segments, in axial order."""
    rows = [s for s in recipe["solids"]
            if s.get("field_region") == SLEEVE_REGION or s.get("field_region", "").startswith(SLEEVE_REGION + "_")]
    return sorted(rows, key=lambda s: min(p[0] for p in s["shape"]["section_zr_mm"]))


def sleeve_intervals(shields, gun_exit_m):
    """Common inner/outer radii (m) and axial intervals (m from the tip) of the sleeve parts."""
    sections = [np.asarray(s["shape"]["section_zr_mm"]) * 1e-3 for s in shields]
    inner = {round(float(x[:, 1].min()), 12) for x in sections}
    outer = {round(float(x[:, 1].max()), 12) for x in sections}
    if len(inner) != 1 or len(outer) != 1:
        raise ValueError("All accelerator sleeve segments must share one bore and one outer radius")
    intervals = [(x[:, 0].min() + gun_exit_m, x[:, 0].max() + gun_exit_m) for x in sections]
    return inner.pop(), outer.pop(), intervals


def within(values, intervals, margin=0.0):
    """True where a position lies strictly inside one of the axial intervals."""
    inside = np.zeros(np.shape(values), dtype=bool)
    for lo, hi in intervals:
        inside |= (values > lo + margin) & (values < hi - margin)
    return inside


def shield_gun_table(
    mesh, native_b, metadata, shields, z, r, a, field, gun_z, gun_exit_m=0.45
):
    """Retain the complete native B outside a material-free inner cylinder."""
    names = [k for shield in shields for k in metadata["named_regions"][shield["field_region"]]]
    iron = mesh.MaterialCF({k: 1 for k in names}, default=0)
    ri, ro, intervals = sleeve_intervals(shields, gun_exit_m)
    radii = gun_radii_for_sleeve(ri, ro)
    inner_mask = radii <= r[-1]
    radial = RegularGridInterpolator(
        (z, r, np.r_[a, 2 * np.pi]), np.concatenate([field, field[:, :, :1]], axis=2)
    )
    gz, gr, ga = np.meshgrid(gun_z, radii[inner_mask], a, indexing="ij")
    table = np.empty((len(gun_z), len(radii), len(a), 3))
    table[:, inner_mask] = radial(np.stack([gz, gr, ga], axis=-1))
    gun_z_ext, radius, phi = np.meshgrid(gun_z, radii[~inner_mask], a, indexing="ij")
    # Exact axial end-plane samples take the vacuum trace, so the last exterior
    # interpolation cell on each end is not contaminated with high-mu material.
    z_eval = gun_z_ext.copy()
    for lo, hi in intervals:
        at_lo = np.isclose(z_eval, lo, rtol=0, atol=1e-13)
        at_hi = np.isclose(z_eval, hi, rtol=0, atol=1e-13)
        z_eval[at_lo] -= 1e-8
        z_eval[at_hi] += 1e-8

    def points(rad, az, axial):
        return mesh(
            (rad * np.cos(az)).ravel(),
            (rad * np.sin(az)).ravel(),
            (axial - gun_exit_m).ravel(),
            tol=1e-11,
        )

    # Check the discrete 3-D interface as well as its design radius.
    wall_z, wall_phi = np.meshgrid(z, a, indexing="ij")
    if np.any(iron(points(np.full_like(wall_z, r[-1]), wall_phi, wall_z))):
        raise ValueError(
            "The vacuum continuation cylinder intersects magnetic material"
        )
    cap_r, cap_phi = np.meshgrid(r, a, indexing="ij")
    for cap_z in (z[0], z[-1]):
        if np.any(iron(points(cap_r, cap_phi, np.full_like(cap_r, cap_z)))):
            raise ValueError(
                "A vacuum continuation endcap intersects magnetic material"
            )

    # At the cylindrical inner face use the vacuum trace of the actual meshed
    # interface along each azimuth, for the endpoint of the last live bore cell.
    face = np.isclose(radius, ri, rtol=0, atol=1e-13) & within(z_eval, intervals)
    wall_axial, wall_angle = np.meshgrid(gun_z, a, indexing="ij")
    live_wall = within(wall_axial, intervals, 1e-13) & bool(radius.size)
    angle, axial = wall_angle[live_wall], wall_axial[live_wall]
    lower = np.full_like(angle, r[-1])
    upper = np.full_like(angle, ri + min(0.1e-3, 0.5 * (ro - ri)))
    wall_range = None
    if len(angle):
        if np.any(iron(points(lower, angle, axial))) or not np.all(
            iron(points(upper, angle, axial))
        ):
            raise ValueError(
                "The retained gas-side and iron-side bracket fails on the sleeve"
            )
        for _ in range(14):
            mid = (lower + upper) / 2
            inside = iron(points(mid, angle, axial)).ravel() > 0
            lower = np.where(inside, lower, mid)
            upper = np.where(inside, mid, upper)
        wall_range = [1000 * float(lower.min()), 1000 * float(upper.max())]
        wall_radius = np.full((len(gun_z), len(a)), np.nan)
        wall_radius[live_wall] = lower - 1e-8
        collar = (radius > r[-1]) & (radius < ri - 1e-13) & within(z_eval, intervals)
        if np.any(collar):
            # An edited dimension can place an extra nominal vacuum node
            # between the safe cylinder and the faceted inner material face.
            # Preserve its fractional position in the actual gas interval.
            zi, _, ai = np.nonzero(collar)
            fraction = (radius[collar] - r[-1]) / (ri - r[-1])
            radius[collar] = r[-1] + fraction * (wall_radius[zi, ai] - r[-1])
        zi, _, ai = np.nonzero(face)
        radius[face] = wall_radius[zi, ai]
        gas = face | collar
        if np.any(iron(points(radius[gas], phi[gas], z_eval[gas]))):
            raise ValueError("Incorrect material trace at the cylindrical bore")
    outer_face = np.isclose(radius, ro, rtol=0, atol=1e-13) & within(z_eval, intervals)
    if np.any(outer_face):
        outer = radius[outer_face]
        outside_angle, outside_axial = phi[outer_face], z_eval[outer_face]
        metal = iron(points(outer, outside_angle, outside_axial)).ravel() > 0
        if np.any(metal):
            outer[metal] += 1e-8
            radius[outer_face] = outer
            if np.any(iron(points(outer, outside_angle, outside_axial))):
                raise ValueError(
                    "The nominal outer sleeve surface did not reach vacuum"
                )
    if radius.size:
        table[:, ~inner_mask] = native_b(points(radius, phi, z_eval)).reshape(
            radius.shape + (3,)
        )
    if not np.isfinite(table).all():
        raise ValueError("Non-finite field in retained full-radius gun mesh")
    domain_ids = [i + 1 for i, name in enumerate(mesh.GetMaterials()) if name in names]
    elements = mesh.ngmesh.Elements3D().NumPy()
    nodes = elements["nodes"][np.isin(elements["index"], domain_ids)]
    corners = mesh.ngmesh.Coordinates()[nodes - 1]
    volumes = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6
    samples = mesh(*corners.mean(axis=1).T, tol=1e-11)
    if not np.all(iron(samples)):
        raise ValueError(
            "A sleeve tetrahedron centroid was located in a different magnetic domain"
        )
    centre_B = np.linalg.norm(native_b(samples), axis=1)
    if not len(centre_B) or not np.isfinite(centre_B).all():
        raise ValueError("The converged sleeve has no finite material-field samples")
    order = np.argsort(centre_B)
    integral = np.cumsum(volumes[order])
    return (
        radii,
        table,
        dict(
            inner_vacuum_continuation_radius_mm=1000 * r[-1],
            outer_table_field="Native full nonlinear FEM B including sleeve material; vacuum-side interface endpoints",
            sleeve_inner_mesh_radius_mm=wall_range,
            sleeve_inner_nominal_mm=1000 * ri,
            sleeve_intervals_from_tip_mm=[[1000 * lo, 1000 * hi] for lo, hi in intervals],
            sleeve_outer_nominal_mm=1000 * ro,
            sleeve_tetrahedra=len(nodes),
            sleeve_volume_m3=float(volumes.sum()),
            sleeve_volume_weighted_centroid_sample_B_T={
                "p50": float(np.interp(0.5, integral / integral[-1], centre_B[order])),
                "p95": float(np.interp(0.95, integral / integral[-1], centre_B[order])),
                "max": float(centre_B.max()),
            },
            recipe_sha256=metadata["input_sha256"],
        ),
    )


def column_wall_points(mesh, metadata, recipe, z, a, safe_r, outer_r):
    """Return gas-side sample positions for the last exported radial node."""
    gun_exit_m = exit_from_tip_mm(recipe) * 0.001
    occupied = mesh.MaterialCF(
        {k: float(mat != "air") for k, (mat, _) in metadata["materials"].items()}
    )
    axial, angle = np.meshgrid(z, a, indexing="ij")

    def locate(radius, theta, axial_z):
        return mesh(
            (radius * np.cos(theta)).ravel(),
            (radius * np.sin(theta)).ravel(),
            (axial_z - gun_exit_m).ravel(),
            tol=1e-11,
        )

    # Flat annular end faces can meet the last bore sample. An exactly
    # coincident sample must be taken from the adjacent axial vacuum side.
    ends = set()
    for solid in recipe["solids"]:
        section = solid["shape"].get("section_zr_mm", [])
        if not section:
            continue
        for (zz, rr), (zn, rn) in zip(section, section[1:] + section[:1], strict=True):
            if zz == zn and min(rr, rn) - 1e-6 <= outer_r * 1000 <= max(rr, rn) + 1e-6:
                ends.add(gun_exit_m + zz * 1e-3)
    axial_changes = {}
    for end in sorted(ends):
        selected = np.isclose(z, end, rtol=0, atol=1e-12)
        if not np.any(selected):
            continue
        plane, theta = axial[selected], angle[selected]
        before = occupied(locate(outer_r, theta, plane - 1e-8)).reshape(plane.shape) > 0
        after = occupied(locate(outer_r, theta, plane + 1e-8)).reshape(plane.shape) > 0
        shift = (before.astype(int) - after.astype(int)) * 1e-8
        axial[selected] += shift
        axial_changes[f"{end*1000:.6f}"] = dict(
            upstream_samples=int((shift < 0).sum()),
            downstream_samples=int((shift > 0).sum()),
        )
    inner = locate(safe_r, angle, axial)
    if np.any(occupied(inner)):
        raise ValueError("The column continuation cylinder intersects a magnetic solid")
    wall_iron = occupied(locate(outer_r, angle, axial)).reshape(axial.shape) > 0
    radius = np.full_like(axial, outer_r)
    if np.any(wall_iron):
        theta, plane = angle[wall_iron], axial[wall_iron]
        low = np.full_like(plane, safe_r)
        high = np.full_like(plane, outer_r)
        for _ in range(16):
            mid = (low + high) / 2
            inside = occupied(locate(mid, theta, plane)).ravel() > 0
            low = np.where(inside, low, mid)
            high = np.where(inside, mid, high)
        radius[wall_iron] = low - 1e-8
    locations = locate(radius, angle, axial)
    if np.any(occupied(locations)):
        raise ValueError(
            "A deposited column wall sample still lies in magnetic material"
        )
    cap_r, cap_a = np.meshgrid(np.linspace(0, safe_r, 33), a, indexing="ij")
    for cap in z[[0, -1]]:
        if np.any(occupied(locate(cap_r, cap_a, np.full_like(cap_r, cap)))):
            raise ValueError(
                "The end of the column continuation intersects a magnetic solid"
            )
    return locations, dict(
        column_vacuum_continuation_radius_mm=float(safe_r * 1000),
        column_outer_sample_radius_mm=float(outer_r * 1000),
        column_outer_sample_evaluation="Native nonlinear B on the gas side, keeping the nominal beam aperture",
        column_adjusted_radial_wall_samples=int(wall_iron.sum()),
        column_minimum_sampled_vacuum_wall_radius_mm=float(1000 * radius.min()),
        column_axial_interface_samples=axial_changes,
        column_gas_side_sampling_margin_nm=10.0,
    )


def round_lens_symmetry(recipe, drives, cfg):
    """Optional m = 0 round-lens filter that keeps excited multipole orders near their windings."""
    if not cfg.get("round_lens_symmetry", False):
        return None
    from temsim.physics.bore_symmetry import multipole_windows_m, symmetrize
    margin = float(cfg.get("multipole_window_margin_mm", 20.0))
    sources = {k: dict(v, current_A=drives[k]) for k, v in recipe["sources"].items()}
    windows = multipole_windows_m(sources, exit_from_tip_mm(recipe), margin)

    def apply(z, a, table):
        return symmetrize(z, a, table, windows)

    apply.record = dict(assumption="Round lenses are continuous and rotationally symmetric; azimuthal harmonics "
                        "other than m = 0 are removed except each excited multipole order near its winding.",
                        multipole_window_margin_mm=margin,
                        multipole_windows_m=[list(w) for w in windows])
    return apply


def winding_half_turn(recipe, drives, cfg, receipt):
    """Validate a requested signed half-turn projection before exporting a basis."""
    from temsim.physics.bore_symmetry import PARITY_SCHEMA, check_geometry

    enabled = cfg.get("winding_half_turn", False)
    if not isinstance(enabled, bool):
        raise ValueError("winding_half_turn must be a boolean")
    if not enabled:
        return None
    if receipt.get("material_model") != "linear":
        raise ValueError("Half-turn winding projection requires linear magnetic materials")
    return dict(schema=PARITY_SCHEMA, **check_geometry(recipe, drives))


def hard_edge_lens(recipe, drives, cfg, *, column_manifest=None):
    """Hard-Edge Lens FEM: zero the bore field outside the excited lenses' windows.

    Returns ``None`` when ``[hard_edge]`` is disabled. Windows and their source are
    defined in ``temsim.physics.hard_edge_lens``.
    """
    from temsim.physics.hard_edge_lens import (hard_edge_settings, installed_column_parts,
                                               lens_windows)
    settings = hard_edge_settings(cfg)
    if settings is None:
        return None
    from native_paths import ROOT
    from temsim.module_manifest import read_document
    config = ROOT / "configs/instruments"
    if column_manifest is None:
        column_manifest = read_document(config / "column/C3_ProbeCorrector.toml")
    parts = installed_column_parts(column_manifest,
                                   read_document(config / "project_and_recording_system/NoEnergyFilter.toml"))
    sources = {k: dict(v, current_A=drives[k]) for k, v in recipe["sources"].items()}
    windows = lens_windows(parts, sources, exit_from_tip_mm(recipe), settings["residual_fraction"])

    return dict(method="Hard-Edge Lens FEM", decomposition="linear-winding-superposition-v1",
                windowing="divergence-free-vector-potential-v1",
                **settings, windows=windows,
                decay_length="ln(1/residual_fraction) * R / j01, j01 = 2.405 (Jackson, Sec. 3.7-3.8)")


def sample_gun(mesh, u, magnetic_field, metadata, recipe, cfg, excitation=None):
    gun_exit_m = exit_from_tip_mm(recipe) * 0.001
    shields = sleeve_solids(recipe)
    gun_radius = (
        0.012
        if not shields
        else 0.98 * min(p[1] for p in shields[0]["shape"]["section_zr_mm"]) * 0.001
    )
    zg, rg, ag, bg = cylinder(
        mesh,
        u,
        -0.03,
        gun_continuation_end(gun_exit_m, cfg["gun_axial_pitch_mm"] / 1000),
        gun_radius,
        cfg["gun_axial_pitch_mm"] / 1000,
        cfg["gun_radial_nodes"],
        cfg["gun_azimuth_nodes"],
        excitation,
    )
    gun_field = RegularGridInterpolator(
        (zg, rg, np.r_[ag, 2 * np.pi]), np.concatenate([bg, bg[:, :, :1]], axis=2)
    )
    gunz = gun_sample_z_m(gun_exit_m)
    gun_indices = np.rint((gunz - zg[0]) / (zg[1] - zg[0])).astype(int)
    np.testing.assert_allclose(zg[gun_indices], gunz, atol=1e-15, rtol=0)
    if shields:
        radii, gun_values, shield_info = shield_gun_table(
            mesh,
            magnetic_field,
            metadata,
            shields,
            zg,
            rg,
            ag,
            bg,
            gunz,
            gun_exit_m,
        )
    else:
        radii, gun_values, shield_info = rg, bg[gun_indices], {}
    return gunz, radii, ag, gun_values, gun_field, shield_info


def sample_column(mesh, u, magnetic_field, metadata, recipe, cfg, registration, gun_field, excitation=None):
    gun_exit_m = exit_from_tip_mm(recipe) * 0.001
    column_shift = gun_exit_m - 0.45
    column_r = np.linspace(0, 0.0028800001, cfg["column_radial_nodes"])
    # The last nominal 2.88 mm node reaches the faceted objective pole bore.
    # Solve the vacuum continuation only inside the preceding full radial cell.
    vacuum_radii = column_r[:-1]
    z, r, a, b = cylinder(
        mesh,
        u,
        0.425 + column_shift,
        1.625 + column_shift,
        vacuum_radii[-1],
        cfg["column_axial_pitch_mm"] / 1000,
        len(vacuum_radii),
        cfg["column_azimuth_nodes"],
        excitation,
    )
    if "wall" not in registration:
        registration["wall"] = column_wall_points(mesh, metadata, recipe, z, a, r[-1], column_r[-1])
    locations, column_info = registration["wall"]
    wall_b = magnetic_field(locations).reshape(len(z), 1, len(a), 3)
    if not np.isfinite(wall_b).all():
        raise ValueError(
            "Non-finite direct objective bore field at a gas-side endpoint"
        )
    b = np.concatenate((b, wall_b), axis=1)
    r = column_r
    # The overlapping gun cylinder supplies the wider vacuum region at the handoff.
    sel = z < 0.47 + column_shift
    pts = np.broadcast_arrays(z[sel, None, None], r[None, :, None], a[None, None, :])
    if gun_field is not None:
        wide = gun_field(np.stack(pts, axis=-1))
        t = np.clip((z[sel] - gun_exit_m) / 0.02, 0, 1)
        t = (t * t * (3 - 2 * t))[:, None, None, None]
        b[sel] = wide * (1 - t) + b[sel] * t
    keep = (z >= 0.449 + column_shift - (1e-14 if column_shift else 0)) & (
        z <= 1.601 + column_shift + (1e-14 if column_shift else 0)
    )
    return z[keep], r, a, b[keep], column_info


def build(level, order, *, column_manifest=None):
    from temsim.physics.bore_symmetry import project_winding
    from temsim.physics.hard_edge_lens import window_mask, windowed_field
    from tempfile import TemporaryDirectory
    from zipfile import ZIP_DEFLATED, ZipFile

    name = f"magnetic{level}-p{order}"
    receipt = read(OUT / (name + ".json"))
    field_file = OUT / (name + ".sol")
    if sha(field_file) != receipt["solution_sha256"]:
        raise ValueError("FEM solution checksum mismatch")
    mesh, space, u, H, _, mu, _, _, metadata = setup(level, order)
    u.Load(str(field_file))
    cfg = DEFAULTS["bore"]
    recipe, drives = inputs()
    symmetry = round_lens_symmetry(recipe, drives, cfg)
    edge = hard_edge_lens(recipe, drives, DEFAULTS.get("hard_edge"), column_manifest=column_manifest)
    parity = winding_half_turn(recipe, drives, cfg, receipt)
    if parity is not None:
        if edge is None:
            raise ValueError("Half-turn winding projection requires the hard-edge winding basis")
        edge["winding_half_turn"] = parity
    gun_exit_m = exit_from_tip_mm(recipe) * 0.001
    frame = {"gun_exit_m": gun_exit_m} if gun_exit_m != 0.45 else {}
    registration = {}
    field = mu_0 * mu * H
    gz, gr, ga, gun, overlap, shield_info = sample_gun(mesh, u, field, metadata, recipe, cfg)
    cz, cr, ca, column, column_info = sample_column(mesh, u, field, metadata, recipe, cfg, registration, overlap)

    def save(kind, z, r, values):
        path = OUT / f"{name}-{kind}.npz"
        from temsim.physics.bore_interpolation import CYLINDER_STENCIL
        provenance = {"cylinder_stencil": CYLINDER_STENCIL} if kind.startswith("column") else {}
        np.savez_compressed(path, z_m=z, radii_m=r, polar_field_T=values, **provenance,
                            field_sha=receipt["solution_sha256"], **frame)
        return path

    if symmetry is not None:
        gun = symmetry(gz, ga, gun)
        column = symmetry(cz, ca, column)
    if edge is not None:
        gun_native = save("gun-native", gz, gr, gun)
        column_native = save("column-native", cz, cr, column)
        gun.fill(0)
        column.fill(0)
        windows = {row["source"]: row for row in edge["windows"]}
        args = edge["shield_planes_from_tip_mm"], edge["edge_smoothing_mm"]
        basis = OUT / f"{name}-windings.npz"
        records = {}
        sum_u = np.zeros(space.ndof)
        with ZipFile(basis, "w", compression=ZIP_DEFLATED, allowZip64=True) as archive, TemporaryDirectory(dir=OUT) as work:
            from pathlib import Path
            stage = Path(work) / "component.npy"
            for key, component, component_h in linear_winding_solutions(mesh, space, mu, metadata, recipe, drives, order):
                print("Sampling hard-edge winding", key, flush=True)
                sum_u += component.vec.FV().NumPy()
                one_window = [windows[key]]
                gw, cw = window_mask(gz, one_window, *args), window_mask(cz, one_window, *args)
                carry_gun = np.any(gw) or np.any(cw[cz < gun_exit_m + .02])
                component_field = mu_0 * mu * component_h
                excitation = recipe, {k: drives[k] if k == key else 0. for k in drives}
                overlap = None
                if carry_gun:
                    _, _, _, g, overlap, _ = sample_gun(mesh, component, component_field, metadata, recipe, cfg, excitation)
                    if symmetry is not None:
                        g = symmetry(gz, ga, g)
                else:
                    g = None
                if np.any(cw):
                    _, _, _, c, _ = sample_column(mesh, component, component_field, metadata, recipe, cfg,
                                                  registration, overlap, excitation)
                    if symmetry is not None:
                        c = symmetry(cz, ca, c)
                else:
                    c = None
                record = records[key] = {"current_a": drives[key]}
                for kind, values, weights, output, grid in (("gun", g, gw, gun, (gz, gr, ga)),
                                                            ("column", c, cw, column, (cz, cr, ca))):
                    windowed = windowed_field(values, grid[0], grid[1], grid[2], weights) if np.any(weights) else None
                    if windowed is None:
                        continue
                    lo, hi, clipped = windowed
                    # An axial window commutes with rotation. Project its edge
                    # contribution too, then store and sum the same samples.
                    if parity is not None:
                        clipped = project_winding(clipped, parity["signs"][key])
                    output[lo:hi] += clipped
                    name_in_basis = f"{len(records)-1}_{kind}"
                    np.save(stage, clipped, allow_pickle=False)
                    archive.write(stage, name_in_basis + ".npy")
                    record[kind] = {"key": name_in_basis, "start": lo, "stop": hi}
        expected = u.vec.FV().NumPy()
        relative = float(np.linalg.norm(sum_u-expected) / max(np.linalg.norm(expected), 1.0))
        if relative > 1e-6:
            raise ValueError(f"The winding potentials do not reconstruct the full linear solve ({relative:g})")
        edge.update(basis_sha256=sha(basis), contributions=records, potential_superposition_relative_error=relative,
                    gun_native_sha256=sha(gun_native), column_native_sha256=sha(column_native))
    gun_file = save("gun", gz, gr, gun)
    column_file = save("column", cz, cr, column)
    write(name + "-bore.json", dict(
        solution_sha256=receipt["solution_sha256"],
        gun_table_sha256=sha(gun_file), column_table_sha256=sha(column_file),
        gun_interpolation="Periodic trilinear interpolation of the magnetic field table",
        column_dz_mm=cfg["column_axial_pitch_mm"], azimuth_nodes=len(ca),
        round_lens_symmetry=None if symmetry is None else symmetry.record,
        hard_edge_lens=edge, radius_mm=float(cr[-1] * 1000),
        **shield_info, **column_info, **frame,
    ))


if __name__ == "__main__":
    requested = refinement_arguments()
    build(requested.level, requested.order)
