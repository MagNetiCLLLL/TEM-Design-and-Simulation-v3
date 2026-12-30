"""Transverse magnetostatic FEM for the post-column prism and M12 carriers.

The prism section uses radial X outward and vertical Y upward. Positive
through-page current points opposite the beam. In a straight M12 the local
right-handed X, Y, Z basis has Z downstream and X inward. The sections
describe the magnet body, not its longitudinal fringe or the winding ends.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import math
import tomllib

import numpy as np
from scipy.constants import mu_0

from temsim.paths import project_root


@dataclass(frozen=True)
class Section:
    key: str
    material: str
    xy_mm: np.ndarray
    turns: float  # signed ampere-turns per unit drive current


def _section(key, points, turns=None):
    xy = np.asarray(points, dtype=float)
    x, y = xy.T
    area = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    if not np.isfinite(area) or abs(area) < 1.0e-8:
        raise ValueError("Degenerate spectrometer section")
    if area < 0.0:
        xy = xy[::-1].copy()
    xy.flags.writeable = False
    return Section(key, "iron" if turns is None else "copper", xy, turns or 0.0)


def _box(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _prism(spec, part):
    r = part["prism_radius_mm"]
    if not math.isfinite(r) or r <= 0:
        raise ValueError("Expected a positive prism radius")
    half = part["pole_gap_mm"] / 2
    taper = half * part["prism_radial_field_index"] / r
    w, h = spec["yoke_half_width_mm"], spec["yoke_half_height_mm"]
    u, v = w - spec["return_thickness_mm"], h - spec["return_thickness_mm"]
    a, b = spec["shoe_half_width_mm"], spec["shoe_back_mm"]
    c, d = spec["neck_half_width_mm"], spec["neck_start_mm"]
    x0, x1 = spec["coil_x_mm"]
    y0, y1 = spec["coil_y_mm"]
    if not (
        0 < part["radial_clear_half_width_mm"] < a < u < w < r
        and 0 < c < min(a, x0)
        and x0 < x1 < u
        and 0 < half - abs(taper) * a <= half + abs(taper) * a < b < d < y0 < y1 < v < h
    ):
        raise ValueError("Incompatible EELS pole gap, winding window or return")
    pole = np.array(
        [
            [-a, half - a * taper],
            [a, half + a * taper],
            [a, b],
            [c, d],
            [c, v],
            [u, v],
            [w, v],
            [w, h],
            [-w, h],
            [-w, v],
            [-u, v],
            [-c, v],
            [-c, d],
            [-a, b],
        ]
    )
    for row, sign in (("upper", 1), ("lower", -1)):
        yield _section("pole_" + row, pole * [1, sign])
        for side, s in (("left", -1), ("right", 1)):
            yield _section(f"coil_{row}_{side}", _box(x0, x1, y0, y1) * [s, sign], -s * spec["turns"])
    for side, s in (("left", -1), ("right", 1)):
        yield _section("return_" + side, _box(u, w, -v, v) * [s, 1])


def _m12(spec, part, order):
    r, outer = part["mechanical_bore_radius_mm"], spec["outer_radius_mm"]
    a, b = spec["tip_half_width_mm"], spec["tip_back_mm"]
    c, h = spec["tip_back_half_width_mm"], spec["neck_half_width_mm"]
    end = spec["neck_end_mm"]
    x0, x1 = spec["coil_x_mm"]
    y0, y1 = spec["coil_y_mm"]
    delta = math.pi / 12
    if not (
        0 < r < b < x0 < x1 < end < outer * math.cos(delta)
        and outer < part["mechanical_outer_radius_mm"]
        and 0 < h < y0 < y1 < x0 * math.tan(delta)
        and 0 < a < r * math.tan(delta)
        and h < c < b * math.tan(delta)
    ):
        raise ValueError("Incompatible M12 pole, winding window or housing")
    edge = end * math.tan(delta)
    angles = np.linspace(-delta, delta, 7)
    arc = outer * np.stack((np.cos(angles), np.sin(angles)), axis=1)
    pole = np.array(
        [
            [r, -a],
            [b, -c],
            [b, -h],
            [end, -h],
            [end, -edge],
            *arc,
            [end, edge],
            [end, h],
            [b, h],
            [b, c],
            [r, a],
        ]
    )
    for k in range(12):
        phi = k * math.pi / 6
        s, t = math.sin(phi), math.cos(phi)
        rot = np.array([[t, s], [-s, t]])
        yield _section(f"pole_{k + 1:02d}", pole @ rot)
        excitation = math.sin(order * phi)
        turns = spec["turns"] * excitation if abs(excitation) > 1.0e-12 else 0.0
        for label, sign in (("plus", 1), ("minus", -1)):
            yield _section(
                f"coil_{k + 1:02d}_{label}", (_box(x0, x1, y0, y1) * [1, sign]) @ rot, turns * sign
            )


def _inputs(kind):
    if kind not in ("prism", "quad", "sext"):
        raise ValueError("Unknown spectrometer magnet")
    root = project_root() / "configs"
    return (
        kind,
        (root / "physics/eels_magnets.toml").read_bytes(),
        (root / "subassemblies/energy_filter.toml").read_bytes(),
    )


def inputs_sha256():
    """Identity of the current EELS calibration and assembly, without solving."""
    _, recipe, assembly = _inputs("prism")
    return sha256(recipe + assembly).hexdigest()


@lru_cache(maxsize=6)
def _spec(recipe):
    spec = tomllib.loads(recipe.decode("utf8"))
    if spec["schema"] != "eels-transverse-v1" or not 1 < spec["relative_permeability"] < 1.0e6:
        raise ValueError("Invalid EELS linear magnet recipe")
    for group in ("prism", "m12"):
        n = spec[group]["turns"]
        if type(n) is not int or n <= 0:
            raise ValueError("Expected a positive integral winding count")
    return spec


def _sections(kind, spec, part):
    if kind == "prism":
        return tuple(_prism(spec["prism"], part))
    if kind in ("quad", "sext"):
        return tuple(_m12(spec["m12"], part, 2 if kind == "quad" else 3))
    raise ValueError("Unknown spectrometer magnet")


def part_sections(kind, part):
    """Apply the FEM construction rules to an uncommitted mechanical part."""
    recipe = (project_root() / "configs/physics/eels_magnets.toml").read_bytes()
    return _sections(kind, _spec(recipe), part)


@lru_cache(maxsize=6)
def _geometry(kind, recipe, assembly):
    spec = _spec(recipe)
    parts = {p["key"]: p for p in tomllib.loads(assembly.decode("utf8"))["parts"]}
    if kind == "prism":
        part = parts["energy_filter_tapered_prism"]
        radius = 0.96 * part["pole_gap_mm"] / 2
    else:
        carriers = [parts[f"energy_filter_multipole_{k:02d}"] for k in range(1, 11)]
        part = carriers[0]
        if any(
            p["pole_zero_angle_deg"] != 0.0
            or p["mechanical_bore_radius_mm"] != part["mechanical_bore_radius_mm"]
            or p["mechanical_outer_radius_mm"] != part["mechanical_outer_radius_mm"]
            for p in carriers
        ):
            raise ValueError("The ten EELS carriers require one transverse section")
        radius = 0.96 * part["mechanical_bore_radius_mm"]
    return _sections(kind, spec, part), spec["relative_permeability"], radius


def sections(kind):
    """Return the same counterclockwise iron and winding outlines used by FEM."""
    return _geometry(*_inputs(kind))[0]


def _mesh(ng, bodies, refinement, bore_mm):
    from netgen.geom2d import SplineGeometry
    from netgen.meshing import MeshingParameters

    # Shared edges between backs and poles are a single FE interface. Give
    # every winding leg its own domain to check areas and signed drive.
    geo = SplineGeometry()
    nodes, edges = {}, {}
    geo.SetMaterial(1, "air")
    scale = float(max(np.abs(p.xy_mm).max() for p in bodies))
    pitch = scale / (24.0 * 2**refinement)
    for domain, body in enumerate(bodies, 2):
        geo.SetMaterial(domain, body.key)
        geo.SetDomainMaxH(domain, pitch)
        ring = []
        for point in body.xy_mm:
            key = tuple(np.round(point, 10))
            if key not in nodes:
                # Resolve the high flux curvature at both corners of each
                # M12 pole tip independently of the larger yoke panels.
                tip = bore_mm is not None and np.linalg.norm(point) < 1.1 * bore_mm
                nodes[key] = geo.AppendPoint(*key, maxh=pitch / 6 if tip else pitch)
            ring.append(nodes[key])
        for i, j in zip(ring, ring[1:] + ring[:1]):
            if (j, i) in edges:
                edges[j, i][1] = domain
            else:
                edges[i, j] = [domain, 1]
    for (i, j), (left, right) in edges.items():
        geo.Append(["line", i, j], leftdomain=left, rightdomain=right, maxh=pitch)
    bound = 4 * scale
    geo.AddRectangle((-bound, -bound), (bound, bound), bc="far")
    mp = MeshingParameters(maxh=scale / 3, grading=0.22)
    if bore_mm is not None:
        mp.RestrictH(0.0, 0.0, 0.0, pitch / 3)
    mesh = ng.Mesh(geo.GenerateMesh(mp))
    if mesh.dim != 2 or set(mesh.GetMaterials()) != {"air", *(body.key for body in bodies)}:
        raise ValueError("The spectrometer mesh dropped a material region")
    return mesh, scale, pitch


@dataclass(frozen=True)
class Magnet:
    kind: str
    sections: tuple[Section, ...]
    coeff_t_per_a: np.ndarray
    _solution: object
    _scale: float
    _metadata: dict

    def report(self):
        """Return JSON-compatible provenance, convergence and field calibration."""
        return dict(self._metadata, coeff_t_per_a=self.coeff_t_per_a.tolist())

    def field(self, x_mm, y_mm):
        """Direct FEM Bx, By in T per supply ampere at Cartesian coordinates."""
        import ngsolve as ng

        x, y = np.broadcast_arrays(np.asarray(x_mm, float), np.asarray(y_mm, float))
        if not np.isfinite(x + y).all() or np.any(np.maximum(abs(x), abs(y)) >= 4 * self._scale):
            raise ValueError("Field query outside the magnetostatic mesh")
        points = self._solution.space.mesh(x.ravel(), y.ravel())
        dx, dy = np.asarray(ng.grad(self._solution)(points)).reshape(-1, 2).T
        return dy.reshape(x.shape), -dx.reshape(x.shape)

    def grid(self, n=201):
        """X and Y axes in mm, then Bx and By [y,x] in T/A, including the iron."""
        axis = np.linspace(-1.1 * self._scale, 1.1 * self._scale, n)
        return axis, axis, *self.field(axis[None, :], axis[:, None])


def _coefficients(kind, az, radius):
    """Continue the solved harmonic vacuum potential inside a source-free disk.

    By+iBx = sum c[k] (x+i y)^k where x and y are in mm. Reflection about
    the pole plane removes skew terms. Sampling a sinusoidal drive on the
    twelve poles admits orders 12j ± n, including the non-ideal aliases.
    """
    phi = 2 * math.pi * np.arange(1024) / 1024
    points = az.space.mesh(radius * np.cos(phi), radius * np.sin(phi))
    values = np.asarray(az(points)).ravel()
    orders = np.arange(1, 25)
    coeff = -2 * orders * (np.fft.rfft(values).real[orders] / len(phi)) / radius**orders
    if kind != "prism":
        n = 2 if kind == "quad" else 3
        coeff[~np.isin(orders % 12, (n, 12 - n))] = 0.0
    coeff.flags.writeable = False
    return coeff


def _certify(magnet, radius):
    """Check held-out polar samples against the unprojected P3 solution."""
    r = np.arange(1, 9) * radius / 8
    z = r[:, None] * np.exp(2j * np.pi * (np.arange(97) + 0.25) / 97)
    bx, by = magnet.field(z.real, z.imag)
    reference = by + 1j * bx
    predicted = np.polynomial.polynomial.polyval(z, magnet.coeff_t_per_a)
    err = abs(predicted - reference)
    peak = float(np.max(np.max(err, axis=1) / np.max(abs(reference), axis=1)))
    if not peak < 0.01:
        raise ValueError("Spectrometer harmonic field failed the FEM cross-check")
    return dict(
        validation_samples=z.size,
        max_error_over_ring_peak=peak,
        relative_l2_error=float(np.linalg.norm(err) / np.linalg.norm(reference)),
    )


@lru_cache(maxsize=6)
def _solve(kind, recipe, assembly, refinement):
    import ngsolve as ng

    bodies, mu_r, radius = _geometry(kind, recipe, assembly)
    mesh, scale, pitch = _mesh(ng, bodies, refinement, None if kind == "prism" else radius / 0.96)
    mu_inv = mesh.MaterialCF({b.key: 1.0 / mu_r for b in bodies if b.material == "iron"}, default=1.0)
    areas = dict(zip(mesh.GetMaterials(), ng.Integrate(1.0, mesh, region_wise=True)))
    current = {}
    for body in bodies:
        x, y = body.xy_mm.T
        area = 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
        if not math.isclose(areas[body.key], area, rel_tol=1.0e-8):
            raise ValueError("A winding or magnetic body changed area during meshing")
        if body.material == "copper":
            current[body.key] = body.turns / area
    balance = float(sum(j * areas[name] for name, j in current.items()))
    if abs(balance) > 1.0e-7:
        raise ValueError("Unbalanced winding currents")
    # For millimetre coordinates and Az in T mm, dAz/dx has units of T.
    # The weak RHS uses 1000 mu0 times J in A/mm².
    j = mesh.MaterialCF(current, default=0.0)
    space = ng.H1(mesh, order=3, dirichlet="far")
    u, v = space.TnT()
    a = ng.BilinearForm(space, symmetric=True)
    a += mu_inv * ng.grad(u) * ng.grad(v) * ng.dx
    f = ng.LinearForm(space)
    f += 1.0e3 * mu_0 * j * v * ng.dx
    a.Assemble()
    f.Assemble()
    az = ng.GridFunction(space)
    az.vec.data = a.mat.Inverse(space.FreeDofs(), inverse="sparsecholesky") * f.vec
    residual = f.vec.CreateVector()
    residual.data = f.vec - a.mat * az.vec
    residual.data = ng.Projector(space.FreeDofs(), True) * residual
    error = float(ng.Norm(residual) / ng.Norm(f.vec))
    if not error < 1.0e-7:
        raise ValueError("Magnetostatic FEM did not converge")
    c = _coefficients(kind, az, radius)
    # The M12 pole corners produce higher orders close to the extraction
    # circle. Restrict transport to a checked inner disk, distinct from both
    # the mechanical bore and the harmonic extraction radius.
    safe_radius = radius if kind == "prism" else radius * 0.70
    metadata = dict(
        kind=kind,
        schema="eels-transverse-v1",
        mesh_triangles=mesh.ne,
        solver="NGSolve H1 transverse Az, straight section, zero Az on outer box",
        order=3,
        dofs=space.ndof,
        refinement=refinement,
        relative_residual=error,
        relative_permeability=mu_r,
        turns_per_coil=_spec(recipe)["prism" if kind == "prism" else "m12"]["turns"],
        iron_domains=len(bodies) - len(current),
        copper_domains=len(current),
        net_ampere_turns=balance,
        max_iron_pitch_mm=pitch,
        half_box_mm=4 * scale,
        contour_radius_mm=radius,
        expansion_radius_mm=safe_radius,
        central_by_t_per_a=float(c[0]),
        gradient_t_m_per_a=float(c[1] * 1.0e3),
        sextupole_t_m2_per_a=float(c[2] * 1.0e6),
        inputs_sha256=sha256(recipe + assembly).hexdigest(),
    )
    result = Magnet(kind, bodies, c, az, scale, metadata)
    metadata.update(_certify(result, safe_radius))
    return result


def solve_magnet(kind, refinement=0):
    """Solve for one drive ampere. Refinement 1 halves the material mesh pitch."""
    if type(refinement) is not int or refinement not in (0, 1):
        raise ValueError("Expected refinement 0 or 1")
    return _solve(*_inputs(kind), refinement)
