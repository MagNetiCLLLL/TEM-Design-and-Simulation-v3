"""Total H magnetostatics in 3-D. Curl(T)=J, H=T-grad(u), div(B(H))=0.

T is a compact winding-current potential, zero outside the winding and its
enclosed window. It is not a free-space magnetic field. Its tangential curl
is the volumetric current density; no vacuum coil field is computed or added.
"""

from common import (
    excitation_file,
    DEFAULTS,
    OUT,
    inputs,
    read,
    refinement_arguments,
    write,
    sha,
)
import numpy as np
import ngsolve as ng
import psutil
from netgen.read_gmsh import ReadGmsh
from scipy.constants import mu_0


def winding_potential(mesh, meta, active_lifts=None):
    """Build T for all windings or just the selected lift regions."""
    x, y, z = ng.x, ng.y, ng.z
    radi = ng.sqrt(x * x + y * y)
    zero = ng.CoefficientFunction((0, 0, 0))
    terms = [zero]
    for index, src in enumerate(meta["lifts"][1:], start=1):
        if active_lifts is not None and index not in active_lifts:
            terms.append(zero)
            continue
        amp = src["amp"]
        if src["kind"] == "disk":
            term = (0, 0, amp)
        elif src["kind"] == "annulus":
            term = (0, 0, amp * (src["ro"] - 1000 * radi) / (src["ro"] - src["ri"]))
        else:
            a, b = src["direction"]
            v = 1000 * (-b * x + a * y)
            dz = z * 1000 - src["z"]
            side = src["side"]
            ramp = (
                1,
                (src["H"] + dz) / (src["H"] - src["h"]),
                (src["W"] - v) / (src["W"] - src["w"]),
                (src["H"] - dz) / (src["H"] - src["h"]),
                (src["W"] + v) / (src["W"] - src["w"]),
            )[side + 1]
            term = (a * amp * ramp, b * amp * ramp, 0)
        terms.append(ng.CoefficientFunction(term))
    return mesh.MaterialCF(
        {
            k: sum((terms[j] for j in ids), zero)
            for k, (_, ids) in meta["materials"].items()
        }
    )


def setup(level, order):
    ng.SetNumThreads(len(psutil.Process().cpu_affinity()))
    meta = read(OUT / f"mesh{level}.json")
    if "input_sha256" in meta and (
        meta["input_sha256"] != sha(OUT / "magnetic-input.json")
        or meta["excitation_sha256"] != sha(excitation_file())
    ):
        raise ValueError(
            "Regenerate this magnetic mesh for the current winding/material inputs"
        )
    native = OUT / f"mesh{level}.vol.gz"
    source = OUT / f"mesh{level}.msh"
    conversion = OUT / f"mesh{level}-conversion.json"
    if meta.get("mesh_format") in {
        "netgen-local-bisection",
        "netgen-circuit-interior-refinement",
        "netgen-lateral-air-extension",
        "netgen-gun-shield",
    }:
        if sha(native) != meta["sha256"]:
            raise ValueError("Local magnetic mesh differs from its refinement receipt")
    else:
        if sha(source) != meta["sha256"]:
            raise ValueError("Gmsh magnetic mesh differs from its geometry receipt")
        mapped = read(conversion) if conversion.is_file() else {}
        if (
            not native.exists()
            or mapped.get("gmsh") != meta["sha256"]
            or sha(native) != mapped.get("netgen")
        ):
            gm = ReadGmsh(str(source))
            gm.Save(str(native))
            write(conversion.name, dict(gmsh=meta["sha256"], netgen=sha(native)))
    mesh = ng.Mesh(str(native))
    T = winding_potential(mesh, meta)
    space = ng.H1(mesh, order=order, dirichlet="exterior")
    u = ng.GridFunction(space)
    H = T - ng.grad(u)
    h = ng.sqrt(H * H + 1e-16)
    recipe, _ = inputs()
    curves = {s["material"]: s["curve"] for s in recipe["solids"]}
    rel = {"air": 1.0}
    tangent = {"air": 1.0}
    energy = {"air": 0.5 * h * h}
    linear = material_model() == "linear"
    for name, curve in curves.items():
        if linear:
            # No saturation: the material only supplies a constant permeability.
            mu_r = material_relative_permeability(name, curve)
            rel[name] = ng.CoefficientFunction(mu_r)
            tangent[name] = ng.CoefficientFunction(mu_r)
            energy[name] = 0.5 * mu_r * h * h
            continue
        hx = curve["h_a_per_m"]
        by = curve["b_t"]
        # A vacuum-slope continuation is used by the Newton line search.
        # The converged peak and the fraction beyond the measured range are reported.
        knots = [hx[0], *hx, hx[-1] + 1e8, hx[-1] + 2e8]
        vals = list(np.array(by) / mu_0) + [
            by[-1] / mu_0 + 1e8,
            by[-1] / mu_0 + 2e8,
            by[-1] / mu_0 + 3e8,
        ]
        fun = ng.BSpline(2, knots, vals)
        rel[name] = fun(h) / h
        tangent[name] = fun.Differentiate()(h)
        energy[name] = fun.Integrate()(h)

    # Optional permeability per named field region (linear model only).
    region_mu = {}
    if linear:
        for region, mu_r in region_relative_permeability().items():
            labels = meta.get("named_regions", {}).get(region)
            if not labels:
                raise ValueError(f"No named mesh region {region!r} for a permeability override")
            region_mu.update({label: mu_r for label in labels})

    def material(data, kind):
        out = {}
        for k, (mat, _) in meta["materials"].items():
            if k in region_mu:
                mu_r = region_mu[k]
                out[k] = 0.5 * mu_r * h * h if kind == "energy" else ng.CoefficientFunction(mu_r)
            else:
                out[k] = data[mat]
        return mesh.MaterialCF(out)

    return (
        mesh,
        space,
        u,
        H,
        h,
        material(rel, "rel"),
        material(tangent, "tangent"),
        material(energy, "energy"),
        meta,
    )


def material_model():
    model = DEFAULTS["magnetic"].get("material_model", "nonlinear_bh")
    if model not in ("nonlinear_bh", "linear"):
        raise ValueError(f"Unknown magnetic material model {model!r}")
    return model


def linear_relative_permeability(curve):
    """Default constant relative permeability: the maximum secant B/(mu0 H) of the material's own curve."""
    h = np.asarray(curve["h_a_per_m"], float)
    b = np.asarray(curve["b_t"], float)
    keep = h > 0
    return float(np.max(b[keep] / (mu_0 * h[keep])))


def _permeability(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 1:
        raise ValueError(f"Relative permeability for {label} must be a finite number >= 1")
    return float(value)


def material_relative_permeability(name, curve):
    """Linear-model permeability of a material label; material names are only labels for the user.

    [magnetic.relative_permeability] in the FEM config overrides a label; otherwise
    the maximum secant of the label's B-H curve is used.
    """
    overrides = DEFAULTS["magnetic"].get("relative_permeability", {})
    if name in overrides:
        return _permeability(overrides[name], name)
    return linear_relative_permeability(curve)


def region_relative_permeability():
    """Linear-model permeability for named field regions, e.g. the gun's accelerator sleeve."""
    return {region: _permeability(value, region)
            for region, value in DEFAULTS["magnetic"].get("region_relative_permeability", {}).items()}


def linear_winding_solutions(mesh, space, mu, meta, recipe, drives, order, *, selected=None, residuals=None):
    """Yield independently excited winding potentials on one linear FEM matrix."""
    from excitation_field import _amplitudes
    from scipy.sparse import csr_matrix
    from symmetric_solve import SymmetricSolve

    if material_model() != "linear":
        raise ValueError("Per-winding hard edges require linear magnetic materials")
    free = space.FreeDofs()
    mask = np.asarray(list(free), bool)
    dx = ng.dx(intrules={ng.ET.TET: ng.IntegrationRule(ng.ET.TET, max(3, 2 * order))})
    g = ng.grad(space.TestFunction())
    a = ng.BilinearForm(space, symmetric=True)
    a += mu * (ng.grad(space.TrialFunction()) * g) * dx
    with ng.TaskManager():
        a.Assemble()
    try:
        direct = SymmetricSolve(reuse_factor=True)
    except (AttributeError, OSError):
        direct = None
    if direct is None:
        inverse = a.mat.Inverse(free, inverse="sparsecholesky")
        matrix = None
    else:
        values, cols, rows = a.mat.CSR()
        matrix = csr_matrix((values, cols, rows), shape=(space.ndof, space.ndof))[mask][:, mask].tocsr()
    index = 1
    try:
        for key, source in recipe["sources"].items():
            current = drives[key]
            if not current:
                continue
            expected = _amplitudes(key, source, current)
            block = meta["lifts"][index:index + len(expected)]
            if len(block) != len(expected) or any(
                row["kind"] != kind or not np.isclose(row["amp"], value, rtol=1e-12, atol=1e-9)
                for row, (kind, value) in zip(block, expected)
            ):
                raise ValueError(f"Mesh lifts differ from the excitation of {key}")
            if selected is not None and key not in selected:
                index += len(expected)
                continue
            T = winding_potential(mesh, meta, set(range(index, index + len(expected))))
            index += len(expected)
            rhs = ng.LinearForm(space)
            rhs += mu * (T * g) * dx
            with ng.TaskManager():
                rhs.Assemble()
            u = ng.GridFunction(space)
            if direct is None:
                u.vec.data = inverse * rhs.vec
            else:
                b = rhs.vec.FV().NumPy()[mask]
                u.vec.FV().NumPy()[mask] = direct.solve_fixed(matrix, b)
            if residuals is not None:
                residual = rhs.vec.CreateVector()
                residual.data = a.mat * u.vec - rhs.vec
                residuals[key] = float(np.linalg.norm(residual.FV().NumPy()[mask]) /
                                       np.linalg.norm(rhs.vec.FV().NumPy()[mask]))
            yield key, u, T - ng.grad(u)
        if index != len(meta["lifts"]):
            raise ValueError("Unassigned native winding lifts")
    finally:
        if direct is not None and not direct.first:
            direct.release(direct.factored_upper if direct.factored_upper is not None else matrix)


def solve(level, order, *, reuse_factor=False, inexact_newton=False, relative_tolerance=None):
    target = DEFAULTS["magnetic"]["relative_residual"] if relative_tolerance is None else relative_tolerance
    if not 0 < target < 1:
        raise ValueError("Expected a relative nonlinear residual target between zero and one")
    mesh, space, u, H, h, mu, diff, W, meta = setup(level, order)
    print("dofs", space.ndof, "elements", mesh.ne, flush=True)
    v = space.TestFunction()
    du = space.TrialFunction()
    g = ng.grad(v)
    d = ng.grad(du)
    a = ng.BilinearForm(space, symmetric=True)
    rule = ng.IntegrationRule(ng.ET.TET, max(3, 2 * order))
    dx = ng.dx if order == 1 else ng.dx(intrules={ng.ET.TET: rule})
    damping = ng.Parameter(0.0)
    longitudinal = (
        diff if order == 1 else ng.IfPos(damping * mu - diff, damping * mu, diff)
    )
    a += (mu * (d * g) + (longitudinal - mu) * (H * d) * (H * g) / (h * h)) * dx
    rhs = ng.LinearForm(space)
    rhs += mu * (H * g) * dx
    name = f"magnetic{level}-p{order}"
    history = []
    linear_history = []
    free = space.FreeDofs()
    mask = np.asarray(list(free), bool)
    direct = None
    if order > 1:
        from scipy.sparse import csr_matrix
        from symmetric_solve import SymmetricSolve

        try:
            direct = SymmetricSolve(reuse_factor=reuse_factor)
        except (AttributeError, OSError):
            print("Using the native symmetric sparse factorization", flush=True)

    def residual():
        rhs.Assemble()
        return np.linalg.norm(rhs.vec.FV().NumPy()[mask])

    with ng.TaskManager():
        start = residual()
        partial = OUT / (name + ".partial.sol")
        partial_meta = OUT / (name + ".partial.json")
        identity = dict(
            mesh_sha256=meta["sha256"],
            order=order,
            recipe_sha256=sha(OUT / "magnetic-input.json"),
        )
        if (
            partial.is_file()
            and partial_meta.is_file()
            and read(partial_meta) == identity
        ):
            u.Load(str(partial))
        elif order > 1 and (OUT / f"magnetic{level}-p1.sol").is_file():
            seed = ng.GridFunction(ng.H1(mesh, order=1, dirichlet="exterior"))
            seed.Load(str(OUT / f"magnetic{level}-p1.sol"))
            u.Set(seed)
            if level > 1 and (OUT / "magnetic1-p2.sol").is_file() and order == 2:
                # Transfer the converged order correction while retaining the new
                # mesh's own first-order material equilibrium near curved interfaces.
                coarse = ng.Mesh(str(OUT / "mesh1.vol.gz"))
                fine_order = ng.GridFunction(
                    ng.H1(coarse, order=2, dirichlet="exterior")
                )
                low_order = ng.GridFunction(
                    ng.H1(coarse, order=1, dirichlet="exterior")
                )
                fine_order.Load(str(OUT / "magnetic1-p2.sol"))
                low_order.Load(str(OUT / "magnetic1-p1.sol"))
                correction = fine_order - low_order
                vertices = np.array([v.point for v in mesh.vertices])
                edges = np.array([[v.nr for v in edge.vertices] for edge in mesh.edges])
                if len(vertices) + len(edges) != space.ndof:
                    raise ValueError("Unsupported quadratic basis ordering")
                cv = correction(coarse(*vertices.T)).ravel()
                edge_basis = ng.GridFunction(space)
                edge_basis.vec.FV().NumPy()[len(vertices) :] = 1.0
                values = u.vec.FV().NumPy()
                values[: len(vertices)] += cv
                for j in range(0, len(edges), 20000):
                    part = edges[j : j + 20000]
                    mid = vertices[part].mean(axis=1).T
                    evaluated = correction(coarse(*mid)).ravel()
                    scale = edge_basis(mesh(*mid)).ravel()
                    if not np.isfinite(evaluated).all() or np.min(abs(scale)) < 0.01:
                        raise ValueError("Invalid correction at a quadratic edge")
                    values[len(vertices) + j : len(vertices) + j + len(part)] += (
                        evaluated - cv[part].mean(axis=1)
                    ) / scale
                values[~mask] = 0.0
        elif level > 1 and (OUT / "magnetic1-p1.sol").is_file():
            coarse = ng.Mesh(str(OUT / "mesh1.vol.gz"))
            seed = ng.GridFunction(ng.H1(coarse, order=1, dirichlet="exterior"))
            seed.Load(str(OUT / "magnetic1-p1.sol"))
            points = np.array([v.point for v in mesh.vertices])
            sampled = seed(coarse(*points.T)).ravel()
            u.vec.FV().NumPy()[: len(sampled)] = sampled
        for it in range(140):
            norm = residual()
            err = norm / start if start else norm
            print(it, "relative residual", err, flush=True)
            terminal_linear_ok = (
                not inexact_newton
                or not linear_history
                or linear_history[-1]["true_relative_residual"] <= 1e-7
                or linear_history[-1]["method"] == "direct"
            )
            if err < target and terminal_linear_ok:
                break
            # Limit large Newton updates at the knee of a B-H curve. Only the
            # search direction is regularised; the tested residual always uses
            # the exact piecewise-linear constitutive curve.
            damping.Set(min(0.18, 2.5 * np.sqrt(err)) if err > 1e-5 else 0.0)
            a.Assemble()
            step = u.vec.CreateVector()
            if direct is None:
                inverse = a.mat.Inverse(free, inverse="sparsecholesky")
                step.data = inverse * rhs.vec
                del inverse
            else:
                values, cols, rows = a.mat.CSR()
                sparse = csr_matrix(
                    (values, cols, rows), shape=(space.ndof, space.ndof)
                )
                free_matrix = sparse[mask][:, mask].tocsr()
                step.FV().NumPy()[:] = 0.0
                # An early inexact Newton direction must still decrease the
                # exact constitutive energy. Tighten the PCG forcing term as
                # the nonlinear residual falls; the terminal solves are exact
                # to the original linear tolerance before physical admission.
                eta = (
                    min(0.05, 0.25 * np.sqrt(err))
                    if inexact_newton and err > 1e-5
                    else 1e-7
                )
                step.FV().NumPy()[mask] = direct.solve(
                    free_matrix,
                    rhs.vec.FV().NumPy()[mask],
                    relative_tolerance=eta,
                )
                linear_history.append(
                    dict(
                        iteration=it,
                        method=direct.last_linear_method,
                        forcing_tolerance=float(eta),
                        true_relative_residual=direct.last_linear_residual,
                    )
                )
            old = u.vec.CreateVector()
            old.data = u.vec
            direction = float(ng.InnerProduct(step, rhs.vec))
            if not np.isfinite(direction) or direction <= 0:
                raise ValueError("The Newton update is not a descent direction")
            w0 = ng.Integrate(W, mesh, order=max(3, 2 * order))
            for j in range(26):
                scale = 2.0**-j
                u.vec.data = old + scale * step
                cost = ng.Integrate(W, mesh, order=max(3, 2 * order))
                energy_ok = cost <= w0 - 1e-4 * scale * direction
                rounding = abs(cost - w0) <= 1e-13 * max(1.0, abs(w0))
                if energy_ok or (
                    (order == 1 or rounding) and residual() / start < err * 0.9
                ):
                    break
            else:
                raise RuntimeError("Nonlinear line search failed")
            history.append([it, float(err), scale, float(cost)])
            print("accepted step", scale, "energy", cost, flush=True)
            temporary = OUT / (name + ".next.sol")
            u.Save(str(temporary))
            temporary.replace(OUT / (name + ".partial.sol"))
            write(partial_meta.name, identity)
        else:
            raise RuntimeError("Nonlinear solve did not converge")
        if direct is not None and not direct.first:
            direct.release(free_matrix)
        u.Save(str(OUT / (name + ".sol")))
        peaks = {}
        curves = {solid["material"]: solid["curve"] for solid in inputs()[0]["solids"]}
        for mat, curve in curves.items():
            flag = mesh.MaterialCF(
                {k: float(group == mat) for k, (group, _) in meta["materials"].items()}
            )
            vol = ng.Integrate(flag, mesh)
            above = ng.Integrate(
                flag * ng.IfPos(h - curve["h_a_per_m"][-1], 1.0, 0.0),
                mesh,
                order=2 * order,
            )
            peaks[mat] = dict(volume_m3=vol, outside_table_fraction=above / vol)
    write(
        name + ".json",
        dict(
            mesh_sha256=meta["sha256"],
            solution_sha256=sha(OUT / (name + ".sol")),
            order=order,
            dofs=space.ndof,
            relative_residual=float(err),
            iterations=history,
            linear_solves=linear_history,
            constitutive_range=peaks,
            formulation="3-D full H; volumetric winding curl(T)=J",
            material_model=material_model(),
            linear_relative_permeability=({solid["material"]: material_relative_permeability(solid["material"], solid["curve"])
                                           for solid in inputs()[0]["solids"]}
                                          if material_model() == "linear" else None),
            region_relative_permeability=(region_relative_permeability() if material_model() == "linear" else None),
        ),
    )


if __name__ == "__main__":
    requested = refinement_arguments()
    solve(requested.level, requested.order)
