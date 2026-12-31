"""Post-specimen round-lens fields on the selected FEM instrument.

The archived 3-D bore grid ends inside a symmetric objective. Continue its
axial field by reflection after verifying the pole sections and overlap.
Use a joint axisymmetric A-phi solve for the four downstream lenses with
the recorded permeability, return iron, winding packs and hard-edge windows.
All distances in the public interface are millimetres from the emitting tip.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import spsolve

from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import input_file, load_profile, validate_active_fem_profile, validate_gun_handoff
from temsim.magnetic_materials import MU0
from temsim.module_manifest import read_document
from temsim.physics.condenser_geometry_study import Pack
from temsim.physics.hard_edge_lens import installed_column_parts, lens_windows, window_mask, decay_length_mm
from temsim.physics.nonlinear_magnetostatics import prepared_mesh


LENSES = {"OL": "objective_lens", "DL": "diffraction_lens", "IL": "intermediate_lens",
          "P1": "projector_lens_1", "P2": "projector_lens_2"}


@dataclass(frozen=True)
class ProjectorField:
    z_mm: np.ndarray
    names: tuple[str, ...]
    bz_t_per_a: np.ndarray
    currents_a: np.ndarray
    meta: dict
    radii_mm: np.ndarray
    bz_t_per_a_r: np.ndarray


def _axis(edges, bands, coarse, padding):
    """Snap all interfaces before refinement. Grade air beyond the iron."""
    cuts = np.unique(np.round([*edges, *(p for a, b, _ in bands for p in (a, b))], 9))
    core = []
    for low, high in zip(cuts, cuts[1:]):
        h = min([coarse] + [step for lo, hi, step in bands if lo < (low+high)/2 < hi])
        core.append(np.linspace(low, high, max(1, int(np.ceil((high-low)/h)))+1)[:-1])
    air = np.geomspace(1., 1.+padding, 29) - 1.
    left = cuts[0]-air[:0:-1] if cuts[0] > 0 else []
    return np.concatenate([left, *core, cuts[-1]+air])*.001


def _partition(spec, packs, pitch_mm, padding_mm):
    """Original interface-snapped partition for mesh export and resolution studies."""
    zr = np.vstack([row["zr_mm"] for row in spec["iron"].values()])
    radial = [0., *zr[:, 1], *(v for group in packs for p in group for v in (p.inner, p.outer))]
    axial = [*zr[:, 0], *(v for group in packs for p in group for v in (p.start, p.stop))]
    # Resolve the small objective bore more tightly than the projector stack.
    rbands = [(0., 30., pitch_mm), (0., 4., pitch_mm/3)]
    zbands = []
    for name in LENSES:
        (a, b), radius = spec["gaps"][name]
        zbands.append((a-radius, b+radius, pitch_mm/3 if name == "OL" else pitch_mm))
    r = _axis(radial, rbands, 3*pitch_mm, padding_mm)
    z = _axis(axial, zbands, 3*pitch_mm, padding_mm)
    return r, z


def _round_solution(matrix, rhs, identity):
    """Only reuse a fixed-mesh solution that passes the original five residual tests."""
    from . import projector_mesh, projector_session

    path = None
    if identity is not None and projector_session.active():
        path = projector_session.session_file(
            ("round-v1", identity, projector_mesh.ROUND_PARTITION_SHA256), kind="round")
    solution = projector_session.read_round(path, rhs.shape)
    norm = np.linalg.norm(rhs, axis=0)
    if solution is not None:
        residuals = np.linalg.norm(matrix @ solution-rhs, axis=0)/norm
        if np.all(residuals < 1.e-7):
            print("Reusing verified round projector unit potentials", flush=True)
            return solution, residuals
    solution = spsolve(matrix, rhs)
    residuals = np.linalg.norm(matrix @ solution-rhs, axis=0)/norm
    if not np.isfinite(solution).all() or not np.all(residuals < 1.e-7):
        raise ValueError("The projector magnetostatic solve did not converge")
    projector_session.write_round(path, solution)
    return solution, residuals


@lru_cache(maxsize=2)
def _solve(recipe_json, pitch_mm, padding_mm, *, fixed=False):
    """Five right-hand sides share one P1 triangular mesh and reluctivity matrix."""
    from matplotlib.path import Path
    from . import projector_mesh

    spec = json.loads(recipe_json)
    packs = [[Pack(**p) for p in spec["packs"][name]] for name in LENSES]
    sections = spec["iron"]
    if fixed:
        lock = projector_mesh.load()
        r, z = lock["r_m"], lock["z_m"]
    else:
        r, z = _partition(spec, packs, pitch_mm, padding_mm)
    mesh = prepared_mesh(tuple(r), tuple(z))
    identity = dict(mesh_id="experimental", nodes_rz=[len(r), len(z)], pitch_mm=pitch_mm, padding_mm=padding_mm)
    if fixed:
        identity = projector_mesh.verify_round(lock, mesh, recipe_json, LENSES, pitch_mm, padding_mm)
    rr, zz = mesh.centres.T
    points = mesh.centres[:, ::-1]
    mu = np.ones(len(rr))
    for row in sections.values():
        contour = Path(np.asarray(row["zr_mm"])*.001)
        inside = contour.contains_points(points)
        if np.any(inside & (mu != 1) & (mu != row["mu_r"])):
            raise ValueError("Overlapping magnetic bodies have conflicting permeability")
        mu[inside] = row["mu_r"]
    rhs, active = [], []
    for group in packs:
        j = sum(p.density(rr, zz) for p in group)
        if np.any((mu != 1) & (j != 0)):
            raise ValueError("An excitation pack intersects the magnetic return")
        if fixed:
            active.append(np.flatnonzero(j))
        rhs.append(mesh.forcing(j)[mesh.free])
    if fixed:
        projector_mesh.verify_partition(mu, active)
    rhs = np.column_stack(rhs)
    local = np.einsum("tqci,tqcj,tq,t->tij", mesh.curl, mesh.curl, mesh.weights, 1/(MU0*mu))
    matrix = mesh.assemble_matrix(local)[mesh.free][:, mesh.free]
    solution, residuals = _round_solution(matrix, rhs, identity if fixed else None)
    # Recover Bz=(1/r)*d(r A_phi)/dr across the projector bore. Include two
    # extra FEM rows outside the 10 mm aperture to avoid edge derivatives.
    nr = np.searchsorted(r, .010)+3
    a = np.zeros((nr, len(z), len(LENSES)))
    a[1:, 1:-1] = solution[:(nr-1)*(len(z)-2)].reshape(nr-1, len(z)-2, -1)
    bz = np.gradient(a, r[:nr], axis=0, edge_order=2)
    bz[0] *= 2
    bz[1:] += a[1:]/r[1:nr, None, None]
    return z*1000., r[:nr]*1000., bz, dict(relative_residuals=residuals.tolist(), **identity)


def _extract(profile, *, _verified=None):
    if _verified is None:
        receipt = validate_active_fem_profile(profile)
        origin = validate_gun_handoff(profile)
    else:
        receipt, origin, parts = _verified
    geometry = load_profile(input_file(profile, "geometry_recipe"))
    solution = load_profile(input_file(profile, "solution_receipt"))
    if (geometry["current_A"] != profile["current_A"] or geometry["installed_geometry"] != profile["installed_geometry"]
            or solution["solution_sha256"] != profile["solution_sha256"]
            or receipt["recipe_sha256"] != profile["assets"]["geometry_recipe"]["sha256"]):
        raise ValueError("Projector geometry or currents differ from the FEM reference")
    if solution["material_model"] != "linear" or solution["region_relative_permeability"]:
        raise ValueError("Projector superposition requires the verified linear material model")
    edge = receipt["hard_edge_lens"]
    if (not profile["refinement"]["hard_edge"]["enabled"]
            or any(v != edge[k] for k, v in profile["refinement"]["hard_edge"].items() if k != "enabled")):
        raise ValueError("The magnetic field support settings differ from the FEM reference")
    recipe = geometry["recipe"]
    if _verified is None:
        parts = installed_column_parts(*(read_document(input_file(profile, k))
                                         for k in ("column_manifest", "recording_manifest")))
    packs, windows, gaps, currents = {}, {}, {}, []
    for short, lens in LENSES.items():
        sources = {k: dict(s, current_A=1.) for k, s in recipe["sources"].items() if k.split("/")[0] == lens}
        values = {profile["current_A"][key] for key in sources}
        if len(sources) != (2 if short == "OL" else 1) or len(values) != 1:
            raise ValueError(f"Missing or inconsistent series windings for {short}")
        currents.append(float(values.pop()))
        packs[short] = []
        for source in sources.values():
            if source["kind"] != "round" or len(source["intervals"]) != 1:
                raise ValueError(f"Expected a round winding for {short}")
            pack = Pack(*source["intervals"][0], source["inner"], source["outer"], source["turns"])
            packs[short].append(asdict(pack))
        rows = lens_windows(parts, sources, origin, edge["residual_fraction"])
        if currents[-1] and any(row not in edge["windows"] for row in rows):
            raise ValueError(f"Window mismatch in {short}")
        windows[short] = rows[0]
        gaps[short] = ([p-origin for p in rows[0]["gap_from_tip_mm"]], rows[0]["bore_radius_mm"])
    if not np.isfinite(currents).all() or currents[0] == 0:
        raise ValueError("Need finite signed currents and a powered objective")
    lo, hi = windows["OL"]["window_from_tip_mm"]
    if any(lo < plane < hi for plane in edge["shield_planes_from_tip_mm"]):
        raise ValueError("Cannot reflect an objective interrupted by a shield")
    for row in edge["windows"]:
        a, b = row["window_from_tip_mm"]
        if a < hi and b > lo and row["source"].split("/")[0] != LENSES["OL"]:
            raise ValueError("The archived objective overlaps another active winding")
    iron = {}
    for solid in recipe["solids"]:
        name = geometry["region_names"][int(solid["name"][1:])]
        if not name.startswith(("objective_", "mini_condenser_", "diffraction_lens_", "intermediate_lens_",
                                "projector_lens_", "dl_il_", "il_p1_", "p1_p2_", "p2_exit_")):
            continue
        if solid["shape"]["kind"] != "revolve":
            raise ValueError(f"Cannot project {name} to a round magnetostatic section")
        material = solid["material"]
        mu = solution["linear_relative_permeability"][material]
        if not np.isfinite(mu) or mu <= 0:
            raise ValueError(f"Invalid magnetic permeability in {name}")
        iron[name] = dict(zr_mm=solid["shape"]["section_zr_mm"], material=material, mu_r=mu)
    if not all(any(name.startswith(key+"_") for name in iron) for key in LENSES.values()):
        raise ValueError("Incomplete objective or projector magnetic circuit")
    spec = dict(packs=packs, iron=iron, gaps=gaps)
    return origin, np.asarray(currents), windows, edge, json.dumps(spec, sort_keys=True, allow_nan=False)


def compact_section(spec, origin, windows, edge):
    """A design trial inside the 85 mm radial envelope, with separate local returns.

    Retain the gap centres and a 10.75 mm clear radius around the 10 mm liner.
    Each winding has constant cross section and two independent end returns.
    """
    if edge['edge_smoothing_mm'] != 0:
        raise ValueError("Compact geometry needs the unsmoothed hard-edge profile")
    iron = {k: v for k, v in spec["iron"].items() if k.startswith(("mini_condenser_", "objective_"))}
    for name in tuple(LENSES)[1:]:
        pole = spec["iron"][LENSES[name]+"_lower_pole/body"]
        material = dict(material=pole["material"], mu_r=pole["mu_r"])
        centre = float(np.mean(spec['gaps'][name][0]))
        bore = 10.75
        half_gap = 3.
        for sign,side in [(-1,'upper'),(1,'lower')]:
            corners = [(half_gap,bore),(half_gap,18.),(half_gap+3.,18.),
                       (half_gap+19.,35.),(36.,35.),(36.,70.),(51.,70.),(51.,bore)]
            iron[name+'_'+side] = dict(zr_mm=[[centre+sign*z,r] for z,r in corners], **material)
        iron[name+'_yoke'] = dict(zr_mm=[[centre+z,r] for z,r in
            [(-51.,70.),(-51.,85.),(51.,85.),(51.,70.)]], **material)
        spec['packs'][name] = [dict(start=centre-32.,stop=centre+32.,inner=39.,outer=66.,turns=480)]
        spec['gaps'][name] = ([centre-half_gap,centre+half_gap],bore)
        gap = [centre+origin-half_gap,centre+origin+half_gap]
        fringe = decay_length_mm(bore,edge['residual_fraction'])
        windows[name] = dict(windows[name],gap_from_tip_mm=gap,bore_radius_mm=bore,
                             window_from_tip_mm=[gap[0]-fringe,gap[1]+fringe])
    spec['iron'] = iron


def _symmetric_objective(spec, centre):
    """Require matching geometry, materials and turns above/below the gap."""
    upper, lower = sorted(spec["packs"]["OL"], key=lambda p: p["start"])
    if (any(upper[k] != lower[k] for k in ("inner", "outer", "turns"))
            or not np.allclose([upper["start"], upper["stop"]],
                               2*centre-np.array([lower["stop"], lower["start"]]), rtol=0, atol=1.e-7)):
        raise ValueError("Objective packs are not symmetric about their working gap")

    def section(row, reflect=False):
        zr = np.array(row["zr_mm"], dtype=float)
        if reflect:
            zr[:, 0] = 2*centre - zr[:, 0]
        return row["material"], row["mu_r"], tuple(sorted(map(tuple, np.round(zr, 7))))

    rows = [r for name, r in spec["iron"].items() if name.startswith("objective_")]
    if sorted(section(r) for r in rows) != sorted(section(r, True) for r in rows):
        raise ValueError("Objective iron is not symmetric about its working gap")


def _axis_sample(z, origin, knots, raw, window, edge, column):
    """Sample a single drive on the transport grid, including its own window."""
    mask = window_mask(z*.001, [window], edge["shield_planes_from_tip_mm"], edge["edge_smoothing_mm"])
    use = mask > 0
    column[use] = CubicSpline(knots+origin, raw, extrapolate=False)(z[use])*mask[use]
    return use, mask


def _match_strength(z, reference, unit, bore):
    """Return the physical coil gain for each installed-equivalent ampere.

    Match each winding in isolation after the hard-edge mask. Apply the
    same scalar throughout the bore so the radial structure is preserved.
    This does not presume identical thick-lens transfer or Larmor rotation.
    """
    initial = trapezoid(reference[:, 1:]**2, z, axis=0)
    trial = trapezoid(unit[:, 1:]**2, z, axis=0)
    if not np.all(np.isfinite([initial, trial])) or min(initial.min(), trial.min()) <= 0:
        raise ValueError("Every projector lens needs a finite nonzero axial strength")
    gain = np.sqrt(initial/trial)
    unit[:, 1:] *= gain
    bore[:, :, 1:] *= gain
    names = tuple(LENSES)[1:]
    return dict(shape_normalization="isolated_bz2_integral",
                coil_a_per_input_a=dict(OL=1., **dict(zip(names, gain.tolist()))),
                installed_t2_mm_per_a2=dict(zip(names, initial.tolist())),
                compact_raw_t2_mm_per_a2=dict(zip(names, trial.tolist())),
                current_definition="Installed-equivalent amperes. Scale by coil_a_per_input_a "
                                   "to recover the physical compact winding currents.")


def projector_field(profile, detector_z_mm, *, step_mm=.05, pitch_mm=.5, padding_mm=170., compact=False):
    """Return Bz per signed series ampere on a uniform specimen-to-detector grid.

    Supply the actual incident OL excitation in place of currents_a[0] for a
    trial. The other four currents are starting points for projector fitting.
    Radial Bz is tabulated [z, r, lens] through the 10 mm downstream bore.
    OL samples beyond its 2.88 mm wall are edge padding for interpolation.
    Transport must apply the physical liner and aperture stops. For compact
    linear poles the input is an installed-equivalent ampere per winding.
    """
    surface = profile["specimen_upper_surface_z_mm"]
    if (not np.isfinite([surface, detector_z_mm, step_mm, pitch_mm, padding_mm]).all()
            or not surface < detector_z_mm <= surface+5000 or not .005 <= step_mm <= .25
            or not .375 <= pitch_mm <= 2. or not 100. <= padding_mm <= 500.):
        raise ValueError("Invalid detector, field sampling step or projector mesh")
    origin, currents, windows, edge, spec = _extract(profile)
    if detector_z_mm <= windows["P2"]["window_from_tip_mm"][1]:
        raise ValueError("Detector must be downstream of P2")
    z = np.linspace(surface, detector_z_mm, int(np.ceil((detector_z_mm-surface)/step_mm))+1)
    shape = {}
    if compact:
        knots, _, raw, _ = _solve(spec, pitch_mm, padding_mm)
        reference = np.zeros((len(z), len(LENSES)))
        for i, name in enumerate(tuple(LENSES)[1:], start=1):
            _axis_sample(z, origin, knots, raw[0, :, i], windows[name], edge, reference[:, i])
        shape["installed_section_sha256"] = hashlib.sha256(spec.encode()).hexdigest()
        section = json.loads(spec)
        compact_section(section, origin, windows, edge)
        spec = json.dumps(section, sort_keys=True, allow_nan=False)
        if detector_z_mm <= windows["P2"]["window_from_tip_mm"][1]:
            raise ValueError("Detector must be downstream of the compact P2 window")
    fixed = not compact and (pitch_mm, padding_mm) == (.5, 170.)
    knots, radial, raw, diagnostics = _solve(spec, pitch_mm, padding_mm, fixed=fixed)
    unit = np.zeros((len(z), len(LENSES)))
    radii = np.arange(41)*.25
    bore = np.zeros((len(z), len(radii), len(LENSES)))
    for i, name in enumerate(LENSES):
        use, mask = _axis_sample(z, origin, knots, raw[0, :, i], windows[name], edge, unit[:, i])
        if name != "OL":
            b = CubicSpline(radial**2, raw[:, :, i], axis=0, extrapolate=False)(radii**2)
            tube = CubicSpline(knots+origin, b.T, axis=0, extrapolate=False)(z[use])
            bore[use, :, i] = tube*mask[use, None]
    if not np.isfinite(unit).all() or not np.all(np.max(abs(unit), axis=0) > 0):
        raise ValueError("Invalid axial projector field")
    # The upper half of the 3-D solution resolves the objective tip more
    # accurately than the projector mesh. Bz is even for mirrored packs.
    centre = float(np.mean(windows["OL"]["gap_from_tip_mm"]))
    section = json.loads(spec)
    _symmetric_objective(section, centre-origin)
    table = load_bore_table(profile, "column")
    source_z = table["z_m"]*1000.
    source = CubicSpline(source_z, table["polar_field_T"][:, 0, 0, 2]/currents[0], extrapolate=False)
    overlap = min(source_z[-1], windows["OL"]["gap_from_tip_mm"][1])-centre
    if (overlap <= 0 or abs(surface-centre) > overlap/2 or unit[0, 0] <= 0
            or not np.isfinite(source(surface)) or source(surface) <= 0):
        raise ValueError("No compatible 3-D objective field across the specimen")
    ratio = float(source(surface)/unit[0, 0])
    region = z <= windows["OL"]["window_from_tip_mm"][1]
    unit[region, 0] = source(2*centre-z[region])
    use = z <= centre + overlap
    weight = np.clip(2*(z[use]-centre)/overlap-1, 0., 1.)
    weight = weight*weight*(3-2*weight)
    mismatch = source(z[use])-unit[use, 0]
    if not np.isfinite(unit).all() or np.max(abs(mismatch)) > 1.e-3*source(surface):
        raise ValueError("The 3-D objective fails the reflection check across the specimen")
    unit[use, 0] += (1.-weight)*mismatch
    # The objective's hard-edge basis has no overlapping non-round sources.
    # Continue every native radial station before resampling in r².
    source_r = table["radii_m"]*1000.
    if source_r[-1] < windows["OL"]["bore_radius_mm"]-1.e-7:
        raise ValueError("The archived OL table does not cover its validated bore")
    archived = table["polar_field_T"][:, :, :, 2].mean(axis=2)/currents[0]
    series = CubicSpline(source_z, archived, axis=0, extrapolate=False)
    tube = series(2*centre-z[region])
    n = len(weight)
    radial_difference = series(z[use])-tube[:n]
    tube[:n] += (1.-weight[:, None])*radial_difference
    bore[region, :, 0] = CubicSpline(source_r**2, tube, axis=1, extrapolate=False)(
        np.minimum(radii, source_r[-1])**2)
    if compact:
        shape.update(_match_strength(z, reference, unit, bore))
    bore[:, 0] = unit
    if not np.isfinite(bore).all():
        raise ValueError("Nonfinite radial projector field")
    meta = dict(schema="fem-projector-field-v1", solution_sha256=profile["solution_sha256"],
                compact=compact, material_model="linear", saturation=False,
                linear_relative_permeability={v["material"]: v["mu_r"] for v in section["iron"].values()},
                **shape,
                scope="Linear axisymmetric A-phi projector solve with symmetric continuation of archived 3-D OL",
                section_sha256=hashlib.sha256(spec.encode()).hexdigest(), mesh=diagnostics.copy(),
                ol_centre_mm=centre, ol_3d_to_rz_ratio=ratio, ol_overlap_mm=float(overlap),
                ol_overlap_max_difference_T=float(np.max(abs(mismatch))*abs(currents[0])),
                ol_radial_overlap_max_difference_T=float(np.max(abs(radial_difference))*abs(currents[0])),
                windows_mm={k: v["window_from_tip_mm"] for k, v in windows.items()},
                peak_z_mm={k: float(z[np.argmax(abs(unit[:, i]))]) for i, k in enumerate(LENSES)},
                peak_t_per_a={k: float(np.max(abs(unit[:, i]))) for i, k in enumerate(LENSES)},
                packs_mm=section["packs"], basis_sha256=hashlib.sha256(unit.tobytes()).hexdigest(),
                radial_basis_sha256=hashlib.sha256(bore).hexdigest(),
                radial_step_mm=float(radii[1]), objective_bore_mm=float(source_r[-1]))
    return ProjectorField(z, tuple(LENSES), unit, currents, meta, radii, bore)
