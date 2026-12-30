"""Write and verify a separate STEP solid per positive-radius CAD section.

Coordinates are local millimetres along +Z. OpenCASCADE is loaded only on
request. This exporter uses an exclusive Gmsh session without meshing.
"""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from itertools import combinations, pairwise
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock

from temsim.cad.geometry import SolidSpec

_SESSION = Lock()


def _section(part):
    if part.shape.get("kind") != "revolve" or part.shape.get("span_deg", 360.) != 360.:
        raise ValueError(f"{part.key} requires a revolved material section")
    points = [(float(z), float(r)) for z, r in part.shape["section_zr_mm"]]
    if points and points[-1] == points[0]:
        points.pop()
    if len(set(points)) != len(points) or len(points) < 3 or any(
            r <= 0 or not math.isfinite(z) or not math.isfinite(r) for z, r in points):
        raise ValueError(f"Invalid positive-radius section for {part.key}")
    # Integral of pi*r² dz over a closed, piecewise linear profile, independent of OCC.
    volume = math.pi / 3 * abs(math.fsum(
        (b-a) * (u*u + u*v + v*v) for (a, u), (b, v) in pairwise(points + points[:1])))
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError(f"Empty material section for {part.key}")
    return points, volume


def section_volume_mm3(part: SolidSpec) -> float:
    """Return the analytical volume of a complete revolved section."""
    return _section(part)[1]


def _revolve(occ, points, span=math.tau):
    vertices = [occ.addPoint(r, 0., z) for z, r in points]
    edges = [occ.addLine(a, b) for a, b in pairwise(vertices + vertices[:1])]
    face = (2, occ.addPlaneSurface([occ.addCurveLoop(edges)]))
    entities = occ.revolve([face], 0., 0., 0., 0., 0., 1., span)
    # A full revolution leaves a loose generator face in the model.
    if span == math.tau:
        occ.remove([face], recursive=True)
    volume, = [entity for entity in entities if entity[0] == 3]
    return volume


def _label_products(path, labels):
    # Gmsh's STEP writer ignores model entity names. Replace only PRODUCT
    # identifiers and names in its own file, then verify the names on reimport.
    data = path.read_bytes()
    pattern = re.compile(rb"\bPRODUCT\('[^']*',\s*'[^']*'")
    count = len(pattern.findall(data))
    if count == len(labels) + 1:
        labels = ["Lens_assembly", *labels]
    elif count != len(labels):
        raise ValueError("Unexpected STEP product count")
    names = iter(labels)

    def replace(match):
        label = next(names).encode("ascii")
        return b"PRODUCT('%s','%s'" % (label, label)

    path.write_bytes(pattern.sub(replace, data))


def _checked_mass(occ, volume, part):
    mass = occ.getMass(*volume)
    if mass <= 0 or not math.isclose(mass, part["analytic_volume_mm3"], rel_tol=1.e-8, abs_tol=1.e-8):
        raise ValueError(f"STEP section volume mismatch for {part['label']}")
    return mass


def _check_interference(occ, volumes):
    checks = 0
    for (a, left), (b, right) in combinations(volumes.items(), 2):
        # Exact local Z/r bounds reject separated sections and contacts at
        # an extremal face. Test all remaining pairs using solid booleans.
        if any(min(x[1], y[1]) <= max(x[0], y[0]) for x, y in zip(left[1], right[1])):
            continue
        checks += 1
        common, _ = occ.intersect(occ.copy([left[0]]), occ.copy([right[0]]))
        overlap = math.fsum(occ.getMass(*item) for item in common if item[0] == 3)
        if overlap > 0.:
            raise ValueError(f"Material overlap between {a} and {b} ({overlap:g} mm³)")
        if common:
            occ.remove(common, recursive=True)
    return checks


def _export(gmsh, solids, path):
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.model.add("assembly")
    occ = gmsh.model.occ
    records = {}
    bounds = {}
    for i, solid in enumerate(solids, 1):
        name = re.sub("[^A-Za-z0-9_-]+", "_", f"{solid.key}_{solid.region}")
        label = f"S{i:03d}_{name[:60]}"
        points, analytic = _section(solid)
        volume = _revolve(occ, points)
        row = dict(label=label, key=solid.key, region=solid.region, material=solid.material,
                   analytic_volume_mm3=analytic, centroid_mm=occ.getCenterOfMass(*volume))
        row["occ_volume_mm3"] = _checked_mass(occ, volume, row)
        records[label] = row
        bounds[label] = [(min(axis), max(axis)) for axis in zip(*points)]

    occ.synchronize()
    gmsh.write(str(path))
    _label_products(path, list(records))
    gmsh.model.add("verify")
    occ.importShapes(str(path), highestDimOnly=False)
    occ.synchronize()
    volumes = occ.getEntities(3)
    if len(volumes) != len(records):
        raise ValueError("STEP readback changed the number of solids")
    faces = gmsh.model.getBoundary(volumes, combined=False, oriented=False)
    if set(occ.getEntities(2)) != set(faces):
        raise ValueError("Unattached construction faces in STEP readback")
    imported = {}
    for volume in volumes:
        label = gmsh.model.getEntityName(*volume).split("/")[-1]
        if label not in records or label in imported:
            raise ValueError(f"Missing or duplicate STEP product label {label}")
        row = records[label]
        row["reimported_volume_mm3"] = _checked_mass(occ, volume, row)
        if math.dist(row["centroid_mm"], occ.getCenterOfMass(*volume)) > 1.e-7:
            raise ValueError(f"STEP centroid mismatch for {label}")
        imported[label] = volume, bounds[label]
    boolean_checks = _check_interference(occ, imported)
    totals = {key: math.fsum(row[key] for row in records.values())
              for key in ("analytic_volume_mm3", "occ_volume_mm3", "reimported_volume_mm3")}
    return dict(verified=True, solid_count=len(records), reimported_solid_count=len(volumes),
                interference_pairs_checked=math.comb(len(records), 2), occ_intersections=boolean_checks,
                parts=list(records.values()), **totals)


def export_step(solids: Iterable[SolidSpec], path: str | Path) -> dict:
    """Validate solids, publish to a new STEP path and return a JSON-ready receipt."""
    import gmsh

    target = Path(path)
    if target.exists():
        raise FileExistsError(target)
    if target.suffix.lower() not in {".step", ".stp"}:
        raise ValueError("Use a .step or .stp output path")
    solids = tuple(solids)
    if not solids:
        raise ValueError("The assembly needs at least one solid")
    with _SESSION, TemporaryDirectory() as temp:
        if gmsh.isInitialized():
            raise RuntimeError("An active Gmsh session must be left untouched")
        stage = Path(temp) / "assembly.step"
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            report = _export(gmsh, solids, stage)
        finally:
            gmsh.finalize()
        payload = stage.read_bytes()
        report["sha256"] = sha256(payload).hexdigest()
        with target.open("xb") as stream:
            stream.write(payload)
        return report
