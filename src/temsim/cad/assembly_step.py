"""Check mixed analytic CAD assemblies and publish separate, named STEP bodies.

All coordinates are millimetres. The evaluator builds exact OpenCASCADE solids
directly from the project's material recipes without going through a mesh.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from temsim.cad.geometry import SolidSpec
from temsim.cad.section_step import _SESSION, _label_products, _revolve


@contextmanager
def _session():
    import gmsh

    with _SESSION:
        if gmsh.isInitialized():
            raise RuntimeError("An active Gmsh session must be left untouched")
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.model.add("assembly")
            yield gmsh
        finally:
            gmsh.finalize()


def _vector(values):
    vector = np.asarray(values, float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite XYZ vector")
    return vector


def _build(occ, shape):
    kind = shape["kind"]
    if kind == "revolve":
        zr = [(float(z), float(r)) for z, r in shape["section_zr_mm"]]
        if zr and zr[-1] == zr[0]:
            zr.pop()
        if (len(zr) < 3 or len(set(zr)) != len(zr) or not np.isfinite(zr).all()
                or min(r for _, r in zr) < 0 or max(r for _, r in zr) <= 0):
            raise ValueError("Invalid revolved section")
        span = math.radians(shape.get("span_deg", 360.))
        if not 0 < span <= math.tau:
            raise ValueError("Invalid angular span")
        return [_revolve(occ, zr, span)]
    if kind == "section_extrusion":
        a, b = float(shape["start_mm"]), float(shape["end_mm"])
        xy = np.asarray(shape["section_xy_mm"], dtype=float)
        if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all()
                or not b > a or not math.isfinite(b-a)):
            raise ValueError("Invalid extrusion section")
        points = [occ.addPoint(x, y, a) for x, y in xy]
        edges = [occ.addLine(u, v) for u, v in zip(points, points[1:]+points[:1])]
        face = occ.addPlaneSurface([occ.addCurveLoop(edges)])
        volume, = [item for item in occ.extrude([(2, face)], 0., 0., b-a) if item[0] == 3]
        return [volume]
    if kind == "annular_sector":
        from temsim.cad.geometry import annulus
        body = annulus(shape["start_mm"], shape["end_mm"], shape["inner_mm"], shape["outer_mm"])
        span = shape["span_deg"]
        pieces = _build(occ, dict(body, span_deg=span))
        occ.rotate(pieces, 0., 0., 0., 0., 0., 1., math.radians(shape["angle_deg"]-span/2))
        return pieces
    if kind == "box":
        size = _vector(shape["size_mm"])
        if np.any(size <= 0):
            raise ValueError("Box dimensions must be positive")
        corner = _vector(shape["center_mm"]) - size/2
        return [(3, occ.addBox(*corner, *size))]
    if kind == "transform":
        from scipy.spatial.transform import Rotation
        rotation = np.asarray(shape["rotation"], float)
        offset = _vector(shape["offset_mm"])
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.e-10, rtol=0.)
                or np.linalg.det(rotation) <= 0.):
            raise ValueError("CAD placement requires a proper rotation")
        bodies = _build(occ, shape["shape"])
        # Avoid affineTransform, which can turn cylinders into spline surfaces.
        axis = Rotation.from_matrix(rotation).as_rotvec()
        angle = np.linalg.norm(axis)
        if angle:
            occ.rotate(bodies, 0., 0., 0., *(axis / angle), angle)
        if np.any(offset):
            occ.translate(bodies, *offset)
        return bodies
    if kind == "difference":
        base = _build(occ, shape["base"])
        tools = [body for tool in shape["tools"] for body in _build(occ, tool)]
        if not tools:
            return base
        result, _ = occ.cut(base, tools)
    elif kind == "union":
        parts = [body for child in shape["shapes"] for body in _build(occ, child)]
        if len(parts) == 1:
            return parts
        if not parts:
            raise ValueError("A union needs at least one body")
        result, _ = occ.fuse(parts[:1], parts[1:])
    else:
        raise ValueError(f"Unsupported STEP primitive: {kind}")
    bodies = [item for item in result if item[0] == 3]
    if not bodies:
        raise ValueError(f"Empty solid after {kind}")
    return bodies


def _measure(occ, volume):
    mass = occ.getMass(*volume)
    center = occ.getCenterOfMass(*volume)
    bounds = occ.getBoundingBox(*volume)
    if not (mass > 0 and np.isfinite([mass, *center, *bounds]).all()):
        raise ValueError("Invalid assembly solid")
    return dict(volume_mm3=mass, centroid_mm=center, bounds_mm=bounds)


def _construct(gmsh, solids):
    occ = gmsh.model.occ
    records = {}
    for part in solids:
        bodies = _build(occ, part.shape)
        for component, volume in enumerate(bodies, 1):
            identity = f"{part.key}/{part.region}"
            if len(bodies) > 1:
                identity += f"#{component}"
            name = re.sub("[^A-Za-z0-9_-]+", "_", identity)[:60]
            records[volume] = dict(label=f"S{len(records)+1:03d}_{name}", key=part.key,
                                   region=part.region, component=component,
                                   identity=identity, material=part.material, **_measure(occ, volume))
    if not records or set(records) != set(occ.getEntities(3)):
        raise ValueError("Expected one or more traceable material solids")
    occ.synchronize()
    return records


def _intersections(occ, records, moving_keys=None):
    checks = 0
    overlaps = []
    for (a, left), (b, right) in combinations(records.items(), 2):
        if moving_keys is not None and (left["key"] in moving_keys) == (right["key"] in moving_keys):
            continue
        u, v = left["bounds_mm"], right["bounds_mm"]
        if any(min(u[i+3], v[i+3]) <= max(u[i], v[i]) for i in range(3)):
            continue
        checks += 1
        common, _ = occ.intersect(occ.copy([a]), occ.copy([b]))
        if common:
            volume = math.fsum(occ.getMass(*x) for x in common if x[0] == 3)
            occ.remove(common, recursive=True)
            if volume > 0:
                overlaps.append(dict(pair=[left["identity"], right["identity"]], volume_mm3=volume))
    return overlaps, checks


def find_overlaps(solids: Iterable[SolidSpec], *, against: Iterable[SolidSpec] | None = None) -> list[dict]:
    """Check all pairs, or only between two disjoint sets of part keys."""
    keys = None
    if against is not None:
        solids, against = tuple(solids), tuple(against)
        keys = {s.key for s in solids}
        if not keys or not against or not keys.isdisjoint(s.key for s in against):
            raise ValueError("Two nonempty, disjoint part groups are required")
        solids += against
    with _session() as gmsh:
        records = _construct(gmsh, solids)
        return _intersections(gmsh.model.occ, records, keys)[0]


def _verify(gmsh, path, records):
    gmsh.write(str(path))
    expected = {records[k]["label"]: records[k] for k in sorted(records)}
    _label_products(path, list(expected))
    gmsh.model.add("verify")
    occ = gmsh.model.occ
    occ.importShapes(str(path), highestDimOnly=False)
    occ.synchronize()
    volumes = occ.getEntities(3)
    if len(volumes) != len(records):
        raise ValueError("STEP readback changed the number of solids")
    faces = gmsh.model.getBoundary(volumes, combined=False, oriented=False)
    if set(occ.getEntities(2)) != set(faces):
        raise ValueError("Loose construction surfaces in STEP file")
    imported = {}
    for volume in volumes:
        label = gmsh.model.getEntityName(*volume).split("/")[-1]
        if label not in expected:
            raise ValueError(f"Missing or duplicate STEP product name {label}")
        original = expected.pop(label)
        actual = _measure(occ, volume)
        if not math.isclose(actual["volume_mm3"], original["volume_mm3"], rel_tol=1.e-7, abs_tol=1.e-7):
            raise ValueError(f"STEP volume mismatch for {label}")
        if math.dist(actual["centroid_mm"], original["centroid_mm"]) > 1.e-5:
            raise ValueError(f"STEP centroid mismatch for {label}")
        if not np.allclose(actual["bounds_mm"], original["bounds_mm"], rtol=0., atol=1.e-4):
            raise ValueError(f"STEP bounding box mismatch for {label}")
        original["reimported_volume_mm3"] = actual["volume_mm3"]
        imported[volume] = dict(identity=original["identity"], **actual)
    overlaps, checks = _intersections(occ, imported)
    return dict(verified=True, solid_count=len(records), reimported_solid_count=len(imported),
                occ_volume_mm3=math.fsum(row["volume_mm3"] for row in records.values()),
                reimported_volume_mm3=math.fsum(row["volume_mm3"] for row in imported.values()),
                interference_pairs_checked=math.comb(len(imported), 2), occ_intersections=checks,
                overlaps=overlaps, parts=list(records.values()))


def export_assembly(solids: Iterable[SolidSpec], path: str | Path, *, reject_overlaps=True) -> dict:
    """Return a receipt for a new STEP file. An explicit diagnostic export may include overlaps."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(target)
    if target.suffix.lower() not in {".step", ".stp"}:
        raise ValueError("Use a .step or .stp output path")
    with TemporaryDirectory() as temp:
        stage = Path(temp) / "assembly.step"
        with _session() as gmsh:
            records = _construct(gmsh, solids)
            report = _verify(gmsh, stage, records)
        if reject_overlaps and report["overlaps"]:
            raise ValueError(f"Material overlaps in assembly: {report['overlaps']}")
        payload = stage.read_bytes()
        report["sha256"] = sha256(payload).hexdigest()
        with target.open("xb") as stream:
            stream.write(payload)
    return report
