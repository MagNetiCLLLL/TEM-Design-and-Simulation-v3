"""Represent the occupied copper and insulation together in the whole-column viewer."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import zip_longest

from temsim.cad_geometry import SolidSpec, annulus, torus


_pack_display = ContextVar("winding_pack_display", default=False)


@contextmanager
def winding_pack_display(enabled=True):
    """Limit pack rendering to this build; part editing and CAD export retain the wires."""
    token = _pack_display.set(enabled)
    try:
        yield
    finally:
        _pack_display.reset(token)


def winding_packs_enabled():
    return _pack_display.get()


def can_display_winding_pack(part):
    """Keep individual faces when a saved shape or material assignment addresses them."""
    if part.get("model_3d"):
        return False
    return not any(
        word in region for region in part.get("material_regions", {})
        for word in ("winding", "turn", "copper", "insulat")
    )


def winding_pack_solid(key, region, base, evidence, parameters):
    count = parameters["winding_turn_count"]
    return SolidSpec(
        key, region, "winding_pack_composite", base, evidence, "configured_geometry",
        f"Winding pack display: {count} turns and residual insulation occupy this volume. "
        "Open 3D Parts to inspect individual turns.", parameters,
    )


def _pack_and_turns(shape):
    """Recover the original pack boundary and the exact volumes removed from it."""
    kind = shape["kind"]
    if kind == "transform":
        inner = _pack_and_turns(shape["shape"])
        if inner is None:
            return None
        base, holes = inner
        return {**shape, "shape": base}, ({**shape, "shape": hole} for hole in holes)
    if kind == "round_winding_insulation":
        base = annulus(shape["start_mm"], shape["end_mm"], shape["inner_mm"], shape["outer_mm"])
        holes = (torus(radius, shape["wire_radius_mm"], z) for radius, z in shape["turns_rz_mm"])
        return base, holes
    if kind == "difference":
        # Its base retains the window in a radial or saddle coil.
        return shape["base"], shape["tools"]
    return None


def display_winding_solids(solids):
    if not _pack_display.get():
        return solids

    wires = defaultdict(list)
    insulation = defaultdict(list)
    for index, solid in enumerate(solids):
        key = (solid.key, solid.parameters.get("coil_index"))
        if solid.region.startswith("winding_turn_") and solid.material == "copper_winding":
            wires[key].append(index)
        elif (solid.region.startswith("winding_insulation_") and solid.material == "insulator"
              and solid.status == "configured_geometry" and "winding_geometry" in solid.parameters):
            insulation[key].append(index)

    omit = set()
    packs = {}
    for key, allocations in insulation.items():
        turns = wires.get(key, ())
        matched = 0
        replacements = {}
        for index in allocations:
            solid = solids[index]
            pair = _pack_and_turns(solid.shape)
            if pair is None:
                break
            base, holes = pair
            count = solid.parameters.get("winding_turn_count")
            if type(count) is not int or count < 0:
                break
            segment = turns[matched:matched + count]
            if len(segment) != count or any(
                turn is None or hole is None or solids[turn].shape != hole
                for turn, hole in zip_longest(segment, holes)
            ):
                break
            matched += count
            replacements[index] = winding_pack_solid(
                solid.key, solid.region.replace("winding_insulation_", "winding_pack_", 1),
                base, solid.evidence, solid.parameters,
            )
        else:
            # An unpaired extra wire, modified shape or missing allocation keeps the entire group detailed.
            if matched == len(turns) and turns:
                omit.update(turns)
                packs.update(replacements)
    if not packs:
        return solids
    return tuple(packs.get(i, solid) for i, solid in enumerate(solids) if i not in omit)
