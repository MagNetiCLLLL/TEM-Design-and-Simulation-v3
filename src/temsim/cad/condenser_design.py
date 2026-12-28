"""C1/C2 pole-piece options for the resolved C3 probe-corrector barrel.

All sections use column-local z and radius in mm. The installed case retains
the user's tecnai reference, split is the earlier mechanical trial, and
split_return uses exactly the steel polygons of the dual-gap FEM solve.
"""

from dataclasses import asdict, dataclass
from math import isclose, isfinite

from temsim.cad.condenser_cartridge import LEDGER, RESOLVED, validate_cartridge_geometry
from temsim.cad.geometry import SolidSpec, annulus, revolve
from temsim.cad.vacuum_tube import PROFILE
from temsim.physics.condenser_geometry_study import DUAL_GAP

PATENTS = {
    "cartridge": "https://patents.google.com/patent/PL141550B2/en",
    "stack": "https://patents.google.com/patent/US2468403A/en",
    "condenser": "https://patents.google.com/patent/US6365898B1/en",
    "double_condenser": "https://patents.google.com/patent/DE1614688B2/en",
    "inner_poles": "https://patents.google.com/patent/CN102169790B/zh",
    "spacers": "https://patents.google.com/patent/US4585942A/en",
    "former": "https://patents.google.com/patent/JP2920390B2/en",
    "insulation": "https://patents.google.com/patent/JP2967966B2/en",
}


@dataclass(frozen=True)
class CartridgeDesign:
    """Proposed dimensions and an illustrative stack allowance, all in mm."""

    pole_bore_diameter: float = 20.
    back_relief_radius: float = 30.
    shank_land: float = 12.
    middle_waist_radius: float = 40.
    middle_land: float = 6.
    pilot_radius: float = 42.
    pilot_depth: float = 1.50
    lip_length: float = 1.35
    pilot_radial_play: float = .020
    stop_radial_relief: float = .30
    lip_radial_error: float = .005
    pilot_radial_error: float = .005
    bore_radial_error: float = .025
    tube_radial_error: float = .025
    datum_offset: float = .030
    face_error: float = .020
    entry_insulator: float = .50
    bobbin_inner_radius: float = 46.
    flange_width: float = 4.
    trim_shim: float = 2.

    def validate(self):
        if any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in asdict(self).values()):
            raise ValueError("Use finite nonnegative mechanical dimensions in mm")
        if not 0 < self.lip_length < self.pilot_depth:
            raise ValueError("A locating lip needs positive axial relief")
        if self.pilot_radial_play <= self.lip_radial_error + self.pilot_radial_error:
            raise ValueError("Locating lips would bind on the carrier under the stated radial errors")
        if self.pilot_depth - self.lip_length <= 2*self.face_error:
            raise ValueError("Locating lips could bottom out before the shoulders seat")


def _part(key, label, material, shape, note, *refs):
    return SolidSpec(key, label, material, shape, (LEDGER, *(PATENTS[k] for k in refs)),
                     "engineering_reconstruction_not_oem", note)


def _tube(column, start, stop):
    geometry = column["geometry"]
    profile = geometry[PROFILE]
    outer = profile[0][1]
    if (profile[0][0] > start or profile[-1][0] < stop
            or any(a[0] >= b[0] or (a[0] < stop and b[0] > start and
                   (a[1] != outer or b[1] != outer)) for a, b in zip(profile, profile[1:]))):
        raise ValueError("This study expects a constant liner OD across the condenser")
    inner = geometry["c1_c2_objective_vacuum_tube_inner_diameter_mm"]
    if not 0 < inner < outer:
        raise ValueError("Invalid vacuum liner")
    return _part("liner", "Vacuum liner", "vacuum_tube", annulus(start, stop, inner/2, outer/2),
                 "Local segment of the continuous tube. No change to the beam aperture.")


def _pole_end(pole, face, direction, bore, pilot, outer, depth):
    """Walk one machined end of a core from bore to OD, including the open taper groove."""
    tip = max(r for z, r in pole if z == face)
    root = max(r for z, r in pole)
    shoulder = min((z for z, r in pole if r == root), key=lambda z: abs(z-face))
    if not (bore < tip < root < pilot < outer and (shoulder-face)*direction > depth):
        raise ValueError("The pole taper or centring pilot does not fit the carrier")
    seat = face + direction*depth
    return [(face, bore), (face, tip), (shoulder, root), (face, root),
            (face, pilot), (seat, pilot), (seat, outer)]


def _cartridge(split, gaps, design):
    # Preserve the four tapers. Machine lightening recesses from the outer
    # ends only, leaving a plain through bore in the double-ended middle core.
    (a, b), (c, d) = gaps
    inner = min(r for z, r in split["middle"])
    outer = max(r for z, r in split["middle"])
    lo = min(z for z, r in split["carrier1"])
    hi = max(z for z, r in split["carrier2"])
    bore = design.pole_bore_diameter/2
    pilot, depth = design.pilot_radius, design.pilot_depth
    lip, fit = design.lip_length, pilot+design.pilot_radial_play
    if not (inner < pilot < fit < outer and 2*depth < min(a-lo, c-b, hi-d)):
        raise ValueError("Invalid pole register or spacer wall")
    def nose(name, face, direction):
        return _pole_end(split[name], face, direction, bore, pilot, outer, depth)

    upstream = [(lo, bore), (lo, pilot), (lo+depth, pilot), (lo+depth, outer)]
    downstream = [(hi, bore), (hi, pilot), (hi-depth, pilot), (hi-depth, outer)]
    first, last = nose("pole1_entry", a, -1), nose("pole2_exit", d, 1)
    relief = design.back_relief_radius
    if relief:
        z1, z2 = first[2][0]-design.shank_land, last[2][0]+design.shank_land
        if not (bore < relief <= inner and design.shank_land > 0
                and lo+depth < z1 and z2 < hi-depth):
            raise ValueError("Back relief would remove the pole shank or register")
        upstream[:1] = [(z1, bore), (z1, relief), (lo, relief)]
        downstream[:1] = [(z2, bore), (z2, relief), (hi, relief)]
    cores = [(upstream, first), (nose("pole1_exit", b, 1), nose("pole2_entry", c, -1)),
             (last, downstream)]
    for i, (left, right) in enumerate(cores, 1):
        waist = []
        if i == 2 and design.middle_waist_radius:
            # Turn from outside, clear of both taper roots. Leave the
            # bearing lands in place and transition at 45 degrees.
            r = design.middle_waist_radius
            start = left[2][0] + design.middle_land
            stop = right[2][0] - design.middle_land
            drop = outer - r
            if (not inner < r < outer or design.middle_land <= 0 or start+drop >= stop-drop
                    or r*r - bore*bore < pilot*pilot - inner*inner):
                raise ValueError("Waist must retain the taper roots and at least the spacer seat area")
            waist = [(start, outer), (start+drop, r), (stop-drop, r), (stop, outer)]
        note = "Integral pole and carrier. Through bore with an annular recess at each active face."
        if waist:
            note += " External waist between the two taper roots with 45-degree transitions."
        yield _part(f"core{i}", ("Upstream core", "Double-ended middle core", "Downstream core")[i-1],
                    "soft_magnetic", revolve(left + waist + right[::-1]), note, "cartridge", "stack")
    for i, (start, stop) in enumerate(gaps, 1):
        shape = revolve([(start, inner), (start, fit), (start-lip, fit), (start-lip, outer),
                         (stop+lip, outer), (stop+lip, fit), (stop, fit), (stop, inner)])
        yield _part(f"spacer{i}", f"C{i} nonmagnetic spacer", "nonmagnetic_housing", shape,
                    "Two locating lips register on stepped cores. Flat shoulders set the working gap.",
                    "cartridge", "spacers")


def _seats(split, packs, design):
    """Two inward end stops and the winding support stack, with a selective rear shim."""
    first, second = packs
    od = max(r for z, r in split["end1"])
    # Register the stack at one end only. Relieve both large diameters
    # and the outlet ID so that a displaced stack can still seat axially.
    core = min(r for z, r in split["end1"]) + design.stop_radial_relief
    lo = min(z for z, r in split["end1"])
    hi = max(z for z, r in split["end2"])
    front = max(z for z, r in split["end1"])
    rear = min(z for z, r in split["end2"])
    ri = design.bobbin_inner_radius
    ro = first["outer"] + 1.
    p = design.pilot_radius + design.pilot_radial_play
    outlet_id = design.pilot_radius + design.stop_radial_relief
    depth, liner = design.pilot_depth, design.entry_insulator
    land, pocket = first["inner"]+3., 1.
    width, shim = design.flange_width, design.trim_shim
    if not (core < ri < first["inner"] == second["inner"] < first["outer"] == second["outer"] < ro < od
            and front == first["start"] and 0 < liner < front-lo-depth and depth < hi-rear
            and 0 < width < (second["start"]-first["stop"])/2
            and pocket < shim < rear+pocket-second["stop"]-width and rear+pocket < hi-depth):
        raise ValueError("Insufficient room for bobbins, end stops or shim")
    # C1 is flush with its end plate. Recess the plate, never the winding.
    seat = [(lo, p), (lo, od), (front, od), (front, ro+.1), (front-liner, ro+.1),
            (front-liner, core), (lo+depth, core), (lo+depth, p)]
    if ro+.1 >= od or land+.1 >= od:
        raise ValueError("Insulator pocket breaks through the end plate")
    yield _part("end1", "Recessed inlet stop", "soft_magnetic", revolve(seat),
                "C1 insulator occupies a recess in this plate. The outer winding envelope stays fixed.", "stack")
    yield _part("end2", "Outlet stop", "soft_magnetic",
                revolve([(rear+pocket, core), (rear+pocket, land+.1), (rear, land+.1), (rear, od),
                         (hi, od), (hi, outlet_id), (hi-depth, outlet_id), (hi-depth, core)]),
                "Axial stop with a relieved bore. Only the inlet stop locates the stack radially.", "stack")
    yield _part("inlet_pad", "C1 inlet insulator", "insulator", annulus(front-liner, front, ri, ro),
                "Thin dielectric seat inside the inlet plate recess.", "insulation")
    for i, pack in enumerate(packs, 1):
        a, b = pack["start"], pack["stop"]
        yield _part(f"bobbin{i}", f"C{i} inner former", "insulator", annulus(a, b, ri, pack["inner"]),
                    "Electrically insulating inner support. Thermal properties remain unspecified.", "former")
        yield _part(f"flange{i}", f"C{i} exit flange", "insulator", annulus(b, b+width, ri, ro),
                    "Separate insulated end flange. No coolant passages are assumed.", "former", "insulation")
    yield _part("inlet2", "C2 inlet flange", "insulator",
                annulus(second["start"]-width, second["start"], ri, ro),
                "Insulated winding seat.", "former")
    shim_seat = rear + pocket
    for key, name, a, b in (
        ("intercoil", "Intercoil thrust ring", first["stop"]+width, second["start"]-width),
        ("rear_support", "Rear support collar", second["stop"]+width, shim_seat-shim),
        ("shim", "Selective closing shim", shim_seat-shim, shim_seat),
    ):
        yield _part(key, name, "nonmagnetic_housing", annulus(a, b, ri, land),
                    "Axial seating on the inner flange land. Adjust the shim after measuring the stack.",
                    "condenser", "stack")


def _geometry(column, model):
    parts = {p["key"]: p for p in column["parts"]}
    carrier = parts["c1_c2_pole_piece_cartridge"]
    validate_cartridge_geometry(carrier, parts)
    if carrier.get("material_class") != RESOLVED:
        raise ValueError("The candidate requires a resolved soft-magnetic cartridge")
    fixed = model["sections_local_zr_mm"]["installed"]
    gaps = model["trial_gaps_local_mm"]
    if (list(map(tuple, gaps)) != [(40., 60.), (190., 210.)]
            or (carrier["local_start_z_mm"], carrier["local_end_z_mm"]) != (0., 300.)
            or (carrier["mechanical_cartridge_spacer_start_local_z_mm"],
                carrier["mechanical_cartridge_spacer_end_local_z_mm"]) != (90., 110.)):
        raise ValueError("The design only fits the resolved 300 mm C1/C2 barrel")
    packs = [{**p, "start": round(p["start"], 9), "stop": round(p["stop"], 9)}
             for p in model["packs_mm"]]
    shared = [_tube(column, 0., 300.)]
    for i, pack in enumerate(packs, 1):
        name = f"condenser_lens_{i}"
        housing = parts[name+"_housing"]
        coil = parts[name+"_excitation_coil"]
        if not all(isclose(x, y, abs_tol=1.e-8) for x, y in zip(
                [pack["start"], pack["stop"], pack["inner"], pack["outer"], pack["turns"]],
                [coil["local_start_z_mm"], coil["local_end_z_mm"], coil["mechanical_inner_diameter_mm"]/2,
                 coil["mechanical_outer_diameter_mm"]/2, sum(coil["winding_interval_turn_counts"])])):
            raise ValueError("The winding pack does not match the mechanical column")
        shared.append(_part(f"housing{i}", f"C{i} outer shell", "nonmagnetic_housing",
                            annulus(housing["local_start_z_mm"], housing["local_end_z_mm"],
                                    housing["mechanical_inner_diameter_mm"]/2,
                                    housing["mechanical_outer_diameter_mm"]/2), "Installed housing envelope."))
        shared.append(_part(f"winding{i}", f"C{i} winding pack", "copper_winding",
                            annulus(pack["start"], pack["stop"], pack["inner"], pack["outer"]),
                            f"Unchanged {pack['turns']}-turn insulated pack represented by its envelope."))
        shared.append(_part(f"yoke{i}", f"C{i} outer yoke", "soft_magnetic", revolve(fixed[f"yoke{i}"]),
                            "Retained cylindrical return path."))
    return shared, packs, fixed, parts


def _bounds(solid):
    z, r = zip(*solid.shape["section_zr_mm"])
    return min(z), max(z), min(r), max(r)


def _dual_gap(original, model):
    """Build the radial return option directly from its solved steel boundaries."""
    steel = model["sections_local_zr_mm"]["split_return"]
    retained = ("liner", "winding1", "winding2", "housing1", "housing2",
                "yoke1", "yoke2", "end1", "end2")
    parts = [s for s in original if s.key in retained]
    for key, label in (("carrier1", "Inlet carrier"), ("middle", "Middle carrier"),
                       ("carrier2", "Outlet carrier")):
        parts.append(_part(key, label, "soft_magnetic", revolve(steel[key]),
                           "One registered inner barrel. Its OD and end faces are retained.",
                           "cartridge", "condenser"))
    parts.append(_part("midplate", "Radial return plate", "soft_magnetic", revolve(steel["midplate"]),
                       "Nominal iron contact from the central land to both outer yokes. "
                       "The FEM assumes zero contact reluctance.", "double_condenser"))
    box = {s.key: _bounds(s) for s in parts}
    z0, z1, ri, ro = box["midplate"]
    joint = box["yoke1"][1]
    middle = [z for z, r in steel["middle"] if r == ri]
    if not (steel["midplate"] == annulus(z0, z1, ri, ro)["section_zr_mm"]
            and ri == box["middle"][3] and ro == box["yoke1"][2] == box["yoke2"][2]
            and joint == box["yoke2"][0] and len(middle) == 2
            and min(middle) <= z0 < joint < z1 <= max(middle)
            and box["winding1"][1] < z0 and z1 < box["winding2"][0]):
        raise ValueError("The return plate must seat on the central land and both yokes between packs")
    for i, (a, b) in enumerate(model["trial_gaps_local_mm"], 1):
        for side, title in (("entry", "upstream"), ("exit", "downstream")):
            key = f"pole{i}_{side}"
            pole = _part(key, f"C{i} {title} pole", "soft_magnetic", revolve(steel[key]),
                         "Tapered nose and a straight bore around the retained vacuum liner.",
                         "inner_poles", "condenser")
            low, high, bore, root = _bounds(pole)
            face_fits = high == a if side == "entry" else low == b
            if bore <= box["liner"][3] or root != box["middle"][2] or not face_fits:
                raise ValueError("Pole interferes with the liner or misses the specified gap or seat")
            parts.append(pole)
        ring = DUAL_GAP.spacer(a, b, box["middle"][2], box["middle"][3])
        parts.append(_part(f"spacer{i}", f"C{i} nonmagnetic locating ring", "nonmagnetic_housing",
                           revolve(ring), "Shoulders locate the gap faces. The lips centre the carriers.",
                           "inner_poles", "spacers"))
    if {s.key: s.shape["section_zr_mm"] for s in parts if s.material == "soft_magnetic"} != steel:
        raise ValueError("Dual-gap CAD and FEM steel must be identical")
    return tuple(parts)


def _audit(solids, design, aperture_start):
    """Bound the nominal stack and an illustrative worst-case radial error chain."""
    box = {s.key: _bounds(s) for s in solids}
    if len(box) != len(solids) or any(not (0 <= a < b <= 300 and 0 < ri < ro <= 90)
                                      for a, b, ri, ro in box.values()):
        raise ValueError("Duplicate part or out-of-envelope section")
    if aperture_start <= max(b for a, b, ri, ro in box.values()):
        raise ValueError("The condenser reaches the downstream aperture housing")
    tube = box["liner"][3]
    running = min(box[k][2] for k in ("core1", "core2", "core3")) - tube
    pilot_error = design.lip_radial_error + design.pilot_radial_error
    # One end register, then two pilots per spacer to the downstream core.
    five_fits = 5*(design.pilot_radial_play + pilot_error)
    tolerance = design.bore_radial_error + design.tube_radial_error + design.datum_offset + five_fits
    if running <= tolerance:
        raise ValueError("Insufficient tube clearance under the specified radial stack")
    # Account for size errors on both surfaces at the free end. An offset
    # also reduces the radial width of the magnetic contact annulus.
    offset = five_fits + design.datum_offset + pilot_error
    outlet_clearance = box["end2"][2] - design.pilot_radius - offset
    outlet_land = box["core3"][3] - box["end2"][2] - offset
    if min(outlet_clearance, outlet_land) <= 0:
        raise ValueError("Outlet stop may bind or lose contact with the downstream core")
    former = min(box[k][2] for k in ("bobbin1", "bobbin2")) - box["core1"][3]
    if former <= five_fits + design.datum_offset:
        raise ValueError("Former could obstruct the axial insertion path")
    # Boundary stations at the radial seating lands, excluding pilots and overlapping lips.
    stack = ("inlet_pad", "winding1", "flange1", "intercoil", "inlet2",
             "winding2", "flange2", "rear_support", "shim")
    # The profile starts on the actual seating face of the outlet shim.
    outlet = next(s.shape["section_zr_mm"][0][0] for s in solids if s.key == "end2")
    if (not isclose(box[stack[0]][0], box["end1"][1]-design.entry_insulator)
            or not isclose(box[stack[-1]][1], outlet)
            or any(not isclose(box[a][1], box[b][0]) or min(box[a][3], box[b][3]) <= max(box[a][2], box[b][2])
                   for a, b in zip(stack, stack[1:]))):
        raise ValueError("Incomplete axial support across the winding seats")
    return dict(tube_radial_nominal=running, tube_radial_allowance=tolerance,
                tube_radial_remaining=running-tolerance, pilot_play_min=design.pilot_radial_play-pilot_error,
                pilot_play_max=design.pilot_radial_play+pilot_error,
                lip_axial_relief_min=design.pilot_depth-design.lip_length-2*design.face_error,
                outlet_radial_remaining=outlet_clearance, outlet_land_remaining=outlet_land,
                former_radial_nominal=former, former_after_register_offsets=former-five_fits-design.datum_offset,
                winding_seat_span=box[stack[-1]][1]-box[stack[0]][0],
                end_plate_web=box["end1"][1]-box["end1"][0]-design.entry_insulator,
                clearance_to_aperture=aperture_start-box["end2"][1])


def build_condenser(column, model, design=CartridgeDesign()):
    """Return CAD comparison and fit report from a verified mechanical and FEM input pair."""
    design.validate()
    shared, packs, fixed, parts = _geometry(column, model)
    original = list(shared)
    for i in (1, 2):
        for key, label in (("end", "end plate"), ("pole", "pole"), ("carrier", "carrier")):
            original.append(_part(f"{key}{i}", f"C{i} {label}", "soft_magnetic",
                                  revolve(fixed[f"{key}{i}"]), "Installed magnetic section."))
    carrier_r = [r for z, r in fixed["carrier1"]]
    original.append(_part("separator", "tecnai shared gap spacer", "nonmagnetic_housing",
                          annulus(90., 110., min(carrier_r), max(carrier_r)),
                          "Original shared gap. The user label does not identify an OEM design."))
    split = model["sections_local_zr_mm"]["split"]
    proposal = (*shared, *_cartridge(split, model["trial_gaps_local_mm"], design),
                *_seats(split, packs, design))
    report = _audit(proposal, design, parts["condenser_aperture_2"]["local_start_z_mm"])
    report["installed_tube_radial_nominal"] = min(r for key in ("pole1", "pole2")
                                                 for z, r in fixed[key]) - _bounds(shared[0])[3]
    return {"installed": tuple(original), "split": proposal,
            "split_return": _dual_gap(original, model)}, report
