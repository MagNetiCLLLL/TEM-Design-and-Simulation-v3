"""Plane-integrated transverse fields and prescribed current in physical stations."""
from dataclasses import replace
import math
from numbers import Integral

import numpy as np

from temsim.editable_optics import _finite, _reset_caches


REFERENCE_RADIUS_M = 1.e-3
_STATIONS = "_transverse_stations"


def _components(state):
    return {c.key: c for c in (*state.deflectors, *state.stigmators, *state.corrector_elements)}


def _active_drives(state):
    from temsim.physics.instrument_magnetic import column_deflector_drives
    return {f"{component.key}:{index}": event
            for component, events, *_ in column_deflector_drives(state)
            for index, event in enumerate(events)}


def initialize_thin_stations(state):
    """Translate existing calibration to plane integrals only on first selection."""
    from temsim.physics.core import electron
    from temsim.physics.posed_column_fields import capture_posed_column_fields

    rows = state.thin_lens_planes.setdefault(_STATIONS, {})
    components = _components(state)
    missing = {key for key, c in components.items() if c.enabled and key not in rows and any(
        hasattr(c, name) for name in ("quadrupole_tensor_m2", "quadrupole_strength_m2",
                                      "hexapole_strength_components_m3"))}
    fields = capture_posed_column_fields(state, include_aligned=True, dipoles=(),
                                         component_keys=missing) if missing else ()
    for field in fields:
        entries = field.polynomial_terms
        order = max(i+j for i, j, _ in entries)
        lower, upper = np.array(field.native_support_mm)*.001
        denominator = math.sqrt(2)*field.sigma_m
        integral_mm = 1000*field.sigma_m*math.sqrt(math.pi/2)*(
            math.erf((upper-field.center_z_m)/denominator)-math.erf((lower-field.center_z_m)/denominator))
        bx = sum(v*REFERENCE_RADIUS_M**i for i, j, v in entries if j == 1)
        by = -sum(i*v*REFERENCE_RADIUS_M**(i-1) for i, j, v in entries if j == 0 and i)
        if order == 3:
            # Thin-lens round lenses have no spherical aberration to correct, so
            # hexapoles start switched off instead of inheriting finite-field strengths.
            bx = by = 0.
        rows[field.key] = dict(owner=field.component_key, z_mm=float(components[field.component_key].z_mm),
                               order=order, x=bx*integral_mm, y=by*integral_mm)
    charge, momentum, _ = electron(state)
    for key, (z, dx, dy) in _active_drives(state).items():
        if key not in rows:
            factor = 1000*momentum/charge
            rows[key] = dict(owner=key.rsplit(":", 1)[0], z_mm=float(z), order=1,
                             x=dy*factor, y=-dx*factor,
                             reference_dx_rad=dx, reference_dy_rad=dy)


def _dipole_at_command(state, row, event):
    from temsim.physics.core import electron
    charge, momentum, _ = electron(state)
    factor = 1000*momentum/charge
    return (row["x"]+(event[2]-row["reference_dy_rad"])*factor,
            row["y"]-(event[1]-row["reference_dx_rad"])*factor)


def thin_station_actions(state, events, *, include_hexapole):
    """Generate q/p gradients of the harmonic integrated A_z for each sheet."""
    from temsim.lens_pose import lens_pose_registration
    from temsim.physics.core import electron
    from temsim.physics.thin_optics import ThinOpticalAction

    rows = state.thin_lens_planes[_STATIONS]
    components = _components(state)
    drives = _active_drives(state)
    charge, momentum, _ = electron(state)
    actions = []
    remaining = [tuple(event) for event in events]
    for key, row in rows.items():
        owner = row["owner"]
        if owner not in components or not components[owner].enabled:
            continue
        order = row["order"]
        if order == 3 and not include_hexapole:
            continue
        bx, by = row["x"], row["y"]
        if order == 1:
            if key not in drives:
                continue
            event = tuple(drives[key])
            if event in remaining:
                remaining.remove(event)
            bx, by = _dipole_at_command(state, row, event)
        scale = charge/momentum*.001/(order*REFERENCE_RADIUS_M**(order-1))
        # Bx = dAz/dy, By = -dAz/dx. Both drives are measured on +x at r_ref.
        terms = []
        for j in range(order+1):
            basis = 1j**j
            value = math.comb(order, j)*(-by*basis.real+bx*basis.imag)*scale
            terms.append((order-j, j, value))
        z = float(row["z_mm"])
        actions.append(ThinOpticalAction(key, owner, z*.001, lens_pose_registration(state, owner),
                                         polynomial=tuple(terms), native_reference_z_mm=z))
    return actions, remaining


def _pack_dimensions(potential):
    coils = potential.coils
    saddle = coils[0]["family"] == "saddle"
    r0 = "inner_radius_mm" if saddle else "radial_start_mm"
    r1 = "outer_radius_mm" if saddle else "radial_end_mm"
    low = min(c[r0] for c in coils)
    high = max(c[r1] for c in coils)
    length = max(c["end_z_mm"]-c["start_z_mm"] if saddle else c["outer_height_mm"] for c in coils)
    return 2*low, 2*high, length


def _set_pack(potential, row):
    """Remap the original radial/axial allocation while keeping channel topology."""
    old_inner, old_outer, old_length = _pack_dimensions(potential)
    inner, outer, length = (row[k] for k in ("inner_diameter_mm", "outer_diameter_mm", "length_mm"))
    if not (0 < inner < outer and length > 0):
        raise ValueError("Winding sizes require 0 < inner diameter < outer diameter and positive length")
    axial_scale = length/old_length
    radial_scale = (outer-inner)/(old_outer-old_inner)
    coils = []
    for base in potential.coils:
        coil = dict(base)
        saddle = coil["family"] == "saddle"
        r0, r1 = ("inner_radius_mm", "outer_radius_mm") if saddle else ("radial_start_mm", "radial_end_mm")
        for coord in (r0, r1):
            coil[coord] = .5*inner + (coil[coord]-.5*old_inner)*radial_scale
        if saddle:
            for coord in ("start_z_mm", "end_z_mm"):
                coil[coord] = coil["center_z_mm"]+(coil[coord]-coil["center_z_mm"])*axial_scale
            coil["band_mm"] *= axial_scale
        else:
            tangential_scale = (coil[r0]+coil[r1])/(base[r0]+base[r1])
            for coord in ("outer_width_mm", "window_width_mm"):
                coil[coord] *= tangential_scale
            for coord in ("outer_height_mm", "window_height_mm"):
                coil[coord] *= axial_scale
        coils.append(coil)
    return tuple(coils)


def _fem_station_currents(state, key):
    receipt = getattr(state,"ideal_coil_inputs",{}).get("_fem_excitation")
    if receipt is None:
        return None
    if key in ("probe_hp1_hexapole", "probe_hp2_hexapole"):
        keys = (key,None)
    elif key.startswith("beam_deflector:"):
        station = key.split(":")[1]
        keys = tuple(f"entrance{station}{axis}" for axis in "xy")
    elif key.startswith("ac_deflector:"):
        station = key.split(":")[1]
        keys = tuple(f"ac/{station}/{axis}" for axis in "xy")
    elif key == "probe_qpol_quadrupole":
        keys = ("qpolx", "qpoly")
    else:
        keys = (key+"_x", key+"_y")
    values = receipt["current_A"]
    matched = any(k in values for k in keys)
    return (tuple(values.get(k,0.) for k in keys),
            "FEM winding" if matched else "No matching FEM winding (0 A)")


def apply_station_input(state, field):
    row = getattr(state, "ideal_coil_inputs", {}).get(_STATIONS, {}).get(field.key)
    if row is None:
        fem = _fem_station_currents(state, field.key)
        if fem is None:
            return field
        currents = fem[0]
        if field.dynamic:
            baseline = state.ideal_coil_inputs["_fem_excitation"]["native_reference_a"].get(field.key, (0.,0.))
            currents = tuple(target+(native-ref) for target,native,ref in
                             zip(currents,field.potential.currents_a,baseline,strict=True))
        return replace(field,potential=replace(field.potential,currents_a=currents,current_segments=None))
    p = field.potential
    if field.dynamic:
        ref = row["reference_currents_a"]
        currents = (row["x"]+p.currents_a[0]-ref[0], row["y"]+p.currents_a[1]-ref[1])
    else:
        currents = (row["x"], row["y"])
    if not any(c["group"] == "y" for c in p.coils) and currents[1] != 0:
        raise ValueError(f"{field.key}: this station has a single physical current channel")
    result = replace(p, currents_a=currents, turn_count_per_coil=row["turns"],
                     coils=_set_pack(p, row), current_segments=None)
    return replace(field, potential=result)


def _coil_fields(state, key=None):
    from temsim.physics.transverse_coil_field import capture_transverse_coil_fields
    return capture_transverse_coil_fields(state, component_keys=None if key is None else {key.split(":")[0]})


def auxiliary_channels(state):
    if state.simulation_mode == "ideal_thin":
        keys = [(k, r["owner"]) for k, r in state.thin_lens_planes.get(_STATIONS, {}).items()]
    else:
        keys = [(f.key, f.component_key) for f in _coil_fields(state)]
    components = _components(state)
    labels = {}
    for key, owner in keys:
        if owner not in components or not components[owner].enabled:
            continue
        suffix = (" / station "+str(int(key.rsplit(":",1)[1])+1)) if ":" in key else ""
        labels[key] = str(getattr(components[owner],"name",owner.replace("_"," ")))+suffix
    return labels


def _station_field(state, key):
    from temsim.editable_optics import _coil_mode
    _coil_mode(state)
    field = next((f for f in _coil_fields(state,key) if f.key==key), None)
    if field is None:
        raise ValueError(f"No active prescribed transverse winding station {key}")
    return field


def auxiliary_controls(state,key):
    if state.simulation_mode == "ideal_thin":
        row = state.thin_lens_planes.get(_STATIONS,{}).get(key)
        if row is None:
            raise ValueError(f"No active integrated field plane {key}")
        x, y = row["x"], row["y"]
        if row["order"] == 1:
            x, y = _dipole_at_command(state,row,_active_drives(state)[key])
        return dict(z_mm=row["z_mm"], order=row["order"], x=x, y=y, unit="T·mm", has_y=True)
    field = _station_field(state,key)
    p = field.potential
    z = float(p.coils[0]["center_z_mm"])
    # The reference point stays in the local winding frame, including after a rigid pose.
    local = np.array([REFERENCE_RADIUS_M,0.,z*.001])
    global_point = p.registration.rotation_array @ local + p.registration.origin_array_m
    b = p.registration.rotation_array.T @ p.field_at_global_positions_t(global_point)
    inner, outer, length = _pack_dimensions(p)
    order = p.provenance.get("multipole_order", 1 if p.coils[0]["family"]=="saddle" else 2)
    row = state.ideal_coil_inputs.get(_STATIONS,{}).get(key,{})
    fem = _fem_station_currents(state,key)
    source = row.get("current_source", fem[1] if fem else "Installed winding")
    return dict(z_mm=z,order=order,x=p.currents_a[0],y=p.currents_a[1],unit="A", current_source=source,
                has_y=any(c["group"]=="y" for c in p.coils), turns=p.turn_count_per_coil,
                field_x_t=float(b[0]),field_y_t=float(b[1]),field_z_t=float(b[2]),
                inner_diameter_mm=inner,outer_diameter_mm=outer,length_mm=length)


def set_auxiliary_strength(state,key,*,x,y,z_mm=None,turns=None,inner_diameter_mm=None,
                           outer_diameter_mm=None,length_mm=None):
    x,y = _finite(x,"X drive"),_finite(y,"Y drive")
    if state.simulation_mode == "ideal_thin":
        if any(value is not None for value in (turns,inner_diameter_mm,outer_diameter_mm,length_mm)):
            raise ValueError("A thin action accepts its integrated field and axial plane")
        current = auxiliary_controls(state,key)
        row = state.thin_lens_planes[_STATIONS][key]
        z = row["z_mm"] if z_mm is None else _finite(z_mm,"Thin station position (mm)")
        if z < 0:
            raise ValueError("Thin plane position must be nonnegative")
        row.update(x=row["x"]+x-current["x"], y=row["y"]+y-current["y"],z_mm=z)
    else:
        if z_mm is not None:
            raise ValueError("Ideal winding stations use their installed axial centres")
        field = _station_field(state,key)
        p = field.potential
        n = p.turn_count_per_coil if turns is None else turns
        if isinstance(n,bool) or not isinstance(n,Integral) or n < 1:
            raise ValueError("Turns per winding must be a positive integer")
        if y and not any(c["group"]=="y" for c in p.coils):
            raise ValueError("This physical station has one current channel")
        inner, outer, length = _pack_dimensions(p)
        saved = state.ideal_coil_inputs.setdefault(_STATIONS,{})
        reference = saved.get(key,{}).get("reference_currents_a",list(p.currents_a))
        if field.dynamic:
            from temsim.physics.transverse_coil_field import capture_transverse_coil_fields
            raw = capture_transverse_coil_fields(state,component_keys={field.component_key},apply_edits=False)
            reference = list(next(f for f in raw if f.key == key).potential.currents_a)
        row = dict(x=x, y=y, turns=int(n), current_source="User",
                   inner_diameter_mm=_finite(inner if inner_diameter_mm is None else inner_diameter_mm,"Inner diameter"),
                   outer_diameter_mm=_finite(outer if outer_diameter_mm is None else outer_diameter_mm,"Outer diameter"),
                   length_mm=_finite(length if length_mm is None else length_mm,"Axial winding length"),
                   reference_currents_a=reference)
        # Validate the candidate against the closed-loop potential before committing the edit.
        replace(p,turn_count_per_coil=n,currents_a=(x,y),coils=_set_pack(p,row),current_segments=None)
        saved[key]=row
    _reset_caches(state)
