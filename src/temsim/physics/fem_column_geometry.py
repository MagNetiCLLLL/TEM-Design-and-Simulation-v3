"""Mechanical apertures and the axial step grid of the Nanoprobe material-field column."""

import numpy as np


def column_landmarks(gun_exit_m):
    return np.array([0.8385, 0.915, 1.0882, 1.1445, 1.14454]) + (gun_exit_m - .45)


def column_grid(reference, gun_exit_m, *, magnetic_z_m=None):
    translated = reference + (gun_exit_m - reference[0])
    grid = np.unique(np.r_[translated, column_landmarks(gun_exit_m)])
    if magnetic_z_m is not None:
        # Resolve the sampled objective fringe and hard-edge transitions even
        # when the reference trajectory took larger steps through a weak field.
        samples = np.asarray(magnetic_z_m)
        additions = np.r_[samples, (samples[:-1] + samples[1:]) / 2]
        additions = additions[(additions > grid[0]) & (additions < grid[-1])]
        upper = grid.searchsorted(additions)
        clear = np.minimum(grid[upper] - additions, additions - grid[upper - 1]) > 1e-10
        grid = np.unique(np.r_[grid, additions[clear]])
    return grid


def foil_intervals(grid, ring):
    mid = .5 * (grid[:-1] + grid[1:])
    spans = np.flatnonzero((mid >= ring["start_m"]) & (mid <= ring["stop_m"]))
    if (not len(spans) or not np.allclose([grid[spans[0]], grid[spans[-1]+1]],
            [ring["start_m"], ring["stop_m"]], atol=1e-12, rtol=0)):
        raise ValueError(f"The tracking grid must resolve both faces of {ring['key']}.")
    return spans


def column_stops(z, request):
    from temsim.assembly.catalog import AssemblyCatalog, AssemblySelection
    from pathlib import Path
    from temsim.optics.column import default_state
    from temsim.physics.potential_geometry import capture_potential_geometry
    from temsim.physics.unified_particle_contacts import compile_contact_geometry

    state = default_state()
    catalog = AssemblyCatalog()

    def selected(options, filename):
        return next(item.name for item in options if Path(item.file).name == filename)

    installed = AssemblySelection(
        selected(catalog.guns, "FEG.toml"),
        selected(catalog.columns, "C3_ProbeCorrector.toml"),
        selected(catalog.recording_systems, "NoEnergyFilter.toml"),
    )
    catalog.apply(state, installed)
    from temsim.column.state_layout import apply_physical_layout_to_state

    apply_physical_layout_to_state(state)
    mech = compile_contact_geometry(capture_potential_geometry(state, z[0], z[-1]))
    mid = (z[:-1] + z[1:]) / 2
    radius = np.full(len(mid), np.inf)
    owner = np.full(len(mid), "", dtype="U100")
    foils = {row["key"]: row for row in request["rings"]
             if row["key"] in ("condenser_aperture_2", "condenser_aperture_3")}
    for i, (key, piece) in enumerate(mech.rows):
        if not mech.native[i] or np.any(mech.origins_mm[i, :2]):
            raise ValueError("Tilted or displaced mechanical stop: " + key)
        rr = mech.radii_mm[i] * 0.001
        if key in foils and mech.aperture[i]:
            # The actual inserted plate is captured by the solved electrode.
            # Its independent housing is included in the other mechanical rows.
            continue
        use = (
            (mid >= mech.axial_lower_m[i])
            & (mid <= mech.axial_upper_m[i])
            & (rr < radius)
        )
        radius[use] = rr
        owner[use] = key
    # The electrically grounded liner is also an absorbing surface.
    for ring in request["grounded_liner"]:
        # For coincident bores attribute impact to the explicit conducting liner.
        use = (
            (mid >= ring["start_m"])
            & (mid <= ring["stop_m"])
            & (ring["inner_m"] <= radius)
        )
        owner[use] = ring["key"]
        radius[use] = ring["inner_m"]
    for ring in foils.values():
        spans = foil_intervals(z, ring)
        spans = spans[ring["inner_m"] <= radius[spans]]
        radius[spans] = ring["inner_m"]
        owner[spans] = ring["key"]
    if np.max(radius) > 0.0028800001:
        raise ValueError("The installed bore exceeds the magnetic sampling volume")
    keys, owners = np.unique(owner, return_inverse=True)
    return radius, keys, owners
