"""Single curved-tip-to-post-specimen electrode FEM using one Dirichlet assignment."""

from common import BASE_PROFILE, DEFAULTS, ROOT, read
import numpy as np
from temsim.fem.profiles import APERTURE_ELECTRODES, fem_aperture_openings, input_file
from temsim.physics.continuous_gun_field import mesh_axes
from temsim.physics.planar_gun_field import request_digest


def extend_axis(old, faces):
    """Insert exact material faces, merging equivalent floating-point coordinates."""
    out = list(old)
    for x in sorted(set(faces)):
        j = np.argmin(abs(np.asarray(out) - x))
        if abs(out[j] - x) < 1e-14:
            out[j] = x
        else:
            out.append(x)
    return np.sort(out)


def base_request_and_axes(opening_edits=None):
    doc = read(ROOT / "configs/physics/gun_electrode_seed.json")
    q = doc["request"]
    assert request_digest(q) == doc["sha"]
    # Recreate the trusted tip grid from its input geometry alone.
    r, z = mesh_axes(q)
    cfg = DEFAULTS["electrostatic"]
    end = cfg["exit_mm"] / 1000
    walls = [
        dict(w, stop_m=min(w["stop_m"], end), potential_rise_v=q["high_tension_v"])
        for w in q["grounded_liner"]
        if w["start_m"] < end
    ]
    assert walls[-1]["stop_m"] == end
    joints = []
    for i, (a, b) in enumerate(zip(walls, walls[1:])):
        assert abs(a["stop_m"] - b["start_m"]) < 1e-14
        if (a["inner_m"], a["outer_m"]) != (b["inner_m"], b["outer_m"]):
            joints.append(
                dict(
                    key=f"grounded_outlet_joint:{i}",
                    start_m=a["stop_m"],
                    stop_m=a["stop_m"],
                    inner_m=min(a["inner_m"], b["inner_m"]),
                    outer_m=max(a["outer_m"], b["outer_m"]),
                    potential_rise_v=q["high_tension_v"],
                )
            )
    # Inserted metal foils are in contact with the grounded column liner.
    # Only their exposed annulus inside the liner needs an additional constraint.
    point = read(BASE_PROFILE)
    if point.get("format") == "fem-rebuild-inputs-v1":
        from temsim.fem import normal_default
        installed = normal_default.aperture_request(normal_default.settings())
    else:
        installed = read(input_file(point, "electrodes"))["request"]
    openings = fem_aperture_openings(installed, opening_edits)
    foils = []
    for key, lo, hi, ri in (
        ("C1_aperture", 0.4449, 0.4451, openings["c1_aperture_um"] / 2e6),
        ("condenser_aperture_2", 0.7649, 0.7651, openings["c2_aperture_um"] / 2e6),
        ("condenser_aperture_3", 1.0099, 1.0101, openings["c3_aperture_um"] / 2e6),
    ):
        wall = next(w for w in walls if w["start_m"] <= lo and w["stop_m"] >= hi)
        foils.append(
            dict(
                key=key,
                start_m=lo,
                stop_m=hi,
                inner_m=ri,
                outer_m=wall["inner_m"],
                potential_rise_v=q["high_tension_v"],
            )
        )
    q["rings"] = (
        [w for w in q["rings"] if not w["key"].startswith("grounded_outlet")]
        + walls
        + joints
        + foils
    )
    q["domain"]["exit_m"] = end
    pitch = cfg["downstream_max_pitch_mm"]
    q["numerics"]["downstream_max_axial_pitch_mm"] = (
        int(pitch) if float(pitch).is_integer() else pitch
    )

    r = extend_axis(r, [w[k] for w in walls + foils for k in ("inner_m", "outer_m")])
    z = extend_axis(
        z,
        [w[k] for w in walls + foils for k in ("start_m", "stop_m")]
        + list(np.arange(0.5 + pitch / 1000, end, pitch / 1000)),
    )
    return q, r, z


def save_transport_field(path, q, fem):
    parents = np.repeat(fem.cut_cells.ravel(), 2)
    selected = fem.lookup[parents]
    ids = np.unique(selected[selected >= 0])
    indices = np.full(fem.cut_cells.shape, -1, np.int32)
    indices[fem.cut_cells] = np.arange(fem.cut_cells.sum())
    np.savez_compressed(
        path,
        r=fem.r,
        z=fem.z,
        voltage=fem.nodal_voltage,
        cut_index=indices,
        lookup=np.where(selected >= 0, np.searchsorted(ids, selected), -1),
        origin=fem.origin[ids],
        inverse=fem.inverse[ids],
        grad=fem.gradient[ids],
        phi0=fem.phi0[ids],
        sha=request_digest(q),
    )


def run(c1_aperture_diameter_um=None, *, opening_edits=None):
    import sys
    import common
    from gun_shield_electric import run as solve_installed

    solve_installed(common, sys.modules[__name__], c1_aperture_diameter_um, opening_edits=opening_edits)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in APERTURE_ELECTRODES:
        parser.add_argument("--" + key.replace("_", "-"), type=float, metavar="DIAMETER",
                            help="Foil diameter in micrometres; defaults to the selected working point.")
    parser.add_argument("--prepare-only", action="store_true", help="Validate the installed electrode grid without solving.")
    args = parser.parse_args()
    edits = {key: getattr(args, key) for key in APERTURE_ELECTRODES if getattr(args, key) is not None}
    if args.prepare_only:
        import sys
        import common
        from gun_shield_electric import installed_axes_and_request
        from temsim.fem.profiles import fem_gun_lens_voltage_kv
        lens_kv = fem_gun_lens_voltage_kv(excitation=common.read(common.excitation_file()))
        request, r, z, _ = installed_axes_and_request(sys.modules[__name__], opening_edits=edits,
                                                      gun_lens_voltage_kv=lens_kv)
        print(f"Electrode grid {len(r)} x {len(z)} nodes, {len(request['rings'])} electrode annuli.")
    else:
        run(opening_edits=edits)
