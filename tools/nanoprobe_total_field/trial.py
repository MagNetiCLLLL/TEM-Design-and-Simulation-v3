"""Trace paired tip emission through the saved total fields."""

from common import OUT, read, sha
import sys

import numpy as np
from scipy.constants import c
from temsim.fem.profiles import TIP_PAIR_SCHEMA, gun_inputs, paired_tip_population
from temsim.gun_module_length import installed_gun_exit_mm
from temsim.physics.fei_tip_transport import transport, REST_EV
from temsim.physics.joint_fem_column import propagate
from temsim.physics.fem_column_geometry import column_grid, column_landmarks, column_stops, foil_intervals


def source(base=OUT, *, paired=False):
    """Load the immutable source seed archive, optionally preparing a new emission."""
    profile = read(base / "tip-source.json")
    track = base / "tip-source.npz"
    if sha(track) != profile["source_file_sha256"]:
        raise ValueError("Original tip source changed")
    with np.load(track) as archive:
        # Only source phase space, absolute current and mechanical geometry.
        data = {k: archive[k] for k in ("phase", "weight_uA", "z")}
        np.testing.assert_array_equal(archive["source_ids"], np.arange(100000))
        sampling = str(archive["source_sampling"]) if "source_sampling" in archive else profile.get("source_sampling")
    if (
        data["phase"].shape != (100000, 6)
        or len(data["weight_uA"]) != 100000
        or not np.isfinite(data["phase"]).all()
        or not np.all(data["weight_uA"] > 0)
        or not np.isclose(data["weight_uA"].sum(), 15.0)
    ):
        raise ValueError("Unexpected tip population")
    if paired:
        data["phase"], data["weight_uA"], source_sha = paired_tip_population(
            data["phase"], data["weight_uA"], sampling=sampling
        )
        profile = dict(profile, source_sampling=TIP_PAIR_SCHEMA, source_phase_current_sha256=source_sha)
    return profile, data


def electric(base=OUT):
    path = base / "electrostatic.npz"
    receipt = read(base / "electrostatic.json")
    if sha(path) != receipt["file_sha256"]:
        raise ValueError("Electrode FEM checksum mismatch")
    table = np.load(path)
    if str(table["sha"]) != receipt["request_sha256"]:
        table.close()
        raise ValueError("The electric potential table belongs to another electrode request")
    return table


def gun(name, destination=OUT, base=OUT, *, source_ids=None):
    profile, data = source(base, paired=True)
    source_sha = profile["source_phase_current_sha256"]
    profile_stops = profile["gun_stops"]
    elec = read(base / "electrostatic.json")["request"]
    gun_exit_m = float(elec["domain"]["gun_exit_m"])
    if not np.isclose(gun_exit_m, installed_gun_exit_mm() * .001, rtol=0, atol=1e-14):
        raise ValueError("Rebuild the fields for the installed gun exit before tracing")
    if elec.get("accelerator_stack"):
        from temsim.physics.planar_gun_field import request_digest
        if profile.get("electric_request_sha256") != request_digest(elec):
            raise ValueError("Gun interception profile and electrode field have different origins")
        material_keys = {
            row["key"]: row for row in elec["floating_conductors"] + elec["dielectrics"]
        }
        if sorted(material_keys) != sorted(stop["key"] for stop in profile_stops if stop["key"] in material_keys):
            raise ValueError("Missing or duplicate floating conductor or insulator in the gun stops")
    else:
        material_keys = {}
    for stop in profile_stops:
        if stop["key"] in material_keys:
            if stop != material_keys[stop["key"]]:
                raise ValueError("Gun material differs from the electrostatic mesh: " + stop["key"])
            continue
        if stop["key"] in (
            "accelerator_bore",
            "gun_deflector_bore",
            "gun_stigmator_bore",
            "outside_outlet_entrance",
        ):
            continue  # Mechanical envelopes, with no independently driven electrode.
        if stop["key"] == "C1_aperture":
            ring = next(w for w in elec["rings"] if w["key"] == "C1_aperture")
            np.testing.assert_allclose(
                [ring[k] for k in ("start_m", "stop_m", "inner_m")],
                [stop[k] for k in ("start_m", "stop_m", "inner_m")],
                rtol=0,
                atol=1e-15,
            )
            continue
        matches = [
            w
            for w in elec["rings"]
            if all(
                w[k] == stop[k]
                for k in ("start_m", "stop_m", "inner_m", "outer_m", "potential_rise_v")
            )
        ]
        if not matches and not (
            stop["key"].startswith("grounded_outlet")
            and stop["potential_rise_v"] == elec["high_tension_v"]
        ):
            raise ValueError(
                "Gun interception geometry differs from electrodes: " + stop["key"]
            )
    phase = data["phase"]
    # A display-only replay uses a private directory and retains the original
    # emission IDs. Full production checkpoints keep their original indexing.
    selected = {}
    if source_ids is not None:
        if any(destination.iterdir()):
            raise ValueError("A sampled replay requires a fresh destination")
        phase = phase[source_ids]
        selected["source_ids"] = source_ids
    field_sha = read(base / (name + ".json"))["solution_sha256"]
    gun_sha = sha(base / (name + "-gun.npz"))
    with electric(base) as el, np.load(base / (name + "-gun.npz")) as gh:
        if "polar_field_T" not in gh:
            raise ValueError(
                "The current gun requires its three-dimensional FEM field table"
            )
        if str(gh["field_sha"]) != field_sha:
            raise ValueError("Gun table has different winding solution")
        if abs(float(gh.get("gun_exit_m", .45)) - gun_exit_m) > 1e-14:
            raise ValueError("The electrostatic and magnetic gun exits differ")
        ef, bf, metal = gun_inputs(profile, el, gh)
        z = np.unique(np.r_[np.linspace(0, 0.04, 61), np.linspace(0.04, gun_exit_m, 151)])
        electric_sha = str(el["sha"])
        chunks = []
        for start in range(0, len(phase), 5000):
            chunk = destination / (name + f"-gun-{gun_sha[:12]}-E-{electric_sha[:12]}-source-{source_sha[:12]}-tip-{start:05d}.npz")
            if chunk.exists():
                with np.load(chunk) as f:
                    if (
                        str(f["field_sha"]) != field_sha
                        or str(f["electric_sha"]) != str(el["sha"])
                        or "source_sha" not in f
                        or str(f["source_sha"]) != source_sha
                        or str(f["source_sampling"]) != TIP_PAIR_SCHEMA
                        or int(f["start"]) != start
                        or str(f["gun_sha"]) != gun_sha
                    ):
                        raise ValueError("Stale partial tip trace")
                chunks.append(chunk)
                continue
            block = phase[start : start + 5000]
            ev, ends, paths = transport(block, ef, bf, metal, z, len(block), 0.5, gun_exit_m=gun_exit_m)
            if (ev < -2).any():
                raise ValueError(
                    f"Gun transport unresolved: {np.unique(ev,return_counts=True)}"
                )
            np.savez(
                chunk,
                events=ev,
                ends=ends,
                paths=paths,
                field_sha=field_sha,
                electric_sha=el["sha"],
                source_sha=source_sha,
                source_sampling=TIP_PAIR_SCHEMA,
                gun_sha=gun_sha,
                start=start,
            )
            chunks.append(chunk)
            print("tip rays completed", start + len(block), flush=True)
        data_out = {}
        for k in ("events", "ends", "paths"):
            items = []
            for chunk in chunks:
                with np.load(chunk) as f:
                    items.append(f[k])
            data_out[k] = np.concatenate(items)
        np.savez(
            destination / (name + "-tip.npz"),
            **data_out,
            z=z,
            field_sha=field_sha,
            electric_sha=el["sha"],
            source_sha=source_sha,
            source_sampling=TIP_PAIR_SCHEMA,
            seed_archive_sha256=profile["source_file_sha256"],
            gun_sha=gun_sha,
            **selected,
        )


def column(name, destination=OUT, base=OUT):
    profile, data = source(base, paired=True)
    receipt = read(base / (name + "-bore.json"))
    col = base / (name + "-column.npz")
    if sha(col) != receipt["column_table_sha256"]:
        raise ValueError("Magnetic force table changed")
    with np.load(destination / (name + "-tip.npz")) as tip:
        # Column transport needs the gun endpoints, not its recorded XY display arrays.
        fields = ("gun_sha", "source_sha", "source_sampling", "field_sha", "electric_sha",
                  "events", "ends", "z", "source_ids")
        inp = {key: tip[key] for key in fields if key in tip}
    if (
        str(inp["gun_sha"]) != receipt["gun_table_sha256"]
        or str(inp["source_sha"]) != profile["source_phase_current_sha256"]
        or "source_sampling" not in inp or str(inp["source_sampling"]) != TIP_PAIR_SCHEMA
    ):
        raise ValueError("The gun exit and the selected source or field table differ")
    events = inp["events"]
    ids = np.where(events == -1)[0]
    ends = inp["ends"]
    gun_exit_m = float(profile.get("gun_exit_m", .45))
    shift = gun_exit_m - .45
    if (abs(gun_exit_m - installed_gun_exit_mm() * .001) > 1e-14
            or abs(float(inp["z"][-1]) - gun_exit_m) > 1e-14
            or not np.allclose(ends[ids, 2], gun_exit_m, atol=1e-14, rtol=0)):
        raise ValueError("The tracked gun exit does not meet the installed column entrance")
    # The immutable tip-seed archive also carries the reference column step grid.
    # Keep its relative positions and all step sizes when the whole column moves.
    landmarks = column_landmarks(gun_exit_m)
    with np.load(col) as magnetic:
        magnetic_nodes = magnetic["z_m"] if receipt.get("hard_edge_lens") else None
    z = column_grid(data["z"], gun_exit_m, magnetic_z_m=magnetic_nodes)
    request = read(base / "electrostatic.json")["request"]
    radius, keys, owner = column_stops(z, request)
    sample = z[-1]
    nodes = np.empty(2 * len(z) - 1)
    nodes[::2] = z
    nodes[1::2] = (z[1:] + z[:-1]) / 2
    c2, = (ring for ring in request["rings"]
           if ring["key"] == "condenser_aperture_2")
    foil = foil_intervals(z, c2)
    last = int(foil[-1])
    desired = np.r_[
        np.arange(gun_exit_m, sample, 0.001),
        np.arange(z[last + 1], 1.155 + shift, 0.00025),
        landmarks,
        sample,
    ]
    obs = np.unique(
        np.clip(
            np.r_[np.searchsorted(z, desired), foil[0], last + 1, len(z) - 1],
            0,
            len(z) - 1,
        )
    )
    with np.load(col) as table, electric(base) as el:
        if abs(float(table.get("gun_exit_m", .45)) - gun_exit_m) > 1e-14:
            raise ValueError("The column field was tabulated for another gun exit")
        if str(inp["field_sha"]) != str(table["field_sha"]) or str(el["sha"]) != str(
            inp["electric_sha"]
        ):
            raise ValueError("Tip and column use different fields")
        ez = el["z"]
        j = np.searchsorted(ez, nodes, side="right") - 1
        dz = ez[j + 1] - ez[j]
        mesh = dict(
            z=z,
            radius=radius,
            observations=obs,
            electric_r=el["r"],
            electric_v=el["voltage"],
            electric_index=j,
            electric_dz=dz,
            electric_fraction=(nodes - ez[j]) / dz,
            reference_factor=c / (2 * np.sqrt(300000.0 * (300000.0 + 2 * REST_EV))),
        )
        from temsim.physics.bore_interpolation import identify_column
        from temsim.physics.joint_fem_column import POLAR_INTERPOLATION
        verified = identify_column(table, receipt["column_table_sha256"])
        end, loss, paths, oz = propagate(mesh, verified, ends[ids])
    np.savez(
        destination / (name + "-trace.npz"),
        column_interpolation=POLAR_INTERPOLATION,
        field_sha=receipt["solution_sha256"],
        electric_sha=inp["electric_sha"],
        source_sha=inp["source_sha"],
        source_sampling=TIP_PAIR_SCHEMA,
        ids=ids,
        loss=loss,
        xy=paths,
        z=oz,
        end=end,
        owner=owner,
        keys=keys,
        grid=z,
        last_foil=last,
        weights=data["weight_uA"][inp["source_ids"]] if "source_ids" in inp else data["weight_uA"],
        sample_z_m=sample,
        radius=radius,
    )
    print(
        "gun exit",
        len(ids),
        "C2 transmitted",
        ((loss == -1) | (loss > last)).sum(),
        "sample",
        (loss == -1).sum(),
        flush=True,
    )


if __name__ == "__main__":
    {"gun": gun, "column": column}[sys.argv[1]](sys.argv[2])
