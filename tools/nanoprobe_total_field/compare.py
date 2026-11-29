"""Compare independent field discretizations with the same emission and apertures."""

from common import OUT, read, write
import itertools
import sys
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compare(cases):
    source_identity = None
    handoff_m = read(OUT / "electrostatic.json")["request"]["domain"]["gun_exit_m"]
    column_shift_mm = handoff_m * 1000 - 450.0
    for name in cases:
        with np.load(OUT / (name + "-tip.npz")) as tip:
            if not np.isclose(tip["z"][-1], handoff_m, rtol=0, atol=1e-12):
                raise ValueError("A mesh comparison requires the same gun-to-column interface")
            identity = (
                str(tip["source_sampling"]) if "source_sampling" in tip else "archived-original",
                str(tip["source_sha"]),
            )
        if source_identity is not None and source_identity != identity:
            raise ValueError("A mesh comparison requires identical tip emission and current weights")
        source_identity = identity
    fig, axes = plt.subplots(
        2, 1, figsize=(10.7, 6.4), sharex=True, layout="constrained"
    )
    counts, identities, values, sampled_fields = {}, {}, {}, {}
    colors = ["#9d7658", "#3d6e9c", "#006b59", "#673782"]
    for name, color in zip(cases, colors, strict=False):
        result = read(OUT / (name + "-result.json"))
        level = int(name.split("-")[0].removeprefix("magnetic"))
        order = int(name.rsplit("p", 1)[1])
        meta = read(OUT / f"mesh{level}.json")
        label = f"P{order}, {meta['cells']:,} tetrahedra"
        data = np.genfromtxt(OUT / (name + "-centroid.csv"), delimiter=",", names=True)
        for ax, col in zip(axes, ("centroid_x_um", "centroid_y_um")):
            ax.plot(data["z_mm"], data[col], color=color, lw=1.5, label=label)
        with np.load(OUT / (name + "-trace.npz")) as tr:
            ids = tr["ids"]
            loss = tr["loss"]
            last = int(tr["last_foil"])
            identities[name] = ids[(loss == -1) | (loss > last)]
        with np.load(OUT / (name + "-column.npz")) as tab:
            z = tab["z_m"]
            onaxis = tab["polar_field_T"][:, 0, 0]
        onaxis_at = CubicSpline(z, onaxis, axis=0)
        fields = {}
        for plane, pos in [
            ("C2_exit", 0.7651),
            ("C3_mid", 0.915),
            ("ADL_mid", 1.0882),
            ("HP2", 1.14454),
        ]:
            fields[plane] = onaxis_at(pos + column_shift_mm / 1000).tolist()
        values[name] = fields
        check = OUT / (name + "-native-vs-bore.csv")
        if check.is_file():
            samples = np.loadtxt(check, skiprows=1, delimiter=",")
            axial = samples[(samples[:, 1] == 0) & (samples[:, 2] == 0)]
            sampled_fields[name] = {}
            for plane, pos in (
                ("C2_exit", 765.1),
                ("HP2", 1144.54),
                ("HP1_to_HPol", 1311.75),
            ):
                pos += column_shift_mm
                (row,) = axial[np.isclose(axial[:, 0], pos, rtol=0, atol=1e-8)]
                sampled_fields[name][plane] = dict(
                    z_mm=pos,
                    native_xyz_T=row[3:6].tolist(),
                    tracking_xyz_T=row[6:9].tolist(),
                )
        counts[name] = {
            key: result[key]
            for key in (
                "gun_exit",
                "C2_transmitted",
                "sample",
                "gun_exit_nA",
                "C2_transmitted_nA",
                "sample_nA",
                "D95_um",
                "sample_centroid_um",
                "C2_incident",
                "C2_exit_direction",
                "sustained_displacement_threshold_um_to_z_mm",
                "planes",
            )
        }
    for ax, label in zip(axes, ("x", "y")):
        ax.set_ylabel(f"Centroid {label} (µm)")
        ax.axhline(0, color="#808080", lw=0.6)
        ax.grid(alpha=0.19)
        for pos in (765.1, 838.5, 991.5, 1088.2, 1144.54):
            ax.axvline(pos + column_shift_mm, color="#7b8589", ls=":", lw=0.65)
    axes[0].legend(fontsize=8)
    for x, label in [
        (765.1, "C2 exit"),
        (838.5, "C3 winding in"),
        (991.5, "C3 winding out"),
        (1088.2, "ADL"),
        (1144.54, "HP2"),
    ]:
        axes[-1].text(
            x + column_shift_mm,
            0.025,
            label,
            transform=axes[-1].get_xaxis_transform(),
            ha="center",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.75),
        )
    axes[-1].set_xlabel("Axial distance from emitting tip (mm)")
    fig.suptitle(
        "C2 aperture exit to HP2  |  Mesh dependence of the live-current centroid"
    )
    fig.savefig(OUT / "centroid-comparison.png", dpi=160)
    plt.close(fig)
    paired = {}
    quadratic = [name for name in cases if name.endswith("-p2")]
    for left, right in itertools.combinations(quadratic, 2):
        shared = np.intersect1d(identities[left], identities[right])
        if not len(shared):
            continue
        result = {}
        for name in (left, right):
            with np.load(OUT / (name + "-trace.npz")) as tr:
                indices = np.searchsorted(tr["ids"], shared)
                xy = tr["xy"][indices]
                w = tr["weights"][shared]
                by_plane = {}
                for plane in (765.1, 838.5, 1088.2, 1144.54):
                    plane += column_shift_mm
                    k = int(np.argmin(abs(tr["z"] * 1000 - plane)))
                    points = xy[:, k].astype(float) * 1e6
                    live = np.isfinite(points).all(axis=1)
                    by_plane[str(plane)] = dict(
                        live=int(live.sum()),
                        xy_um=(
                            np.average(points[live], axis=0, weights=w[live]).tolist()
                            if np.any(live)
                            else None
                        ),
                    )
                result[name] = by_plane
        paired[left + " / " + right] = dict(shared_at_C2=len(shared), cases=result)
    write(
        "comparison.json",
        dict(
            source_identity=source_identity,
            cases=counts,
            axis_field_xyz_T=values,
            native_and_tracking_on_axis=sampled_fields,
            paired_C2_transmitted_centroids=paired,
            common_C2_primary_ids={
                a + " / " + b: int(len(np.intersect1d(identities[a], identities[b])))
                for a, b in itertools.combinations(cases, 2)
            },
        ),
    )


if __name__ == "__main__":
    compare(sys.argv[1:])
