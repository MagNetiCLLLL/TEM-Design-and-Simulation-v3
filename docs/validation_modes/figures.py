"""Audit four separate FEM measurements and render the TEM bandwidth comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import normal_default
from temsim.fem.detector_counts import audit_channels, doublet_evidence, load_scan
from temsim.fem.profiles import load_profile, default_fem_profile
from temsim.fem.projector import trial_trace
from temsim.fem.tem_camera import load_camera
from temsim.fem.tem_evidence import camera_evidence


def compare(root, nano):
    profile = load_profile(default_fem_profile())
    normal = normal_default.verify(nano, profile, dual_gap=True, emitted=100000, seed=82671, mg_feg=True)
    screen = load_profile(root / "flu/projection.json")
    if (screen["incident_landings_sha256"] != normal["landings_sha256"]
            or screen["geometry"]["detector"] != "flu_screen"
            or screen["validation"]["status"] != "PASS"):
        raise ValueError("Wrong screen or incident source")
    scan = root / "haadf"
    audit = audit_channels(scan)
    _, _, tables, haadf = load_scan(scan / "si110.npz")
    normal_default.check_scan_source(nano, scan, haadf)
    if audit["status"] != "PASS":
        raise ValueError("HAADF counts do not balance")
    micro, _ = trial_trace(root / "micro/micro_probe", profile)
    camera = root / "strict"
    counts, meta = load_camera(camera, profile, repeat_draw=True)
    spots = camera_evidence(counts, meta, directory=camera)
    ctf = load_profile(root / "verified-hrtem.json")
    if (ctf["landings_sha256"] != micro["landings_sha256"]
            or meta["source_sha256"] != micro["landings_sha256"]
            or spots.get("incident_cone") != micro["incident_cone"]):
        raise ValueError("Microprobe measurements must share the same launch")
    return {
        "nano_source": normal["landings_sha256"],
        "nano_image": {key: screen[key] for key in (
            "specimen_rays", "detector_rays", "detector_pA", "illumination_alpha95_mrad", "vacuum_probe")},
        "nano_diffraction": dict(counts=haadf["counts"], dwell_us=haadf["dwell_us"],
                                 central_line=tables["detected"][len(tables["detected"])//2].tolist(),
                                 audit=audit["status"], evidence=doublet_evidence(tables["detected"])),
        "micro_source": micro["landings_sha256"],
        "micro_diffraction": dict(counts=meta["counts"], exposure_ms=meta["exposure_ms"], evidence=spots),
        "micro_image": {k: ctf[k] for k in ("target", "objective_um", "camera_pitch_um", "installed",
                                              "hypothetical_sensor")},
    }


def draw(data, destination):
    from matplotlib.figure import Figure

    tem = data["micro_image"]
    fig = Figure(figsize=(10, 4.9), dpi=155, facecolor="#f7f9fb")
    ax = fig.add_axes([.082, .20, .88, .58], facecolor="#f7f9fb")
    ink = "#102f44"
    fig.text(.08, .902, "Microprobe imaging at 100,000×", fontsize=17, weight="bold", color=ink)
    fig.text(.08, .836, "On-axis weak-phase transfer   /   30 µm objective aperture   /   0 nm defocus   /   5 energy groups",
             color="#455967", fontsize=10)
    for k in ("left", "bottom", "top", "right"):
        ax.spines[k].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6e1e7", lw=.8)
    ax.tick_params(colors=ink, length=0, pad=7, labelsize=9)
    ax.set(xlim=(0, 6.2), ylim=(0, 1.08))
    ax.set_xlabel("Spatial frequency (nm⁻¹)", color=ink, fontsize=10)
    ax.set_ylabel("Mean |CTF|", color=ink, fontsize=10)
    limit = tem["installed"]["nyquist_nm_inv"]
    ax.axvline(limit, color="#a14114", linestyle="--", lw=1.1)
    ax.text(limit+.06, .98, "Installed limit\n1.79 nm⁻¹", color="#a14114", va="top", fontsize=9)
    for record, color, label in (
        (tem["installed"], "#bf4e14", "Installed 28 µm pixels"),
        (tem["hypothetical_sensor"]["transfer"], "#00777a", "Simulated 2.5 µm pixels"),
    ):
        freq = np.array(record["frequency_nm_inv"])
        ok = freq <= record["bandwidth_nm_inv"]
        ax.plot(freq[ok], np.array(record["ctf_mean"])[ok], color=color, lw=2.1, marker=".", ms=3.7, label=label)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=ink, borderpad=.2)
    fig.text(.08, .043, "Current-weighted response including pixel integration. Source angular spread and detector blur are omitted.",
             color="#455967", fontsize=9)
    fig.savefig(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("nano", type=Path)
    args = cli.parse_args()
    record = compare(args.root, args.nano)
    output = Path(__file__).parent
    (output / "measurements.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n",
                                               encoding="utf8", newline="\n")
    draw(record, output / "tem-transfer.png")
