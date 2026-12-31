"""Plot verified camera counts and a separate vacuum-referenced diagnostic."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from temsim.fem.profiles import load_profile
from temsim.fem.ronchi_records import diagnostics, load_frame, read_exposure, view_data


def read(folder, report):
    wave, record = read_exposure(folder, report)
    frames = record["frames"]
    camera = record["camera"]
    images = [load_frame(folder, f) for f in frames]
    data = []
    for row, image in zip(frames, images, strict=True):
        stats = row["stats"]
        data.append(dict(setting=row["setting"], counts=stats["counts"], seed=stats["seed"],
                         camera_pA=stats["detected_pA"], exposure_ms=stats["exposure_ms"],
                         audit=row["recount"]["status"], **diagnostics(image, images[0], camera),
                         event_sha256=row["event_sha256"], tif_sha256=row["tif_sha256"]))
    summary = dict(emitted=report["emitted"], specimen=report["sample"], source=report["source_sampling"]["method"],
                   specimen_pA=wave["pupil"]["sample_pA"], alpha95_mrad=report["geometric_probe"]["alpha95_mrad"],
                   landings_sha256=report["landings_sha256"], field_sha256=report["field_sha256"],
                   film=wave["film"], energies=len(wave["channels"]), nodes=wave["channels"][0]["nodes"],
                   vacuum_l1_max=max(x["vacuum_l1"] for x in wave["channels"]),
                   frames=data, nominal_camera_mm=camera["calibration"]["camera_length_mm"],
                   field_transfer=camera["ronchi_transfer"])
    return summary, images, camera


def draw(path, data, images, camera):
    if [row["setting"] for row in data["frames"]] != [
            {"vacuum": True}, *[dict(defocus_nm=f, astig_nm=a, phi_deg=t) for f, a, t in
                                [(0, 0, 0), (-60, 0, 0), (60, 0, 0), (0, 35, 30)]]]:
        raise ValueError("Use the default carbon exposure with --controls")
    bg, ink, hint, accent = "#0b1321", "#f3f7fe", "#b2c8dc", "#58dfcb"
    fig = Figure(figsize=(14, 10.82), facecolor=bg, dpi=124)
    FigureCanvasAgg(fig)
    fig.text(.039, .944, "Nanoprobe   /   Carbon Ronchigram", fontsize=23, color=ink, weight="bold")
    film = data["film"]
    dose = data["frames"][0]["exposure_ms"]
    fig.text(.04, .904, f"Normal B    ·    300 keV    ·    {data['alpha95_mrad']:.2f} mrad α95    ·    "
             f"{film['thickness_nm']:g} nm amorphous carbon    ·    300 mm camera    ·    "
             f"{dose:g} ms per frame    ·    {data['specimen_pA']:.2f} pA at specimen", color=hint, fontsize=12)
    window = images[0][images[0] > .5*images[0].max()]
    low, high = np.percentile(window, [.1, 99.9])/1000
    low, high = int(np.floor(low))-1, int(np.ceil(high))+1
    source = "GUI default" if data["source"] == "angular_quadrature" else "Regulated Cold FEG"
    fig.text(.956, .944, source, color=accent, fontsize=15, ha="right")
    panels = [(0, False, "Vacuum"), (1, False, "Carbon at working focus"),
              (1, True, "Working focus"), (2, True, "ΔC10  −60 nm"),
              (3, True, "ΔC10  +60 nm"), (4, True, "ΔC12  +35 nm at 30°")]
    for i, (index, relative, title) in enumerate(panels):
        x = .04+.315*(i%3)
        y = .494-.406*(i//3)
        ax = fig.add_axes([x, y, .288, .288*14/10.82])
        ax.set_facecolor("#03070d")
        img, half = view_data(images[index], images[0], camera, relative=relative)
        limits = (.90, 1.10) if relative else (1000*low, 1000*high)
        ax.imshow(img, extent=(-half, half, -half, half), origin="lower", interpolation="nearest",
                  vmin=limits[0], vmax=limits[1], cmap="gray")
        ax.text(.035, .942, title, transform=ax.transAxes, color=ink, weight="bold", fontsize=12)
        rms = data["frames"][index]["rms_fraction_25_mrad"]
        tag = f"Ratio   ·   RMS {rms:.2%}" if relative else "Raw counts"
        ax.text(.035, .034, tag, transform=ax.transAxes, color=accent, fontsize=10.5)
        ax.plot([24., 34.], [-32., -32.], lw=2.1, color=ink)
        ax.text(29., -35.6, "10 mrad", color=ink, fontsize=9, ha="center")
        for edge in ax.spines.values():
            edge.set_color("#30405a")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(.04, .049, f"Raw display    {low}–{high}k electrons/pixel     |     Carbon / vacuum    0.90–1.10"
             "     |     Shot-noise corrected RMS within 25 mrad", color=ink, fontsize=11)
    fig.text(.04, .022, "Same carbon volume and optical settings throughout. Diagnostic offsets apply to the "
             "incident wave. Nominal angular scale in camera coordinates.", color=hint, fontsize=10)
    fig.savefig(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("illumination", type=Path)
    p.add_argument("exposure", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--compare", type=Path, nargs="*", default=[])
    p.add_argument("--standard", type=Path, nargs=2, metavar=("TRIAL", "EXPOSURE"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = load_profile(args.illumination/"result.json")
    data, images, camera = read(args.exposure, report)
    draw(args.output/"carbon.png", data, images, camera)
    data["sampling_checks"] = []
    for path in args.compare:
        check, _, _ = read(path, report)
        if check["film"] != data["film"] or check["frames"][1]["setting"] != data["frames"][1]["setting"]:
            raise ValueError("Not the same film and focus")
        data["sampling_checks"].append(check)
    if args.standard:
        trial, exposure = args.standard
        standard, raw, camera = read(exposure, load_profile(trial/"result.json"))
        draw(args.output/"carbon-default.png", standard, raw, camera)
        data["standard_comparison"] = standard
    (args.output/"measurement.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
