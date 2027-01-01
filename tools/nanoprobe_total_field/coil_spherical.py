"""Measure object-referred geometric spherical aberration of an Ideal Coil relay.

Use fresh imaging outputs from calibrate_coil_projection --request JOB --check.
Each case uses its own 1 nm X/Y position transfer, including image parity and
rotation. Input angle is in radians. The coefficients describe transverse
ray displacement in the object frame and are not fitted wavefront phases.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TILTS_MRAD = np.array([.001, .01, .1, .5, 1., 5., 10., 20., 30.])


def _transfer(trials, key, value):
    rows = [r for r in trials if r.get(key) == value]
    if len(rows) != 1 or rows[0]["camera_hits"] != 4:
        raise ValueError(f"Need four camera arrivals at {key}={value} in exactly one trial")
    row = rows[0]
    matrix = np.asarray(row["xy_transfer"], dtype=float)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 2x2 camera response")
    gain = np.linalg.norm(matrix)/np.sqrt(2.)
    expected = row["position_gain" if key == "radius_nm" else "angular_gain_mm"]
    if not np.isclose(gain, expected, rtol=1.e-10, atol=1.e-12):
        raise ValueError("Inconsistent camera transfer and reported gain")
    if key == "tilt_mrad" and not np.isclose(
            gain*np.tan(value*.001), row["rms_offset_mm"], rtol=1.e-10, atol=1.e-12):
        raise ValueError("Inconsistent camera displacement")
    if not np.isfinite(row["max_center_shift_mm"]) or row["max_center_shift_mm"] < 0.:
        raise ValueError("Invalid opposite-pair centre shift")
    return matrix, row["max_center_shift_mm"]


def _fit(angle, displacement, linear, degree):
    """Fit displacement/angle over a finite angular band, with measured C1 fixed."""
    columns = np.arange(3, degree+1, 2)
    selected = angle <= (.020 if degree == 5 else .030)
    scale = angle[selected].max()
    powers = (angle[:, None]/scale)**(columns-1)
    data = displacement/angle[:, None] - linear
    coeff, _, rank, _ = np.linalg.lstsq(powers[selected], data[selected], rcond=None)
    if rank != len(columns):
        raise ValueError("Angular probes cannot resolve the requested orders")
    residual = (data-powers @ coeff)*angle[:, None]*1.e6  # nm
    terms = np.vstack((linear, coeff/scale**(columns[:, None]-1)))
    return dict(tilts_mrad=(angle[selected]*1000.).tolist(),
                radial_mm={f"C{i}": float(value) for i, value in zip(range(1, degree+1, 2), terms[:, 0], strict=True)},
                tangential_mm={f"C{i}": float(value) for i, value in zip(range(1, degree+1, 2), terms[:, 1], strict=True)},
                max_fit_residual_nm=float(np.linalg.norm(residual[selected], axis=1).max()),
                residual_at_30_mrad_nm=float(np.linalg.norm(residual[-1])))


def _components(m):
    # For +X the positive tangential direction is +Y. For +Y it is -X.
    return np.stack(((m[..., 0, 0]+m[..., 1, 1])*.5, (m[..., 1, 0]-m[..., 0, 1])*.5), axis=-1)


def measure(report):
    """Measure the full angular fan, including defocus, before fitting any model."""
    if "imaging" not in report or report["imaging"]["projection"] != "imaging":
        raise ValueError("Expected an imaging calibration")
    row = report["imaging"]
    pairs = row.get("finite_pairs")
    if not pairs or not pairs.get("angular_response"):
        raise ValueError("Missing native camera pairs. Run calibrate_coil_projection with --check")
    if (pairs["pair_order"] != ["+X", "-X", "+Y", "-Y"] or pairs["energy_ev"] != 300000.
            or not np.isclose(pairs["camera_z_mm"], 2986.65, rtol=0., atol=1.e-7)
            or not np.allclose(row["paraxial"]["z_mm"], [1599.2, 2986.65], rtol=0., atol=1.e-7)):
        raise ValueError("Expected the 300 kV specimen and camera planes and native X/Y pair order")
    trials = pairs["projection_trials"]
    position, shift = _transfer(trials, "radius_nm", 1.)
    matrices, shifts = zip(*(_transfer(trials, "tilt_mrad", angle) for angle in TILTS_MRAD))
    if np.linalg.det(position) <= 0. or np.linalg.matrix_rank(position) < 2:
        raise ValueError("Singular or reflected object transfer")
    angles = TILTS_MRAD*.001
    slopes = np.tan(angles)
    fraction = (slopes[0]/slopes[1])**2
    b0 = (matrices[0]-fraction*matrices[1])/(1.-fraction)
    native = pairs["angular_response"]
    if (native["tilts_mrad"] != TILTS_MRAD[:2].tolist() or not np.isclose(
            np.linalg.norm(b0)/np.sqrt(2.), native["angular_gain_at_camera_mm"], rtol=1.e-7, atol=1.e-10)):
        raise ValueError("Inconsistent near-axis tilt extrapolation")
    # The finite-pair engine divides each opposite-pair half-difference by
    # tan(angle). Restore the displacement before fitting in true angle.
    linear = _components(np.linalg.solve(position, b0))
    camera = np.asarray(matrices[2:])*slopes[2:, None, None]
    obj = np.linalg.solve(position, camera)
    signed = _components(obj)
    angular = []
    for tilt, axis, sensor, delta in zip(TILTS_MRAD[2:], signed, camera, obj, strict=True):
        radial, tangent = axis
        other = delta-np.array([[radial, -tangent], [tangent, radial]])
        angular.append(dict(tilt_mrad=float(tilt), camera_rms_mm=float(np.linalg.norm(sensor)/np.sqrt(2.)),
                            radial_um=float(radial*1000.), tangential_um=float(tangent*1000.),
                            rms_um=float(np.linalg.norm(delta)*1000./np.sqrt(2.)),
                            non_rotational_rms_um=float(np.linalg.norm(other)*1000./np.sqrt(2.))))
    return dict(energy_ev=pairs["energy_ev"], camera_z_mm=pairs["camera_z_mm"],
                position_gain=float(np.linalg.norm(position)/np.sqrt(2.)),
                position_transfer=position.tolist(), angular_gain_at_camera_mm=native["angular_gain_at_camera_mm"],
                max_pair_center_shift_mm=max(shift, *shifts), tilts=angular, rms_30_mrad_um=angular[-1]["rms_um"],
                fit_through_20_mrad=_fit(angles[2:], signed, linear, 5),
                sensitivity_through_30_mrad=_fit(angles[2:], signed, linear, 7))


def compare(baseline, active):
    before, after = baseline["rms_30_mrad_um"], active["rms_30_mrad_um"]
    return dict(gain_ratio=active["position_gain"]/baseline["position_gain"],
                reduction_30_mrad_um=before-after,
                reduction_30_mrad_percent=100.*(before-after)/before if before else None)


def plot(path, baseline, active):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 5.2), dpi=150)
    fig.subplots_adjust(left=.09, right=.97, top=.76, bottom=.15, wspace=.3)
    axes = fig.subplots(1, 2)
    ink = "#172f49"
    fig.text(.045, .91, "Imaging error referred to the specimen", color=ink, fontsize=18, weight="bold")
    for entry, name, color, marker in ((baseline, "Previous", "#c56d20", "s"),
                                       (active, "Current", "#007a79", "o")):
        rows = entry["tilts"]
        tilts = [r["tilt_mrad"] for r in rows]
        for ax, key, scale in zip(axes, ("radial_um", "tangential_um"), (1., 1000.), strict=True):
            ax.plot(tilts, [r[key]*scale for r in rows], marker=marker, color=color, lw=1.8,
                    label=f"{name}   {entry['position_gain']:,.1f}×", markersize=5)
    for ax, label in zip(axes, ("Radial displacement (µm)", "Tangential displacement (nm)"), strict=True):
        ax.set_ylabel(label, color=ink)
        ax.set_xlabel("Ray angle at specimen (mrad)", color=ink)
        ax.grid(color="#e1e7ec", lw=.65)
        ax.axhline(0., color=ink, lw=.7)
        ax.tick_params(colors=ink)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.036, .89),
               ncol=2, frameon=False, fontsize=11)
    fig.savefig(path)


def load(path):
    raw = path.read_bytes()
    return dict(projection_sha256=hashlib.sha256(raw).hexdigest(), **measure(json.loads(raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--projection", required=True, type=Path, help="Current imaging calibration JSON")
    parser.add_argument("--baseline", required=True, type=Path, help="Reference imaging calibration JSON")
    parser.add_argument("--plot", type=Path, help="Save a signed residual chart")
    args = parser.parse_args()
    previous, current = load(args.baseline), load(args.projection)
    result = dict(baseline=previous, active=current, comparison=compare(previous, current),
                  definition="Object-referred transverse ray displacement from opposite camera pairs. "
                             "Positive radial follows the launch tilt. Positive tangential is +90 degrees. "
                             "C1, C3, C5 and C7 multiply odd powers of the mechanical angle in radians. "
                             "The 30 mrad errors include defocus and are measured directly.")
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")
    if args.plot:
        plot(args.plot, previous, current)
    print(result["comparison"])


if __name__ == "__main__":
    main()
