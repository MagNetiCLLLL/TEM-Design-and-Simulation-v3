"""Weak phase diagnostic for the position series, independent of the Si structure.

Build one real Jacobian from the illumination and the calibrated camera. A
thin phase perturbation at the middle of the propagation interval changes
the expected count via 2 Re(conj(blank field) * i * propagated perturbation).
All positions reuse this Jacobian translated by known detector-pixel offsets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy import fft
from scipy.constants import elementary_charge

from temsim.fem.diffraction import calculate_probe
from temsim.fem.normal_camera import source_nodes
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.si110 import _register_vacuum_peak
from temsim.fem.tem_camera import digest
from temsim.fem.tem_field_camera import _polynomial, fit_field

# The fit uses the central 12 x 12 detector pixels of every exposure.
# Allow an extra four phase cells in each direction before stage translations.
DETECTOR = 12
PATCH = DETECTOR+8
SPLIT = 83361


@njit(cache=True)
def angular_transform(q, h, phase):
    """Forward q -> q' and coherent amplitude in normalized aperture coordinates."""
    projected = np.zeros_like(q)
    multiplier = np.zeros_like(q)
    for i, k in enumerate(q):
        if abs(k) <= 1.:
            x, a, b = _polynomial(h[0], k)
            y, c, d = _polynomial(h[1], k)
            det = (1.+a)*(1.+d)-b*c
            if det <= 0.:
                raise ValueError("Angular map is folded")
            projected[i] = k+complex(x, y)
            # The integral here is over the input aperture. The output Jacobian
            # cancels the inverse square-root density except for sqrt(det).
            multiplier[i] = np.sqrt(det)*np.exp(-1j*_polynomial(phase, k)[0])
    return projected, multiplier


def _synthesis(axis, k, modes):
    """Separable nonuniform Fourier sums on a small Cartesian patch."""
    x = np.exp(2j*np.pi*np.outer(k.real, axis))
    y = np.exp(2j*np.pi*np.outer(k.imag, axis))
    return np.array([(y*row[:, None]).T @ x for row in modes]).reshape(len(modes), -1)


def _impulse(camera, source, angular, side):
    """Angular integral between phase points and the pixel quadrature positions."""
    delta = source[1]-source[0]
    span = side*delta
    freq = fft.fftfreq(side, d=delta)
    k = (freq[None, :]+1j*freq[:, None]).ravel()
    q, mask = angular(k)
    idx = np.flatnonzero(mask)
    if abs(k[idx]).max() >= .9*.5/delta:
        raise ValueError("Aperture aliases on phase integration grid")
    mask *= np.exp(-2j*np.pi*source[0]*(k.real+k.imag))/span**2
    z = (camera[None, :]+1j*camera[:, None]).ravel()
    out = np.empty((len(z), len(source)**2), complex)
    for start in range(0, len(z), 32):
        block = slice(start, start+32)
        phase = np.real(z[block, None]*q[idx].conj())
        grid = np.zeros((len(phase), side**2), complex)
        grid[:, idx] = mask[idx]*np.exp(2j*np.pi*phase)
        impulse = fft.fft2(grid.reshape(-1, side, side), workers=1, overwrite_x=True)
        out[block] = impulse[:, :len(source), :len(source)].reshape(len(phase), -1)
    return out


def response(pupil, offsets, weights, pitch, thickness, pixel_nm, wavelength, turn, edge,
             h, phase, *, side=128):
    """Mean single-screen response per incoming electron, detector pixels by phase cells."""
    # Three Gauss points along each pixel and two midpoints per phase cell.
    # Reconstruct the smooth band-limited phase at the latter using a
    # five-lobe windowed sinc, without imposing an atomic motif.
    gauss, w = np.polynomial.legendre.leggauss(3)
    gauss = (gauss+1.)/2.
    area = np.tile(w*.5, DETECTOR)
    detector_weight = (area[:, None]*area[None, :]).ravel()
    camera = pixel_nm*(np.arange(DETECTOR)[:, None]-DETECTOR//2+gauss).ravel()
    points = .5*pixel_nm*(np.arange(2*PATCH)+.5-PATCH)
    cutoff = edge/wavelength

    def angular(k):
        q, m = angular_transform(k*turn.conjugate()/cutoff, h, phase)
        return q*turn*cutoff, m*np.exp(-.5j*np.pi*wavelength*thickness*abs(k)**2)

    y, x = np.nonzero(pupil)
    width = len(pupil)*pitch
    k = (x-len(pupil)//2+1j*(y-len(pupil)//2))/width
    z = offsets[:, 0]+1j*offsets[:, 1]
    origin = np.exp(-2j*np.pi*np.real(z[:, None]*k.conj()))
    origin *= (pupil[y, x]/(np.linalg.norm(pupil)*width)
               *np.exp(-.5j*np.pi*wavelength*thickness*abs(k)**2))
    # The camera and phase axes share the signed image rotation. Input
    # source translations stay in the original specimen coordinate system.
    incident = _synthesis(points, k*turn, origin)
    q, transfer = angular(k*turn)
    blank = _synthesis(camera, q, origin*transfer)
    mutual = (blank.conj()*weights[:, None]).T @ incident
    jac = -2.*np.imag(mutual*_impulse(camera, points, angular, side))
    jac *= (detector_weight*pixel_nm**4/4.)[:, None]
    jac = jac.reshape(DETECTOR, 3, DETECTOR, 3, len(points), len(points)).sum(axis=(1, 3))
    u = points[:, None]/pixel_nm-(np.arange(PATCH)+.5-PATCH//2)
    basis = np.sinc(u)*np.sinc(u/5.)*(abs(u) < 5.)
    basis /= basis.sum(axis=1, keepdims=True)
    jac = basis.T @ jac @ basis
    mean = (weights @ abs(blank)**2)*detector_weight
    mean = mean.reshape(DETECTOR, 3, DETECTOR, 3).sum(axis=(1, 3))
    return jac.reshape(DETECTOR**2, PATCH, PATCH), mean*pixel_nm**2


def finite_difference(tables, cal, pixel, turn, thickness):
    """Independent nonlinear camera check with off-centre Gaussian phase screens."""
    from temsim.fem.diffraction import wavelength_nm
    from temsim.fem.tem_field_camera import fine_map, fine_image
    from temsim.fem.tem_scan_calibration import interpolate

    energy, n, pitch = 300000.51, 640, .005
    table = interpolate(tables, energy)
    wave = wavelength_nm(energy)
    h, phase, _ = fit_field(table, cal, wave, 0.)
    q = fft.fftshift(fft.fftfreq(n, pitch))
    k = q[None, :]+1j*q[:, None]
    pupil = np.exp(-abs(k/11.)**4)*(abs(k) < 16.)
    offset = .017-.020j
    spectrum = pupil/np.linalg.norm(pupil)*np.exp(-2j*np.pi*(k.conj()*offset).real)
    fresnel = np.exp(-.5j*np.pi*wave*thickness*abs(k)**2)
    middle = fft.fftshift(fft.ifft2(fft.ifftshift(spectrum*fresnel), norm="ortho"))
    mapping = fine_map(table, cal, dict(pixels=n, pitch_nm=pitch, wavelength_nm=wave), 0., 2400, {})
    jac, ctrl = response(pupil, np.array([[offset.real, offset.imag]]), np.ones(1), pitch,
                         thickness, pixel, wave, turn, table["u_rad"][-1], h, phase)
    z = np.arange(n)-n//2
    position = turn*pitch*(z[None, :]+1j*z[:, None])
    axis = pixel*(np.arange(PATCH)+.5-PATCH//2)
    grid = axis[None, :]+1j*axis[:, None]

    def image(screen):
        field = fft.fftshift(fft.fft2(fft.ifftshift(middle*np.exp(1j*screen)), norm="ortho"))
        exit_wave = fft.fftshift(fft.ifft2(fft.ifftshift(field*fresnel), norm="ortho"))
        return fine_image(exit_wave, mapping, DETECTOR)[0]

    def relative(measured, reference):
        return float(np.linalg.norm(measured-reference)/np.linalg.norm(reference))

    eps = .0001
    trials = []
    for point in (.01-.03j, -.04+.05j):
        for width in (.025, .045):
            def target(r):
                return np.exp(-.5*abs((r-point)/width)**2)
            direct = (image(eps*target(position))-image(-eps*target(position)))/(2.*eps)
            predicted = (jac.reshape(DETECTOR**2, -1) @ target(grid).ravel()).reshape(DETECTOR, DETECTOR)
            trials.append(dict(centre_nm=[point.real, point.imag], sigma_nm=width,
                               relative_l2=relative(predicted, direct)))
    return dict(energy_eV=energy, perturbation_rad=eps, vacuum_relative_l2=relative(ctrl, image(0.)),
                trials=trials, scope="Synthetic apodized pupil, single incident state. Symmetric "
                                     "differences of the nonlinear fine camera against the "
                                     "predicted change per radian. No fit to Si.")


def build(illumination, calibration, output, *, nodes=8):
    """Use only the incident beam, propagation distance and magnetic calibration."""
    from temsim.fem.tem_scan_calibration import read_table, interpolate
    tables, projection, _ = read_table(calibration)
    report, rays = trial_trace(illumination, load_profile(default_fem_profile()))
    if report["field_sha256"] != projection["incident_sha256"]:
        raise ValueError("Calibration and illumination disagree")
    cal = projection["calibration"]
    turn = np.sign(cal["a"])*np.exp(1j*cal["rotation_rad"])
    pixel = 1.e3*projection["geometry"]["pitch_um"]/abs(cal["a"])
    modes = []
    # The independent inverse uses the nominal free-space interval only.
    pitch, thickness = .005, .770
    probe = calculate_probe(rays["end"], rays["current_uA"], rays["energy_eV"], ray_ids=rays["ray_ids"],
                            axial_field_T=float(rays["axial_field_T"]), pixels=640, pitch_nm=pitch,
                            energy_bins=128, phase_order=6, mode_callback=lambda *args: modes.append(args),
                            tem_scan=True)
    modes, _ = _register_vacuum_peak(probe, modes, pitch)
    if len(modes) != 128:
        raise ValueError("Need exactly 128 groups")
    total = float(rays["current_uA"].sum())
    jac = np.zeros((DETECTOR**2, PATCH, PATCH))
    control = np.zeros((DETECTOR, DETECTOR))
    energy, mass = [], []
    node_data = []
    for i, (pupil, info, residual, weights) in enumerate(modes):
        offsets, w = source_nodes(residual, weights, nodes)
        node_data.append(dict(source_nodes_nm=offsets.tolist(), source_fractions=w.tolist()))
        table = interpolate(tables, info["energy_eV"])
        h, phase, _ = fit_field(table, cal, info["wavelength_nm"], 0.)
        args = (pupil, offsets, w, pitch, thickness, pixel, info["wavelength_nm"], turn, table["u_rad"][-1], h, phase)
        sensitivity, blank = response(*args)
        if i == 64:
            finer, _ = response(*args, side=192)
            change = np.linalg.norm(finer-sensitivity)/np.linalg.norm(finer)
        energy.append(info["energy_eV"])
        mass.append(info["current_uA"]/total)
        jac += mass[-1]*sensitivity
        control += mass[-1]*blank
        if i%16 == 0:
            print(f"Linear response {i+1}/128", flush=True)
    if not np.isclose(sum(mass), 1.) or np.any(control <= 0.) or control.sum() > 1.:
        raise ValueError("Nonphysical blank response")
    check = finite_difference(tables, cal, pixel, turn, thickness)
    with output.open("xb") as f:
        np.savez_compressed(f, jacobian=jac, blank=control, energies=energy, masses=mass, object_pixel_nm=pixel,
                            landings_sha256=report["landings_sha256"], calibration_sha256=digest(calibration),
                            thickness_nm=thickness, node_count=nodes, grid_check=change,
                            source_json=json.dumps(node_data, allow_nan=False),
                            finite_difference_json=json.dumps(check, allow_nan=False),
                            cal_json=json.dumps(cal, allow_nan=False))


def design(kernel, moves):
    """Crop an object translated by +dx at a fixed laboratory detector coordinate."""
    border = int(np.abs(moves).max())
    side = PATCH+2*border
    rows = np.zeros((len(moves), DETECTOR**2, side, side))
    for row, (dx, dy) in zip(rows, moves, strict=True):
        r, c = border-dy, border-dx
        row[:, r:r+PATCH, c:c+PATCH] = kernel
    rows = rows.reshape(len(moves)*DETECTOR**2, -1)
    # A spatially constant phase is unobservable. Remove roundoff and
    # the residual response of the cropped phase-screen boundary.
    return rows-rows.mean(axis=1, keepdims=True)


def _measure(field, variance, inverse, angle, pitch, distance):
    """Use the requested pair only for this downstream evaluation of a completed fit."""
    if __package__:
        from .tem_scan_reconstruct import _extrema
    else:
        from tem_scan_reconstruct import _extrema

    side = len(field)
    q = pitch*(np.arange(side)+.5-side/2)
    z = (q[None, :]+1j*q[:, None])*np.exp(-1j*angle)
    basis = []
    for offset in np.arange(-2, 3)*distance/2:
        region = (abs(z.real-offset) < 25.) & (abs(z.imag) < 25.)
        if not np.any(region):
            raise ValueError("Undersampled phase windows")
        basis.append(region.ravel()/region.sum())
    regions = np.asarray(basis)
    differences = regions[[1, 3, 1, 3]]-regions[[2, 2, 0, 4]]
    values = differences @ field.ravel()
    err = np.sqrt(((differences @ inverse)**2) @ variance)
    profile = []
    for j in range(-8, 8):
        chosen = (np.floor(z.real/pitch) == j) & (abs(z.imag) < 25.)
        if chosen.any():
            profile.append(dict(position=float(z[chosen].real.mean()), ratio=float(field[chosen].mean())))
    bright = _extrema(profile, "bright", distance)
    return dict(phase_rad=(regions @ field.ravel()).tolist(), differences_rad=values.tolist(),
                difference_errors_rad=err.tolist(), z=(values/err).tolist(),
                candidate=bool(np.all(values > 5.*err) and bright["unambiguous_pair"]),
                bright=bright, profile=[dict(position_pm=p["position"], phase_rad=p["ratio"]) for p in profile])


def _inverse(operator, relative):
    """Tikhonov inverse at a fixed fraction of the largest singular value."""
    from scipy.linalg import cho_factor, cho_solve, eigvalsh
    gram = operator.T @ operator
    top = len(gram)-1
    ridge = relative**2*eigvalsh(gram, subset_by_index=[top, top])[0]
    gram.flat[::len(gram)+1] += ridge
    return cho_solve(cho_factor(gram), operator.T)


def fit(raw, vacuum, moves, kernel, control, dose, angle, pitch, distance):
    """Fit signed phases without a lattice, atom library or nonnegativity prior."""
    if __package__:
        from .tem_scan_reconstruct import split
    else:
        from tem_scan_reconstruct import split
    if raw.shape != vacuum.shape or raw.shape != (len(moves), DETECTOR, DETECTOR):
        raise ValueError("Mismatched phase-fit pixel windows")
    rng = np.random.default_rng(SPLIT)
    a, b = split(raw, rng)
    c, d = split(vacuum, rng)
    scale = np.sqrt(2.*np.tile(control.ravel(), len(moves)))
    op = design(kernel, moves)/scale[:, None]
    side = int(np.sqrt(op.shape[1]))
    records = {}
    arrays = {}
    for name, si, blank, exposure in (("full", raw, vacuum, dose), ("a", a, c, dose/2),
                                       ("b", b, d, dose/2), ("vacuum", c, d, dose/2)):
        denominator = scale*exposure
        records[name] = ((si.astype(float)-blank).ravel()/denominator,
                         (si.astype(float)+blank).ravel()/denominator**2)
    # Each inverse is independent of the measured sample counts.
    result = {}
    for fraction, names in ((.08, ("full", "a", "b", "vacuum")), (.04, ("lo",)), (.16, ("hi",))):
        inv = _inverse(op, fraction)
        for name in names:
            y, variance = records.get(name, records["full"])
            model = inv @ y
            arrays[name] = model.reshape(side, side)
            result[name] = _measure(arrays[name], variance, inv, angle, pitch, distance)
            result[name]["ridge_relative"] = fraction

    def validate(observed, predicted, photons):
        error = np.mean((observed-predicted)**2)
        null = np.mean(observed**2)
        return dict(null_normalized_mse=float(photons*null), model_normalized_mse=float(photons*error),
                    reduction=float(1.-error/null) if null else 0.)

    first = op @ arrays["a"].ravel()
    scores = dict(half_b_from_half_a=validate(records["b"][0], first, dose/2))
    even = ((np.arange(len(moves))%2) == 0).repeat(DETECTOR**2)
    y = records["full"][0]
    for name, train in (("odd_from_even", even), ("even_from_odd", ~even)):
        predicted = op[~train] @ (_inverse(op[train], .08) @ y[train])
        scores[name] = validate(y[~train], predicted, dose)
    stable = (all(result[key]["candidate"] for key in ("full", "a", "b", "lo", "hi"))
              and not result["vacuum"]["candidate"] and all(v["reduction"] > 0. for v in scores.values()))
    arrays["prediction"] = (dose*scale*(op @ arrays["full"].ravel())).reshape(raw.shape)
    arrays["measured"] = raw.astype(np.int64)-vacuum.astype(np.int64)
    arrays["residual"] = arrays["measured"]-arrays["prediction"]
    return dict(phase_pair_stable=stable, positions=result, predictive_checks=scores), arrays


def analyse(camera, response_path):
    from temsim.fem.tem_scan import verify_scan
    if __package__:
        from .tem_scan_reconstruct import displacements
    else:
        from tem_scan_reconstruct import displacements
    meta, frames = verify_scan(camera)
    moves, settings = displacements(meta)
    cal = settings["projection"]["calibration"]
    with np.load(response_path, allow_pickle=False) as response_data:
        data = dict(response_data)
    spec = settings["specimen"]
    energies = [g["energy_eV"] for g in meta["channels"]]
    weights = [g["current_uA"]*1.e6/meta["current_pa"] for g in meta["channels"]]
    nodes = json.loads(str(data["source_json"]))
    if (json.loads(str(data["cal_json"])) != cal or str(data["landings_sha256"]) != meta["source_sha256"]
            or any(not np.allclose(source[k], actual[k], rtol=1.e-8, atol=1.e-10)
                   for actual, source in zip(meta["channels"], nodes, strict=True) for k in source)
            or not np.allclose(data["energies"], energies, rtol=0., atol=1.e-8)
            or not np.allclose(data["masses"], weights, rtol=1.e-12, atol=1.e-14)
            or abs(data["thickness_nm"]-spec["thickness_nm"]) > .001
            or abs(data["object_pixel_nm"]-meta["object_pixel_nm"]) > 1.e-8):
        raise ValueError("Linear sensitivity and measured camera settings differ")
    side = frames["si"].shape[1]
    centre = slice((side-DETECTOR)//2, (side+DETECTOR)//2)
    raw, vacuum = [frames[key][:, centre, centre].astype(np.int64) for key in ("si", "vacuum")]
    dose = meta["current_pa"]*meta["exposure_ms"]*1.e-15/elementary_charge
    pixel = meta["object_pixel_nm"]*1.e3
    angle = settings["transfer"]["axis_rotation_rad"]
    measured_blank = vacuum.mean(axis=0)/dose
    result, arrays = fit(raw, vacuum, moves, data["jacobian"], data["blank"], dose, angle, pixel,
                         spec["column_separation_nm"]*1.e3)
    result.update(schema="tem-scan-linear-inverse-v1", scan_sha256=digest(camera/"scan.json"),
                  response_sha256=digest(response_path), pitch_pm=pixel, angle_rad=angle,
                  nominal_separation_pm=spec["column_separation_nm"]*1.e3,
                  detector_window_px=DETECTOR, kernel_width_px=PATCH, bins=len(energies),
                  si_electrons=int(raw.sum()), vacuum_electrons=int(vacuum.sum()), half_seed=SPLIT,
                  control_probability=float(data["blank"].sum()),
                  measured_control_probability=float(measured_blank.sum()),
                  control_absolute_l1=float(np.abs(measured_blank-data["blank"]).sum()),
                  kernel_relative_grid_change=float(data["grid_check"]),
                  finite_difference=json.loads(str(data["finite_difference_json"])),
                  scope="Secondary linear diagnostic in radians using one weak phase layer at 0.385 nm. "
                        "The scattering structure, specimen sites, and simulated Si probabilities are "
                        "absent from the inverse. Only measured count differences enter the fit. "
                        "The nominal sites enter the separate downstream check. The fit uses a local "
                        "square object grid and the central detector window at every stage position. "
                        "Finite support, pixel quadrature and weak phase model error limit accuracy.",
                  method="Coherent camera and illumination response per energy and source node. "
                         "Weight by calculated blank shot noise, exclude constant phase, "
                         "use a fixed ridge at 8% of the largest singular value. Independent 4% and "
                         "16% fits check regularization sensitivity. All uncertainties cover shot noise "
                         "only. Half doses use independent Poisson thinnings. The holdout score "
                         "compares measured Si minus blank counts against a zero-contrast prediction. "
                         "An ideal match to shot noise gives roughly unit normalized MSE.",
                  criterion="Both 50 pm column windows must exceed the midpoint and respective outer "
                            "windows by 5 propagated standard deviations. Positive local extrema must "
                            "lie within 25 pm of both target sites in the full, two half-dose and two "
                            "regularization checks. The vacuum control must fail and all three "
                            "holdout errors must decrease. This tests the inferred phase only.")
    return result, arrays


def plot(path, result, arrays):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(13.5, 5.1), layout="constrained", facecolor="#fafbfc")
    ink = "#102938"
    a, b, c = fig.subplots(1, 3, width_ratios=[1., 1.09, 1.32])
    fig.suptitle("Secondary reconstruction   /   Single weak phase layer   ·   128 energy groups",
                 fontsize=16, weight="bold", color=ink)
    limit = float(np.max(abs(arrays["full"])))
    pitch = result["pitch_pm"]
    site = result["nominal_separation_pm"]*.5
    pair = np.array([-site, site])*np.exp(1j*result["angle_rad"])
    for ax, key, title in ((a, "full", "Fitted phase"), (b, "vacuum", "Blank split control")):
        half = pitch*len(arrays[key])/2
        view = ax.imshow(1.e3*arrays[key], origin="lower", interpolation="nearest",
                         cmap="RdBu_r", extent=(-half, half, -half, half),
                         vmin=-limit*1.e3, vmax=limit*1.e3)
        ax.scatter(pair.real, pair.imag, facecolors="none", edgecolors=ink, s=135, lw=1)
        ax.set(xlabel="Camera X at object scale (pm)", xlim=(-200, 200), ylim=(-200, 200))
        ax.tick_params(labelsize=8)
        ax.set_title(title, color=ink)
    a.set_ylabel("Camera Y at object scale (pm)")
    bar = fig.colorbar(view, ax=b, shrink=.72, fraction=.05, pad=.04)
    bar.set_label("Phase (mrad)")
    for key, label, colour in (("a", "Half A", "#975525"), ("b", "Half B", "#585296"),
                               ("full", "Full", "#00736a")):
        rows = result["positions"][key]["profile"]
        c.plot([r["position_pm"] for r in rows], [r["phase_rad"]*1000. for r in rows], marker="o",
               ms=3., lw=2.2 if key == "full" else 1.1, label=label, color=colour)
    for x in (-site, site):
        c.axvline(x, color="#758cad", ls="--", lw=1.)
    c.set(xlabel="Along [001] (pm)", ylabel="Phase (mrad)")
    c.set_title("Inferred phase   ·   50 pm strip", color=ink)
    c.spines[["top", "right"]].set_visible(False)
    c.grid(axis="y", alpha=.24)
    c.legend(frameon=False, fontsize=9)
    score = result["predictive_checks"]["half_b_from_half_a"]
    fig.supxlabel("Si sites marked after fitting.    Half B predicted from A    /    "
                  f"Weighted MSE    {score['null_normalized_mse']:.2f} → {score['model_normalized_mse']:.2f}"
                  "    ·    Shot noise ≈ 1", color=ink, fontsize=10)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    make = commands.add_parser("build", help="Construct the response before inspecting any sample counts")
    make.add_argument("illumination", type=Path)
    make.add_argument("calibration", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--nodes", type=int, default=8)
    solve = commands.add_parser("fit", help="Infer a weak phase screen from the verified native frames")
    solve.add_argument("camera", type=Path)
    solve.add_argument("response", type=Path)
    solve.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.operation == "build":
        if args.output.exists():
            parser.error("Choose a new response path")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        build(args.illumination, args.calibration, args.output, nodes=args.nodes)
        return
    root = args.output or args.camera
    root.mkdir(exist_ok=True, parents=True)
    files = [root/("phase."+suffix) for suffix in ("json", "npz", "png")]
    if any(path.exists() for path in files):
        parser.error("Choose a new output directory")
    report, arrays = analyse(args.camera, args.response)
    plot(files[2], report, arrays)
    np.savez_compressed(files[1], **arrays)
    report["phase_arrays_sha256"] = digest(files[1])
    files[0].write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print("Phase pair stable", report["phase_pair_stable"])
    print(report["predictive_checks"])


if __name__ == "__main__":
    main()
