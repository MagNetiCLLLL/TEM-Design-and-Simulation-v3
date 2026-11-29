"""STEM focus-pair image moments and a finite-pupil axial aberration fit.

Lengths are nm, absolute and local pupil angles are laboratory X/Y in rad.
W follows aberration_basis; the geometrical intercept is -grad(W). Signed
focus offset d adds d*theta**2/2 to W. The independent data are intensities.
"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.signal import fftconvolve
import tifffile

from temsim.optics.probe_correction import TERMS, pupil_gradient
from temsim.optics.probe_service import ROUTES


SCHEMA = "stem-probe-tableau-v1"
ALIASES = {"C52": "S5", "C54": "R5"}
SERVICE = {"A1": ("AT_A1fine", "AT_A1"), "A2": ("AT_A2fine", "AT_A2"),
           "B2": ("AT_B2fine", "AT_B2"), "C3": ("AT_C3",),
           "S3": ("AT_S3",), "A3": ("AT_A3C",)}


def route_text(term):
    if term == "C1":
        return "Objective lens focus at the specimen"
    tools = SERVICE.get(term, ())
    if not tools:
        return "Independent winding response uncalibrated"
    rows = []
    for route in ROUTES.values():
        if route.tool in tools:
            outputs = ", ".join(f"{name} ({gain:+g})" if gain is not None else f"{name} (?)"
                                for name, gain in route.intrinsic)
            rows.append(f"{route.key}: {outputs}")
    return "Intrinsic routes (model %/%, ? = uncalibrated): " + " / ".join(rows)


def disk_pupil(alpha_mrad):
    """Equal azimuth, Gauss-Legendre in squared radius for uniform areal flux."""
    r2, w = np.polynomial.legendre.leggauss(16)
    r = np.sqrt((1 + r2) / 2) * alpha_mrad * .001
    phi = np.arange(64) * (2*np.pi/64)
    u = np.column_stack(((r[:, None]*np.cos(phi)).ravel(), (r[:, None]*np.sin(phi)).ravel()))
    return u, np.repeat(w/128, 64)


def make_plan(pixel_nm=.16, alpha_mrad=16., outer_mrad=24., focus_nm=160.,
              voltage_kv=300., magnification=225000., resolution_nm=.8):
    tilts = [(0., 0.)]
    for ring in range(1, 4):
        phi = (np.arange(8) + (ring % 2)*.5) * np.pi/4
        tilts.extend(np.column_stack((np.cos(phi), np.sin(phi))) * (outer_mrad*ring/3))
    plan = dict(schema=SCHEMA, modality="HAADF-STEM", pixel_nm=pixel_nm,
                semiangle_mrad=alpha_mrad, voltage_kv=voltage_kv,
                nominal_magnification=magnification, resolution_nm=resolution_nm, roi_pixels=192,
                scan_rotation_deg=0., row_y_sign=-1, pupil="uniform disk",
                specimen="3-5 nm Au particles on a thin carbon support", origin="external acquisition",
                acquisition_notes=dict(instrument="", tilt_pivot_calibration="", scan_calibration="",
                                       focus_calibration="", detector_inner_mrad=None, detector_outer_mrad=None,
                                       dwell_us=None, acquisition_time_utc=""),
                focus_convention="positive adds to C1", pairs=[])
    for i, tilt in enumerate(tilts):
        plan["pairs"].append(dict(tilt_mrad=list(tilt), defocus_nm=[-focus_nm, focus_nm],
                                  images=[f"tilt-{i:02d}-under.tif", f"tilt-{i:02d}-over.tif"]))
    plan["pairs"][0]["reference_image"] = "tilt-00-in-focus.tif"
    validate_plan(plan)
    return plan


def validate_plan(plan):
    if (plan.get("schema") != SCHEMA or plan.get("modality") != "HAADF-STEM"
            or plan.get("focus_convention") != "positive adds to C1"):
        raise ValueError("Expected calibrated HAADF-STEM focus pairs, with positive focus adding to C1.")
    numbers = [plan[k] for k in ("pixel_nm", "semiangle_mrad", "voltage_kv", "resolution_nm")]
    if not np.isfinite(numbers).all() or min(numbers) <= 0:
        raise ValueError("Pixel pitch, semi-angle, voltage and requested spatial period must be positive.")
    if 2*plan["pixel_nm"] > plan["resolution_nm"]:
        raise ValueError("The requested spatial frequency exceeds the specimen scan Nyquist limit.")
    if not isinstance(plan.get("origin"), str) or not plan["origin"].strip():
        raise ValueError("Record the acquisition source in the manifest.")
    if not isinstance(plan.get("specimen"), str) or not plan["specimen"].strip():
        raise ValueError("Identify the calibration specimen in the manifest.")
    if plan["row_y_sign"] not in (-1, 1) or not np.isfinite(plan["scan_rotation_deg"]):
        raise ValueError("Calibrate the scan rotation and the sign of the increasing image row.")
    if not 1 <= len(plan["pairs"]) <= 256 or plan["pupil"] not in ("uniform disk", "measured per tilt"):
        raise ValueError("Specify 1–256 focus pairs and a calibrated pupil model.")
    for pair in plan["pairs"]:
        t, d = np.asarray(pair["tilt_mrad"]), np.asarray(pair["defocus_nm"])
        if (t.shape != (2,) or d.shape != (2,) or not np.isfinite([t, d]).all()
                or not d[0] < 0 < d[1] or len(pair["images"]) != 2):
            raise ValueError("Each tilt requires laboratory X/Y angles and an ordered under/over pair.")
        if (d[1]-d[0])*plan["semiangle_mrad"]*.001 < 2*plan["pixel_nm"]:
            raise ValueError("Focus separation spans less than two specimen pixels at the aperture edge.")
        if plan["pupil"] == "measured per tilt":
            pair_pupil(plan, pair)


def pair_pupil(plan, pair):
    if plan["pupil"] == "uniform disk":
        return disk_pupil(plan["semiangle_mrad"])
    a = np.asarray(pair["pupil_xy_mrad_weight"], float)
    if (a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not np.isfinite(a).all()
            or a[:, 2].min() < 0 or a[:, 2].sum() <= 0):
        raise ValueError("Expected calibrated local pupil X/Y (mrad) and nonnegative intensity weights.")
    w = a[:, 2] / a[:, 2].sum()
    if np.linalg.norm(w @ a[:, :2]) > 1e-5:
        raise ValueError("Local pupil coordinates must be relative to their weighted mean tilt.")
    return a[:, :2]*.001, w


def term_axes(order):
    if order not in range(1, 6):
        raise ValueError("Select a geometric order from one to five.")
    return [(term, axis) for term, (n, m) in TERMS.items() if n <= order
            for axis in range(2 if m else 1)]


def image_covariance(image, pixel_nm):
    """Background-subtracted central moments of an isolated, completely imaged ROI."""
    a = np.asarray(image)
    if (a.ndim != 2 or min(a.shape) < 32 or a.dtype.kind not in "uif"
            or not np.isfinite(a).all()):
        raise ValueError("Use a finite, single-channel intensity ROI of at least 32 × 32 pixels.")
    if a.dtype.kind in "ui" and np.any(a == np.iinfo(a.dtype).max):
        raise ValueError("Saturated image. Reduce detector gain or dose and reacquire.")
    a = a.astype(float)
    border = np.ones(a.shape, bool)
    border[3:-3, 3:-3] = False
    guard = np.ones_like(border)
    guard[6:-6, 6:-6] = False
    # Signed weights retain unbiased dark-subtracted moments under additive noise.
    bg = np.median(a[border])
    noise = 1.4826*np.median(abs(a[border]-bg))
    signal = a-bg
    peak, total = np.max(signal), signal.sum()
    if peak <= max(5*noise, 0.) or total <= max(8*noise*np.sqrt(a.size), 0.):
        raise ValueError("No resolved particle contrast above the measured border background.")
    if signal[guard].max() > max(.015*peak, 6*noise):
        raise ValueError("Particle or probe tails touch the border. Use a wider, isolated ROI.")
    x, y = [np.arange(s)*pixel_nm for s in (a.shape[1], a.shape[0])]
    x -= x @ signal.sum(axis=0)/total
    y -= y @ signal.sum(axis=1)/total
    cov = np.array([[x**2 @ signal.sum(axis=0), y @ signal @ x],
                    [y @ signal @ x, y**2 @ signal.sum(axis=1)]])/total
    if np.linalg.eigvalsh(cov)[0] <= 0:
        raise ValueError("The measured second moment is unresolved. Check background and ROI.")
    return cov, total


def _vec(matrix):
    return np.array([matrix[0, 0], matrix[1, 1], np.sqrt(2.)*matrix[0, 1]])


def fit_pairs(plan, images, order=5, cancelled=lambda: False):
    """Joint linear method of moments, using only raw image intensities and calibration."""
    validate_plan(plan)
    axes = term_axes(order)
    phi = np.deg2rad(plan["scan_rotation_deg"])
    rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]) @ np.diag([1, plan["row_y_sign"]])
    blocks, observations, reference_errors = [], [], []
    digest = sha256()
    if len(plan["pairs"]) != len(images):
        raise ValueError("Missing focus pairs.")
    for i, (pair, frames) in enumerate(zip(plan["pairs"], images)):
        if cancelled():
            raise InterruptedError("Tableau cancelled.")
        if (len(frames) != 2 + int("reference_image" in pair)
                or any(f.shape != frames[0].shape for f in frames)):
            raise ValueError(f"Pair {i+1}: underfocus and overfocus must have the same image shape.")
        for image in frames:
            digest.update(str((image.shape, image.dtype.str)).encode())
            digest.update(np.ascontiguousarray(image).view(np.uint8))
        try:
            (under, a), (over, b) = [image_covariance(f, plan["pixel_nm"]) for f in frames[:2]]
        except ValueError as error:
            raise ValueError(f"Pair {i+1}: {error}") from error
        if abs(a-b) > .12*max(a,b):
            raise ValueError(f"Pair {i+1}: integrated intensities differ by over 12%. Check dose, crop and specimen stability.")
        u, w = pair_pupil(plan, pair)
        theta = u + .001*np.asarray(pair["tilt_mrad"])
        du, do = pair["defocus_nm"]
        pupil_cov = u.T @ (w[:, None]*u)
        if len(frames) == 3:
            sharp, flux = image_covariance(frames[2], plan["pixel_nm"])
            if abs(flux-a) > .12*max(flux,a):
                raise ValueError("Focus reference intensity differs from its tilt pair.")
            diversity = rotation @ ((do*under-du*over)/(do-du)-sharp) @ rotation.T
            expected = -du*do*pupil_cov
            error = np.linalg.norm(diversity-expected)/np.linalg.norm(expected)
            if error > .2:
                raise ValueError("Focus reference fails the calibrated focus-diversity check (>20%).")
            reference_errors.append(float(error))
        measured = rotation @ (over-under) @ rotation.T / (do-du) - (do+du)*pupil_cov
        observations.append(_vec(measured))
        columns = []
        for term, (n, _) in TERMS.items():
            if n <= order:
                for gradient in pupil_gradient(theta, term):
                    # Convert minus-gradient per mm to positive gradient per nm.
                    cross = (u*w[:, None]).T @ (-gradient*1e-6)
                    columns.append(_vec(cross+cross.T))
        blocks.append(np.column_stack(columns))
    design, obs = np.vstack(blocks), np.concatenate(observations)
    if not reference_errors and np.linalg.norm(obs) < 1e-12:
        raise ValueError("A null tableau needs an in-focus reference to verify that defocus changed.")
    scale = np.linalg.norm(design, axis=0)
    if np.any(scale == 0) or len(obs) <= len(axes):
        raise ValueError("Insufficient independent tilts for the selected order.")
    X = design/scale
    value, _, rank, singular = np.linalg.lstsq(X, obs, rcond=1e-9)
    if rank < len(axes) or singular[0]/singular[-1] > 1e6:
        raise ValueError("Tilt coverage cannot separate these coefficients. Add tilt radii and azimuths.")
    residual = X @ value - obs
    # Tilt pairs, rather than three correlated tensor entries, form independent blocks.
    jackknife, predictions = [], []
    tilts = np.round([p["tilt_mrad"] for p in plan["pairs"]], 8)
    unique, groups = np.unique(tilts, axis=0, return_inverse=True)
    for j in range(len(unique)):
        keep = np.repeat(groups != j, 3)
        part, _, local_rank, sv = np.linalg.lstsq(X[keep], obs[keep], rcond=1e-9)
        if local_rank != rank or sv[0] / sv[-1] > 1e6:
            raise ValueError("Add redundant tilt coverage to verify the image fit.")
        jackknife.append(part/scale)
        predictions.extend(X[~keep] @ part - obs[~keep])
    errors = np.std(jackknife, axis=0)*np.sqrt(len(unique)-1)
    values = value/scale
    heldout = float(np.sqrt(np.mean(np.square(predictions))))
    pixel_scale = plan["pixel_nm"]**2 / np.median([np.diff(p["defocus_nm"])[0] for p in plan["pairs"]])
    # A residual below the single-pixel moment scale can still be limited by noise,
    # scale calibration or the angular pupil model.
    poor_fit = heldout > max(pixel_scale, .25*np.sqrt(np.mean(obs**2)))
    result = {}
    for term in dict.fromkeys(t for t, _ in axes):
        where = [i for i, (t, _) in enumerate(axes) if t == term]
        v, err = values[where], errors[where]
        m = TERMS[term][1]
        amplitude = np.linalg.norm(v) if m else v[0]
        resolved = not poor_fit and abs(amplitude) > max(3*np.linalg.norm(err), 1e-9)
        angle = float(np.rad2deg(np.arctan2(v[1], v[0])) / m) if m and resolved else None
        result[term] = dict(cartesian_nm=v.tolist(), component_se_nm=err.tolist(),
                            value_nm=float(amplitude), azimuth_deg=angle, resolved=bool(resolved))
    return dict(schema=SCHEMA, kind="joint image-fit diagnostic", coefficients=result, order=order,
                accepted_corrector_adjustment=False, coefficient_units="nm; laboratory X/Y quadratures",
                origin=plan["origin"], pairs=len(blocks), rank=int(rank),
                condition=float(singular[0]/singular[-1]), nyquist_per_nm=.5/plan["pixel_nm"],
                intensity_sha256=digest.hexdigest(), independent_tilts=len(unique),
                heldout_rms_nm=heldout, model_check="review tilt residuals" if poor_fit else "within fit tolerance",
                focus_reference_relative_errors=reference_errors,
                residual_rms_nm=float(np.sqrt(np.mean(residual**2))), pair_residual_nm=residual.reshape(-1,3).tolist(),
                uncertainty="leave-one-tilt-out jackknife; excludes calibration and model systematics")


def gold_field(size, pixel_nm):
    if pixel_nm > 1.5 or size*pixel_nm < 14:
        raise ValueError("Resolve the 3 nm particles with at least two pixels and use a field wider than 14 nm.")
    y, x = np.indices((size, size), float)
    x = (x-size/2)*pixel_nm
    y = (y-size/2)*pixel_nm
    field = np.zeros_like(x)
    for cx, cy, diameter in ((-2.8,-1.5,3.), (2.8,-1.,4.), (0.,3.,5.)):
        field += np.sqrt(np.maximum((diameter/2)**2 - (x-cx)**2 - (y-cy)**2, 0))
    return field


def focus_images(positions_nm, angles, weights, pair, target, pixel_nm, *, flux_scale=1.):
    """Convolve thin-object mass-thickness contrast with each geometrical probe."""
    size = len(target)
    frames = []
    for d in [*pair["defocus_nm"], *([0.] if "reference_image" in pair else [])]:
        pos = positions_nm - d*angles
        pos = pos - weights @ pos  # recenter the scan ROI, preserve the probe shape
        ij = pos*np.array([1., -1.])/pixel_nm + size//2
        if not np.isfinite(ij).all():
            raise ValueError("The tilted probe contains nonfinite coordinates.")
        if ij.min() < 1 or ij.max() >= size-2:
            needed = 2*np.abs(pos).max() + 12.
            raise ValueError(f"Probe exceeds the {size*pixel_nm:.4g} nm scan field. Its full centered extent "
                             f"with the Au target requires about {needed:.4g} nm. Increase the field or refocus.")
        base = np.floor(ij).astype(int)
        frac = ij-base
        psf = np.zeros_like(target)
        for dx, dy in ((0,0), (1,0), (0,1), (1,1)):
            area = (frac[:,0] if dx else 1-frac[:,0]) * (frac[:,1] if dy else 1-frac[:,1])
            np.add.at(psf, (base[:,1]+dy, base[:,0]+dx), weights*area)
        frames.append((10. + 200.*flux_scale*fftconvolve(target, psf, mode="same")).astype(np.float32))
    return frames


def reference_images(plan, coefficients_nm=None, cancelled=lambda: False):
    """Geometrical calibration standard. No column, coherent waves or mechanical errors."""
    coefficients_nm = coefficients_nm or {}
    target = gold_field(plan["roi_pixels"], plan["pixel_nm"])
    frames = []
    for pair in plan["pairs"]:
        if cancelled():
            raise InterruptedError("Tableau cancelled.")
        u, w = pair_pupil(plan, pair)
        theta = u + np.asarray(pair["tilt_mrad"])*.001
        pos = np.zeros_like(theta)
        for term, v in coefficients_nm.items():
            for c, grad in zip(v, pupil_gradient(theta, term), strict=True):
                pos += c*1e-6*grad
        frames.append(focus_images(pos, theta, w, pair, target, plan["pixel_nm"]))
    return frames


def load_images(manifest, cancelled=lambda: False):
    path = Path(manifest)
    plan = json.loads(path.read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    frames, nbytes = [], 0
    for pair in plan["pairs"]:
        row = []
        for name in image_names(pair):
            if cancelled():
                raise InterruptedError("Tableau cancelled.")
            with tifffile.TiffFile(path.parent/name) as tf:
                series = tf.series[0]
                if len(series.shape) != 2 or min(series.shape) < 32:
                    raise ValueError(f"Expected a single two-dimensional ROI in {name}.")
                nbytes += int(np.prod(series.shape))*series.dtype.itemsize
                if nbytes > 384*1024**2 or max(series.shape) > 4096:
                    raise ValueError("Crop isolated particle ROIs before loading this tableau (384 MiB total).")
                row.append(series.asarray())
        frames.append(row)
    return plan, frames


def image_names(pair):
    return [*pair["images"], *([pair["reference_image"]] if "reference_image" in pair else [])]
