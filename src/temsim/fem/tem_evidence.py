"""Evidence from audited, native Microprobe camera counts.

The indicators describe this exposure. They do not certify the microscope,
choose a reference material or require a particular probe diameter.
"""

from pathlib import Path

import numpy as np

from temsim.optics.mode_checks import measured_cone, microprobe_angle_status, microprobe_cone_summary


# Family-wise false-alarm bound used to *describe* detectable structure.
# No resolution specification is implied by this statistical convention.
FALSE_ALARM = .01


def _spot(frame, row, trials):
    """Recount a projected disk and test against a local, equal-density null."""
    from scipy.special import betainc

    result = dict(hkl=row.get("hkl"), condition="blocked")
    if not row.get("transmitted"):
        return result
    x, y = row["predicted_px"]
    r = float(row["roi_radius_px"])
    if not np.isfinite([x, y, r]).all() or r <= 0:
        raise ValueError("Invalid projected diffraction spot")
    mid = len(frame) / 2
    if max(abs(x), abs(y)) + 2*r > mid:
        return dict(result, condition="clipped")
    if np.hypot(x, y) <= 2*r:
        return dict(result, condition="overlaps direct beam")
    lo, top = int(mid+x-2*r), int(mid+y-2*r)
    sub = frame[top:int(mid+y+2*r)+1, lo:int(mid+x+2*r)+1]
    yy, xx = np.indices(sub.shape)
    pos = (xx+lo+.5-mid) + 1j*(yy+top+.5-mid)
    distance = abs(pos-complex(x, y))
    core = distance <= r
    ring = (distance > r) & (distance <= 2*r)
    if not core.any() or not ring.any():
        return dict(result, condition="undersampled")
    hits, surrounding = int(sub[core].sum()), int(sub[ring].sum())
    if "electrons" in row and hits != row["electrons"]:
        raise ValueError("Reflection count differs from the native frame")
    result.update(electrons=hits, surrounding=surrounding,
                  background=float(surrounding*core.sum()/ring.sum()))
    if not hits:
        return dict(result, condition="empty")
    centroid = complex(np.average(pos[core], weights=sub[core]))
    rms = np.sqrt(np.average(abs(pos[core]-centroid)**2, weights=sub[core]))
    # Conditional on the number of events in the two regions, the inner
    # count is binomial under a spatially uniform Poisson background.
    p = betainc(hits, surrounding+1, core.sum()/(core.sum()+ring.sum()))
    result.update(centroid_px=[centroid.real, centroid.imag], rms_px=float(rms),
                  offset_px=abs(centroid-complex(x, y)), p_bound=min(1., float(p)*trials))
    return dict(result, condition="detected" if result["p_bound"] <= FALSE_ALARM else "weak")


def _diffraction(frame, meta, alpha):
    refs = meta.get("reflections") or []
    rows = [_spot(frame, row, len(refs)) for row in refs]
    for i, first in enumerate(refs):
        if not first.get("transmitted"):
            continue
        for j, second in enumerate(refs[:i]):
            if second.get("transmitted"):
                separation = np.linalg.norm(np.subtract(first["predicted_px"], second["predicted_px"]))
                if separation <= first["roi_radius_px"]+second["roi_radius_px"]:
                    rows[i]["condition"] = rows[j]["condition"] = "overlapping disks"
    angle = microprobe_angle_status(alpha)
    seen = sum(r["condition"] == "detected" for r in rows)
    status, condition = "UNRESOLVED", "no spot references"
    if rows:
        if seen == len(rows):
            condition, status = "all tracked spots detected", "PASS"
        elif seen:
            condition = "partial pattern"
        else:
            condition = "no distinct tracked spots"
            if all(r["condition"] in ("blocked", "empty", "weak") for r in rows):
                status = "FAIL"
    return dict(status=status, condition=condition, rows=rows, spots=seen, angle_status=angle,
                alpha_mrad=float(alpha) if angle != "UNRESOLVED" else None)


def _phase_transfer(directory, meta, peaks):
    """Weak phase response at measured frequencies, including pixel integration.

    The odd phase of an asymmetric pupil rotates the complex response. Its
    magnitude depends on half the sum of the phases at +q and -q.
    """
    from temsim.fem.tem_camera import digest
    from temsim.fem.tem_angular import BRANCH, evaluate, wave_surface
    from temsim.fem.tem_transfer import image_pupil

    path = Path(directory) / "transfer.npz"
    if digest(path) != meta["files"]["transfer.npz"]:
        raise ValueError("The camera pupil changed after validation")
    cal = meta["projection"]["calibration"]
    wavelength = meta["specimen"]["wavelength_nm"]
    focus = meta["underfocus_nm"]
    transfer = meta["transfer"]
    with np.load(path, allow_pickle=False) as radial:
        edge = radial["u_rad"][-1]
        if not np.isclose(edge/wavelength, transfer["bandwidth_nm_inv"]):
            raise ValueError("Camera pupil bandwidth mismatch")
        angular = cal.get("branch") == BRANCH
        if angular:
            coeff, _ = wave_surface(radial, cal, wavelength, focus)
        else:
            phase, _ = image_pupil(radial, cal, wavelength, focus)
        for row in peaks:
            u = row["frequency_nm_inv"]*wavelength
            q = np.array(row["camera_q_nm_inv"])
            if angular:
                az = np.arctan2(q[1], q[0])-transfer["axis_rotation_rad"]
                pair, _ = evaluate(coeff, np.array([u/edge]), np.array([az, az+np.pi]))
                chi = pair.mean()
            else:
                chi = phase(u)
            pixel = np.prod(np.sinc(q*transfer["object_pixel_nm"]))
            row["weak_phase_abs"] = float(abs(np.sin(chi)*pixel))


def _image(frame, meta, directory):
    """Find independent local Fourier peaks in the central flat illumination.

    A periodic Hann window limits leakage. Excluding its DC and first bins
    gives zero expected Fourier amplitude for uniform independent arrivals.
    Each real and imaginary per-hit term lies in [-1, 1]. Hoeffding's bound
    with a union bound over both components and all searched bins avoids
    assigning significance to a peak picked by searching a noisy frame.
    """
    from scipy.ndimage import maximum_filter

    result = dict(status="UNRESOLVED", rows=[], condition="missing transfer")
    transfer = meta.get("transfer", {})
    pitch = transfer.get("object_pixel_nm")
    band = transfer.get("bandwidth_nm_inv")
    flat = meta.get("specimen", {}).get("flat_radius_nm")
    if None in (pitch, band, flat):
        return result
    if not np.isfinite([pitch, band, flat]).all() or min(pitch, band, flat) <= 0:
        raise ValueError("Invalid camera sampling or illuminated field")
    nyquist = .5/pitch
    mid = len(frame)//2
    half = min(mid, int(flat/np.sqrt(2.)/pitch))
    result.update(nyquist_nm_inv=nyquist, bandwidth_nm_inv=band, object_pixel_nm=pitch,
                  pupil_exceeds_nyquist=bool(band > nyquist), roi_side_px=2*half)
    if half < 3:
        return dict(result, condition="insufficient sampled field")
    patch = frame[mid-half:mid+half, mid-half:mid+half]
    count = int(patch.sum())
    result["roi_electrons"] = count
    if not count:
        return dict(result, condition="no central hits")
    n = 2*half
    win = np.hanning(n+1)[:-1]
    fourier = abs(np.fft.rfft2(patch * win[:, None] * win))
    fy = np.fft.fftfreq(n, pitch)[:, None]
    fx = np.fft.rfftfreq(n, pitch)[None, :]
    frequency = np.hypot(fy, fx)
    use = (frequency < nyquist) & (frequency <= band) & (frequency >= 2./(n*pitch))
    use[:, 0] &= fy[:, 0] > 0  # retain each conjugate pair once
    if not use.any():
        return dict(result, condition="insufficient sampled bandwidth")
    limit = np.sqrt(4*count*np.log(4*int(use.sum())/FALSE_ALARM))
    dc = fourier[0, 0]
    fourier[~use] = 0.
    maxima = (fourier > limit) & (fourier == maximum_filter(fourier, 3, mode=("wrap", "nearest")))
    j, i = np.nonzero(maxima)
    if not len(i):
        return dict(result, condition="no significant modulation")
    # Report the strongest local peaks. An observed image frequency by
    # itself cannot establish a point resolution or rule out aliasing.
    for k in np.argsort(-fourier[j, i])[:8]:
        y, x = j[k], i[k]
        result["rows"].append(dict(
            frequency_nm_inv=float(frequency[y, x]), period_nm=float(1./frequency[y, x]),
            camera_q_nm_inv=[float(fx[0, x]), float(fy[y, 0])],
            modulation=float(2*fourier[y, x]/dc)))
    if directory is not None and meta.get("files", {}).get("transfer.npz"):
        _phase_transfer(directory, meta, result["rows"])
    return dict(result, condition="image modulation detected")


def camera_evidence(image, meta, *, alpha_mrad=None, directory=None):
    """Use the native frame and metadata from load_camera, never the rendered PNG."""
    frame = np.asarray(image)
    mode = meta["mode"]
    family = meta.get("projection", {}).get("illumination_mode")
    if (mode not in ("imaging", "diffraction") or meta.get("convergent")
            or family not in (None, "micro_probe")):
        raise ValueError("Expected a Microprobe camera exposure")
    if (frame.ndim != 2 or frame.shape[0] != frame.shape[1] or not frame.size
            or frame.dtype.kind not in "iu" or frame.min() < 0
            or frame.sum() != meta["counts"]["detected"]):
        raise ValueError("Expected the original counted camera image")
    cone = meta.get("projection", {}).get("incident_cone", {})
    if cone:
        alpha_mrad = cone.get("alpha_max_mrad")
    details = (_diffraction(frame, meta, alpha_mrad) if mode == "diffraction"
               else _image(frame, meta, directory))
    if mode == "diffraction" and cone:
        details["incident_cone"] = measured_cone(cone)
    return dict(mode=mode, detected=int(frame.sum()), false_alarm_bound=FALSE_ALARM, **details)


def evidence_summary(evidence):
    """Concise native-channel readout for the camera dialog and exposure logs."""
    e = evidence
    if e["mode"] == "diffraction":
        cone = microprobe_cone_summary(e["alpha_mrad"], e.get("incident_cone", {}))
        conditions = ", ".join(dict.fromkeys(row["condition"] for row in e["rows"]
                                             if row["condition"] != "detected"))
        summary = (f"TEM diffraction spots {e['status']} · {e['spots']}/{len(e['rows'])} tracked spots detected"
                   f" · {cone}")
        return summary + (" · " + conditions if conditions else "")
    text = "HRTEM"
    if "nyquist_nm_inv" in e:
        text += f" · Nyquist {e['nyquist_nm_inv']:.3g} nm⁻¹ · pupil {e['bandwidth_nm_inv']:.3g} nm⁻¹"
    if e["rows"]:
        row = e["rows"][0]
        text += f" · peak {row['frequency_nm_inv']:.3g} nm⁻¹ ({row['modulation']:.1%})"
        if "weak_phase_abs" in row:
            text += f" · |CTF| {row['weak_phase_abs']:.3g}"
    else:
        text += " · " + e["condition"]
    if e.get("pupil_exceeds_nyquist"):
        text += " · alias risk"
    return text + " · resolution unverified"


def _energy_bins(reference, energy_eV, current_uA):
    """Reduce the actual current distribution to at most five equal-current strata."""
    if energy_eV is None and current_uA is None:
        return np.array([reference]), np.ones(1)
    e, w = np.asarray(energy_eV, float), np.asarray(current_uA, float)
    if (e.ndim != 1 or e.shape != w.shape or not np.isfinite(e).all() or not np.isfinite(w).all()
            or np.any(e <= 0.) or np.any(w < 0.) or not 0. < w.sum() < np.inf):
        raise ValueError("Provide aligned energies and specimen current weights")
    idx = np.argsort(e)
    e, w = e[idx], w[idx]/w.sum()
    bin_id = np.minimum(((w.cumsum()-.5*w)*5).astype(int), 4)
    bins = np.bincount(bin_id, weights=w)
    values = np.bincount(bin_id, weights=w*(e-reference))
    active = bins > 0.
    return reference+values[active]/bins[active], bins[active]


def hrtem_transfer(tracer, receipt, *, energy_eV=None, current_uA=None, underfocus_nm=0.):
    """Estimate the on-axis weak-phase response without a specimen or a camera draw.

    Trace positive and negative canonical pupil coordinates through the same
    FEM projector. Integrate each object-referred ray displacement radially
    to obtain the pupil phase. Combine the complex weak-phase response over
    energy before taking its magnitude. The arm weights vanish beyond the
    first obstruction. Optical sampling adds no field nodes or subdivisions.
    """
    from scipy.interpolate import CubicSpline
    from temsim.fem.diffraction import wavelength_nm

    cal, geometry = receipt["calibration"], receipt["geometry"]
    if (receipt.get("illumination_mode") != "micro_probe"
            or (cal["mode"], cal["detector"]) != ("imaging", "camera")
            or receipt["validation"]["status"] != "PASS"
            or tracer.geometry.summary() != geometry):
        raise ValueError("Match the verified Microprobe imaging camera and its projector")
    mag, energy = float(cal["a"]), float(cal["energy_ev"])
    pitch = 1000.*geometry["pitch_um"]/abs(mag)
    nyquist = .5/pitch
    bound = .001*cal["cutoff_mrad"]/wavelength_nm(energy)
    if not np.isfinite([pitch, bound, underfocus_nm, cal["rotation_rad"]]).all() or min(pitch, bound) <= 0.:
        raise ValueError("Invalid object pixel pitch, pupil or focus")
    energies, weights = _energy_bins(energy, energy_eV, current_uA)
    wavelength = np.array([wavelength_nm(value) for value in energies])
    q = np.linspace(0., min(nyquist, bound), 49)
    phi = np.arange(12)*(2*np.pi/12)
    directions = np.exp(1j*phi)
    offsets = wavelength[:, None, None]*directions[None, :, None]*q[None, None, :]
    rays = np.zeros((*offsets.shape, 4))
    rays[..., 2], rays[..., 3] = offsets.real, offsets.imag
    result = tracer.trace(rays.reshape(-1, 4), np.broadcast_to(energies[:, None, None], offsets.shape).ravel(),
                          canonical=True, keep=0, check_turns=True)
    accepted = np.logical_and.accumulate(result.hit.reshape(offsets.shape), axis=2)
    if not accepted[:, :, 0].all():
        raise ValueError("Central beam missing from the selected imaging camera")
    xy = result.final_mm.reshape(rays.shape[:-1]+(2,))
    norm = np.exp(-1j*cal["rotation_rad"])*1.e6/mag
    shift = ((xy[..., 0]+1j*xy[..., 1])*norm*directions[None, :, None].conj()).real
    shift -= underfocus_nm*wavelength[:, None, None]*q
    if not np.isfinite(shift[accepted]).all():
        raise ValueError("Non-finite on-camera pupil")
    phase = np.zeros_like(shift)
    for i, j in np.ndindex(len(energies), len(phi)):
        n = int(accepted[i, j].sum())
        if n > 1:
            integral = CubicSpline(q[:n], shift[i, j, :n]).antiderivative()
            phase[i, j, :n] = 2.*np.pi*(integral(q[:n])-integral(0.))
    plus, minus = np.split(accepted*np.exp(-1j*phase), 2, axis=1)
    response = .5j*(plus-minus.conj())
    transfer = np.abs(np.sum(weights[:, None, None]*response, axis=0))
    lab = directions[:6]*np.exp(1j*cal["rotation_rad"])
    cycles = lab[:, None]*pitch*q
    pixel = np.sinc(cycles.real)*np.sinc(cycles.imag)
    signal = transfer*pixel
    clear = accepted.all(axis=(0, 1))
    peak = int(np.argmax(signal.mean(axis=0)))
    increments = np.abs(np.diff(phase, axis=-1))[accepted[:, :, 1:]]
    return dict(schema="temsim-hrtem-ctf-v1", status="MEASURED" if clear[1] else "UNRESOLVED",
                object_pixel_nm=pitch, nyquist_nm_inv=nyquist, paraxial_pupil_nm_inv=bound,
                bandwidth_nm_inv=float(q[clear][-1]), underfocus_nm=float(underfocus_nm),
                energies_eV=energies.tolist(), current_fractions=weights.tolist(),
                rays=int(offsets.size), hits=int(result.hit.sum()), directions_deg=list(range(0, 180, 30)),
                frequency_nm_inv=q.tolist(), pixel_mean=pixel.mean(axis=0).tolist(),
                ctf_mean=signal.mean(axis=0).tolist(), ctf_min=signal.min(axis=0).tolist(),
                ctf_max=signal.max(axis=0).tolist(), peak_frequency_nm_inv=float(q[peak]),
                peak_ctf=float(signal[:, peak].mean()), max_phase_step_rad=float(increments.max(initial=0.)),
                scope="On-axis weak-phase estimate from radial pupil integration. Six paired azimuths. "
                      "Sampled up to the lower of the paraxial pupil and detector Nyquist. "
                      "Bandwidth is the last sampled frequency reaching the camera in all energy bins "
                      "and directions. Includes square pixels. No source angular envelope, detector blur, "
                      "noise, specimen or resolution certification.")


def transfer_summary(result):
    """Show optical transfer independently of image acquisition or resolution criteria."""
    if result.get("status") != "MEASURED":
        return "HRTEM · transfer unresolved"
    caution = " · coarse phase sampling" if result["max_phase_step_rad"] >= np.pi else ""
    return (f"HRTEM · {result['object_pixel_nm']:.4g} nm/px · Nyquist {result['nyquist_nm_inv']:.4g} nm⁻¹"
            f" · tested band to {result['bandwidth_nm_inv']:.4g} nm⁻¹"
            f" · peak mean |CTF| {result['peak_ctf']:.3g} at {result['peak_frequency_nm_inv']:.4g} nm⁻¹"
            f" · underfocus {result['underfocus_nm']:.3g} nm{caution}")
