"""Finite angular field of a rotation-locked TEM diffraction projection."""
import numpy as np

from .diffraction_zoom import validate_diffraction
from .projector_session import diffraction_cache, save_diffraction_rings
from .zoom_survey import _bounds, _census


def survey(tracer, receipt, *, refinements=8):
    """Survey central mechanical inclinations and transmission across the finite source.

    Distortion is measured against L tan(theta) at the fixed nominal orientation.
    The finite source test includes the immersion field through mechanical inputs.
    No surviving positions are recentered or used to fit a new camera length.
    """
    validate_diffraction(receipt)
    g = tracer.geometry
    cal = receipt["calibration"]
    zoom = cal["diffraction_zoom"]
    length = float(cal["target"])
    alpha = float(receipt["illumination_alpha95_mrad"])
    diameter = float(receipt["illumination_d95_nm"])
    if (g.summary() != receipt["geometry"] or not 0. < alpha < 500.*np.pi
            or not 0. < diameter < 2.e6*tracer.radii[0]):
        raise ValueError("Invalid diffraction geometry or measured Microprobe extent")
    limit = 1000.*np.arctan(g.outer_mm/length)
    phase = np.deg2rad(zoom["target_rotation_deg"])
    # Include the tangencies to the square sensor, independent of image rotation.
    directions = np.exp(1j*np.r_[np.arange(16)*np.pi/8, np.arange(4)*np.pi/2-phase])
    n = len(directions)
    rings = {}
    cache_file, previous = diffraction_cache(tracer, receipt)

    def chiefs(angles):
        # The refinement brackets must contain only angles requested by
        # the new survey. In particular a previous alpha95 may be absent.
        required = set(angles)-rings.keys()
        for angle in required & previous.keys():
            rings[float(angle)] = previous[angle]
        angles = np.array(sorted(required-rings.keys()), dtype=float)
        if not len(angles):
            return
        slopes = np.tan(angles[:, None]*.001)*directions
        states = np.zeros((*slopes.shape, 4))
        states[..., 2], states[..., 3] = slopes.real, slopes.imag
        rays = tracer.trace(states.reshape(-1, 4), cal["energy_ev"], keep=0, check_turns=True)
        for i, angle in enumerate(angles):
            part = slice(i*n, (i+1)*n)
            hit = rays.hit[part]
            stats = _census(g, rays.stop_index[part], rays.stop_z_mm[part], hit)
            radial = angular = None
            if hit.any():
                x, y = rays.final_mm[part][hit].T
                ratio = (x+1j*y)/(length*np.exp(1j*phase)*slopes[i, hit])
                if not np.isfinite(ratio).all():
                    raise ValueError("Non-finite diffraction coordinates")
                radial = float(np.max(abs(abs(ratio)-1.)))
                angular = float(np.max(abs(np.angle(ratio, deg=True))))
            full = bool(hit.all())
            rings[float(angle)] = dict(stats, angle_mrad=float(angle), transmitted=full,
                                       max_radial_error=radial, max_angle_error_deg=angular,
                                       usable=full and radial <= .01 and angular <= .1)

    chiefs([*np.geomspace(min(.01, limit*.001), limit, 24), *np.linspace(0., limit, 49)[1:],
            *(x for x in (alpha, 1., 5., 10., 20., 50., 100.) if x <= limit)])
    for _ in range(refinements):
        edges = [_bounds(rings, key) for key in ("transmitted", "usable")]
        chiefs([.5*(a+b) for a, b in edges if b is not None])
    usable, failed = _bounds(rings, "usable")
    transmitted, _ = _bounds(rings, "transmitted")
    accepted = [v for k, v in rings.items() if k <= usable]
    save_diffraction_rings(cache_file, rings)

    # Keep the nominal specimen, not a vanishing pencil. At each field direction
    # include the centre and eight edge points of the measured D95 circle,
    # with the central slope and eight inclinations at measured alpha95.
    disk = np.r_[0., np.exp(1j*np.arange(8)*np.pi/4)]
    xy = disk*diameter*.5e-6
    slope = disk*np.tan(alpha*.001)
    samples = {}

    def cones(angles):
        angles = np.array(sorted(set(angles)-samples.keys()), float)
        if not len(angles):
            return
        central = np.tan(angles[:, None]*.001)*directions
        total = central[:, :, None]+slope
        states = np.empty((len(angles), n, len(xy), len(slope), 4))
        states[..., 0], states[..., 1] = xy[:, None].real, xy[:, None].imag
        states[..., 2], states[..., 3] = total[:, :, None, :].real, total[:, :, None, :].imag
        # At zero field angle all 20 azimuths describe the same incident
        # cones. Compare all four float64 bit patterns (including signed
        # zero) and expand back to the original order for the census.
        flat = states.reshape(-1, 4)
        keys = flat.view(np.dtype((np.void, flat.strides[0]))).ravel()
        _, unique, restore = np.unique(keys, return_index=True, return_inverse=True)
        rays = tracer.trace(flat[unique], cal["energy_ev"], keep=0, check_turns=True)
        for i, angle in enumerate(angles):
            count = n*len(xy)*len(slope)
            part = restore[i*count:(i+1)*count]
            hit = rays.hit[part]
            data = _census(g, rays.stop_index[part], rays.stop_z_mm[part], hit)
            x, y = rays.final_mm[part][hit].T
            ideal = np.repeat(central[i]*np.exp(1j*phase), len(xy)*len(slope))[hit]
            peak = float(np.max(abs((x+1j*y)/length-ideal))*1000.) if hit.any() else None
            samples[float(angle)] = dict(data, angle_mrad=float(angle), transmitted=bool(hit.all()),
                                         peak_offset_mrad=peak)

    cones(np.linspace(0., usable, 5))
    clear, upper = _bounds(samples, "transmitted")
    if upper:
        for _ in range(refinements):
            cones([.5*(clear+upper)])
            clear, upper = _bounds(samples, "transmitted")
    return dict(schema="tem-diffraction-field-v1", target_mm=length, rotation_deg=zoom["rotation_deg"],
                alpha95_mrad=alpha, diameter95_nm=diameter, sensor_limit_mrad=float(limit),
                usable_mrad=usable, clear_mrad=clear, transmitted_mrad=transmitted,
                first_unusable_mrad=failed, azimuths=n, energy_ev=cal["energy_ev"],
                max_radial_error=max((r["max_radial_error"] for r in accepted), default=None),
                max_angle_error_deg=max((r["max_angle_error_deg"] for r in accepted), default=None),
                rings=[rings[k] for k in sorted(rings)], bundles=[samples[k] for k in sorted(samples)],
                scope="Sampled chief angles within 1% radial and 0.1 degree polar error. "
                      "Clear semiangle also requires transmission across the measured D95 and alpha95.")
