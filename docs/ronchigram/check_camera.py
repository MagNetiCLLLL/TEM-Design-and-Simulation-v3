"""Compare off-grid FEM rays against the on-axis energy and radial interpolator."""
import argparse
from pathlib import Path

import numpy as np

from temsim.fem import projector_mesh
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.ronchi_camera import calibrate, _transfer
from temsim.fem.ronchi_records import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera-cache", type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report, _ = trial_trace(args.illumination, profile)
    camera = calibrate(profile, report, cache=args.camera_cache)
    tracer, receipt = solve_projector(profile, report, "diffraction", "camera", target=300, probe_diffraction=True)
    digest = projector_mesh.compare_solution(camera.receipt, receipt)
    axes = np.arange(12)*np.pi/6.
    radii = np.linspace(0., .075, 81)
    xy = np.array([0., 4.608, -4.608, 4.608j, -4.608j])*1.e-6
    states = np.zeros((len(radii), len(axes), len(xy), 4))
    u = radii[:, None, None]*np.exp(1j*axes[None, :, None])
    states[..., 2], states[..., 3] = u.real, u.imag
    states[..., 0], states[..., 1] = xy.real, xy.imag
    checks = []
    for energy in (299998., 300002.):
        result = tracer.trace(states.reshape(-1, 4), energy, canonical=True, keep=0)
        if not result.hit.all():
            raise ValueError("An off-axis check ray did not reach the camera")
        actual = result.final_mm[:, 0]+1j*result.final_mm[:, 1]
        edge, factor = _transfer(camera, energy)
        pred = u*np.interp(radii, np.linspace(0., edge, len(factor)), factor)[:, None, None]
        residual = np.abs(actual.reshape(states.shape[:-1])-pred)/(.001*receipt["geometry"]["pitch_um"])
        checks.append(dict(energy_eV=energy, rays=len(actual), all_hit=bool(result.hit.all()),
                           max_error_px=float(residual.max()), rms_error_px=float(np.mean(residual**2)**.5),
                           max_inside_30mrad_px=float(residual[radii <= .030].max())))
    write_json(args.output, dict(camera_length_mm=receipt["calibration"]["camera_length_mm"],
                                 probe_area_radius_nm=4.608, radial_basis_sha256=digest,
                                 azimuths=len(axes), nr=len(radii), max_mrad=75., records=checks))


if __name__ == "__main__":
    main()
