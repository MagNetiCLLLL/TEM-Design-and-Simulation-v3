"""Fresh radial FEM mesh check for the 400,000x compact TEM relay.

Run with PYTHONPATH=src and a fresh JSON output path. The magnetic
equilibrium and the four downstream currents are solved separately for
each mesh. The archived 3-D objective and the camera plane remain fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import ProjectorTransport, projector_field, projector_geometry, verify_projector
from temsim.fem.projector_calibration import transport
from temsim.fem.projector_nonlinear import calibrate_nonlinear
from temsim.fem.resources import limit_worker
from temsim.fem.tem_exit import _illumination
from temsim.fem.tem_transfer import image_pupil, sample_projector


E0 = 300000.
OL_A = -11.714
TARGET = 400000.
UNDERFOCUS_NM = 70.


def incident_grid():
    """Only the input wave sampling and support are needed for the pencil trace."""
    import abtem

    grid, _, radius, _ = _illumination(1024, .008)
    wave = abtem.Waves(grid.T.astype(np.complex64), energy=E0, sampling=.08)
    cutoff = min(a*k*.5 for a, k in zip(wave.angular_sampling, wave.antialias_cutoff_gpts))
    return dict(energy_eV=E0, illumination_radius_nm=radius, cutoff_mrad=float(cutoff),
                wavelength_nm=float(wave.wavelength/10.))


def fit(u, r, fraction):
    """Fit the signed object displacement in mm, using odd powers through nine."""
    take = (u > 0.) & (u < fraction*u[-1])
    scale = u[take].max()
    order = np.arange(1, 10, 2)
    matrix = (u[:, None]/scale)**order
    raw = np.linalg.lstsq(matrix[take], r.real[take], rcond=None)[0]
    terms = raw/scale**order
    error = matrix@raw-r.real
    return dict(radius_fraction=fraction, samples=int(take.sum()), C10_nm=terms[0]*1.e6-UNDERFOCUS_NM,
                C10_raw_nm=terms[0]*1.e6, C30_mm=terms[1], C50_mm=terms[2],
                all_radii_max_error_pm=float(np.max(abs(error))*1.e9),
                condition=float(np.linalg.cond(matrix[take])))


def chromatic(tracer, field, solution, normalization):
    """Hold every winding and reference scale fixed under symmetric energy offsets."""
    steps = np.array([.3, 1., 3.])
    energies = np.r_[E0-steps, E0+steps]
    # Opposite canonical pencil pairs at two radii cancel constant and cubic errors.
    angles = np.array([1.e-5, 5.e-6])
    states = np.zeros((4, 4))
    states[::2,2], states[1::2,2] = angles, -angles
    rays = tracer.trace(np.tile(states, (len(energies), 1)), np.repeat(energies, 4), canonical=True, keep=0)
    if not rays.hit.all():
        raise ValueError("Chromatic test pencil missed the camera")
    pairs = (rays.final_mm[:,0]+1j*rays.final_mm[:,1]).reshape(len(energies), 2, 2)
    slopes = (pairs[:,:,0]-pairs[:,:,1])/(2*angles)
    c1 = ((4*slopes[:,1]-slopes[:,0])/(3*normalization)).real
    linear = np.array([transport(field, tracer.geometry, solution.currents_a, energy_ev=float(e)).b_mm[-1]
                       for e in energies])/solution.a[-1]

    def cc(y):
        minus, plus = np.split(y, 2)
        return -(plus-minus)*E0/(2*steps)

    return dict(Cc_mm=float(cc(c1)[1]), d_underfocus_nm_per_eV=float(cc(c1)[1]*1.e6/E0),
                energy_steps_eV=steps.tolist(), Cc_by_step_mm=cc(c1).tolist(),
                Cc_paraxial_by_step_mm=cc(linear).tolist())


def measure(field, solution, geometry, specimen, subdivisions):
    tracer = ProjectorTransport(field, geometry, solution.currents_a, subdivide=subdivisions)
    check = verify_projector(tracer, solution)
    cal = solution.report()
    projection = dict(validation=check, calibration=cal, geometry=geometry.summary())
    radial = sample_projector(tracer, projection, specimen)
    u = radial["u_rad"]
    normalization = cal["a"]*np.exp(1j*cal["rotation_rad"])
    object_mm = (radial["x_mm"]+1j*radial["y_mm"])/normalization
    _, transfer = image_pupil(radial, cal, specimen["wavelength_nm"], UNDERFOCUS_NM)
    return dict(subdivisions=subdivisions, validation=check, pupil_mrad=float(u[-1]*1.e3),
                camera_transfer=transfer, near_axis=fit(u,object_mm,.6),
                sensitivity=[fit(u,object_mm,f) for f in (.4, .8)],
                chromatic=chromatic(tracer,field,solution,normalization))


def study():
    profile = load_profile(default_fem_profile())
    geometry = projector_geometry(profile, "camera", objective_um=30.)
    specimen = incident_grid()
    reference = projector_field(profile, geometry.detector_z_mm, step_mm=.05, pitch_mm=.5)
    results = []
    for pitch in (.5, .375):
        print(f"Recalibrating compact projector at mesh pitch {pitch} mm", flush=True)
        field, solution = calibrate_nonlinear(profile, reference, geometry, "imaging", objective_a=OL_A,
                                              energy_ev=E0, target=TARGET, pitch_mm=pitch, compact=True)
        print("Peak material induction (T)", {k:v["peak_T"] for k,v in field.meta["materials"].items()}, flush=True)
        for row in field.meta["materials"].values():
            if not 0. < row["peak_T"] <= row["limit_T"]:
                raise ValueError("Invalid magnetic induction or out-of-range material")
        coarse = measure(field, solution, geometry, specimen, 2)
        print("Production trace", coarse["near_axis"], coarse["chromatic"], flush=True)
        fine = measure(field, solution, geometry, specimen, 4)
        print("Refined trace", fine["near_axis"], fine["chromatic"], flush=True)
        results.append(dict(pitch_mm=pitch, field=field.meta, calibration=solution.report(),
                            production=coarse, refined=fine))
    relative = {}
    for name in ("production", "refined"):
        before, after = (r[name] for r in results)
        relative[name] = {key:100.*(abs(after[section][key]/before[section][key])-1.)
                          for key,section in (("C30_mm","near_axis"),("C50_mm","near_axis"),("Cc_mm","chromatic"))}
    return dict(schema="fem-compact-convergence-v1", specimen=specimen, objective_um=30.,
                underfocus_nm=UNDERFOCUS_NM, axial_step_mm=.05,
                scope="Compact nonlinear DL/IL/P1/P2 only. Fixed linear 3-D OL at the sample. "
                      "Same camera and target on both meshes. No evidence of convergence from one mesh change.",
                fit="C30 and C50 from a ninth-degree fit of the normalized transverse object shift "
                    "to the inner 60 percent of u = wavelength * spatial frequency. C10 includes underfocus. "
                    "The camera transfer cs_mm is a separate fifth-degree fit between 12 and 60 percent.",
                chromatic="Cc = E0 times the derivative of positive underfocus with respect to kinetic energy, "
                          "opposite to the C10 derivative. Winding currents, camera and normalization held fixed.",
                results=results, relative_magnitude_change_percent=relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    report = study()
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["relative_magnitude_change_percent"])


if __name__ == "__main__":
    main()
