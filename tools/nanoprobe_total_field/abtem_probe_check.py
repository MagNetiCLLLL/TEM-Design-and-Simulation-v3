"""Cross-check the diffraction kernel with CPU abTEM and optionally scan thin Si [110].

Run from the checkout with PYTHONPATH=src. Only the representative coherent
mode is propagated through Si. The separate projected-object test uses the
full ensemble intensity. The ensemble has no single complex wave.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.paths import BUNDLED_SI_CIF
from temsim.physics.beam_statistics import _weighted_quantile

if __package__:
    from .probe_diffraction_reference import airy_reference
else:
    from probe_diffraction_reference import airy_reference


ENERGY_EV = 300_000.
EDGE_MRAD = 30.
ABERRATIONS = dict(C10=-8., C12=5., phi12=.33, C30=7000.)


def _normalized(array):
    values = np.asarray(array, dtype=np.complex128)
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Expected finite, nonzero coherent amplitude")
    return values / norm


def _metrics(wave):
    """Independent central line widths and exact-grid radial power quantiles."""
    intensity = np.abs(_normalized(wave.array))**2  # abTEM axes x, y
    pattern = wave.diffraction_patterns(max_angle="full", parity="same")
    n = len(intensity)
    mid = n // 2
    delta_nm = wave.sampling[0] / 10.
    radii2 = np.arange(-mid, mid)**2
    rings = (radii2[:, None] + radii2[None, :]).ravel()

    def quantiles(values, fractions):
        bins = np.bincount(rings, weights=values.ravel())
        valid = np.flatnonzero(bins > 0)
        return [float(np.sqrt(_weighted_quantile(valid, bins[valid], f))) for f in fractions]

    def width(row):
        if row[mid] < .999 * row.max():
            return None
        cuts = []
        for direction in (-1, 1):
            half = row[mid::direction] / row[mid]
            below = np.flatnonzero(half <= .5)
            if not below.size:
                return None
            i = int(below[0])
            cuts.append(i - 1 + (half[i - 1] - .5) / (half[i - 1] - half[i]))
        return float(sum(cuts) * delta_nm)

    r50, r80, r95 = quantiles(intensity, (.5, .8, .95))
    q95, = quantiles(pattern.array, (.95,))
    return dict(
        fwhm_x_nm=width(intensity[:, mid]), fwhm_y_nm=width(intensity[mid, :]),
        d50_nm=2 * delta_nm * r50, d80_nm=2 * delta_nm * r80, d95_nm=2 * delta_nm * r95,
        alpha95_mrad=float(1.e3 * np.arcsin(q95 * pattern.angular_sampling[0] / 1.e3)),
        diffraction_flux=float(pattern.array.sum(dtype=float)),
    )


def compare_pupil(n, pitch_nm, aberrations):
    """Use abTEM's paraxial angle lambda*q on both pupil grids for complex comparison."""
    import abtem
    from temsim.fem.diffraction import coherent_probe

    probe = abtem.Probe(energy=ENERGY_EV, gpts=n, sampling=10. * pitch_nm,
                        semiangle_cutoff=EDGE_MRAD, soft=False, device="cpu", **aberrations)
    wave = probe.build(lazy=False)
    q = np.fft.fftshift(np.fft.fftfreq(n, pitch_nm * 10.))
    alpha = np.hypot(q[:, None], q[None, :]) * probe.wavelength
    phi = np.arctan2(q[:, None], q[None, :])
    chi = 2 * np.pi / probe.wavelength * (
        .5 * alpha**2 * (aberrations.get("C10", 0.) +
                        aberrations.get("C12", 0.) * np.cos(2 * (phi - aberrations.get("phi12", 0.))))
        + .25 * alpha**4 * aberrations.get("C30", 0.))
    pupil = (alpha <= EDGE_MRAD * 1.e-3) * np.exp(-1j * chi)
    calculated = coherent_probe(pupil / np.linalg.norm(pupil), pitch_nm, ENERGY_EV)
    # TEMsim uses [y,x]. Remove only an arbitrary global complex phase.
    target = _normalized(wave.array.T)
    actual = _normalized(calculated.representative_amplitude)
    phase = np.angle(np.vdot(actual, target))
    error = float(np.linalg.norm(target - actual * np.exp(1j * phase)))
    intensity_error = float(np.abs(np.abs(target)**2 - np.abs(actual)**2).sum())
    measured = _metrics(wave)
    passed = (error < 2.e-4 and intensity_error < 2.e-4
              and abs(measured["diffraction_flux"] - 1.) < 2.e-5
              and abs(measured["alpha95_mrad"] - calculated.metrics["alpha95_mrad"]) < .005
              and all(abs(measured[k] - calculated.metrics[k]) < pitch_nm / 3.
                      for k in ("fwhm_x_nm", "fwhm_y_nm"))
              and all(abs(measured[k] - calculated.metrics[k]) < 2. * pitch_nm
                      for k in ("d50_nm", "d80_nm", "d95_nm")))
    if not aberrations:
        airy = airy_reference(ENERGY_EV * .001, EDGE_MRAD)
        passed &= (abs(measured["fwhm_x_nm"] / airy["fwhm_nm"] - 1.) < .02
                   and abs(measured["d95_nm"] - airy["d95_nm"]) < .012
                   and abs(measured["alpha95_mrad"] - EDGE_MRAD * .95**.5) < .3)
    return dict(pixels=n, pitch_nm=pitch_nm, aberrations_A_rad=aberrations,
                complex_l2=error, intensity_l1=intensity_error, abtem=measured,
                temsim={k: calculated.metrics[k] for k in (
                    "fwhm_nm", "fwhm_x_nm", "fwhm_y_nm", "d50_nm", "d80_nm", "d95_nm", "alpha95_mrad")},
                status="PASS" if passed else "FAIL")


def _load_mode(path):
    with np.load(path, allow_pickle=False) as record:
        meta = json.loads(str(record["metadata_json"]))
        if meta.get("schema") != "temsim-fem-probe-v1":
            raise ValueError("Select a TEMsim FEM diffraction result")
        x, q = record["x_nm"], record["q_inv_nm"]
        if "amplitude" not in record:
            raise ValueError("A representative complex mode is required for propagation")
        amp = record["amplitude"]
    n = len(x)
    if (x.shape != (n,) or q.shape != (n,) or not 32 <= n <= 4096 or n % 2
            or amp.shape != (n, n) or not np.iscomplexobj(amp)):
        raise ValueError("Require a centered complex mode on an even square grid")
    pitch_nm = float(x[n // 2 + 1])
    if (not np.isfinite(pitch_nm) or pitch_nm <= 0
            or not np.allclose(x, (np.arange(n) - n // 2) * pitch_nm, atol=1.e-10, rtol=1.e-7)
            or not np.allclose(q, np.fft.fftshift(np.fft.fftfreq(n, pitch_nm)), atol=1.e-10, rtol=1.e-7)):
        raise ValueError("The probe coordinate and diffraction axes disagree")
    energy = float(meta.get("representative_energy_eV", meta["wave"].get("representative_energy_eV", np.nan)))
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Missing or invalid representative kinetic energy")
    return meta, _normalized(amp.T), pitch_nm * 10., energy


def _si110(length_A):
    """Orient the unstrained CIF as X=[001], Y=[1,-1,0], beam Z=[110]."""
    from ase.build import make_supercell
    from ase.io import read

    crystal = read(BUNDLED_SI_CIF)
    if len(crystal) != 8 or set(crystal.get_chemical_symbols()) != {"Si"} or not np.allclose(
            crystal.cell, np.eye(3) * crystal.cell[0, 0]):
        raise ValueError("Expected a conventional cubic 8-atom Si CIF")
    transform = np.array([[0, 0, 1], [1, -1, 0], [1, 1, 0]])
    unit = make_supercell(crystal, transform)
    basis = transform / np.linalg.norm(transform, axis=1)[:, None]
    a, b, c = unit.cell.lengths()
    unit.set_cell([a, b, c])
    unit.positions[:] = unit.positions @ basis.T
    unit.wrap()
    nx, ny = np.ceil(length_A / (2 * np.array([a, b]))).astype(int)
    atoms = unit * (2 * nx, 2 * ny, 1)
    # Put the central dumbbell at x = +/-a/8 and the four planes at slice centres.
    atoms.positions[:] += [length_A / 2 - a / 8 - nx * a, length_A / 2 - ny * b, c / 8]
    xy = atoms.positions[:, :2]
    atoms = atoms[np.all((xy > 3.) & (xy < length_A - 3.), axis=1)]
    atoms.set_cell([length_A, length_A, c])
    atoms.pbc = False
    near = atoms.positions[:, :2] - length_A / 2
    pair = near[np.linalg.norm(near, axis=1) < a / 4]
    if (len(pair) != 4 or not np.allclose(pair[:, 1], 0.)
            or not np.allclose(np.sort(pair[:, 0]), np.array([-1, -1, 1, 1]) * a / 8)):
        raise ValueError("Projected [110] central pair not found")
    return atoms, a / 8


def _dip(values):
    """Use the known column positions. No peak search or scan repositioning."""
    lower = min(values[4], values[12])
    return dict(midpoint_dip_relative_to_weaker_column=1. - values[8] / lower if lower > 0 else None,
                nominal_columns_both_local_maxima=all(values[i] > max(values[i-1], values[i+1]) for i in (4, 12)))


def _projected_line(intensity, atoms, positions_A, pitch_A):
    """Incoherent point-scatterer model with one equal scattering weight per Si atom."""
    from scipy.ndimage import map_coordinates

    n = len(intensity)
    if (intensity.shape != (n, n) or np.iscomplexobj(intensity) or not np.isfinite(intensity).all()
            or intensity.min() < 0. or not 0. < intensity.sum(dtype=float) < np.inf):
        raise ValueError("Total wave intensity must be finite, real, nonnegative and nonzero")
    density = intensity / (intensity.sum(dtype=float) * (pitch_A / 10.)**2)
    # The incoming image is [y,x]. A positive scan offset translates the incident
    # probe to the right, so an atom at x samples the original image at x-offset.
    x, y = atoms.positions[:, :2].T / pitch_A
    values = [float(map_coordinates(density, [y, x - step / pitch_A], order=1).sum()) for step in positions_A]
    return dict(
        scope="Full incident intensity on projected Si point scatterers. Equal per-atom weights. "
              "No channeling, phase-sensitive scattering, detector response, thermal motion or dose.",
        x_nm=(positions_A / 10.).tolist(), summed_density_per_nm2=values, **_dip(values),
        imaging_status="UNRESOLVED")


def _line(wave, intensity=None):
    """Translate only the representative incident amplitude, then integrate outgoing power."""
    import abtem

    inner, outer = 60., 120.
    cutoff = min(a * n * .5 for a, n in zip(wave.angular_sampling, wave.antialias_cutoff_gpts))
    if outer >= .9 * cutoff or wave.extent[0] < 16:
        raise ValueError("Si line requires an extent >= 1.6 nm and detector below the antialias roll-off. "
                         "At 300 kV use 512 or 1024 pixels with 0.004 nm pitch.")
    atoms, offset = _si110(wave.extent[0])
    thickness = float(atoms.cell[2, 2])
    potential = abtem.Potential(
        atoms, gpts=wave.gpts, slice_thickness=(thickness / 4.,) * 4,
        parametrization="lobato", projection="infinite", periodic=False, device="cpu").build(lazy=False)
    positions = np.linspace(-2 * offset, 2 * offset, 17)
    data = np.fft.fft2(wave.array)
    freq = np.fft.fftfreq(len(wave.array), wave.sampling[0])
    detector = dict(inner=inner, outer=outer)
    incoming = wave.diffraction_patterns(max_angle="full", parity="same")
    vacuum = float(incoming.integrate_radial(**detector).array)
    values, flux = [], []
    for position in positions:
        array = np.fft.ifft2(data * np.exp(-2j * np.pi * position * freq[:, None]))
        incident = abtem.Waves(array.astype(np.complex64), energy=wave.energy, sampling=wave.sampling)
        exit_wave = incident.multislice(potential)
        pattern = exit_wave.diffraction_patterns(max_angle="full", parity="same")
        values.append(float(pattern.integrate_radial(**detector).array))
        flux.append(float(pattern.array.sum(dtype=float)))
    projected = None if intensity is None else _projected_line(intensity, atoms, positions, wave.sampling[0])
    return dict(
        scope="One coherent mode, static 4-plane Si, elastic multislice. No phonons, dose or source average.",
        cif_sha256=hashlib.sha256(BUNDLED_SI_CIF.read_bytes()).hexdigest(),
        beam="[110]", scan_direction="[001]", thickness_nm=thickness / 10, atoms=len(atoms),
        column_separation_nm=offset / 5, detector_mrad=[inner, outer], antialias_cutoff_mrad=float(cutoff),
        x_nm=(positions / 10).tolist(), signal_fraction=values, vacuum_fraction=vacuum,
        transmitted_fraction_range=[min(flux), max(flux)],
        **_dip(values), projected_ensemble=projected, imaging_status="UNRESOLVED")


def check_mode(path, *, si110=False):
    import abtem

    meta, amp, pitch, energy = _load_mode(path)
    wave = abtem.Waves(amp.astype(np.complex64), energy=energy, sampling=pitch).normalize("reciprocal")
    diffraction = wave.diffraction_patterns(max_angle="full", parity="same").array
    independent = np.abs(np.fft.fftshift(np.fft.fft2(amp, norm="ortho")))**2
    err = float(np.abs(diffraction - independent).sum())
    with np.load(path, allow_pickle=False) as record:
        pupil = _normalized(record["pupil"].T)
        if pupil.shape != amp.shape:
            raise ValueError("The representative pupil and mode have different grids")
        intensity = record["intensity"] if si110 else None
        if intensity is not None and intensity.shape != amp.shape:
            raise ValueError("The ensemble intensity and representative mode have different grids")
    # Move the origin to sample zero before the forward transform. A centered
    # real-space array would otherwise add a checkerboard phase to the pupil.
    centered = abtem.Waves(np.fft.ifftshift(wave.array), energy=energy, sampling=pitch)
    transformed = centered.diffraction_patterns(max_angle="full", parity="same", return_complex=True)
    actual = _normalized(transformed.array)
    phase = np.angle(np.vdot(actual, pupil))
    pupil_error = float(np.linalg.norm(pupil - actual * np.exp(1j * phase)))
    return dict(case=meta["case"], variant=meta.get("variant"), field_sha256=meta["field_sha256"],
                source_reconstruction_reliable=meta["wave"].get("reliable"),
                source_warnings=meta["wave"].get("warnings"),
                representative_energy_eV=energy, pitch_nm=pitch * .1, pixels=len(amp),
                probe_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                mode_metrics_about_origin=_metrics(wave), diffraction_l1=err, pupil_complex_l2=pupil_error,
                fft_status="PASS" if err < 2.e-5 and pupil_error < 2.e-5 else "FAIL",
                si110=_line(wave, intensity) if si110 else None)


def validate(probe=None, *, si110=False):
    import abtem

    if si110 and not probe:
        raise ValueError("Select a FEM probe to scan Si")
    with abtem.config.set({"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False}):
        checks = [compare_pupil(n, pitch, aberrations)
                  for n, pitch in ((512, .004), (1024, .004), (1024, .003))
                  for aberrations in ({}, ABERRATIONS)]
        mode = check_mode(probe, si110=si110) if probe else None
    passed = all(row["status"] == "PASS" for row in checks) and (mode is None or mode["fft_status"] == "PASS")
    return dict(schema="abtem-fem-probe-check-v1", version=abtem.__version__,
                scope="Independent CPU reference for coherent Fourier propagation. "
                      "Does not validate FEM phase reconstruction, probe current or imaging resolution.",
                energy_eV=ENERGY_EV, aperture_mrad=EDGE_MRAD, reference=airy_reference(300., EDGE_MRAD),
                reference_checks=checks, representative_mode=mode,
                fft_status="PASS" if passed else "FAIL")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path, help="Saved FEM probe.npz with a representative complex mode")
    parser.add_argument("--si110", action="store_true", help="Run a single-mode static annular line scan")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.si110 and not args.probe:
        parser.error("--si110 requires --probe")
    data = validate(args.probe, si110=args.si110)
    payload = json.dumps(data, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"abTEM coherent Fourier propagation: {data['fft_status']}")
    print("Imaging resolution: UNRESOLVED")
    return 0 if data["fft_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
