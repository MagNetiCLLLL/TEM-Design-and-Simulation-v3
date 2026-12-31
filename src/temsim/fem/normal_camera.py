"""Si [110] camera probabilities for measured, convergent Normal B illumination."""
from __future__ import annotations

from hashlib import sha256

import numpy as np
from scipy import fft

from temsim.fem.si110 import _scan_source
from temsim.fem.tem_angular import BRANCH, angular_table, wave_surface
from temsim.fem.tem_exit import silicon_110_unit
from temsim.fem.tem_transfer import sample_projector, transfer_wave, wide_image_map


def source_nodes(offsets, weights, count):
    """Stratify residual translations and retain every ray's probability.

    Split each packet on its principal axis. An affine correction restores
    the full transverse covariance after replacing packets by centroids.
    """
    w = np.asarray(weights, dtype=float)
    xy = np.asarray(offsets, dtype=float)
    if (xy.shape != (len(w), 2) or not np.all(np.isfinite(xy)) or not np.all(w > 0.)
            or not np.isclose(w.sum(), 1., rtol=1.e-10, atol=0.) or not 4 <= count <= 64):
        raise ValueError("Invalid Normal source quadrature")
    packets = [np.arange(len(w))]
    while len(packets) < count:
        moments = []
        for ids in packets:
            local = xy[ids]-np.average(xy[ids], axis=0, weights=w[ids])
            values, vectors = np.linalg.eigh((local.T*w[ids]) @ local)
            moments.append((values[-1], vectors[:, -1]))
        selected = int(np.argmax([m[0] for m in moments]))
        if moments[selected][0] < 1.e-24:
            break
        ids = packets.pop(selected)
        ids = ids[np.argsort(xy[ids] @ moments[selected][1], kind="stable")]
        j = np.searchsorted(np.cumsum(w[ids]), .5*w[ids].sum())
        j = max(1, min(len(ids)-1, int(j)+1))
        packets.extend((ids[:j], ids[j:]))
    nodes = np.array([np.average(xy[ids], axis=0, weights=w[ids]) for ids in packets])
    masses = np.array([w[ids].sum() for ids in packets])
    centre = w @ xy
    target = ((xy-centre).T*w) @ (xy-centre)
    model = ((nodes-centre).T*masses) @ (nodes-centre)
    # Round-off can give collinear sources a spurious second eigenvalue.
    spectra = np.linalg.eigvalsh(np.stack((model, target)))
    if np.all(spectra[:, 0] > np.maximum(1.e-20, spectra[:, 1]*1.e-12)):
        transform = np.linalg.solve(np.linalg.cholesky(model).T, np.linalg.cholesky(target).T)
        nodes = (nodes-centre) @ transform+centre
    return nodes, masses


def _waves(pupil, energy, pitch_nm, shifts, potential, repeats):
    """Translate before the crystal and propagate each state coherently."""
    import abtem
    axis = fft.fftfreq(len(pupil), pitch_nm)
    spectrum = fft.ifftshift(pupil.T/np.linalg.norm(pupil))
    for dx, dy in shifts:
        ramp = np.exp(-2j*np.pi*(dx*axis[:, None]+dy*axis[None, :]))
        field = fft.fftshift(fft.ifft2(spectrum*ramp, norm="ortho", workers=1))
        wave = abtem.Waves(np.ascontiguousarray(field), energy=energy, sampling=pitch_nm*10.)
        cutoff = min(a*k*.5 for a, k in zip(wave.angular_sampling, wave.antialias_cutoff_gpts))
        for _ in range(repeats):
            wave = wave.multislice(potential)
        result = np.ascontiguousarray(wave.array.T, dtype=np.complex128)
        yield result, float(cutoff)


def _sampling_check(wave, channel, projection, radial, underfocus_nm, image_map, frame, subdivisions):
    """Check a single coherent state before applying source weights or drawing counts."""
    mid = len(frame)//2

    def summary(probability):
        return dict(detected=float(probability.sum()),
                    centre_2x2=float(probability[mid-1:mid+1, mid-1:mid+1].sum()),
                    l1_from_nominal=float(np.abs(probability-frame).sum()),
                    peak_pixel_error=float(np.abs(probability-frame).max()))

    def integrate(mapping):
        result, _, _ = transfer_wave(wave, channel, projection, radial, underfocus_nm=underfocus_nm,
                                    subdivisions=8, image_map=mapping)
        return result

    finer = integrate(image_map)
    doubled = wide_image_map(radial, projection["calibration"], channel, underfocus_nm, window_factor=2)
    wider = integrate(doubled)
    if projection.get("fine_sensor"):
        subdivisions = image_map[1]["factor"]
    refined = subdivisions+1 if projection.get("fine_sensor") else 8
    return dict(scope="Middle energy, first source translation. Absolute pixel probabilities "
                      "per incident electron before the dose draw. L1 is summed over the full camera.",
                energy_eV=channel["energy_eV"], window_nm=image_map[2]["image_width_nm"],
                doubled_window_nm=doubled[2]["image_width_nm"], doubled_pixels=doubled[2]["image_pixels"],
                nominal_subdivisions=subdivisions, refined_subdivisions=refined,
                nominal=summary(frame), finer_detector=summary(finer), wider_with_finer_detector=summary(wider),
                l1_wider_vs_finer=float(np.abs(wider-finer).sum()))


def project_normal(tracer, projection, rays, cells, underfocus_nm, cif_hash, *, nodes=8, vacuum=False,
                   paired_tables=None):
    """Incoherent sum of absolute per-incident pixel masses and loss channels."""
    import abtem
    if paired_tables is not None and (not vacuum or tracer is not None):
        raise ValueError("Only a paired vacuum control may reuse the measured angular tables")
    pixels, pitch_nm = 768, .004
    modes, atoms, thickness, axis, _, total, metrics = _scan_source(
        rays, silicon_110_unit, 17, 3, pixels, pitch_nm, register_peak=True)
    imaging = projection["calibration"]["mode"] == "imaging"
    generation = projection["calibration"].get("branch")
    corrected = generation in ("normal-b-projection-v2", BRANCH)
    subdivisions = (4 if corrected else 2) if imaging else 5
    sampling = None
    period_A = thickness/2.
    half_A = float(axis[-1])*5.
    atoms = atoms[atoms.positions[:, 2] < period_A]
    atoms.cell[2, 2] = period_A
    spec = dict(pixels=pixels, pitch_nm=pitch_nm, cells=cells, vacuum=False,
                beam="[110]", axis_x="[001]", axis_y="[1,-1,0]", lattice_nm=float(8.*half_A/10.),
                thickness_nm=cells*period_A/10., period_nm=period_A/10., column_separation_nm=half_A/5.,
                illumination_radius_nm=pixels*pitch_nm/2., illumination="Measured Normal B convergent probe",
                slices=2*cells, abtem=abtem.__version__, cif_sha256=cif_hash,
                potential="Static Si, Lobato, infinite projection by atomic plane")
    side = projection["geometry"]["pixels"]
    frame = np.zeros((side, side))
    losses = dict(unresolved=0., blocked=0., missed=0.)
    source = dict(sample_pA=total*1.e6, rays=len(rays["current_uA"]),
                  registration=metrics["scan_registration"], warnings=metrics["warnings"],
                  method="Current-weighted FEM arrivals, phase order 6, three incoherent energy groups. "
                         "Weighted principal-axis translation quadrature matched to source covariance.")
    channels, radial_records = [], {}
    digest = sha256()
    with abtem.config.set({"fft": "numpy", "device": "cpu", "precision": "float64",
                           "diagnostics.progress_bar": False}):
        potential = abtem.Potential(
            atoms, gpts=(pixels, pixels), slice_thickness=(period_A/2.,)*2,
            parametrization="lobato", projection="infinite", periodic=False, device="cpu").build(lazy=False)
        if vacuum:
            # Keep the same slice distances and antialiasing for a matched blank.
            potential.array.fill(0.)
            spec.update(vacuum=True, potential="Zero potential over the matched propagation distance")
        for k, (pupil, info, residual, weights) in enumerate(modes):
            energy = info["energy_eV"]
            mass = info["current_uA"]/total
            shifts, fractions = source_nodes(residual, weights, nodes)
            if np.max(abs(shifts))+.5 >= spec["illumination_radius_nm"]:
                raise ValueError("Normal translations reach the lateral boundary of the Si patch")
            channel = dict(spec, energy_eV=energy, wavelength_nm=info["wavelength_nm"])
            waves = _waves(pupil, energy, pitch_nm, shifts, potential, cells)
            contributions = []
            print(f"Normal {projection['calibration']['mode']} group {k+1}/3 at {energy:.6f} eV", flush=True)
            for j, ((wave, cutoff), frac) in enumerate(zip(waves, fractions, strict=True)):
                digest.update(wave.tobytes())
                transmitted = float(np.vdot(wave, wave).real)
                if not .95 < transmitted <= 1.+1.e-10:
                    raise ValueError("Invalid convergent Si exit flux")
                channel.update(transmitted_fraction=transmitted, cutoff_mrad=cutoff)
                if j == 0:
                    if paired_tables is None:
                        radial = sample_projector(tracer, projection, channel, spacing_mrad=.05, channel_energy_ev=energy)
                        if imaging and generation == BRANCH:
                            radial.update(angular_table(tracer, projection, channel, radial))
                    else:
                        prefix = f"group_{k}_"
                        radial = {key[len(prefix):]: value for key, value in paired_tables.items()
                                  if key.startswith(prefix)}
                        if (float(radial["energy_eV"]) != energy
                                or abs(radial["tested_u_rad"][-1]*1000.-cutoff) > 1.e-9
                                or ("field_jacobian" in radial) != bool(projection.get("fine_sensor"))):
                            raise ValueError("The paired aperture or transmitted energy has changed")
                    radial_records.update({f"group_{k}_{key}": value for key, value in radial.items()})
                    image_map = (wide_image_map(radial, projection["calibration"], channel, underfocus_nm)
                                 if imaging else None)
                    if image_map:
                        print("Image window", image_map[2], flush=True)
                prob, loss, details = transfer_wave(
                    wave, channel, projection, radial, underfocus_nm=underfocus_nm,
                    subdivisions=subdivisions, image_map=image_map)
                # The compact corrected image can fit inside a 24 nm square.
                # Check both detector integration and Fourier wrap-around.
                if (imaging and corrected and not vacuum and k == 1 and j == 0
                        and image_map[2]["image_pixels"] <= 5900):
                    sampling = _sampling_check(wave, channel, projection, radial, underfocus_nm,
                                               image_map, prob, subdivisions)
                frame += (mass*frac)*prob
                for key in losses:
                    losses[key] += mass*frac*loss[key]
                contributions.append(dict(shift_nm=shifts[j].tolist(), fraction=float(frac),
                                          transmitted_fraction=transmitted, detected=float(prob.sum()), **loss))
                if "angular_mass_error" in details:
                    contributions[-1]["angular_mass_error"] = details.pop("angular_mass_error")
                print(f"  source {j+1}/{len(shifts)} on camera {prob.sum():.8f}", flush=True)
            for key in ("balance", "objective_pupil_loss", "final_or_angular_clip"):
                details.pop(key)
            channels.append(dict(energy_eV=energy, current_uA=info["current_uA"], fraction=mass,
                                 rays=info["rays"], wavelength_nm=channel["wavelength_nm"],
                                 cutoff_mrad=cutoff, sampled_edge_mrad=info["sampled_edge_mrad"],
                                 residual_rms_nm=info["residual_rms_nm"], nodes=contributions, transfer=details))
            if k == 1:
                radial_records.update(radial)
                spec.update(energy_eV=energy, wavelength_nm=channel["wavelength_nm"], cutoff_mrad=cutoff)
                middle = details
            del image_map
    if not np.isclose(frame.sum()+sum(losses.values()), 1., rtol=0., atol=1.e-9):
        raise ValueError("Normal camera channels do not conserve incident probability")
    transfer = dict(middle, channels=channels, representative_group=1, balance=float(frame.sum()+sum(losses.values())))
    if sampling is not None:
        transfer["sampling_check"] = sampling
    return frame, losses, transfer, radial_records, source, spec, digest.hexdigest()


def audit_normal(meta, radial, probability):
    """Independently rebuild the expected dose partition from source channels."""
    source = meta["source_density"]
    transfer = meta["transfer"]
    channels = transfer["channels"]
    coordinates = ("unresolved", "blocked", "missed", "detected")
    expected = np.zeros(4)
    if (meta["source"] != "trial" or meta["current_pa"] != source["sample_pA"]
            or transfer["representative_group"] != 1 or len(channels) != 3
            or sum(m["rays"] for m in channels) != source["rays"]
            or probability.shape != tuple(meta["stats"]["shape"])
            or not np.isfinite(probability).all() or probability.min() < 0.):
        raise ValueError("Invalid convergent illumination or camera probabilities")
    for i, channel in enumerate(channels):
        prefix = f"group_{i}_"
        theta = radial[prefix+"u_rad"]
        fraction = channel["fraction"]
        if (not 0. < fraction <= 1. or not np.isclose(fraction*meta["current_pa"],
                1.e6*channel["current_uA"], rtol=1.e-12, atol=0.)
                or channel["energy_eV"] != float(radial[prefix+"energy_eV"])
                or theta.ndim != 1 or len(theta) < 4 or theta[0] != 0.
                or not np.all(np.diff(theta) > 0.)
                or channel["transfer"]["pupil_mrad"] != theta[-1]*1000.
                or channel["transfer"]["pupil_mrad"] >= .9*channel["cutoff_mrad"]):
            raise ValueError("Invalid channel energy, current or measured pupil")
        if meta["mode"] == "imaging":
            data = channel["transfer"]
            if (data["image_width_nm"]*.5 <= meta["specimen"]["illumination_radius_nm"]+data["max_shift_nm"]
                    or data["image_pitch_nm"]*theta[-1] >= .25*channel["wavelength_nm"]):
                raise ValueError("The image field or intensity bandwidth is undersampled")
            cal = meta.get("projection", {}).get("calibration", {})
            if cal.get("branch") == BRANCH:
                table = {k[len(prefix):]: radial[k] for k in radial if k.startswith(prefix)}
                _, check = wave_surface(table, cal, channel["wavelength_nm"], meta["underfocus_nm"])
                if meta["projection"].get("fine_sensor"):
                    from temsim.fem.tem_field_camera import fit_field
                    _, _, extra = fit_field(table, cal, channel["wavelength_nm"], meta["underfocus_nm"])
                    check.update(extra)
                    if (not data["fine_sensor"] or data["edge_error_pixels"] >= .5
                            or any(abs(row["angular_mass_error"]) > 3.e-4 for row in channel["nodes"])):
                        raise ValueError("The fine image failed field or angular flux verification")
                for name, value in check.items():
                    if (name not in data or (data[name] != value if isinstance(value, str)
                                             else not np.isclose(data[name], value, rtol=1.e-7, atol=1.e-9))):
                        raise ValueError("The saved angular pupil disagrees with the observed camera rays")
        nodes = channel["nodes"]
        if not np.isclose(sum(row["fraction"] for row in nodes), 1., atol=1.e-12, rtol=0.):
            raise ValueError("Incomplete source quadrature")
        for row in nodes:
            values = np.array([row[k] for k in coordinates])
            if (not 0. < row["fraction"] <= 1. or not np.isfinite(values).all() or np.any(values < 0.)
                    or abs(values.sum()-1.) > 1.e-9
                    or not .95 < row["transmitted_fraction"] <= 1.+1.e-10
                    or abs(row["transmitted_fraction"]+values[0]-1.) > 1.e-9):
                raise ValueError("Invalid source-node probability partition")
            expected += fraction*row["fraction"]*values
    if (not np.allclose(expected, [meta["stats"]["probability"][k] for k in coordinates], rtol=0., atol=1.e-9)
            or abs(expected[-1]-probability.sum()) > 1.e-9):
        raise ValueError("Convergent channel weights disagree with the camera")
