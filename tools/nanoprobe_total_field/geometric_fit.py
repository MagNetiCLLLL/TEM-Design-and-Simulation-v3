"""Refine the 200 µm C1 objective-coil setting at fixed illumination.

Search on a separate angular quadrature. Geometric terms are projected at
the mean energy. All propagated images include the original energy spread.
The full bore solver with all apertures and crossover tests is required to
validate the frozen setting independently.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from temsim.fem import large_angle_wave as wave
from temsim.fem.illumination import read_lenses, restrict_aperture
from temsim.fem.objective_coil import apply_coils, specification
from temsim.fem.objective_grid import refine_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.threefold import ThreefoldMerit
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root
from temsim.physics.fem_inner_batch import _batch, _plane

if __package__:
    from .flux_fit import _angle, _settings
    from .flux_wave import local_merit
    from .higher_order_fit import OL, C3, SCALES, UNITS, _relay, _sensitivity_basis
    from .large_angle_aperture import incident
else:
    from flux_fit import _angle, _settings
    from flux_wave import local_merit
    from higher_order_fit import OL, C3, SCALES, UNITS, _relay, _sensitivity_basis
    from large_angle_aperture import incident


DATA = bundled_root() / "docs/nanoprobe/data"
BASE = DATA / "large_angle_coil/proposal.json"
COUNT, SEED = 16384, 8107
DRIVES = len(SCALES)


class InnerFit:
    """Share the magnetic Taylor tables and reject any step outside the disk."""
    def __init__(self, initial, energy, z, radius, cell, factor, inner, responses, start):
        self.initial, self.energy, self.z = initial, energy, z
        self.aperture2, self.cell, self.factor = radius**2, cell, factor
        self.inner, self.responses = inner.copy(), responses
        self.start, self.last = start.copy(), start.copy()
        self.obs = np.searchsorted(z, [1.504, 1.508, z[-1]])
        self.plane = _plane
        from llvmlite.binding import get_host_cpu_features
        if get_host_cpu_features().get("avx512f", False):
            from temsim.physics.fem_inner_vector import vector_plane
            self.plane = vector_plane

    def __call__(self, amps, ids, *, with_waist=False):
        for j in np.flatnonzero(amps != self.last):
            section, coefficients = self.responses[j]
            self.inner[section] += (amps[j]-self.last[j])*coefficients
            self.last[j] = amps[j]
        end, stop, path = _batch(self.initial[ids], self.energy[ids], self.z, self.aperture2,
                                 self.obs, self.cell, self.factor, self.inner, self.plane)
        if np.any(stop != -1):
            raise ValueError("Fit step lost a ray or exceeded the Taylor disk")
        if not with_waist:
            return end
        a, b = self.z[self.obs[:2]]*1000.
        xy = path[:, 0].astype(float)
        delta = path[:, 1]-xy
        # Two neighboring samples estimate the last relay waist during
        # optimization. Validation uses measured full histories instead.
        waist = a-(b-a)*np.sum(xy*delta)/np.sum(delta*delta)
        return end, waist


def prepare(cache):
    profile = load_profile(default_fem_profile())
    plan = load_profile(BASE)
    trial, diameter = trial_fields(profile, plan)
    mesh, table, rays, _ = incident(profile, cache, COUNT, SEED, plan["c1_diameter_um"])
    mesh = refine_mesh(mesh, plan["objective_field"])
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [f for f in rings if f["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, diameter)
    study = WindowStudy(profile, table)
    trace, initial, factors, current, _, energy = _relay(
        mesh, table, study, trial, rays, plan["current_A"], objective_modes=np.eye(7), inner_solver=InnerFit)
    return trace, factors, current, plan, study


def proposal(plan, study, vector):
    settings = _settings(plan["current_A"], vector[:DRIVES])
    rings = vector[DRIVES:] + np.array(plan["objective_field"]["coil_at"])
    spec = specification(vector[OL], rings, substeps=plan["objective_field"]["rk_substeps"])
    trial = apply_coils(study, settings, spec)
    fit = dict(schema="large-angle-geometric-v1", preserve_current=True,
               baseline_field_sha256=plan["field_sha256"], training_count=COUNT, training_seed=SEED,
               target_alpha95_mrad=35., target_column_waists=5,
               method="Geometric order and symmetry residuals with intensity containment and halo penalties. "
                      "No chromatic coefficient, energy sensitivity or energy filter in the merit.")
    # Retain the archival key that selects the dense waist observation layout.
    return dict(plan, lenses_A=read_lenses(settings), current_A=settings,
                field_sha256=str(trial["field_sha"]), objective_field=spec,
                cc_correction=fit, geometric_correction=fit)


class GeometricResidual:
    """Uniform-disk orthogonal terms of the mean-energy landing polynomial.

    The energy columns separate the monochromatic map from source energy
    correlations. They are never penalty rows. Area weighting and increasing
    polynomial order make each retained block orthogonal to lower orders.
    """
    def __init__(self, entrance, energy, w):
        self.three = ThreefoldMerit(entrance, energy, w, threefold_weight=1., energy_weight=0.)
        uv = (entrance[:, 2:]-w @ entrance[:, 2:])/self.three.scale[0]
        powers = wave._powers(9)
        basis = wave._basis(uv, powers)
        design = np.column_stack([basis, (energy-w @ energy)[:, None]*basis[:, :len(wave._powers(3))]])
        root = np.sqrt(w[:, None])
        fit = np.linalg.pinv(root*design, rcond=1.e-11)[:len(powers)]*root.T
        disk, area = wave._disk()
        triangular = np.linalg.qr(wave._basis(disk, powers)*np.sqrt(area[:, None]), mode="r")
        self.projection = triangular @ fit
        self.low = len(wave._powers(4))

    def terms(self, xy, jac):
        targets = np.concatenate([xy[:, :, None], jac], axis=2)
        geom = (self.projection @ targets.reshape(len(xy), -1)).reshape(len(self.projection), -1, targets.shape[-1])
        third = self.three.three @ (targets[:, 0]+1j*targets[:, 1])
        return (geom[1:].reshape(-1, targets.shape[-1]), geom[self.low:].reshape(-1, targets.shape[-1]),
                np.vstack((third.real, third.imag)))


class Fit:
    def __init__(self, trace, factors, current):
        self.trace = trace
        self.weights = current/current.sum()
        self.current = current
        self.merit = GeometricResidual(trace.initial, trace.energy, self.weights)
        self.ids, self.basis, self.inverse = _sensitivity_basis(
            trace.initial, factors, self.weights, pupil_scale=self.merit.three.scale)
        self.scale = np.r_[list(SCALES.values()), np.full(7, 80.)]
        self.scale[OL] = .08
        self.index = np.arange(len(current))

    def anchor(self, amps):
        self.base = self.trace(amps, self.index)
        self.reference = self.base[self.ids]

    def predict(self, subset):
        return self.base+self.basis @ (self.inverse @ (subset-self.reference))

    def derivative(self, amps, *, symmetric_step=None):
        y, waist = self.trace(amps, self.ids, with_waist=True)
        base = self.predict(y)
        h = .00001
        if symmetric_step is None:
            sub = np.stack([(self.trace(amps+s, self.ids)-y)*UNITS/h for s in np.diag(self.scale*h)], axis=-1)
        else:
            h = float(symmetric_step)
            if not np.isfinite(h) or h <= 0.:
                raise ValueError("Supply a positive step for the centered sensitivity")
            sub = np.stack([(self.trace(amps+s, self.ids)-self.trace(amps-s, self.ids))*UNITS/(2*h)
                            for s in np.diag(self.scale*h)], axis=-1)
        jac = (self.basis @ (self.inverse @ sub.reshape(len(self.ids), -1))).reshape(len(base), 4, -1)
        jac -= np.einsum("i,ijk->jk", self.weights, jac)
        dz = np.zeros(len(amps))
        for i in range(OL+1, DRIVES):
            ez = np.eye(len(amps))[i]*self.scale[i]*.01
            dz[i] = (self.trace(amps+ez, self.ids, with_waist=True)[1]-waist)/.01
        return base, jac, waist, dz

    def measure(self, amps, end, *, pixels=448, pitch=.008, bins=7):
        tr = self.trace
        _, waist = tr(amps, self.ids, with_waist=True)
        data = dict(entrance=tr.initial, energy_eV=tr.energy, current_uA=self.current, end=end,
                    axial_field_T=tr.inner[-1, 0, 2])
        stats, image = wave.reconstruct(data, pixels=pixels, pitch_nm=pitch, energy_bins=bins)
        x, y = stats["centroid_xy_nm"]
        axis = (np.arange(pixels)-pixels//2)*pitch
        r = np.hypot(axis-x, axis[:, None]-y)
        xy = (end-self.weights @ end)[:, :2]*1.e9
        terms = self.merit.terms(xy, np.empty((len(end), 2, 0)))
        result = {k: stats[k] for k in ("d50_nm", "d95_nm", "alpha95_mrad", "third_harmonic_fraction",
                                        "phase_residual_rms_nm", "sample_pA", "warnings")}
        result.update(waist_proxy_mm=waist, geometry_nm=float(np.linalg.norm(terms[0])),
                      order5_plus_nm=float(np.linalg.norm(terms[1])), threefold_nm=float(np.linalg.norm(terms[2])))
        for cut in (.5, 1.):
            side = image[r > cut]
            result[f"outside_{cut}"] = float(side.sum()/image.sum())
            result[f"peak_{cut}"] = float(side.max()*1.e6/pitch**2)
        return result


    def step(self, amps, config, *, linearization=None):
        """Fit an image step in the local drive response and restore it by nonlinear transport."""
        state = (self.derivative(amps, symmetric_step=config.get("symmetric_step"))
                 if linearization is None else linearization)
        base, jac, waist, dz = state
        w = self.weights
        xy = (base-w @ base)[:, :2]*1.e9
        orders = self.merit.terms(xy, jac[:, :2])
        weighted = np.vstack([np.sqrt(a)*row for a, row in zip(config["orders"], orders)])
        if "polar_weights" in config:
            if __package__:
                from .outer_fit import polar_rows
            else:
                from outer_fit import polar_rows
            self.trace(amps, self.ids[:1])
            polar = polar_rows(self.trace.initial, self.trace.energy, w, self.trace.inner[-1, 0, 2],
                               base, jac, config)
            weighted = np.vstack((weighted, polar))
        flat = (jac[:, :2]*np.sqrt(w[:, None, None])).reshape(-1, len(amps))
        angle, da = _angle(base, jac, w)
        # Use the actual current-signed angular transfer. Only position
        # derivatives are interpolated in the wave trial model.
        reg = np.array([.003]*8+[.00012]+[.0018]*5+[.00072]+[.00012]*7)
        reg[DRIVES:] *= config["ring_reg"]
        reg[OL] *= config["ring_reg"]
        ridge = config["reg"]*np.diag(reg)
        az = config.get("waist_weight", .02)
        h = config.get("angle_weight", .5)
        focus = np.clip(waist, 1505., config["waist"])
        rows = np.vstack([weighted[:, 1:], ridge, np.sqrt(config["trust"])*flat,
                          az*dz, h*da])
        offset = np.r_[weighted[:, 0], np.zeros(len(amps)+len(flat)), az*(waist-focus),
                       h*(angle-config["alpha"])]
        objective = None
        if config.get("merit_weights"):
            self.trace(amps, self.ids[:1])
            objective = local_merit(self.trace.initial, self.trace.energy, w, self.trace.inner[-1, 0, 2],
                                    base, jac[:, :2], config)

        def minimize_step(m):
            # QR is stable even for nearly collinear series and ring responses.
            q, r = np.linalg.qr(np.vstack([m, 2.*flat]), mode="reduced")
            mapping = np.linalg.inv(r)
            normalized = m @ mapping
            gram, tangent = normalized.T @ normalized, normalized.T @ offset

            def loss(x):
                value = x @ (gram @ x+2.*tangent)
                grad = 2.*(gram @ x+tangent)
                if objective is not None:
                    penalty, g = objective(mapping @ x)
                    value += penalty
                    grad += g @ mapping
                return value, grad

            if objective is None:
                return mapping @ np.linalg.solve(gram, -tangent)
            fit = minimize(loss, np.zeros(len(amps)), jac=True, method="BFGS",
                           tol=1.e-6, options=dict(maxiter=40))
            if not np.isfinite(fit.fun) or fit.fun > loss(np.zeros(len(amps)))[0]+1.e-9:
                raise ValueError("No descent of the local adjoint objective")
            return mapping @ fit.x

        delta = minimize_step(rows)
        if amps[C3]+self.scale[C3]*delta[C3] < -4.98:
            limit = np.eye(len(amps))[C3]*5.
            ridge = np.vstack([ridge, limit])
            offset = np.r_[offset, 0.]
            delta = minimize_step(np.vstack([rows, limit]))
        delta *= config["fraction"]
        return self.correct(amps, delta, xy, jac, flat, angle, da, waist, dz, ridge)

    def correct(self, amps, delta, xy, jac, flat, angle, da, waist, dz, ridge):
        """Match the linearized spot and waist with physical drive changes, including OL trim."""
        w = self.weights
        target = xy+jac[:, :2] @ delta
        x = amps+self.scale*delta
        probe = self.ids[:24]
        basis = np.vstack([flat, da, .02*dz, 10.*ridge])
        shift = np.eye(len(x))[OL]*1.e-6
        for j in range(7):
            for _ in range(5):
                orig = self.trace(x, probe)[:, :2]
                col = self.trace(x+shift, probe)[:, :2]-orig
                col -= col.mean(axis=0)
                trim = 1.e-6*np.sum(col*(orig-1.e-9*target[probe]))/np.sum(col*col)
                x[OL] -= trim
                if abs(trim) < 1.e-10:
                    break
            subset, z = self.trace(x, self.ids, with_waist=True)
            states = self.predict(subset)
            diff = (states-w @ states)[:, :2]*1.e9-target
            error = np.r_[(np.sqrt(w[:, None])*diff).ravel(), _angle(states, jac, w)[0]-angle-da @ delta,
                          .02*(z-waist-dz @ delta), np.zeros(len(ridge))]
            if np.linalg.norm(error) < .00005 or j == 6:
                break
            x -= self.scale*np.linalg.lstsq(basis, error, rcond=1.e-12)[0]
        return x


def replay(profile, study, reference, checkpoint):
    """Recompose the selected physical field from the archived sequence."""
    if (checkpoint["schema"] != "large-angle-geometric-search-v1"
            or checkpoint["baseline_field_sha256"] != reference["field_sha256"]
            or checkpoint["drive_order"] != list(SCALES) or checkpoint["count"] != COUNT
            or checkpoint["seed"] != SEED or reference["foil_diameter_um"] != 2.85
            or reference["c1_diameter_um"] != 200. or not checkpoint["steps"]):
        raise ValueError("Use the original training population, reference field and drive order")
    trial_fields(profile, reference)
    vector = np.r_[[next(v for k, v in reference["current_A"].items() if k.partition("/")[0] == key)
                    for key in SCALES], np.zeros(7)]
    for entry in checkpoint["steps"]:
        if not np.array_equal(entry["previous"], vector):
            raise ValueError("Broken optimization sequence")
        vector = np.asarray(entry["accepted"], float)
        if vector.shape != (DRIVES+7,) or not np.isfinite(vector).all():
            raise ValueError("Provide each series current and seven ring increments")
    result = proposal(reference, study, vector)
    if result["field_sha256"] != checkpoint["selected_field_sha256"]:
        raise ValueError("The final physical field differs from the selected trial")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the proposal and optional training replay")
    parser.add_argument("--checkpoint", type=Path, default=DATA/"large_angle_geometric/checkpoint.json")
    parser.add_argument("--gun-cache", type=Path, help="Replay the training sample as well")
    parser.add_argument("--repeat-step", type=int, help="Repeat one recorded local search (one-based index)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    limit_worker()
    cfg = load_profile(args.checkpoint)
    if args.repeat_step is not None and (not args.gun_cache or not 1 <= args.repeat_step <= len(cfg["steps"])):
        parser.error("Use a recorded step number with --gun-cache")
    profile = load_profile(default_fem_profile())
    if args.gun_cache:
        trace, factors, current, plan, study = prepare(args.gun_cache)
    else:
        from temsim.fem.lens_scan_fields import load_bore_table
        plan = load_profile(BASE)
        study = WindowStudy(profile, load_bore_table(profile, "column"))
    records = {"proposal": replay(profile, study, plan, cfg)}
    if args.gun_cache:
        fit = Fit(trace, factors, current)
        audit = dict(training_count=COUNT, seed=SEED, arrivals=len(current), pixels=768,
                     pitch_nm=.004, bins=7, scope="Search diagnostics only. Use the pooled wave for validation.")
        for name, vector in (("before", trace.start), ("after", np.asarray(cfg["steps"][-1]["accepted"]))):
            fit.anchor(vector)
            audit[name] = fit.measure(vector, fit.base, pixels=768, pitch=.004)
        if args.repeat_step is not None:
            step = cfg["steps"][args.repeat_step-1]
            fit.anchor(np.asarray(step["anchor"]))
            candidate = fit.step(np.asarray(step["previous"]), step["config"])
            fit.anchor(candidate)
            audit["repeated_step"] = dict(index=args.repeat_step, vector=candidate.tolist(),
                                          metrics=fit.measure(candidate, fit.base, pixels=768, pitch=.004))
            records["trial"] = proposal(plan, study, candidate)
        records["training"] = audit
    args.output.mkdir(parents=True)
    for name, value in records.items():
        with (args.output/(name+".json")).open("x", encoding="utf8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("Selected geometric field", records["proposal"]["field_sha256"])


if __name__ == "__main__":
    main()
