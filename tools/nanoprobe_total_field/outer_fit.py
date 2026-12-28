"""Direct C83 and C90 correction for the fixed-aperture Large Angle preset.

Use the scalar-gradient convention of geometric_wave with the same
projection through ray degree nine. The pupil and the fitted displacement
both move when a drive changes. Energy is a nuisance variable in this fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from temsim.fem import large_angle_wave as wave
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.window_study import WindowStudy
from temsim.fem.lens_scan_fields import load_bore_table

if __package__:
    from . import geometric_fit as geo
    from .outer_boundary import edge_rows
else:
    import geometric_fit as geo
    from outer_boundary import edge_rows

BASE = geo.DATA / "large_angle_geometric/proposal.json"
DATA = geo.DATA / "large_angle_outer"


def maps(entrance, energy, w, bz, end, jac):
    """Return 9th-degree polynomial coefficients, with drive tangents in the last axis."""
    uv = entrance[:, 2:]-w @ entrance[:, 2:]
    uv /= np.linalg.norm(uv, axis=1).max()
    mean = w @ energy
    slope = end[:, 2:]
    denom = np.sqrt(1.+(slope*slope).sum(axis=1, keepdims=True))
    direction = slope/denom
    ds = jac[:, 2:]*.001
    df = (ds-direction[:, :, None]*(ds*direction[:, :, None]).sum(axis=1, keepdims=True))/denom[:, :, None]
    alpha = np.concatenate([direction[:, :, None], df], axis=2)
    # Constant translation and reference ray drop out in the scalar projection.
    xy = np.concatenate([((end[:, :2]-w @ end[:, :2])*1.e9)[:, :, None], jac[:, :2]], axis=2)
    shift = -.5e-18*wave.e/wave.h*bz*wave.wavelength_nm(mean)
    alpha[:, 0] -= shift*xy[:, 1]
    alpha[:, 1] += shift*xy[:, 0]
    states = np.concatenate([alpha, xy], axis=1)
    result = wave._fit_map(uv, states.reshape(len(w), -1), energy-mean, w, 9, 3)[0]
    result = result.reshape(10, 10, 4, -1)
    return result[:, :, :2], result[:, :, 2:]


def _design(z):
    """Cartesian gradient of W for real and imaginary polar coefficients."""
    powers = [np.ones_like(z)]
    for _ in range(10):
        powers.append(powers[-1]*z)
    conjugate = [p.conj() for p in powers]
    columns = []
    terms = {}
    for n in range(10):
        for m in range((n+1) % 2, n+2, 2):
            a = (n+1+m)//2
            b = n+1-a
            left = (a/(n+1))*powers[b]*conjugate[a-1]
            right = (b/(n+1))*powers[a]*conjugate[b-1] if b else 0.
            terms[n, m] = len(columns)
            columns.append(left+right)
            if m:
                columns.append(1j*(left-right))
    return np.column_stack(columns), terms


def projection(qmap, xy):
    """Differentiate the full least-squares solution with a moving design matrix.

    All output terms have displacement units (nm) at 0.035 direction cosine.
    The two small symmetric differences differentiate only polynomial basis
    functions in normalized canonical x and y, independent of drive scaling.
    """
    r2, weight = np.polynomial.legendre.leggauss(44)
    angle = 2*np.pi*np.arange(192)/192.
    z = (np.sqrt((r2[:, None]+1.)*.5)*np.exp(1j*angle)).ravel()
    u = np.column_stack((z.real, z.imag))
    root = np.repeat(np.sqrt(weight/384.), 192)
    powers = wave._powers(9)
    basis = wave._basis(u, powers)
    def eval_map(data):
        c = data[tuple(np.asarray(powers).T)]
        return basis @ (c[:, 0]+1j*c[:, 1])
    alpha = (eval_map(qmap)-(qmap[0, 0, 0]+1j*qmap[0, 0, 1]))/.035
    observed = eval_map(xy)*root[:, None]
    position = alpha[:, 0]
    design, terms = _design(position)
    def stack(matrix):
        return np.vstack([matrix.real, matrix.imag])
    matrix = stack(design*root[:, None])
    q, r = np.linalg.qr(matrix, mode="reduced")
    if np.linalg.cond(r) > 1.e8:
        raise ValueError("Ill-conditioned scalar-gradient projection")
    inverse = np.linalg.inv(r)
    out = inverse @ (q.T @ stack(observed))
    # dC = A+ (dy - dA C) + (A.T A)^-1 dA.T (y - A C)
    residual = observed[:, 0]-root*(design @ out[:, 0])
    for direction, change in ((1., alpha[:, 1:].real), (1j, alpha[:, 1:].imag)):
        h = 2.e-6
        diff = (_design(position+h*direction)[0]-_design(position-h*direction)[0])/(2.*h)
        diff *= root[:, None]
        out[:, 1:] -= inverse @ (q.T @ stack((diff @ out[:, 0])[:, None]*change))
        cross = (diff.conj()*residual[:, None]).real.T @ change
        out[:, 1:] += inverse @ (inverse.T @ cross)
    return out, terms


def polar_rows(entrance, energy, w, bz, end, jac, config):
    """Target both orientations of C83 and signed C90 while preserving the pupil."""
    pupil, xy = maps(entrance, energy, w, bz, end, jac)
    values, index = projection(pupil, xy)
    rows = []
    for name, weight in config["polar_weights"].items():
        n, m = map(int, name[1:])
        start = index[n, m]
        part = values[start:start+(2 if m else 1)].copy()
        part[:, 0] -= np.asarray(config.get("targets_nm", {}).get(name, 0.))
        rows.append(part*np.sqrt(weight))
    if config.get("edge_weight"):
        rows.append(edge_rows(pupil, config["edge_weight"]))
    return np.vstack(rows)


def initial_vector():
    return np.asarray(load_profile(geo.DATA/"large_angle_geometric/checkpoint.json")["steps"][-1]["accepted"])


def proposal(profile, study, vector):
    """Apply the absolute series drives and seven offsets from the coil baseline."""
    reference = load_profile(BASE)
    base = load_profile(geo.BASE)
    reference_check = geo.proposal(base, study, initial_vector())
    if (reference_check["field_sha256"] != reference["field_sha256"]
            or reference["foil_diameter_um"] != 2.85 or reference["c1_diameter_um"] != 200.):
        raise ValueError("Reference excitation or aperture has changed")
    trial_fields(profile, reference)
    plan = geo.proposal(base, study, vector)
    if any(plan["lenses_A"][k] != reference["lenses_A"][k] for k in ("C1", "C2")):
        raise ValueError("Condenser drive changed")
    meta = dict(plan["geometric_correction"], schema="large-angle-outer-v1",
                baseline_field_sha256=reference["field_sha256"],
                method="Minimize both C83 components and signed C90 in the ninth-degree projection, "
                       "the threefold residual, the integrated halo and outer peaks at fixed transmission. "
                       "No chromatic penalty, filtering or energy selection.")
    return dict(plan, geometric_correction=meta, outer_correction=meta, cc_correction=meta)


def replay(profile, study, checkpoint):
    ref = load_profile(BASE)
    if (checkpoint["schema"] != "large-angle-outer-search-v1" or not checkpoint["steps"]
            or checkpoint["drive_order"] != list(geo.SCALES)
            or (checkpoint["count"], checkpoint["seed"]) != (geo.COUNT, geo.SEED)
            or checkpoint["baseline_field_sha256"] != ref["field_sha256"]):
        raise ValueError("Use the correct geometric baseline, drive order and training sample")
    vector = initial_vector()
    for row in checkpoint["steps"]:
        if not np.array_equal(vector, row["previous"]):
            raise ValueError("Discontinuous optimization record")
        vector = np.asarray(row["accepted"], float)
        if vector.shape != (geo.DRIVES+7,) or not np.isfinite(vector).all():
            raise ValueError("Incomplete drive vector")
    plan = proposal(profile, study, vector)
    if plan["field_sha256"] != checkpoint["selected_field_sha256"]:
        raise ValueError("Replayed field differs from selected trial")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DATA/"checkpoint.json")
    parser.add_argument("--gun-cache", type=Path, help="Also retrace the training beam and repeat the final step")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh directory")
    limit_worker()
    profile = load_profile(default_fem_profile())
    checkpoint = load_profile(args.checkpoint)
    if args.gun_cache:
        trace, factors, current, _, study = geo.prepare(args.gun_cache)
    else:
        study = WindowStudy(profile, load_bore_table(profile, "column"))
    records = {"proposal": replay(profile, study, checkpoint)}
    if args.gun_cache:
        fit = geo.Fit(trace, factors, current)
        last = checkpoint["steps"][-1]
        train = dict(count=geo.COUNT, seed=geo.SEED, arrivals=len(current), pixels=768, pitch_nm=.004, bins=7)
        for key, v in (("before", initial_vector()), ("after", np.asarray(last["accepted"]))):
            fit.anchor(v)
            train[key] = fit.measure(v, fit.base, pixels=768, pitch=.004)
        fit.anchor(np.asarray(last["anchor"]))
        v = fit.step(np.asarray(last["previous"]), last["config"])
        fit.anchor(v)
        train["repeated_step"] = dict(vector=v.tolist(), metrics=fit.measure(v, fit.base, pixels=768, pitch=.004))
        records["training"] = train
    args.output.mkdir(parents=True)
    for key, record in records.items():
        (args.output/(key+".json")).write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Selected outer correction", records["proposal"]["field_sha256"])


if __name__ == "__main__":
    main()
