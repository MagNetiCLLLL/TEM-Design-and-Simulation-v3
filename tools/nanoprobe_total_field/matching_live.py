"""Current-weighted alignment diagnostics for the live, newly emitted population."""
import numpy as np
import psutil

from temsim.fem.live_trace import _check_run, _station_slice
from temsim.fem.optical_controls import read_controls


class LiveDifferential:
    """Observe a small sample of the current integrator in memory. No retrace."""

    controls = ("c1", "c3", "adl", "tl22", "tl21", "tl12", "mini", "ol",
                "qpolx", "qpoly", "hp1", "hp2", "hpolx", "hpoly", "hpcx", "hpcy")

    def __init__(self, point):
        self.point = point
        self.response = None
        self.report = dict(status="unavailable", reason="Insufficient stage memory or population")

    def allocate(self, size, steps):
        vm = psutil.virtual_memory()
        budget = max(0, min(1200*1024**2, int((vm.available-.25*vm.total)/4)))
        count = min(size, 1024, budget//(steps*16*8))
        if count < 32:
            return None, None
        # Uniform selection among current gun survivors, independent of their
        # ordering by angular band. Keep the original weight of each ray.
        slots = np.full(size, -1, np.int64)
        ids = np.sort(np.random.default_rng(27108).choice(size, count, replace=False))
        slots[ids] = np.arange(count)
        return slots, np.empty((count, steps, 4, 4))

    def evaluate(self, slots, stages, loss, end, initial, energy, z, table, field, scales, ep, r2, factor):
        rows = np.flatnonzero((slots >= 0) & (loss == -1))
        if len(rows) < 32:
            return
        print(f"Fresh FEM | Measuring coil derivatives on {len(rows)} live specimen arrivals", flush=True)
        try:
            from tangent_fields import winding_derivatives
            from tangent_map import landing_jacobian
            nodes = np.empty(2*len(z)-1)
            nodes[::2], nodes[1::2] = z, .5*(z[1:]+z[:-1])
            responses = winding_derivatives(self.point, table, nodes, self.controls)
            s = np.sum(initial[rows, :2]**2, axis=1)
            j = np.searchsorted(r2, s, side="right") - 1
            phi0 = ep[0, j, 0] + (s-r2[j])*ep[0, j, 1]
            jac = landing_jacobian(stages[slots[rows]], z, energy[rows], phi0, field,
                                   scales, ep, r2, factor, responses)
            self.report = _normal_equations(self.controls, read_controls(self.point["current_A"]),
                                            end[rows], self.weights[rows], jac)
            from probe_symmetry_live import fit_response
            self.response = fit_response(end[rows], self.weights[rows], jac)
        except (ArithmeticError, KeyError, ValueError, RuntimeError, TypeError, ImportError) as exc:
            # Diagnostics must never substitute a fitted landing for a real one.
            self.report = dict(status="unavailable", reason=f"{type(exc).__name__}: {exc}")


def _normal_equations(controls, values, end, weights, jac):
    """Linearized changes around the measured point. No controls are applied."""
    if jac.shape != (len(end), 4, len(controls)) or not np.all(np.isfinite(jac)):
        raise ValueError("Invalid winding derivatives")
    w = weights/np.sum(weights)
    root = np.sqrt(w)[:, None]
    current = np.array([values[name] for name in controls])
    x = end[:, :2]*1.e9
    t = end[:, 2:4]
    a = jac[:, :2]*1.e9
    b = jac[:, 2:4]*1.e3
    # Minimize centroid-relative displacement. Limit the change of each
    # ray's semi-angle, leaving azimuthal rotation free.
    x -= w @ x
    a -= np.einsum("i,ijk->jk", w, a)
    radius = np.maximum(1.e-12, np.linalg.norm(t, axis=1))
    angle = np.einsum("ij,ijk->ik", t, b)/(radius*(1.+radius**2))[:, None]
    y = (x*root).ravel()
    design = (a*root[:, :, None]).reshape(len(y), -1)
    angles = angle*root
    # Step scales are regularization parameters (A), not hardware limits.
    scale = np.array([.1, .01, .1, .1, .1, .1, .1, .002, .002, .002, 1., 1., 10., 10., 10., 10.])
    trials = {}
    for key, selected in (("corrector", range(7, len(controls))), ("coupled", range(len(controls)))):
        use = list(selected)
        matrix = np.vstack((design[:, use], 8*angles[:, use]))*scale[use]
        rhs = np.r_[-y, np.zeros(len(end))]
        for reg in (1., .03):
            solution = np.linalg.lstsq(np.vstack((matrix, reg*np.eye(len(use)))),
                                       np.r_[rhs, np.zeros(len(use))], rcond=None)[0]
            step = np.zeros_like(current)
            step[use] = solution*scale[use]
            trials[f"{key}_{reg:g}"] = dict(
                delta_A=step.tolist(), linear_rms_nm=float(np.linalg.norm(y+design@step)),
                angular_change_rms_mrad=float(np.linalg.norm(angles@step)))
    return dict(status="complete", count=len(end), effective_rays=float(1./(w@w)),
                rms_nm=float(np.linalg.norm(y)), controls=list(controls), current_A=current.tolist(),
                rms_response_nm_per_A=np.linalg.norm(design, axis=0).tolist(),
                angular_response_mrad_per_A=np.linalg.norm(angles, axis=0).tolist(),
                position_normal= (design.T@design).tolist(), position_gradient=(design.T@y).tolist(),
                angle_normal=(angles.T@angles).tolist(), proposals=trials,
                scope="Local derivatives on transmitted rays only. Excludes stop membership changes.")


def _q95(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, .95*cumulative[-1])]])


def _fit(plane, weights):
    # In the specimen's laboratory frame, condition position on the local
    # mechanical slopes. The fitted coefficients are descriptive, not calibrated
    # optical aberration constants. Use a fixed 30 mrad slope scale across runs.
    x, y, tx, ty, energy = plane.T
    position = (x + 1j*y) * 1.e9
    slope = (tx + 1j*ty) / .03
    conj = slope.conj()
    w = weights / weights.sum()
    root = np.sqrt(w)
    mean = np.dot(w, energy)
    groups = [
        ("isotropic", [("centre", np.ones_like(x)), ("linear", slope)]),
        ("linear", [("conjugate", conj)]),
        ("quadratic", [("d2", slope**2), ("dc", slope*conj), ("c2", conj**2)]),
        ("cubic", [("d3", slope**3), ("d2c", slope**2*conj),
                   ("dc2", slope*conj**2), ("c3", conj**3)]),
        ("energy", [("delta_e", energy-mean), ("d_delta_e", slope*(energy-mean)),
                    ("c_delta_e", conj*(energy-mean))]),
    ]
    residuals, columns = {}, []
    for label, terms in groups:
        columns.extend(terms)
        matrix = np.column_stack([col for _, col in columns])
        coef, _, rank, _ = np.linalg.lstsq(root[:, None]*matrix, root*position, rcond=None)
        residual = np.abs(position-matrix@coef)
        residuals[label] = dict(rms_nm=float(np.sqrt(np.dot(w, residual**2))),
                                diameter95_nm=2*_q95(residual, w), rank=int(rank))
    # Separate angle-dependent structure from the association with energy.
    # This is a regression on the recorded endpoints, not a beam with the
    # energy spread removed. Keep both regressions on identical launch IDs.
    extra = {}
    if len(w) >= 100 and 1./(w@w) >= 64:
        high = list(matrix[:, :-3].T)
        for degree in (4, 5, 6):
            terms = [slope**j * conj**(degree-j) for j in range(degree+1)]
            high.extend(terms)
            design = np.column_stack(high)
            for chromatic in (False, True):
                block = np.column_stack((design, matrix[:, -3:])) if chromatic else design
                solution, _, rank, _ = np.linalg.lstsq(root[:, None]*block, root*position, rcond=None)
                err = np.abs(position-block@solution)
                extra[f"degree_{degree}" + ("_with_energy" if chromatic else "")] = dict(
                    rms_nm=float(np.sqrt(np.dot(w, err**2))),
                    diameter95_nm=2*_q95(err, w), rank=int(rank))
    return dict(slope_scale=.03, mean_energy_eV=float(mean), residuals=residuals,
                higher_order_residuals=extra,
                coefficients_nm={name: [float(c.real), float(c.imag)]
                                 for (name, _), c in zip(columns, coef, strict=True)})


def matching_report(directory, case, result, differential):
    """Hold specimen IDs fixed when measuring the incident beam along the column."""
    with np.load(directory / f"{case}-trace.npz", allow_pickle=False) as trace:
        _check_run(result, trace)
        rows = np.flatnonzero(trace["loss"] == -1)
        ids = trace["ids"][rows]
        w = trace["weights"][ids]*1e6
        if (len(ids) != result["sample"] or not np.all(w > 0.) or
                not np.isclose(w.sum(), result["sample_nA"]*1.e3, rtol=1.e-10, atol=0.)):
            raise ValueError("Inconsistent matching cohort")
        if not len(ids):
            return dict(status="no_arrivals")
        z = trace["plane_z"]
        names = trace["plane_names"]
        use = [i for i, name in enumerate(names) if not str(name).startswith(("C1_C2_+", "C1_C2_-"))]
        states = _station_slice(trace, "plane_states", rows, use, 5)
    if names[use[-1]] != "specimen" or not np.isfinite(states).all():
        raise ValueError("Incomplete optical station records")
    stations = []
    for j, index in enumerate(use):
        a = states[:, j]
        r = np.hypot(a[:, 0], a[:, 1])
        t = np.hypot(a[:, 2], a[:, 3])
        t2 = np.average(t*t, weights=w)
        focus = -np.average(a[:, 0]*a[:, 2]+a[:, 1]*a[:, 3], weights=w)/t2 if t2 else None
        stations.append(dict(key=str(names[index]), z_mm=float(z[index]*1e3),
                             r95_um=_q95(r, w)*1.e6, angle95_mrad=np.arctan(_q95(t, w))*1.e3,
                             rms_um=float(np.sqrt(np.average(r**2, weights=w))*1.e6),
                             tangent_focus_mm=None if focus is None else float(focus*1.e3)))
    from probe_symmetry_live import symmetry
    return dict(status="complete", count=len(ids), current_pA=float(w.sum()), planes=stations,
                symmetry=symmetry(states[:, -1], w, differential),
                fit=_fit(states[:, -1], w) if len(ids) >= 32 else None)
