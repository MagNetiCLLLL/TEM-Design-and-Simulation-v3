"""Signed single-term perturbations measured on current-weighted specimen landings."""
from dataclasses import dataclass, replace

import numpy as np

from temsim.optics.aberration_basis import WAVE_TERMS
from temsim.physics.beam_statistics import _weighted_quantile


# (geometric order, azimuthal harmonic); use polar codes for less common terms.
TERMS = {term.name: (term.geometric_order, term.harmonic) for term in WAVE_TERMS}
TERMS.update(B4=(4, 1), D4=(4, 3), A4=(4, 5), C52=(5, 2), C54=(5, 4))
TERMS = dict(sorted(TERMS.items(), key=lambda item: item[1]))


@dataclass
class ProbeFrame:
    z_mm: np.ndarray
    paths_mm: np.ndarray  # display subset, (ray, z, xy)
    ids: np.ndarray
    current_na: np.ndarray
    xy_nm: np.ndarray
    slopes: np.ndarray

    def validate(self):
        n = len(self.ids)
        if (self.ids.ndim != 1 or self.ids.dtype.kind not in "iu" or np.any(self.ids < 0)
                or len(np.unique(self.ids)) != n or n < 3
                or self.xy_nm.shape != (n, 2) or self.slopes.shape != (n, 2)
                or self.current_na.shape != (n,) or np.any(self.current_na <= 0)
                or not all(np.isfinite(a).all() for a in (self.xy_nm, self.slopes, self.current_na))
                or self.z_mm.ndim != 1 or self.z_mm.size < 2
                or not np.isfinite(self.z_mm).all() or np.any(np.diff(self.z_mm) <= 0)
                or self.paths_mm.ndim != 3 or self.paths_mm.shape[1:] != (len(self.z_mm), 2)):
            raise ValueError("Incomplete specimen landings, current, identity or column coordinates")
        return self

    def residual(self):
        weights = self.current_na / self.current_na.sum()
        return ((self.xy_nm - weights @ self.xy_nm) * np.sqrt(weights[:, None])).ravel()

    def metrics(self):
        r = np.linalg.norm(self.xy_nm - np.average(self.xy_nm, axis=0, weights=self.current_na), axis=1)
        return dict(rms_nm=float(np.linalg.norm(self.residual())),
                    d95_nm=2 * _weighted_quantile(r, self.current_na, .95),
                    current_nA=float(self.current_na.sum()),
                    centroid_core_50nm_nA=float(self.current_na[r <= 50].sum()),
                    axis_core_50nm_nA=float(self.current_na[np.linalg.norm(self.xy_nm, axis=1) <= 50].sum()),
                    arrivals=len(r), specimen_z_mm=float(self.z_mm[-1]))


def pupil_gradient(slopes, term):
    """Ray intercept change (nm/mm of coefficient), -grad W in laboratory XY."""
    order, m = TERMS[term]
    p, k = order + 1, (order + 1 - m) // 2
    x, y = slopes.T
    q, r2 = x + 1j*y, x*x + y*y
    radial = k*r2**(k-1) if k else np.zeros_like(x)
    angular = m*q**(m-1) if m else np.zeros_like(q)
    g = -1e6 * np.stack((2*x*radial*q**m + r2**k*angular,
                          2*y*radial*q**m + 1j*r2**k*angular), axis=1) / p
    return (g.real, g.imag) if m else (g.real,)


class PupilTrials:
    """Geometrical pupil response at a fixed surface; upstream paths stay measured."""
    linear = True

    def __init__(self, frame, target, step_nm, previous=None):
        self.frame = frame.validate()
        if not np.isfinite(step_nm) or step_nm <= 0:
            raise ValueError("Pupil perturbation must be positive")
        previous = previous or {}
        shifted = frame.xy_nm.copy()
        self.steps, columns = [], []
        for name in TERMS:
            labels = component_labels(name)
            if any(label in previous for label in labels):
                for label, g in zip(labels, pupil_gradient(frame.slopes, name)):
                    shifted += previous.get(label, 0.) * g
        self.frame = replace(frame, xy_nm=shifted)
        for g in pupil_gradient(frame.slopes, target):
            rms = np.linalg.norm(replace(frame, xy_nm=g).residual())
            if not np.isfinite(rms) or rms <= 0:
                raise ValueError(f"The illuminated pupil cannot resolve {target}")
            self.steps.append(step_nm / rms)
            columns.append(g * self.steps[-1])
        self.labels = component_labels(target)
        self.columns = np.stack(columns, axis=-1)
        self.base = np.array([previous.get(label, 0.) for label in self.labels])
        self.steps = np.asarray(self.steps)

    def observe(self, offsets):
        return replace(self.frame, xy_nm=self.frame.xy_nm + self.columns @ offsets)


def component_labels(name):
    return [name + suffix + " (mm)" for suffix in ((" X", " Y") if TERMS[name][1] else ("",))]


def _target_fit(frame, term):
    """Fit the requested term while letting other coefficients through this order float."""
    order = TERMS[term][0]

    def columns(name):
        return [replace(frame, xy_nm=g).residual() for g in pupil_gradient(frame.slopes, name)]

    target = np.column_stack(columns(term))
    scale = np.linalg.norm(target, axis=0)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0):
        raise ValueError(f"The illuminated pupil cannot resolve {term}")
    normalized = target / scale
    nuisance = [col for name, (degree, _) in TERMS.items() if degree <= order and name != term
                for col in columns(name)]
    if nuisance:
        other = np.column_stack(nuisance)
        norms = np.linalg.norm(other, axis=0)
        other = other[:, norms > 0] / norms[norms > 0]
        if other.shape[1]:
            normalized -= other @ np.linalg.lstsq(other, normalized, rcond=1e-8)[0]
    u, singular, vt = np.linalg.svd(normalized, full_matrices=False)
    if len(singular) != len(scale) or singular[-1] <= 1e-8:
        raise ValueError(f"The measured angular distribution cannot identify {term} separately")
    fit = (vt.T / singular / scale[:, None]) @ u.T
    return fit, np.linalg.qr(target, mode="r")


def correct_selected_term(trials, target, *, tolerance=.001, notify=lambda *args: None,
                          cancelled=lambda: False):
    """Change only the requested controls, measuring each trial on all its real arrivals."""
    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("The iteration tolerance must be a positive fraction below one")
    offsets = np.zeros(len(trials.base))

    def observe(values):
        if cancelled():
            raise InterruptedError("Probe correction cancelled")
        return trials.observe(values).validate()

    baseline = observe(offsets)
    check_crossovers = getattr(trials, "relative_crossovers", None)
    initial_crossovers = final_crossovers = check_crossovers() if check_crossovers else None
    operator, reference_scale = _target_fit(baseline, target)

    def measure(frame):
        if frame.z_mm[-1] != baseline.z_mm[-1]:
            raise ValueError("Compare measurements at the same specimen plane")
        # A physical current perturbation can change the transmitted population or
        # pupil. Fit its full measured frame; sharing is exact for fixed pupil trials.
        fit = operator if trials.linear else _target_fit(frame, target)[0]
        return fit @ frame.residual()

    def magnitude(coeff):
        return float(np.linalg.norm(reference_scale @ coeff))

    def readout(coeff):
        harmonic = TERMS[target][1]
        amp = float(np.linalg.norm(coeff))
        return dict(cartesian_mm=coeff.tolist(), amplitude_mm=amp,
                    azimuth_deg=float(np.degrees(np.arctan2(coeff[1], coeff[0])) / harmonic)
                    if harmonic and magnitude(coeff) > threshold else None)

    current = baseline
    first = coeff = operator @ baseline.residual()
    threshold = max(tolerance * magnitude(first),
                    64 * np.finfo(float).eps * max(1., np.linalg.norm(baseline.residual())))
    history = [dict(stage="Baseline", **baseline.metrics())]
    notify("Baseline", baseline)
    status = "Iteration budget reached"
    for iteration in range(2 if trials.linear else 12):
        response, signed = [], []
        for axis, label in enumerate(trials.labels):
            delta = np.zeros_like(offsets)
            delta[axis] = 1.
            minus, plus = observe(offsets - delta), observe(offsets + delta)
            response.append((measure(plus) - measure(minus)) / 2)
            signed.append(dict(control=label, minus=minus.metrics(), plus=plus.metrics()))
            if iteration == 0:
                notify("Target − " + label, minus)
                notify("Target + " + label, plus)
        history.append(dict(stage="Signed " + target, samples=signed, measured=readout(coeff)))
        if magnitude(coeff) <= threshold:
            status = "Selected response converged"
            break
        matrix = reference_scale @ np.column_stack(response)
        size = np.linalg.norm(matrix, axis=0)
        if np.any(size == 0) or not np.isfinite(size).all():
            raise ValueError("A selected control has no measurable signed response")
        direction, _, rank, _ = np.linalg.lstsq(matrix / size, -(reference_scale @ coeff), rcond=1e-8)
        if rank != len(size):
            raise ValueError("The measured response cannot separate the selected controls")
        change = direction / size
        if not trials.linear:
            change /= max(1., np.max(abs(change)) / (128 * 4 ** iteration))
        rejected_crossovers = False
        for fraction in (1., .5, .25, .125):
            proposal = offsets + fraction * change
            if not trials.linear:
                values = trials.base + trials.steps * proposal
                if any(not s.minimum <= v - step <= v + step <= s.maximum
                       for s, v, step in zip(trials.specs, values, trials.steps)):
                    continue
            candidate = observe(proposal)
            revised = measure(candidate)
            if magnitude(revised) < magnitude(coeff):
                if check_crossovers:
                    positions = check_crossovers()
                    if positions["status"] == "FAIL":
                        rejected_crossovers = True
                        history.append(dict(stage="Crossover positions outside reference intervals",
                                            controls=(trials.base + proposal * trials.steps).tolist(),
                                            crossovers=positions))
                        continue
                    final_crossovers = positions
                offsets, current, coeff = proposal, candidate, revised
                history.append(dict(stage="Adjust " + target, measured=readout(coeff), **current.metrics()))
                notify("Adjust " + target, current)
                break
        else:
            status = ("No improving step retained the required relative crossover positions"
                      if rejected_crossovers else "No further improvement in the measured direction")
            break
    if magnitude(coeff) <= threshold:
        status = "Selected response converged"
    notify("Final " + target, current)
    return current, dict(target=target, before=baseline.metrics(), after=current.metrics(), stages=history,
                         initial_target=readout(first), final_target=readout(coeff), status=status,
                         relative_crossovers=dict(before=initial_crossovers, after=final_crossovers)
                         if check_crossovers else dict(status="UNASSESSED", message="Fixed traced column paths."),
                         controls=dict(zip(trials.labels, (trials.base + offsets * trials.steps).tolist())))


