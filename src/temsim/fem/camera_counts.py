"""Dose and integer landing records for an ideal, pixelated TEM camera."""

from __future__ import annotations

import math

import numpy as np
from scipy.constants import elementary_charge


_TERMINALS = ("unresolved", "blocked", "missed", "detected")
_SCHEMA = "temsim-fem-camera-counts-v1"
_INT_LIMIT = 2**63


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return int(value)


def _real(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("Expected a real scalar")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("Expected a finite scalar") from exc
    if not math.isfinite(value):
        raise ValueError("Expected a finite scalar")
    return value


def _dose(current_pa, exposure_ms):
    current, exposure = _real(current_pa), _real(exposure_ms)
    # pA times ms gives 10^-15 coulombs.
    mean = current * exposure * (1.e-15 / elementary_charge)
    if min(current, exposure) <= 0. or not 0. < mean < _INT_LIMIT:
        raise ValueError("Need a positive finite camera exposure and current within the count range")
    return mean


def _fractions(unresolved, blocked, missed, detected):
    p = np.array([_real(v) for v in (unresolved, blocked, missed, detected)])
    if p.min() < 0. or p.max() > 1. + 1.e-9:
        raise ValueError("Each camera outcome must be a probability")
    error = 1. - math.fsum(p)
    if abs(error) > 1.e-9:
        raise ValueError("Camera pixels and all three loss channels must partition unit incident flux")
    # Assign only floating-point roundoff to the largest component. A zero
    # probability channel must remain impossible even with a very large dose.
    p[p.argmax()] += error
    return p


def _partition(rng, population, p):
    """Divide an integer population, placing the largest bin last for the residual."""
    largest = int(p.argmax())
    p[largest], p[-1] = p[-1], p[largest]
    counts = rng.multinomial(population, p)
    counts[largest], counts[-1] = counts[-1], counts[largest]
    return counts


def count_camera(probability, *, current_pa, exposure_ms, seed, unresolved, blocked, missed):
    """Sample an incident dose and retain every detected electron by landing pixel.

    The input is absolute per-incident-electron probability integrated over
    each square camera pixel [y, x]. Resolve the three mutually exclusive
    losses before distributing the surviving integer count over the camera.
    Group equal landing IDs to keep memory proportional to camera area.
    """
    p = np.asarray(probability)
    if (p.ndim != 2 or not p.size or p.shape[0] != p.shape[1] or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or p.min() < 0. or p.max() > 1. + 1.e-9):
        raise ValueError("Need a square array of finite nonnegative camera pixel probabilities")
    mean = _dose(current_pa, exposure_ms)
    seed = _integer(seed)
    received = float(p.sum(dtype=np.float64))
    fractions = _fractions(unresolved, blocked, missed, received)
    rng = np.random.default_rng(seed)
    incident = int(rng.poisson(mean))
    outcomes = _partition(rng, incident, fractions.copy())
    hits = int(outcomes[-1])
    if hits:
        # The conditional distribution only assigns addresses to the electrons
        # already detected. It cannot turn a lost electron into a camera hit.
        weights = np.divide(p, received, dtype=np.float64, order="C").ravel()
        arrivals = _partition(rng, hits, weights)
        pixel_id = np.flatnonzero(arrivals)
        multiplicity = arrivals[pixel_id]
    else:
        pixel_id = multiplicity = np.empty(0, np.int64)
    events = dict(pixel_id=pixel_id, multiplicity=multiplicity, losses=outcomes[:3].copy())
    image = np.zeros(p.shape, np.int64)
    image.ravel()[pixel_id] = multiplicity
    stats = dict(schema=_SCHEMA, shape=list(p.shape), current_pa=float(current_pa),
                 exposure_ms=float(exposure_ms), seed=seed,
                 probability=dict(incident=1., **dict(zip(_TERMINALS, fractions.tolist()))),
                 expected=dict(incident=mean, **dict(zip(_TERMINALS, (mean * fractions).tolist()))),
                 counts=dict(incident=incident, **dict(zip(_TERMINALS, outcomes.tolist()))),
                 encoding="Row-major pixel_id = y * width + x, one multiplicity per occupied pixel. "
                          "Losses in order of unresolved, blocked, missed.")
    return image, events, stats


def _integers(values):
    values = np.asarray(values)
    if values.dtype.kind not in "iu" or (values.size and values.min() < 0):
        raise ValueError("Camera records require nonnegative integers")
    return values


def audit_camera(image, events, stats):
    """Recount every landing and loss independently of the displayed image."""
    try:
        image = _integers(image)
        ids = _integers(events["pixel_id"])
        runs = _integers(events["multiplicity"])
        losses = _integers(events["losses"])
        mean = _dose(stats["current_pa"], stats["exposure_ms"])
        _integer(stats["seed"])
        probs = stats["probability"]
        p = _fractions(*(probs[k] for k in _TERMINALS))
        if (stats["schema"] != _SCHEMA or image.ndim != 2 or not image.size
                or image.shape[0] != image.shape[1]
                or image.shape != tuple(_integer(n) for n in stats["shape"])
                or ids.ndim != 1 or runs.shape != ids.shape or losses.shape != (3,)
                or (ids.size and (ids[-1] >= image.size or (ids[1:] <= ids[:-1]).any()))
                or (runs == 0).any() or runs.sum(dtype=np.float64) >= _INT_LIMIT):
            raise ValueError("Invalid camera dimensions or compressed landing records")
        # Every recorded ID is distinct. Matching both its count and the total
        # number of occupied pixels also verifies every unrecorded pixel is zero.
        if np.count_nonzero(image) != ids.size or not np.array_equal(image.ravel()[ids], runs):
            raise ValueError("Camera counts disagree with the landing records")
        detected = int(runs.sum(dtype=np.int64))
        terminal = [*losses.tolist(), detected]
        incident = sum(terminal)
        counts = dict(incident=incident, **dict(zip(_TERMINALS, terminal)))
        reported = {k: _integer(stats["counts"][k]) for k in counts}
        if (incident >= _INT_LIMIT or counts != reported or _real(probs["incident"]) != 1.
                or any(f == 0 and n for f, n in zip(p, terminal))):
            raise ValueError("Camera electron counts do not balance")
        for key, fraction in zip(counts, (1., *p)):
            if not math.isclose(_real(stats["expected"][key]), mean * fraction, rel_tol=1.e-12):
                raise ValueError("Camera dose and expected counts disagree")
    except (TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed camera event records") from exc
    return dict(status="PASS", pixels=image.size, occupied_pixels=ids.size, counts=counts)
