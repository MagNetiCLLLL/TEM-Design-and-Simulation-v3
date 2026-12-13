"""One reproducible population for Hard-Edge calibration, rebuild and replay.

The paired archive supplies the radial and energy distribution. Angular
quadrature resamples its two azimuths and preserves the *original* pair IDs.
Every scrambled net integrates the entire emission before pooling.
"""
from __future__ import annotations

import numpy as np

from temsim.fem.profiles import FEM_ILLUMINATION_LABELS, fem_illumination_mode
from temsim.physics.fem_source_sampling import BAND_EDGES, MICROPROBE_BAND_EDGES, angular_quadrature


def default_seed(mode):
    """Use the held-out populations of the four-condition calibration."""
    if not isinstance(mode, str) or mode not in FEM_ILLUMINATION_LABELS:
        raise ValueError("Unknown FEM probe family for source sampling")
    return 2401 if mode == "micro_probe" else 1219


def angular_budgets(count):
    """Decompose an exact launch count into complete scrambled Sobol nets."""
    if type(count) is not int or count < 16 or count % 16:
        raise ValueError("Angular ray count must be a positive multiple of 16")
    return [1 << bit for bit in reversed(range(count.bit_length())) if count & (1 << bit)]


def population_plan(mode, count=100000, *, method="angular_quadrature", seed=None):
    """Return JSON-ready metadata. No illumination limit is inferred from a band."""
    family_seed = default_seed(mode)
    if method == "paired_tip_archive":
        if type(count) is not int or count <= 0 or count % 2 or seed is not None:
            raise ValueError("Paired archive sampling needs the full even population and no seed")
        return dict(method=method, runs=[dict(emitted=count)])
    if method != "angular_quadrature":
        raise ValueError("Unknown FEM sampling method")
    seed = family_seed if seed is None else seed
    if type(seed) is not int or not 0 <= seed <= 2_147_483_647:
        raise ValueError("Use an integer angular seed from 0 to 2147483647")
    edges = MICROPROBE_BAND_EDGES if mode == "micro_probe" else BAND_EDGES
    return dict(method=method, band_edges_mc=list(edges),
                runs=[dict(emitted=n, seed=seed+i) for i, n in enumerate(angular_budgets(count))])


def validate_population(mode, count, population):
    """Reject changed strata, scramble ordering or counts, including JSON booleans."""
    if not isinstance(population, dict):
        raise ValueError("Expected a FEM population record")
    runs = population.get("runs")
    if (not isinstance(runs, list) or not runs or
            any(not isinstance(run, dict) or type(run.get("emitted")) is not int or
                ("seed" in run and type(run["seed"]) is not int) for run in runs)):
        raise ValueError("Invalid FEM population runs")
    expected = population_plan(mode, count, method=population.get("method"), seed=runs[0].get("seed"))
    if population != expected:
        raise ValueError("Population does not match the requested family, launch count or seed")
    return expected


def resolve_population(profile, mode, count, *, method=None, seed=None):
    """Reuse a saved recipe only for that family and budget, unless overridden."""
    if (method is None and seed is None and "population" in profile
            and mode == fem_illumination_mode(profile) and count == profile.get("source_count")):
        return validate_population(mode, count, profile["population"])
    return population_plan(mode, count, method="angular_quadrature" if method is None else method, seed=seed)


def angular_nets(phase, current, radius_nm, runs, band_edges):
    """Return independent nets before weighting, also used by sampling studies."""
    samples = [angular_quadrature(phase, current, radius_nm, run["emitted"], run["seed"],
                                  band_edges=band_edges) for run in runs]
    return tuple(np.concatenate(values) for values in zip(*samples))


def pool_currents(weights, sizes):
    """Pool in place by the emitted counts, never by survivors at any stop."""
    count = sum(sizes)
    if not count or count != len(weights):
        raise ValueError("Angular runs must account for every source weight")
    start = 0
    for n in sizes:
        weights[start:start+n] *= n/count
        start += n
    return weights


def launch_population(phase, weights, radius_nm, population):
    """Construct a validated plan from paired seed arrays for native transport."""
    runs = population["runs"]
    if population["method"] == "paired_tip_archive":
        if runs != [dict(emitted=len(weights))]:
            raise ValueError("Paired replay must include the complete source archive")
        return phase, weights, np.arange(len(weights)) // 2
    launched, current, parents, _ = angular_nets(phase, weights, radius_nm, runs, population["band_edges_mc"])
    pool_currents(current, [run["emitted"] for run in runs])
    if not np.isclose(current.sum(), weights.sum(), atol=0., rtol=1.e-12):
        raise ValueError("Angular sampling changed the absolute emitted current")
    return launched, current, parents
