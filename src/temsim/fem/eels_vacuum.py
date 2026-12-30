"""Scatter-free object plane for open-beam EELS diagnostics."""

from __future__ import annotations

import numpy as np


def is_vacuum(column):
    return column.get("specimen", {}).get("model") == "vacuum"


def is_mono(column):
    """Only the energy coordinate is replaced, at the empty object plane."""
    return is_vacuum(column) and "mono_ev" in column["specimen"]


def _metadata(energy, mono_ev=None):
    record = dict(
        model="vacuum", thickness_nm=0.0, energy_ev=float(energy.mean(dtype=float)), seed=None,
        zero=len(energy), lost_energy=0, diffracted=0, single_plasmon=0, plural_plasmon=0, core=0,
        scope="Empty object plane. Incident position, direction and kinetic energy pass unchanged.",
    )
    if mono_ev is not None:
        if not np.isfinite(mono_ev) or mono_ev <= 0:
            raise ValueError("Expected a positive monoenergetic reference")
        record.update(
            mono_ev=float(mono_ev),
            energy_ev=float(mono_ev),
            source_mean_ev=float(energy.mean(dtype=float)),
            scope="At the empty object plane only, replace kinetic energy with the relay reference. "
            "Keep each incident position, direction, current and launch ID. No scattering or energy cut.",
        )
    return record


def pass_through(end, energy_ev, *, mono_ev=None):
    """Preserve all four phase coordinates, even for electrons with nonzero tilt."""
    states = np.array(end, dtype=float, copy=True)
    energy = np.asarray(energy_ev, dtype=float)
    if (
        energy.ndim != 1 or not energy.size or states.shape != (energy.size, 4)
        or not np.isfinite(states).all() or not np.isfinite(energy).all() or np.any(energy <= 0.0)
    ):
        raise ValueError("Expected finite vacuum ray states and positive kinetic energies")
    n = len(energy)
    events = dict(
        order=np.zeros(n, dtype=np.int32), kick=np.zeros((n, 2)), loss_ev=np.zeros(n),
        plasmon=np.zeros(n, dtype=np.int64), ionisation=np.zeros(n, dtype=np.int64),
    )
    return states, events, _metadata(energy, mono_ev)


def verify(column, a):
    """Check the entire empty plane and the projector survivors on both archive paths."""
    n = column["sample"]
    m = column["passed_projector"]
    energy = a["specimen_incident_ev"]
    mono = is_mono(column)
    reference = column["reference_ev"] if mono else None
    source = a.get("pre_calibration_ev") if mono else energy
    if (
        mono != ("pre_calibration_ev" in a)
        or source is None or source.shape != (n,) or n < 1 or not np.isfinite(source).all() or np.any(source <= 0)
        or energy.shape != (n,) or (mono and not np.all(energy == reference))
        or column["specimen"] != _metadata(source, reference)
        or a["specimen_out_mm"].shape != (n, 4) or not np.isfinite(a["specimen_out_mm"]).all()
        or not np.array_equal(a["energy_ev"], a["incident_ev"])
    ):
        raise ValueError("Invalid vacuum handoff or energy change at the object plane")
    for name in ("specimen_loss_ev", "loss_ev", "order", "kick", "plasmon", "ionisation"):
        shape = (n,) if name == "specimen_loss_ev" else (m, 2) if name == "kick" else (m,)
        if name not in a or a[name].shape != shape or np.any(a[name] != 0):
            raise ValueError(f"Unexpected vacuum interaction data in {name}")
