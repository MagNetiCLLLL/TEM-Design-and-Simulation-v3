"""Read-only trials on the archived, linear hard-edge FEM column responses.

The saved winding samples already contain the radial field of the window edges.
Only a narrower window can be recovered without solving for each winding again.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from numbers import Real

import numpy as np

from temsim.fem.lens_scan_fields import _c2_response
from temsim.fem.profiles import (
    fem_beam_condition, fem_illumination_mode, input_file, load_profile, validate_active_fem_profile,
    validate_fem_fields,
)
from temsim.physics.hard_edge_lens import decay_length_mm, window_mask, window_support


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Expected a finite real current or window parameter")
    return float(value)


def _mask(window, z, planes, residual, smoothing):
    left, right = window["gap_from_tip_mm"]
    length = decay_length_mm(window["bore_radius_mm"], residual)
    bounds = [left - length, right + length]
    if not np.isfinite(bounds).all() or left > right:
        raise ValueError("Invalid magnetic working gap")
    return window_mask(z, [dict(window, window_from_tip_mm=bounds)], planes, smoothing)


@dataclass(frozen=True)
class _Winding:
    section: slice
    field: np.ndarray
    reference_a: float
    mask: np.ndarray
    slope: np.ndarray

    def reweight(self, weights, derivative):
        """Return a field multiplier and the *additional* radial edge coefficient.

        With F the unwindowed field, B = m F - m' A_theta(Fz) e_r.
        In the interior scale B by q = n/m, then add (q m' - n') A_theta(Fz).
        At m=0 only the old edge kick survives and can be rescaled by n'/m'.
        """
        interior = self.mask > 0
        edge_only = ~interior & (self.slope != 0)
        if np.any(weights[~interior]) or np.any(derivative[~(interior | edge_only)]):
            raise ValueError("Requested window needs missing unwindowed samples")
        scale = np.zeros_like(weights)
        scale[interior] = weights[interior] / self.mask[interior]
        scale[edge_only] = derivative[edge_only] / self.slope[edge_only]
        extra = np.zeros_like(weights)
        extra[interior] = (scale[interior] * self.slope[interior] - derivative[interior]) / self.mask[interior]
        return scale, extra, self.field[:, 0, 0, 2] * scale

    def adjusted(self, scale, extra, radii, angles):
        """Apply the same polar flux quadrature as hard_edge_lens.windowed_field."""
        out = self.field * scale[:, None, None, None]
        edge = extra != 0
        if np.any(edge):
            rb = self.field[edge, :, :, 2] * radii[None, :, None]
            flux = np.cumsum(.5 * (rb[:, 1:] + rb[:, :-1]) * np.diff(radii)[None, :, None], axis=1)
            radial = (flux / radii[None, 1:, None]) * extra[edge, None, None]
            out[edge, 1:, :, 0] += radial * np.cos(angles)
            out[edge, 1:, :, 1] += radial * np.sin(angles)
        return out


class WindowStudy:
    """Compose column-only trials from verified physical winding keys and signed A.

    The caller retains ownership of the original load_bore_table(..., "column")
    dictionary. Treat its arrays as read-only throughout the study.
    """

    def __init__(self, profile, table, *, inputs_only=False, winding_half_turn=False):
        if (profile["refinement"]["magnetic"]["material_model"] != "linear"
                or str(table["field_sha"]) != profile["solution_sha256"]):
            raise ValueError("A window study requires the original linear magnetic field")
        receipt = validate_active_fem_profile(profile, inputs_only=True) if inputs_only else validate_fem_fields(profile)
        path = input_file(profile, "geometry_recipe")
        recipe = load_profile(path)
        if recipe["current_A"] != profile["current_A"]:
            raise ValueError("The working point and magnetic recipe disagree on winding currents")
        self._load_basis(table, receipt, recipe, input_file(profile, "winding_basis"))
        unit = _c2_response(profile, path)
        if unit is not None:
            with np.load(path.with_name("c2-unit-field.npz"), allow_pickle=False) as basis:
                self._register(unit["window"], unit["contribution"], 0., basis)
            self._reference["c2_unit"] = unit["basis_sha256"]
        if winding_half_turn:
            self._project_windings(recipe)

    def _project_windings(self, recipe):
        """Project only after authenticating the unmodified sum, including any C2 supplement."""
        from temsim.physics.bore_symmetry import PARITY_SCHEMA, check_geometry, project_winding
        drives = dict(recipe["current_A"])
        for key, part in self._responses.items():
            drives[key] = part.reference_a
        signs = check_geometry(recipe["recipe"], drives)["signs"]
        applied = {}
        for key, part in self._responses.items():
            applied[key] = signs[key]
            self._responses[key] = replace(part, field=project_winding(part.field, signs[key]))
        self._reference["winding_half_turn"] = dict(schema=PARITY_SCHEMA, signs=applied)

    def _load_basis(self, table, receipt, recipe, basis_path):
        """Register a verified linear solve. A supplemental zero-current C2 belongs to its own profile."""
        edge = receipt["hard_edge_lens"]
        self._table = table
        self._z = z = table["z_m"]
        self._radii = r = table["radii_m"]
        samples = table["polar_field_T"]
        if (z.ndim != 1 or len(z) < 2 or r.ndim != 1 or len(r) < 2 or r[0] != 0
                or not np.isfinite(z).all() or not np.isfinite(r).all()
                or np.any(np.diff(r) <= 0) or np.any(np.diff(z) <= 0)
                or samples.shape != (len(z), len(r), receipt["azimuth_nodes"], 3)
                or not np.issubdtype(samples.dtype, np.floating)):
            raise ValueError("Invalid polar column grid")
        self._angles = np.arange(samples.shape[2]) * 2 * np.pi / samples.shape[2]
        self._planes = edge["shield_planes_from_tip_mm"]
        self._original = (_number(edge["residual_fraction"]), _number(edge["edge_smoothing_mm"]))
        self._reference = dict(solution=str(table["field_sha"]), basis=edge["basis_sha256"],
                               table=receipt["column_table_sha256"])
        self._responses = {}
        self._windows = {}
        self._currents = {}
        self._cache = {}
        groups = {}
        for key, source in recipe["recipe"]["sources"].items():
            if source["kind"] == "round":
                groups.setdefault(key.split("/")[0], set()).add(key)
        self._series = [keys for keys in groups.values() if len(keys) > 1]
        windows = {w["source"]: w for w in edge["windows"]}
        if len(windows) != len(edge["windows"]) or windows.keys() != edge["contributions"].keys():
            raise ValueError("Inconsistent winding windows and contributions")
        total = np.zeros_like(samples)
        with np.load(basis_path, allow_pickle=False) as basis:
            for key, row in edge["contributions"].items():
                if "gun" in row:
                    raise ValueError("Cannot re-window a gun response in a column-only study")
                if "column" not in row:
                    continue  # The winding lies beyond the sampled column.
                current = _number(recipe["current_A"][key])
                if not current or current != row["current_a"]:
                    raise ValueError(f"Inconsistent reference current for {key}")
                part = self._register(windows[key], row, current, basis)
                total[part.section] += part.field
        if not self._responses or not np.array_equal(total, samples):
            raise ValueError("The winding basis does not reproduce this column table")

    def _register(self, window, row, nominal, basis):
        key = window["source"]
        grid = row["column"]
        start, stop = grid["start"], grid["stop"]
        section = slice(start, stop)
        weights = _mask(window, self._z, self._planes, *self._original)
        saved = window_mask(self._z, [window], self._planes, self._original[1])
        support = window_support(weights, self._z)
        if (key in self._responses or not np.array_equal(weights, saved)
                or support is None or support[:2] != (start, stop) or grid["key"] not in basis):
            raise ValueError(f"Invalid stored window support for {key}")
        field = basis[grid["key"]]
        if (field.shape != self._table["polar_field_T"][section].shape
                or not np.isfinite(field).all() or not np.any(field)):
            raise ValueError(f"Invalid winding samples for {key}")
        part = _Winding(section, field, row["current_a"], weights[section], support[2][section])
        self._responses[key] = part
        self._windows[key] = window
        self._currents[key] = nominal
        return part

    @property
    def currents(self):
        """Physical winding keys supported on this grid, with their nominal currents."""
        return self._currents.copy()

    @property
    def windows(self):
        """Original window records, including the independent C2 response if installed."""
        from copy import deepcopy
        return deepcopy(self._windows)

    def summary(self):
        return dict(reference=self._reference.copy(), current_A=self.currents, windows=self.windows,
                    residual_fraction=self._original[0], edge_smoothing_mm=self._original[1],
                    shield_planes_from_tip_mm=list(self._planes))

    def _plan(self, currents, residual_fraction, smoothing_mm, inset_mm=0.):
        updates = {} if currents is None else currents
        if not isinstance(updates, dict) or not updates.keys() <= self._currents.keys():
            raise ValueError("Select physical column windings with solved responses")
        values = self.currents
        values.update({k: _number(v) for k, v in updates.items()})
        for keys in self._series:
            if keys.intersection(updates) and (not keys <= updates.keys() or len({values[k] for k in keys}) != 1):
                raise ValueError("Change all series windings of a lens together")
        residual, smoothing = _number(residual_fraction), _number(smoothing_mm)
        if not self._original[0] <= residual < 1 or smoothing < 0:
            raise ValueError("Cannot widen the archived window or use invalid edge settings")
        settings = (residual, smoothing)
        inset_mm = _number(inset_mm)
        if inset_mm:
            if inset_mm < 0 or smoothing != 0 or settings != self._original:
                raise ValueError("An inward taper needs an original, unsmoothed window.")
            settings = (*settings, "inward_cosine_mm", inset_mm)
        if settings not in self._cache:
            plan = {}
            for key, part in self._responses.items():
                window = self._windows[key]
                radius = window["bore_radius_mm"]
                if (decay_length_mm(radius, residual) + smoothing
                        > decay_length_mm(radius, self._original[0]) + self._original[1]):
                    raise ValueError(f"Cannot widen the archived window for {key}, including its ramp")
                if inset_mm:
                    # Keep the same physical outer support for every winding.
                    # The unmasked field outside this range is unavailable.
                    lo, hi = window["window_from_tip_mm"]
                    a, b = window["gap_from_tip_mm"]
                    if lo + inset_mm > a or hi - inset_mm < b:
                        raise ValueError(f"Requested ramp would reach the working gap of {key}")
                    ramp = dict(window, window_from_tip_mm=[lo + inset_mm, hi - inset_mm])
                    weights = window_mask(self._z, [ramp], self._planes, inset_mm)
                else:
                    weights = _mask(window, self._z, self._planes, *settings)
                support = window_support(weights, self._z)
                section = part.section
                if support is None or support[0] < section.start or support[1] > section.stop:
                    raise ValueError(f"Insufficient sampled support for {key}")
                plan[key] = part.reweight(weights[section], support[2][section])
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[settings] = plan
        return values, settings, self._cache[settings]

    def axial(self, currents=None, *, residual_fraction=1e-3, smoothing_mm=0.):
        """Return Bz in T at r=0. Scanning currents reads only short cached vectors."""
        values, settings, plan = self._plan(currents, residual_fraction, smoothing_mm)
        if settings == self._original and values == self._currents and "winding_half_turn" not in self._reference:
            return self._table["polar_field_T"][:, 0, 0, 2].copy()
        axis = np.zeros_like(self._z, dtype=float)
        for key, part in self._responses.items():
            axis[part.section] += plan[key][2] * (values[key] / part.reference_a)
        return axis

    def compose(self, currents=None, *, residual_fraction=1e-3, smoothing_mm=0., inset_mm=0.):
        """Return a fresh polar field compatible with joint_fem_column transport."""
        values, settings, plan = self._plan(currents, residual_fraction, smoothing_mm, inset_mm)
        original = self._table["polar_field_T"]
        if settings == self._original and values == self._currents and "winding_half_turn" not in self._reference:
            return dict(self._table, polar_field_T=original.copy())
        out = np.zeros_like(original)
        for key, part in self._responses.items():
            if not values[key]:
                continue
            scale, extra, _ = plan[key]
            field = part.adjusted(scale, extra, self._radii, self._angles)
            field *= values[key] / part.reference_a
            out[part.section] += field
        identity = json.dumps(["fem-window-study-v1", self._reference, values, settings],
                              sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(identity.encode()).hexdigest()
        return dict(self._table, polar_field_T=out, field_sha=np.array(digest))


def column_trial_illumination(trial):
    """The column-study archive stores its probe identifier under 'mode'."""
    if (not isinstance(trial, dict) or trial.get("schema") != "hard-edge-column-study-v1"
            or "mode" not in trial or trial.get("illumination_mode", trial["mode"]) != trial["mode"]):
        raise ValueError("The trial must identify its FEM illumination mode")
    selection = dict(trial, illumination_mode=trial["mode"])
    return fem_illumination_mode(selection), fem_beam_condition(selection)


def apply_column_trial(profile, table, trial):
    """Apply a saved mode-specific study without changing the working point."""
    from temsim.fem.relay import reference

    column_trial_illumination(trial)
    if trial.get("reference") != reference(profile):
        raise ValueError("The trial must identify this FEM source, field and stops")
    study = WindowStudy(profile, table)
    currents = trial.get("current_A")
    if (trial.get("basis") != study.summary()["reference"] or not isinstance(currents, dict)
            or currents.keys() != study.currents.keys()):
        raise ValueError("A column trial requires all supported winding currents and matching basis data")
    return study.compose(currents, residual_fraction=trial["residual_fraction"],
                         smoothing_mm=trial["smoothing_mm"])
