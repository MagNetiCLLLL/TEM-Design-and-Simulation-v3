"""Load and apply assembly-aware condenser/projector operating modes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from temsim import input_io
import tomllib

from temsim.paths import OPERATING_MODE_CONFIG_ROOT


MINI_CONDENSER_MODE_CONTROL_SCHEMA = "signed_equal_magnitude_v1"


def is_nanoprobe_mode(key: str) -> bool:
    """Both Nanoprobe ranges use a focused probe and negative CM polarity."""
    return key in {"nano_probe", "nano_probe_large_angle"}


def operating_catalog_key(state) -> str:
    """A shared executor is not a shared excitation or calibration record."""
    from temsim.simulation_modes import mode_key
    mode = mode_key(state)
    if mode == "unified" and getattr(state, "round_lens_field_model", None) == "copper_coil":
        return "ideal_coil"
    return mode


def has_two_condenser_hardware(state) -> bool:
    """C1+C2 hardware is distinct from an installed, switched-off C3."""
    return getattr(state, "layout_c3_hardware", "three_condenser") == "two_condenser"


def _operating_column_name(state, requested):
    if has_two_condenser_hardware(state):
        if requested not in (None, "C2"):
            raise ValueError("The installed two-condenser hardware requires the C2 operating reference")
        return "C2"
    if requested == "C2":
        raise ValueError("The C2 operating reference requires physical two-condenser hardware")
    return requested


def validate_nanoprobe_range(value: str) -> str:
    if value not in ("normal", "large_angle"):
        raise ValueError("Nanoprobe range must be normal or large_angle")
    return value


def condenser_mode_key(state) -> str:
    """Identify applied illumination, retaining range while in Microprobe.

    ``probe_mode`` is supported for existing lightweight observers; the live
    instrument uses illumination_mode and the separately persisted range.
    Unknown illumination remains unknown rather than implying Nanoprobe.
    """
    mode = str(getattr(state, "probe_mode", "")).lower()
    if mode not in {"micro_probe", "nano_probe", "nano_probe_large_angle"}:
        mode = {"TEM": "micro_probe", "STEM": "nano_probe"}.get(
            str(getattr(state, "illumination_mode", "")).upper(), "")
    if is_nanoprobe_mode(mode) and has_two_condenser_hardware(state):
        return "nano_probe"
    if mode == "nano_probe":
        selected = validate_nanoprobe_range(getattr(state, "nanoprobe_range", "normal"))
        return "nano_probe_large_angle" if selected == "large_angle" else mode
    return mode


def load_mini_condenser_default_excitation_percent(column_module: str | None = None) -> float:
    """Read an installation default, never an independent per-mode live value.

    Column overrides are keyed by resolved module path, not by a display name
    or the presence of any corrector. An unspecified column uses the historical
    baseline; operating-mode changes preserve the component's live magnitude.
    """
    path = OPERATING_MODE_CONFIG_ROOT / "catalog.toml"
    with input_io.open_input(path) as stream:
        control = tomllib.load(stream).get("mini_condenser_control", {})
    if control.get("schema") != MINI_CONDENSER_MODE_CONTROL_SCHEMA:
        raise ValueError(f"{path}: unsupported Mini Condenser control schema")
    overrides = control.get("column_startup_excitation_percent", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"{path}: Mini Condenser column startup values must be a table")

    def validated(raw):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{path}: Mini Condenser default magnitude must be numeric")
        magnitude = float(raw)
        if not math.isfinite(magnitude) or not 0.0 <= magnitude <= 100.0:
            raise ValueError(f"{path}: Mini Condenser default magnitude must be in [0, 100]")
        return magnitude

    baseline = validated(control.get("default_excitation_percent"))
    magnitudes = {key: validated(raw) for key, raw in overrides.items()}
    return magnitudes.get(column_module, baseline)


@dataclass(frozen=True)
class OperatingModeDefinition:
    key: str
    name: str
    family: str
    calibration_status: str
    compatible_columns: tuple[str, ...]
    compatible_recording_systems: tuple[str, ...]
    devices: dict[str, dict[str, object]]
    apertures: dict[str, dict[str, object]]
    targets: dict[str, object]
    calibration_reference: str


@dataclass(frozen=True)
class CrossoverConstraint:
    key: str
    upstream_lens: str
    downstream_lens: str
    target_z_source: str
    applies_to_modes: tuple[str, ...]
    status: str
    note: str


@dataclass(frozen=True)
class DirectAlignmentDefinition:
    """One user-level coupled adjustment backed by a live optical solve."""

    key: str
    name: str
    family: str
    mode_key: str
    unit: str
    minimum: float
    maximum: float
    default_value: float
    devices: tuple[str, ...]
    observable: str
    constraint: str
    calibration_status: str
    calibration_reference: str
    targets: dict[str, object]
    applies_to_modes: tuple[str, ...]
    state_parameters: tuple[str, ...]

    @property
    def definition_id(self) -> str:
        if self.observable == "sample_current_weighted_95_percent_semi_angle":
            return "chief-ray-current-contained-semiangle-95-v1"
        if self.observable == "sample_current_weighted_95_percent_diameter":
            return "chief-ray-current-contained-diameter-95-v1"
        return self.observable + "-v1"

    @property
    def active_mode_keys(self) -> tuple[str, ...]:
        return self.applies_to_modes or (self.mode_key,)


@dataclass(frozen=True)
class OperatingModeCatalog:
    modes: tuple[OperatingModeDefinition, ...]
    crossover_constraints: tuple[CrossoverConstraint, ...]
    direct_alignments: tuple[DirectAlignmentDefinition, ...]
    source_path: Path
    column_overrides: dict[str, dict[str, OperatingModeDefinition]] = field(default_factory=dict)
    method: str | None = None


@input_io.scoped_lru_cache(maxsize=2)
def _editor_defaults(method):
    with input_io.open_input(OPERATING_MODE_CONFIG_ROOT / "catalog.toml") as stream:
        return tomllib.load(stream).get("editor_defaults", {}).get(method, {})


def initialize_editor_settings(state):
    """Apply only on a fresh editor, before selecting its operating point."""
    method = operating_catalog_key(state)
    settings = _editor_defaults(method)
    if settings:
        illumination = settings["illumination"]
        state.illumination_mode = {"micro_probe": "TEM", "nano_probe": "STEM",
                                   "nano_probe_large_angle": "STEM"}[illumination]
        state.nanoprobe_range = "large_angle" if illumination == "nano_probe_large_angle" else "normal"
        state.projector_mode = {"imaging": "image", "diffraction": "diffraction"}[settings["projection"]]
        # The initial hardware configuration belongs to the fresh editor.
        # Optical preset changes must not operate the holder or receivers.
        if getattr(state, "recording_planes", ()):
            for detector in state.stem_detectors:
                detector.inserted = detector.readout_enabled = state.illumination_mode == "STEM"
            state.fluorescent_screen.inserted = False
            state.camera.inserted = state.illumination_mode == "TEM"
        if method == "ideal_thin" and hasattr(state, "descan_deflector"):
            from temsim.thin_projector import supports_thin_projector
            if supports_thin_projector(state):
                # The default descan ramp predates this relay. An explicit
                # descan calibration or later user edits remain in effect.
                state.descan_deflector.scan_enabled = False
    step = float(settings.get("step_mm", .05))
    if not math.isfinite(step) or step <= 0:
        raise ValueError("The initial editor step must be finite and positive")
    state.step_mm = step


def _editable_catalog(catalog, method):
    """Keep shared mode labels with independent optical drives and stops.

    Thin points are column-specific. A missing point retains the editable
    settings and must not advertise measurements from a different model.
    """
    if method not in ("ideal_thin", "ideal_coil") or catalog.method == method:
        return catalog
    label = "Thin lens" if method == "ideal_thin" else "Ideal coil"
    settings = _editor_defaults(method)

    def uncalibrated(mode, column=None):
        apertures = {key: dict(values) for key, values in mode.apertures.items()}
        if settings and mode.family == "condenser":
            diameter = (settings["two_condenser_c2_mm"] if column == "C2" and mode.key == "nano_probe"
                        else settings["c2_diameter_mm"][mode.key])
            apertures["condenser_aperture_2"] = dict(enabled=True, diameter_mm=float(diameter))
        return replace(mode, devices={}, apertures=apertures, targets={}, calibration_status="retained_not_recomputed_" + method,
                       calibration_reference=f"{label} has no stored {mode.name} excitation for this assembly. "
                                             "Existing settings are retained.")

    modes = tuple(uncalibrated(mode) for mode in catalog.modes)
    overrides = {column: {key: uncalibrated(value, column) for key, value in rows.items()}
                 for column, rows in catalog.column_overrides.items()}
    if method == "ideal_thin":
        from temsim.thin_working_points import load_thin_working_points
        for key, point in load_thin_working_points().items():
            for column in point.compatible_columns:
                rows = overrides.setdefault(column, {})
                base = rows.get(key) or next(mode for mode in modes if mode.key == key)
                rows[key] = replace(base, targets=point.targets, calibration_status=point.calibration_status,
                                    calibration_reference=point.calibration_reference)
    if method == "ideal_coil":
        from temsim.editor_illumination import COLUMN, working_points
        for key in working_points(method):
            rows = overrides.setdefault(COLUMN, {})
            base = rows.get(key) or next(mode for mode in modes if mode.key == key)
            rows[key] = replace(base, calibration_status="coil_illumination_" + key,
                                calibration_reference=f"Ideal coil · {base.name} · independent incident "
                                "series currents in A. The objective and projector currents stay fixed.")
        from temsim.coil_projector import MODES, working_points as relay_points
        if relay_points():
            rows = overrides.setdefault(COLUMN, {})
            for key in MODES:
                base = rows.get(key) or next(mode for mode in modes if mode.key == key)
                rows[key] = replace(base, calibration_status="coil_projection_" + key,
                                    calibration_reference=f"Ideal coil {key} uses independent DL, IL, P1 and P2 "
                                    "currents. Switching back restores edits. Reapply to restore the relay defaults. "
                                    "The shared objective and all receivers stay fixed.")
    return replace(catalog, modes=modes, column_overrides=overrides, method=method)


def _selected_catalog(state, catalog):
    method = operating_catalog_key(state)
    if catalog is None:
        return load_operating_mode_catalog(method)
    return _editable_catalog(catalog, method)


@dataclass(frozen=True)
class AppliedOperatingModes:
    condenser: OperatingModeDefinition
    projector: OperatingModeDefinition | None
    changed_devices: tuple[str, ...]
    image_projection: object | None = None

    @property
    def summary(self) -> str:
        convergence = self.condenser.targets.get(
            "achieved_convergence_sem_angle_mrad"
        )
        relay_um = (self.projector.targets.get("achieved_relay_error_um")
                    if self.projector and self.image_projection is None else None)
        details = []
        if convergence is not None:
            # Even a computed catalog entry describes its recorded working
            # point, not a new measurement of the user's current instrument.
            details.append(f"stored reference semi-angle {float(convergence):.3f} mrad")
        if relay_um is not None:
            details.append(f"stored reference conjugate residual {float(relay_um):.3f} µm")
        details.append(
            "condenser preset not recalculated for current controls, geometry or source model; "
            "edited working points require revalidation"
        )
        if self.image_projection is not None:
            details.append(self.image_projection.summary)
        if self.projector and self.projector.calibration_status.startswith(("thin_normal_", "coil_projection_")):
            details.append(self.projector.calibration_reference)
        suffix = "; ".join(details)
        return (
            (f"{self.condenser.name} + {self.projector.name}" if self.projector
             else f"{self.condenser.name} illumination; projection settings retained")
            + (f": {suffix}" if suffix else "")
        )


@dataclass(frozen=True)
class AppliedProjectorMode:
    projector: OperatingModeDefinition
    changed_devices: tuple[str, ...]
    image_projection: object | None = None

    @property
    def summary(self) -> str:
        if self.image_projection is not None:
            return (self.image_projection.summary + " Scan controls retained; use "
                    "Calibrate Descan (keep AC) for the new target optics.")
        if not self.projector.devices or self.projector.calibration_status.startswith("thin_normal_"):
            return self.projector.calibration_reference
        return (f"Stored {self.projector.name} projector strengths applied. "
                "Current objective and recording-plane conjugacy are unqualified; "
                "no image focus or diffraction stability was recalculated. "
                "Scan controls retained; use Calibrate Descan (keep AC) to hold AC at the new target optics.")


@input_io.scoped_lru_cache(maxsize=8)
def load_operating_mode_catalog(simulation_mode: str | None = None) -> OperatingModeCatalog:
    """Load references for one field model without changing the live state.

    The default catalog retains historical calibration data. Model overrides
    merge device controls, but replace their entire target/qualification record
    so a new working point cannot inherit another model's measured claims.
    """
    path = OPERATING_MODE_CONFIG_ROOT / "catalog.toml"
    with input_io.open_input(path) as stream:
        document = tomllib.load(stream)
    if int(document.get("format_version", 0)) != 1:
        raise ValueError(f"{path}: unsupported operating-mode format")

    rows = document.get("modes", ())
    overrides = document.get("simulation_mode_overrides", {}).get(simulation_mode, {})
    known_keys = {str(item["key"]) for item in rows}
    if set(overrides) - known_keys:
        raise ValueError(f"{path}: simulation-model override references an unknown mode")
    resolved_rows = []
    for item in rows:
        override = overrides.get(str(item["key"]))
        if override is None:
            resolved_rows.append(item)
            continue
        allowed = {"devices", "targets", "calibration_status", "calibration_reference"}
        required = {"targets", "calibration_status", "calibration_reference"}
        if not isinstance(override, dict) or set(override) - allowed or not required <= set(override):
            raise ValueError(f"{path}: model override requires its own qualification record")
        devices = {key: dict(values) for key, values in item.get("devices", {}).items()}
        for key, values in override.get("devices", {}).items():
            if key not in devices:
                raise ValueError(f"{path}: model override references an unknown device {key!r}")
            devices[key].update(values)
        resolved_rows.append({**item, **override, "devices": devices})

    def definition(item):
        return OperatingModeDefinition(
            key=str(item["key"]),
            name=str(item["name"]),
            family=str(item["family"]),
            calibration_status=str(item["calibration_status"]),
            compatible_columns=tuple(
                str(value) for value in item["compatible_columns"]
            ),
            compatible_recording_systems=tuple(
                str(value)
                for value in item["compatible_recording_systems"]
            ),
            devices={
                str(key): dict(value)
                for key, value in item.get("devices", {}).items()
            },
            apertures={
                str(key): dict(value)
                for key, value in item.get("apertures", {}).items()
            },
            targets={
                str(key): value
                for key, value in item.get("targets", {}).items()
            },
            calibration_reference=str(
                item.get("calibration_reference", "")
            ),
        )

    modes = tuple(definition(item) for item in resolved_rows)
    mode_keys = [mode.key for mode in modes]
    if len(set(mode_keys)) != len(mode_keys):
        raise ValueError(f"{path}: duplicate operating-mode key")
    if {mode.family for mode in modes} - {"condenser", "projector"}:
        raise ValueError(f"{path}: unsupported operating-mode family")
    column_overrides = {}
    override_document = document.get("column_mode_overrides", {})
    if not isinstance(override_document, dict):
        raise ValueError(f"{path}: column mode overrides must be a table")
    base_rows = {str(item["key"]): item for item in resolved_rows}
    for column_name, column_rows in override_document.items():
        if not isinstance(column_rows, dict) or set(column_rows) - set(base_rows):
            raise ValueError(f"{path}: column override references an unknown operating mode")
        resolved = {}
        for key, override in column_rows.items():
            required = {"devices", "apertures", "targets", "calibration_status", "calibration_reference"}
            allowed = required | {"compatible_recording_systems", "name"}
            if not isinstance(override, dict) or set(override) - allowed or not required <= set(override):
                raise ValueError(f"{path}: column override requires its own complete controls and qualification record")
            for group in ("devices", "apertures", "targets"):
                if not isinstance(override[group], dict):
                    raise ValueError(f"{path}: column override {group} must be a table")
            if column_name == "C2":
                if key == "nano_probe_large_angle":
                    raise ValueError(f"{path}: two-condenser Nanoprobe has no Normal/Large angle branches")
                forbidden = {"condenser_lens_3", "adapter_lens"}
                if (forbidden.intersection(override["devices"])
                        or any(str(device).startswith("probe_") for device in override["devices"])
                        or "condenser_aperture_3" in override["apertures"]):
                    raise ValueError(f"{path}: C2 controls cannot reference absent C3 or probe-corrector hardware")
            # Entire tables replace the other assembly's controls and evidence.
            resolved[key] = definition({**base_rows[key], **override,
                                        "compatible_columns": [str(column_name)]})
        column_overrides[str(column_name)] = resolved
    definitions = (*modes, *(mode for values in column_overrides.values() for mode in values.values()))
    for mode in definitions:
        for key, values in mode.devices.items():
            if "percent" in values:
                percent = float(values["percent"])
                if not 0.0 <= percent <= 100.0:
                    raise ValueError(
                        f"{path}: {mode.key}.{key} exceeds 100%"
                    )
        for key, values in mode.apertures.items():
            if "radius_mm" in values:
                raise ValueError(
                    f"{path}: {mode.key}.{key} must use diameter_mm; "
                    "radius_mm is an internal legacy representation"
                )
            if "diameter_mm" not in values:
                raise ValueError(
                    f"{path}: {mode.key}.{key} must define diameter_mm"
                )
            if float(values["diameter_mm"]) <= 0.0:
                raise ValueError(
                    f"{path}: {mode.key}.{key}.diameter_mm must be positive"
                )

    constraints = tuple(
        CrossoverConstraint(
            key=str(item["key"]),
            upstream_lens=str(item["upstream_lens"]),
            downstream_lens=str(item["downstream_lens"]),
            target_z_source=str(item["target_z_source"]),
            applies_to_modes=tuple(
                str(value) for value in item.get("applies_to_modes", ())
            ),
            status=str(item.get("status", "pending")),
            note=str(item.get("note", "")),
        )
        for item in document.get("crossover_constraints", ())
    )
    known_modes = set(mode_keys)
    for constraint in constraints:
        unknown = set(constraint.applies_to_modes) - known_modes
        if unknown:
            raise ValueError(
                f"{path}: crossover {constraint.key} references unknown modes"
            )

    direct_alignments = tuple(
        DirectAlignmentDefinition(
            key=str(item["key"]),
            name=str(item["name"]),
            family=str(item["family"]),
            mode_key=str(item["mode_key"]),
            unit=str(item["unit"]),
            minimum=float(item["minimum"]),
            maximum=float(item["maximum"]),
            default_value=float(item["default_value"]),
            devices=tuple(str(value) for value in item["devices"]),
            observable=str(item["observable"]),
            constraint=str(item["constraint"]),
            calibration_status=str(item["calibration_status"]),
            calibration_reference=str(item["calibration_reference"]),
            targets={
                str(key): value
                for key, value in item.get("targets", {}).items()
            },
            applies_to_modes=tuple(
                str(value)
                for value in item.get("applies_to_modes", ())
            ),
            state_parameters=tuple(
                str(value)
                for value in item.get("state_parameters", ())
            ),
        )
        for item in document.get("direct_alignments", ())
    )
    direct_keys = [definition.key for definition in direct_alignments]
    if len(set(direct_keys)) != len(direct_keys):
        raise ValueError(f"{path}: duplicate direct-alignment key")
    expected_direct_keys = {
        "nanoprobe_convergence",
        "microprobe_illumination",
        "image_magnification",
        "diffraction_camera_length",
    }
    if set(direct_keys) != expected_direct_keys:
        raise ValueError(
            f"{path}: direct alignments must define exactly "
            + ", ".join(sorted(expected_direct_keys))
        )
    expected_devices = {
        "nanoprobe_convergence": (
            "condenser_lens_2", "condenser_lens_3",
        ),
        "microprobe_illumination": (
            "condenser_lens_2", "condenser_lens_3",
        ),
        "image_magnification": (
            "objective_lens", "diffraction_lens", "intermediate_lens",
            "projector_lens_1", "projector_lens_2",
        ),
        "diffraction_camera_length": (
            "diffraction_lens", "intermediate_lens",
            "projector_lens_1", "projector_lens_2",
        ),
    }
    expected_state_parameters = {
        "nanoprobe_convergence": (),
        "microprobe_illumination": (),
        "image_magnification": (),
        "diffraction_camera_length": (),
    }
    for definition in direct_alignments:
        if definition.family not in {"condenser", "projector"}:
            raise ValueError(
                f"{path}: {definition.key} has unsupported family"
            )
        if definition.mode_key not in known_modes:
            raise ValueError(
                f"{path}: {definition.key} references unknown mode "
                f"{definition.mode_key!r}"
            )
        mode = next(item for item in modes if item.key == definition.mode_key)
        if mode.family != definition.family:
            raise ValueError(
                f"{path}: {definition.key} family does not match its mode"
            )
        unknown_modes = set(definition.active_mode_keys) - known_modes
        if unknown_modes:
            raise ValueError(
                f"{path}: {definition.key} references unknown active modes"
            )
        if any(
            next(item for item in modes if item.key == mode_key).family
            != definition.family
            for mode_key in definition.active_mode_keys
        ):
            raise ValueError(
                f"{path}: {definition.key} active modes do not match its family"
            )
        if not math.isfinite(definition.default_value) or definition.default_value <= 0:
            raise ValueError(f"{path}: {definition.key} needs a finite positive starting target")
        if definition.devices != expected_devices[definition.key]:
            raise ValueError(
                f"{path}: {definition.key} must couple "
                + ", ".join(expected_devices[definition.key])
            )
        if (
            definition.state_parameters
            != expected_state_parameters[definition.key]
        ):
            raise ValueError(
                f"{path}: {definition.key} has an invalid state parameter set"
            )
        if not definition.unit.strip():
            raise ValueError(f"{path}: {definition.key} unit is empty")
        if not definition.calibration_status.strip():
            raise ValueError(
                f"{path}: {definition.key} calibration status is empty"
            )
        if not definition.calibration_reference.strip():
            raise ValueError(
                f"{path}: {definition.key} calibration reference is empty"
            )
    catalog = OperatingModeCatalog(
        modes, constraints, direct_alignments, path, column_overrides
    )
    return _editable_catalog(catalog, simulation_mode)


def mode_by_key(
    key: str, catalog: OperatingModeCatalog | None = None, *, column_name: str | None = None
) -> OperatingModeDefinition:
    catalog = catalog or load_operating_mode_catalog()
    override = catalog.column_overrides.get(str(column_name), {}).get(str(key))
    if override is not None:
        return override
    try:
        mode = next(mode for mode in catalog.modes if mode.key == str(key))
        if column_name == "C2" and mode.family == "condenser":
            raise ValueError(f"{mode.name} has no independent C2 operating reference")
        return mode
    except StopIteration as exc:
        choices = ", ".join(mode.key for mode in catalog.modes)
        raise KeyError(f"Unknown operating mode {key!r}; choices: {choices}") from exc


def direct_alignment_by_key(
    key: str, catalog: OperatingModeCatalog | None = None
) -> DirectAlignmentDefinition:
    # Recovery is separate from the four calibrated imaging observables and
    # intentionally has no Nano/Microprobe focus claim or preset entry.
    if key == "column_transport":
        from temsim.optics.transport_matching import DEFINITION
        return DEFINITION
    if key == "beam_centre_direction":
        from temsim.beam_alignment import DEFINITION
        return DEFINITION
    if key == "condenser_twofold_shape":
        from temsim.stigmator_alignment import DEFINITION
        return DEFINITION
    catalog = catalog or load_operating_mode_catalog()
    try:
        return next(
            definition
            for definition in catalog.direct_alignments
            if definition.key == str(key)
        )
    except StopIteration as exc:
        choices = ", ".join(
            definition.key for definition in catalog.direct_alignments
        )
        raise KeyError(
            f"Unknown direct alignment {key!r}; choices: {choices}"
        ) from exc


def compatible_modes(
    family: str,
    column_name: str,
    recording_name: str,
    catalog: OperatingModeCatalog | None = None,
) -> tuple[OperatingModeDefinition, ...]:
    """Return catalog modes that can be shown for one loaded assembly."""

    catalog = catalog or load_operating_mode_catalog()

    def matches(values: tuple[str, ...], selected: str) -> bool:
        return "*" in values or selected in values

    return tuple(
        mode
        for original in catalog.modes
        if (matches(original.compatible_columns, column_name)
            or original.key in catalog.column_overrides.get(column_name, {}))
        for mode in (mode_by_key(original.key, catalog, column_name=column_name),)
        if mode.family == family
        and matches(mode.compatible_columns, column_name)
        and matches(mode.compatible_recording_systems, recording_name)
    )


def validate_illumination_devices(keys) -> None:
    """An illumination preset owns the incident column, including the objective pre-field."""
    from temsim.thin_projector import POSTFIELD, PROJECTOR_KEYS
    downstream = {key for key in keys if key in PROJECTOR_KEYS or key == POSTFIELD or key.startswith("image_")}
    if downstream:
        raise ValueError("Illumination cannot set projection devices: " + ", ".join(sorted(downstream)))


def _validate_preset_scope(mode: OperatingModeDefinition) -> None:
    from temsim.thin_projector import PROJECTOR_KEYS
    if mode.family == "projector":
        if set(mode.devices) - set(PROJECTOR_KEYS) or mode.apertures:
            raise ValueError("A projector-only preset may change only D/I/P1/P2")
    else:
        validate_illumination_devices(mode.devices)
        if any(not key.startswith("condenser_aperture_") for key in mode.apertures):
            raise ValueError("An illumination preset may change only condenser apertures")


def _apply_values(state, mode: OperatingModeDefinition) -> tuple[str, ...]:
    # Imported lazily to keep catalog parsing independent of the runtime GUI.
    from temsim.runtime_parameters import (
        runtime_targets,
        validate_runtime_assignment,
    )

    targets = runtime_targets(state)
    changed = []
    for group in (mode.devices, mode.apertures):
        for key, values in group.items():
            try:
                target = targets[key]
            except KeyError as exc:
                raise ValueError(
                    f"Operating mode {mode.key!r} references missing device {key!r}"
                ) from exc
            for field, raw_value in values.items():
                runtime_field = {
                    "field_polarity": "polarity",
                }.get(field, field)
                if not hasattr(target.obj, runtime_field):
                    raise ValueError(
                        f"Operating mode {mode.key!r}: {key}.{field} does not exist"
                    )
                value = validate_runtime_assignment(
                    target, runtime_field, raw_value
                )
                setattr(target.obj, runtime_field, value)
            changed.append(key)
    return tuple(changed)


def _apply_operating_mode_pair(
    state,
    condenser_key: str,
    projector_key: str | None,
    *,
    column_name: str | None = None,
    recording_name: str | None = None,
    catalog: OperatingModeCatalog | None = None,
) -> AppliedOperatingModes:
    """Apply one independently selectable illumination/projector preset pair."""

    catalog = _selected_catalog(state, catalog)
    column_name = _operating_column_name(state, column_name)
    condenser = mode_by_key(condenser_key, catalog, column_name=column_name)
    projector = mode_by_key(projector_key, catalog, column_name=column_name) if projector_key is not None else None
    if condenser.family != "condenser" or (projector is not None and projector.family != "projector"):
        raise ValueError("A mode pair requires one condenser and one projector mode")

    def require_compatible(mode: OperatingModeDefinition) -> None:
        if (
            column_name is not None
            and "*" not in mode.compatible_columns
            and column_name not in mode.compatible_columns
        ):
            raise ValueError(f"{mode.name} is not calibrated for {column_name}")
        if (
            recording_name is not None
            and "*" not in mode.compatible_recording_systems
            and recording_name not in mode.compatible_recording_systems
        ):
            raise ValueError(f"{mode.name} is not calibrated for {recording_name}")

    require_compatible(condenser)
    if projector is not None:
        require_compatible(projector)
    previous = condenser_mode_key(state)
    previous_projection = state.projector_mode
    state.illumination_mode = {
        "micro_probe": "TEM",
        "nano_probe": "STEM",
        "nano_probe_large_angle": "STEM",
    }[condenser.key]
    if is_nanoprobe_mode(condenser.key):
        state.nanoprobe_range = "large_angle" if condenser.key == "nano_probe_large_angle" else "normal"
    if projector is not None:
        state.projector_mode = {
            "imaging": "image",
            "diffraction": "diffraction",
        }[projector.key]
    changed = _apply_values(state, condenser)
    if projector is not None:
        changed += _apply_values(state, projector)
    from temsim.editor_illumination import FILES, MODES, apply_drives, installed, working_points
    from temsim.simulation_modes import is_thin
    method = operating_catalog_key(state)
    calibrated = method in FILES and installed(state, column_name) and bool(working_points(method))
    switching = calibrated and projector is None and condenser.key in MODES
    if not switching and not bool(getattr(state, "monochromator_installed", False)):
        state.condenser_aperture_3.radius_mm = state.condenser_aperture_3.maximum_radius_mm

    state.sync_objective()
    if calibrated:
        changed += apply_drives(state, method, previous, condenser.key, reset=projector is not None)
    if (method == "ideal_coil" and projector is not None and installed(state, column_name)
            and projector.calibration_status.startswith("coil_projection_")):
        from temsim.coil_projector import apply_relay
        changed += apply_relay(state, projector.key, previous_projection, initialize=True)
    if is_thin(state):
        from temsim.thin_working_points import apply_thin_working_point, load_thin_working_points
        point = load_thin_working_points().get(condenser.key)
        if point:
            validate_illumination_devices((*point.lenses, *point.hexapoles_off))
        # The combined initialization also owns the thin objective pre-field
        # and hexapole defaults. An illumination-only switch never resets them.
        if not calibrated or projector is not None:
            point = apply_thin_working_point(state, condenser.key, column_name=column_name)
            if point is not None:
                changed += tuple(point.lenses) + point.hexapoles_off
        from temsim.thin_projector import (
            POSTFIELD, PROJECTOR_KEYS, apply_thin_projector, supports_thin_projector,
        )
        if projector is not None and supports_thin_projector(state):
            preset = _thin_preset(state, projector.key)
            changed += apply_thin_projector(state, preset, initialize_objective=True)
            projector = _thin_projection_description(projector, preset)
        elif projector is not None and POSTFIELD in state.thin_lens_planes and not supports_thin_projector(state):
            # Do not carry the calibrated post-field and relay into an
            # uncalibrated column. Restore the independent thin defaults.
            from temsim.editable_optics import _initial_thin_fields, _reset_caches
            defaults = _initial_thin_fields()
            del state.thin_lens_planes[POSTFIELD]
            for key in PROJECTOR_KEYS:
                state.thin_lens_planes[key]["field_t"] = defaults.get(key, 0.)
            changed += (POSTFIELD, *PROJECTOR_KEYS)
            _reset_caches(state)
    image_projection = None
    return AppliedOperatingModes(condenser, projector, changed, image_projection)


def apply_operating_mode_pair(
    state,
    condenser_key: str,
    projector_key: str | None,
    *,
    column_name: str | None = None,
    recording_name: str | None = None,
    catalog: OperatingModeCatalog | None = None,
) -> AppliedOperatingModes:
    """Apply the requested illumination and, if explicit, the entire projector preset.

    This is the combined operation for fresh instruments and intentional pair
    resets. Use apply_projector_mode to switch projections on a tuned column.
    """
    catalog = _selected_catalog(state, catalog)
    column_name = _operating_column_name(state, column_name)
    if column_name is None and catalog.method in ("ideal_thin", "ideal_coil"):
        from temsim.thin_working_points import _installed_column_name
        column_name = _installed_column_name(state)
    arguments = dict(
        column_name=column_name, recording_name=recording_name, catalog=catalog,
    )
    from temsim.runtime_parameters import runtime_targets

    targets = runtime_targets(state)
    saved = []
    for key in (condenser_key, projector_key):
        if key is None:
            continue
        definition = mode_by_key(key, catalog, column_name=column_name)
        _validate_preset_scope(definition)
        for group in (definition.devices, definition.apertures):
            for device_key, values in group.items():
                obj = targets[device_key].obj
                for field in values:
                    field = {"field_polarity": "polarity"}.get(field, field)
                    saved.append((obj, field, getattr(obj, field)))
    saved.extend((
        (state, "illumination_mode", state.illumination_mode),
        (state, "nanoprobe_range", state.nanoprobe_range),
        (state, "projector_mode", state.projector_mode),
        (state.condenser_aperture_3, "radius_mm", state.condenser_aperture_3.radius_mm),
    ))
    from copy import deepcopy
    saved_thin_planes = deepcopy(getattr(state, "thin_lens_planes", {}))
    saved_coils = deepcopy(getattr(state, "ideal_coil_inputs", {}))
    edits = getattr(state, "editor_illumination_edits", None)
    try:
        return _apply_operating_mode_pair(
            state, condenser_key, projector_key, **arguments
        )
    except Exception:
        for obj, field, value in reversed(saved):
            setattr(obj, field, value)
        if hasattr(state, "thin_lens_planes"):
            state.thin_lens_planes = saved_thin_planes
        if hasattr(state, "ideal_coil_inputs"):
            state.ideal_coil_inputs = saved_coils
        if edits is None:
            vars(state).pop("editor_illumination_edits", None)
        else:
            state.editor_illumination_edits = edits
        state.sync_objective()
        raise


def apply_condenser_mode(
    state, condenser_key: str, *, column_name: str | None = None,
    recording_name: str | None = None, catalog: OperatingModeCatalog | None = None,
) -> AppliedOperatingModes:
    """Apply illumination transactionally without loading a projector preset.

    A downstream image corrector can share validated incident optics while
    its projector/recording-plane conjugacy remains separately unqualified.
    """
    return apply_operating_mode_pair(
        state, condenser_key, None, column_name=column_name,
        recording_name=recording_name, catalog=catalog,
    )


def _thin_preset(state, projector_key):
    """Focus the current plane without inserting a device or changing readout."""
    from temsim.thin_projector import applied_receiver
    receiver = applied_receiver(state)
    if projector_key == "imaging" and receiver == "stem":
        # With both planar receivers retracted the camera remains an optical reference.
        receiver = "camera"
    return receiver + "_" + projector_key


def _thin_projection_description(projector, preset):
    receiver = preset.split("_")[0]
    target = "100,000× image, 4 intermediate real images" if projector.key == "imaging" else "50 mm camera length"
    return replace(projector, calibration_status="thin_normal_" + preset,
                   calibration_reference=f"Thin lens · {receiver} · {target} · illumination retained")


def apply_projector_mode(
    state, projector_key: str, *, column_name: str | None = None,
    recording_name: str | None = None, catalog: OperatingModeCatalog | None = None,
    focus_at_receiver: bool = False,
) -> AppliedProjectorMode:
    """Apply D/I/P1/P2 while retaining the incident working point.

    Request focus_at_receiver explicitly to solve D/I at the active receiver.
    """
    column_name = _operating_column_name(state, column_name)
    selected_catalog = _selected_catalog(state, catalog)
    if column_name is None and selected_catalog.method == "ideal_coil":
        from temsim.thin_working_points import _installed_column_name
        column_name = _installed_column_name(state)
    projector = mode_by_key(projector_key, selected_catalog, column_name=column_name)
    if projector.family != "projector" or projector.key not in {"imaging", "diffraction"}:
        raise ValueError("A projector switch requires Image or Diffraction")
    for selected, supported, label in (
        (column_name, projector.compatible_columns, "column"),
        (recording_name, projector.compatible_recording_systems, "recording system"),
    ):
        if selected is not None and "*" not in supported and selected not in supported:
            raise ValueError(f"{projector.name} is not compatible with {label} {selected}")
    _validate_preset_scope(projector)
    if selected_catalog.method == "ideal_coil" and projector.calibration_status.startswith("coil_projection_"):
        from temsim.coil_projector import apply_relay
        from temsim.editor_illumination import installed
        if not installed(state, column_name):
            raise ValueError("Ideal Coil projection requires the installed C3 + Probe Corrector")
        if focus_at_receiver:
            raise ValueError("Automatic refocusing at a different receiver is unavailable for Ideal Coil")
        return AppliedProjectorMode(projector, apply_relay(state, projector.key, state.projector_mode))
    from temsim.thin_projector import apply_thin_projector, supports_thin_projector
    if supports_thin_projector(state):
        preset = _thin_preset(state, projector_key)
        changed = apply_thin_projector(state, preset)
        return AppliedProjectorMode(_thin_projection_description(projector, preset), changed)
    from temsim.runtime_parameters import runtime_targets
    targets = runtime_targets(state)
    saved = [(targets[key].obj, dict(vars(targets[key].obj))) for key in projector.devices]
    previous_mode = state.projector_mode
    try:
        changed = _apply_values(state, projector)
        state.projector_mode = {"imaging": "image", "diffraction": "diffraction"}[projector.key]
        image_projection = None
        if focus_at_receiver and projector.key == "imaging":
            from temsim.optics.projector_reference import focus_image_projector
            image_projection = focus_image_projector(state)
    except Exception:
        for obj, values in saved:
            obj.__dict__.clear()
            obj.__dict__.update(values)
        state.projector_mode = previous_mode
        raise
    return AppliedProjectorMode(projector, changed, image_projection)
