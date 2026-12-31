"""Map live signed current edits to the active, completed B illumination trial."""
from __future__ import annotations

import math
from numbers import Real

from temsim.fem import normal_default as normal
from temsim.fem.illumination import read_lenses
from temsim.fem.illumination_mesh import MESH_ID, MESH_SHA256
from temsim.fem.projection_state import on_b_column
from temsim.gui.illumination_controls import B_PROBE_DRIVES, normal_b_options, tem_b_options


def _binding(page):
    """Never derive a live control from an uncommitted selector or historical rays."""
    manifest = page.total_field_manifest
    if (not page._active or page.output is None or page.ray_paths is None
            or not page.result or not page.profile or not page._trial_options
            or manifest in page._outdated_profiles or not normal.is_reference_profile(manifest)):
        raise ValueError("Wait for a current Plan B illumination trace")
    mode, options = page._trial_options
    plan = page.result["illumination"]
    accepted = page._illumination_settings.get((manifest, mode))
    if (not accepted or accepted[0] is not plan or accepted[1] != tuple(options)
            or plan["mode"] != mode or not on_b_column(page.result, page.profile)
            or plan["count"] != page.result["emitted"] or plan["foil_diameter_um"] != normal.APERTURE_UM
            or plan["focus_calibration"] is not None or plan["lenses_A"] != read_lenses(plan["current_A"])
            or plan["lenses_A"]["OL"] == 0.):
        raise ValueError("The B illumination settings changed. Retrace before tuning.")
    if "mesh_lock" in plan and plan["mesh_lock"] != dict(mesh_id=MESH_ID, mesh_sha256=MESH_SHA256):
        raise ValueError("The selected illumination does not match the fixed Plan B mesh")
    if mode == normal.MODE:
        if "--split-return" not in options or plan["geometry"] != normal.DUAL_GAP or plan["round_only"]:
            raise ValueError("Live Nanoprobe requires the dual-gap Normal relay")
    elif mode == "micro_probe":
        if "--tem-b" not in options or not plan.get("tem_b") or not plan["round_only"]:
            raise ValueError("Live Microprobe requires the Plan B TEM launch")
    else:
        raise ValueError("This illumination has no live B winding controls")
    return plan, options


def _currents(plan):
    lenses = plan["lenses_A"]
    currents = {key: lenses[key] for key in normal.B_ILLUMINATION_LENSES}
    if plan["mode"] == normal.MODE:
        values = plan["current_A"] | lenses
        currents.update({label: values[key] for key, label in B_PROBE_DRIVES.items()})
    return currents


def live_illumination_currents(page) -> dict[str, float]:
    """Return amperes under short display names for the accepted incident beam."""
    try:
        plan, _ = _binding(page)
        return _currents(plan)
    except (KeyError, OSError, TypeError, ValueError):
        return {}


def live_illumination_options(page, edits: dict[str, float]) -> tuple[str, list[str]]:
    """Vary only the requested physical drives, retaining the source and launch."""
    try:
        return _options(page, edits)
    except (KeyError, OSError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid live FEM winding or stale illumination settings") from exc


def _options(page, edits):
    plan, options = _binding(page)
    active = _currents(plan)
    if not isinstance(edits, dict) or not edits or not edits.keys() <= active.keys():
        raise ValueError("The drive is unavailable in this illumination")
    for key, value in edits.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or abs(value) > 1.e6:
            raise ValueError(f"{key} requires a finite signed winding current within ±1,000,000 A")
        if key == "OL" and value == 0.:
            raise ValueError("Live projection requires a nonzero OL series current")
        active[key] = float(value)

    mode, count, seed = plan["mode"], plan["count"], plan["seed"]
    if mode == "micro_probe":
        previous = plan.get("condenser_overrides_A", {})
        validate = normal.matches_adjusted_tem_b if previous else normal.matches_tem_b
        if not validate(page.result, page.profile) or tem_b_options(count, seed, previous) != list(options):
            raise ValueError("The active Microprobe trial has changed. Retrace before tuning.")
        # The same gun population reconstructs the same automatic relay. A
        # drive restored to its untrimmed value can return to automatic mode.
        base = plan.get("condenser_base_A", plan["lenses_A"])
        trims = {k: v for k, v in active.items() if v != base[k] or (k in previous and k not in edits)}
        return mode, tem_b_options(count, seed, trims)

    regulated = "--mg-feg" in options
    if regulated != (normal.MG_RELAY in (plan.get("relay_id"), plan.get("trimmed_from"))):
        raise ValueError("The active Nanoprobe source differs from its matched relay")
    defaults = (normal.mg_relay(page.profile)["current_A"] if regulated
                else normal.dual_gap_drives(page.profile))
    nominal = read_lenses(defaults)
    trims = {k: active[k] for k in normal.B_ILLUMINATION_LENSES if active[k] != nominal[k]}
    baseline = defaults | nominal
    probe = {key: active[label] for key, label in B_PROBE_DRIVES.items() if active[label] != baseline[key]}
    return mode, normal_b_options(count, seed, trims, probe, regulated=regulated)
