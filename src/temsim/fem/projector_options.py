"""Shared FEM worker options for installed optics and the separate projector design trial."""

from math import isfinite

MODELS = {
    "linear": "Installed · linear, no saturation",
    "compact_linear": "Compact poles · linear, no saturation",
    "nonlinear": "Installed · nonlinear B–H",
    "compact": "Compact poles · nonlinear B–H design trial",
}
LINEAR_HELP = ("Fixed relative permeability at every excitation. No saturation or thermal limits. "
               "Illumination and OL drive stay fixed. The Normal B defaults use a shaped post-field "
               "and a physical image corrector with four transfer lenses, two hexapoles and an adapter lens.")
SHAPE_HELP = ("For each isolated lens the compact field changes shape while matching the installed "
              "on-axis integral of Bz² at equal input drive. Calibration may adjust the drives.")
NONLINEAR_HELP = ("Solve DL, IL, P1 and P2 with nonlinear magnetic material curves. "
                  "Illumination and OL stay fixed. Calibration takes longer.")
COMPACT_HELP = "Compact poles are a design trial. The installed geometry remains unchanged."
MODEL_HELP = {
    "linear": LINEAR_HELP,
    "compact_linear": LINEAR_HELP + " " + SHAPE_HELP,
    "nonlinear": NONLINEAR_HELP,
    "compact": COMPACT_HELP + " " + NONLINEAR_HELP,
}


def add_projector_options(parser):
    parser.add_argument("--nonlinear-projector", action="store_true", help=NONLINEAR_HELP)
    parser.add_argument("--compact-projector", action="store_true",
                        help=COMPACT_HELP + " By default, use fixed permeability without saturation. "
                        + SHAPE_HELP + " Add --nonlinear-projector for a B–H solve instead.")


def projector_options(parser, args):
    if args.compact_projector:
        print(COMPACT_HELP, flush=True)
        if not args.nonlinear_projector:
            print(MODEL_HELP["compact_linear"], flush=True)
    return dict(nonlinear=args.nonlinear_projector, compact=args.compact_projector)


def _check_winding_currents(field, calibration):
    """Verify that a compact winding and its equivalent drive describe one excitation."""
    gains = field.get("coil_a_per_input_a")
    drives = calibration.get("currents_a")
    coils = calibration.get("coil_currents_a")
    if not all(isinstance(row, dict) and row.keys() == {"OL", "DL", "IL", "P1", "P2"}
               for row in (gains, drives, coils)):
        raise ValueError("Incomplete compact winding or equivalent drive record")
    if (gains["OL"] != 1. or any(type(x) not in (int, float) or not isfinite(x)
                                 for row in (gains, drives, coils) for x in row.values())
            or any(gains[k] <= 0. or gains[k]*drives[k] != coils[k] for k in drives)):
        raise ValueError("Compact winding currents differ from the matched field drives")


def recorded_model(receipt):
    """Read legacy linear receipts but never accept an incompatible design/material pair."""
    if not isinstance(receipt, dict):
        raise ValueError("Invalid projector receipt")
    field = receipt.get("field", {})
    if not isinstance(field, dict):
        raise ValueError("Invalid projector field description")
    material = field.get("material_model", "linear")
    compact = field.get("compact", False)
    schema = field.get("schema")
    if material not in ("linear", "nonlinear") or not isinstance(compact, bool):
        raise ValueError("Inconsistent projector material model and design")
    if material == "linear" and field.get("saturation", False) is not False:
        raise ValueError("A fixed permeability field cannot include saturation")
    if schema == "fem-nonlinear-projector-v1":
        calibration = receipt.get("calibration")
        if (material != "nonlinear" or "compact" not in field
                or not isinstance(calibration, dict)
                or not field.get("current_A") or field["current_A"] != calibration.get("currents_a")):
            raise ValueError("Nonlinear projector field and calibration disagree")
    elif schema == "fem-projector-field-v1" and material != "linear":
        raise ValueError("A linear basis cannot represent the nonlinear projector")
    elif schema not in (None, "fem-projector-field-v1"):
        raise ValueError("Unrecognized projector field schema")
    if compact and material == "linear":
        if (schema != "fem-projector-field-v1" or "material_model" not in field
                or field.get("shape_normalization") != "isolated_bz2_integral"):
            raise ValueError("Compact linear fields require a matched on-axis Bz² integral")
        if "calibration" in receipt:
            if not isinstance(receipt["calibration"], dict):
                raise ValueError("Invalid compact projector calibration")
            _check_winding_currents(field, receipt["calibration"])
        return "compact_linear"
    if field.get("shape_normalization") is not None:
        raise ValueError("Only the linear compact design accepts field shape normalization")
    return "compact" if compact else material


def check_projector_model(receipt, expected):
    if recorded_model(receipt) != expected:
        raise ValueError("The recorded projector material model or design differs from the selected model")


def plot_suffix(receipt):
    """Keep the separate magnetic design visible even on an exported count image."""
    model = recorded_model(receipt)
    if model == "compact_linear":
        return "   ·   Compact poles, no saturation"
    if model == "compact":
        return "   ·   Compact pole design trial"
    if model == "nonlinear":
        return "   ·   Installed nonlinear B–H"
    return ""
