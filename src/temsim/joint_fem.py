"""Compatibility imports for temsim.fem.profiles."""

from temsim.fem.profiles import (
    TIP_PAIR_SCHEMA, APERTURE_ELECTRODES, fem_gun_lens_voltage_kv, fem_aperture_openings,
    CURRENT_FIELD_STATUS, current_total_profile, default_fem_profile, default_c1_fem_profile,
    validate_active_fem_profile, load_profile, input_file, validate_gun_handoff,
    paired_tip_population, gun_sample_z_m, gun_polar_input, gun_inputs, run, main,
)

__all__ = [
    "TIP_PAIR_SCHEMA", "APERTURE_ELECTRODES", "fem_gun_lens_voltage_kv", "fem_aperture_openings",
    "CURRENT_FIELD_STATUS", "current_total_profile", "default_fem_profile",
    "default_c1_fem_profile", "validate_active_fem_profile", "load_profile", "input_file",
    "validate_gun_handoff", "paired_tip_population", "gun_sample_z_m", "gun_polar_input",
    "gun_inputs", "run", "main",
]


if __name__ == "__main__":
    main()
