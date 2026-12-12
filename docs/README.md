# TEM simulation documentation

See the [project guide](../README.md) for installation, package locations, command entry points and tests.

Start with [Hard-Edge Lens FEM](hard_edge_lens_fem.md) for the field model, the calculation sequence and the settings used by the workbench. The Nanoprobe studies below use that method. Their currents and results apply only to the FEM working point named in each study.

The [FEM input audit](ui/hard-edge.md) traces editor values into computation requests and distinguishes view controls, solver parameters and saved results.

## Full instrument

The [mechanical register](mechanical/instrument/README.md) links the [part definitions](mechanical/instrument/Parts.csv), [material regions](mechanical/instrument/Regions.csv), [assembly combinations](mechanical/instrument/Assemblies.csv) and [fit checks](mechanical/instrument/Checks.csv). See the [CAD sections](mechanical/instrument/Fit-trials.png) for the C3 plate and objective bridge studies. See [corrector fits and vacuum continuity](mechanical/qualification/README.md) for the interface checks across seven columns and 84 assemblies.

The [Hard-Edge window survey](nanoprobe/data/window_survey.json) compares the three illumination references, checks the signed current response of each supported lens group and measures the specimen-plane probe on 100,000 launches.

## Nanoprobe Normal

Start with the [augmented optical design and controls](nanoprobe/hybrid_probe.md), the [particle-to-wave model](nanoprobe/fem_diffraction.md) and the [abTEM Si line check](nanoprobe/abtem_probe_check.md). They use a separate design with an ideal gun-exit energy selector and a scalar phase plate at C2.

| Question | Study | Numerical record |
| --- | --- | --- |
| How does the current relay trial perform at the specimen? | [Hexapole correction and validation, v3](nanoprobe/nanoprobe_hexapole_validation.md) | [Matched launches, conjugacy and numerical checks](nanoprobe/data/nanoprobe_hexapole_validation.json) |
| Would separating the two condenser pole gaps improve control? | [C1/C2 geometry comparison](nanoprobe/condenser_geometry_study.md) | [Three axisymmetric models and mesh checks](nanoprobe/data/condenser_geometry_study.json) |
| How would the two gaps, winding seats and alignment features fit? | [Mechanical study and patent references](references/cad-round-lenses.md) · [Drawing](mechanical/C1-C2.png) · [Interactive section](mechanical/C1-C2.html) | [STEP model](mechanical/C1-C2.step) · [Solid checks, tolerances and field comparison](mechanical/C1-C2.json) |
| Which optical requirements come from the manuals? | [Optical review and initial baseline](nanoprobe/nanoprobe_optical_review.md) | The review includes the original measurements and references. |
| What changed in the earlier round-field correction? | [Relay optimisation, v2](nanoprobe/nanoprobe_relay_optimisation.md) | [Earlier excitation and validation](nanoprobe/data/nanoprobe_relay_validation.json) |

The [installed Normal working point](../configs/operating_modes/hard_edge_fem/nanoprobe/working-point.json) retains its original excitation. The [v3 relay trial](../configs/operating_modes/hard_edge_fem/nanoprobe/relay-trial.json) holds candidate currents for the same geometry. The split-gap comparison is a separate design study.

## Reproducing a calculation

Run the PowerShell commands in the selected study from the **repository root**. The [FEM scripts](../tools/nanoprobe_total_field/) write fresh results to the requested destination. Use a new directory under `tmp/` for each run. The JSON files in [nanoprobe/data](nanoprobe/data/) preserve the published comparisons, including their original numerical methods. Running an older example with the current code uses the current solver.
