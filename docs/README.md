# TEM simulation documentation

[Single-electron transport](single_electron/README.md) covers all three column methods, the twelve GUI cases, detector hits and specimen checks.

See the [project guide](../README.md) for installation, package locations, command entry points and tests.

Start with [Hard-Edge Lens FEM](hard_edge_lens_fem.md) for the field model, the calculation sequence and the settings used by the workbench. The Nanoprobe studies below use that method. Their currents and results apply only to the FEM working point named in each study.

The [FEM input audit](ui/hard-edge.md) traces editor values into computation requests and distinguishes view controls, solver parameters and saved results.

Open **Hard-Edge Lens FEM → Si [110] EELS…** for the [200,000-electron gun-to-detector study](eels/fixed/README.md). It includes Si spectra, a separate 0.75 eV doublet test and fixed-current 3D FEM comparisons. Axial refinement is stable. Independent transverse meshes still disagree. The [100,000-electron study](eels/joint/README.md) documents the earlier solver.

See [post-column EELS](eels/README.md) for the 3D spectrometer, magnet FEM, finite slit, detector counts and the reproducible 100,000-electron acceptance runs.

## Full instrument

The [mechanical register](mechanical/instrument/README.md) links the [part definitions](mechanical/instrument/Parts.csv), [material regions](mechanical/instrument/Regions.csv), [assembly combinations](mechanical/instrument/Assemblies.csv) and [fit checks](mechanical/instrument/Checks.csv). See the [CAD sections](mechanical/instrument/Fit-trials.png) for the C3 plate and objective bridge studies. See [corrector fits and vacuum continuity](mechanical/qualification/README.md) for the interface checks across seven columns and 84 assemblies.

The [Hard-Edge window survey](nanoprobe/data/window_survey.json) compares the three illumination references, checks the signed current response of each supported lens group and measures the specimen-plane probe on 100,000 launches.

## Parallel TEM and Nanoprobe Normal

The [TEM camera switching study](nanoprobe/tem_switch.md) gives the bidirectional current matches, field limits and full GUI ray diagrams for ten magnifications and eleven camera lengths. The [TEM Microprobe exit study](nanoprobe/tem_exit.md) covers the fixed SA station, vignetting and camera counts. The [Nanoprobe and previous TEM calibration](nanoprobe/sa_multipoles.md) documents the other outlet and the field-dependent multipole correction.

The [Normal B image corrector](nanoprobe/project_b8.md) includes 42 post-specimen winding packs with seven pole discs and a return sleeve, two iron hexapoles and two air-core trims, a dodecapole, five round lenses, joint 3D FEM leakage and crossover measurements, three full GUI ray diagrams and a separate 128-group reconstruction from 25 Si and 25 vacuum exposures.

The [earlier post-objective study](nanoprobe/project_b3.md) compares the original four-image relay, an isolated round-field trim and an equivalent multipole map. It includes independent integration, mesh and energy tests, full GUI trajectories and new Si [110] camera counts.

The [prior Normal B projection study](nanoprobe/project_b2.md) uses the unchanged incident beam for four intermediate images, 100,000× camera imaging, diffraction at 50 mm, paired Si [110] exposures and three full GUI views.

The [current dual-gap B working point](nanoprobe/dual_core.md) includes complete FEM views to the screen and camera, four independent source scrambles, 128-group wave probes and Si [110] HAADF counts. See the [electron gun](nanoprobe/normal_gun.md) for the exit distribution and the [previous B tune](nanoprobe/dual_halo.md) for the preceding comparison.

The [full-bandwidth Normal correction](nanoprobe/normal_geometry.md) uses the installed magnetic circuits and the 100 µm C2 opening. It compares matched 128-group wave probes, geometric orders, third and sixth harmonics, distant sidelobes and all four measured column waists.

The [Normal C50 and focus study](nanoprobe/normal_focus.md) constrains the individual sixth, seventh and eighth geometric degrees and measures the effect of an isolated series objective current adjustment through focus.

The [Normal halo study](nanoprobe/normal_halo.md) covers the optional tecnai currents and a paired Si [110] scan with and without vacuum peak registration. [Reproduce the GUI and backend beam](hard_edge_lens_fem.md#reproduce-the-default-normal-beam) or review the [previous 100,000-launch validation](nanoprobe/normal_default_100k.md). The [higher-statistics study](nanoprobe/normal_sixfold.md) compares 128-group waves before and after the earlier objective trim.

The [installed C1/C2 study](nanoprobe/installed_c12.md) covers shared-gap field responses, independent adjustments, measured crossovers and Microprobe camera frames.

See [Large Angle aberration correction](nanoprobe/large_angle_correction.md) for the matched launch comparison and independent 16,384-launch check at fixed currents.

The [higher-order Large Angle fit](nanoprobe/large_angle_higher_order.md) includes the independent 65,536-launch comparison, fitted aberrations and crossover positions.

The [threefold and chromatic study](nanoprobe/large_angle_threefold.md) compares propagated wave intensities, current containment, single-electron symmetry and separate source and downstream energy responses.

The [Large Angle Cc and sidelobe study](nanoprobe/large_angle_cc.md) measures the fixed-exit focal derivative, compares wave D50 and D95 on 131,072 matched launches and quantifies the loss of transmitted current.

The [current-preserving Large Angle study](nanoprobe/large_angle_flux.md) fixes both condenser drives and apertures, divides the chromatic response into six axial intervals and compares wave probes on two matched launch populations.

The [experimental objective-gap study](nanoprobe/large_angle_objective.md) shows the axial field and wall reversal, compares chromatic response at equal paraxial focus and measures the distant halo on 524,288 matched launches.

The [objective coil FEM study](nanoprobe/large_angle_coil.md) replaces the prescribed wall field with finite winding sections. It compares both designs at equal integration steps and checks magnetic mesh sensitivity, probe containment, and distant sidelobes.

The [Large Angle geometric correction](nanoprobe/large_angle_geometric.md) compares orders five through nine, threefold residuals and distant sidelobes with the same 2.85 µm C2 aperture and identical transmitted electrons. It includes the matched 128-channel probes and objective field profiles.

The [C83, C90 and outer-current study](nanoprobe/large_angle_outer.md) compares two fixed Large Angle settings on 2,097,152 matched launches. It includes the threefold residual, integrated outer current, peak density and independent continuous-disk calculation.

The [Si [110] TEM camera study](nanoprobe/tem_camera.md) compares real-space imaging and diffraction on a shared exit wave. The linked TIFFs contain the full simulated electron counts.

The [installed linear projector](nanoprobe/installed_projector.md) shows all four original pole sections, field widths and independent calibrations at two mesh pitches. The [compact geometry trial](nanoprobe/projector_shape.md) compares pole shapes at equal isolated field strength. The [nonlinear projector study](nanoprobe/projector_bh.md) covers coupled B–H calibration, symmetric launches and mesh sensitivity.

Use [projector calibration and Si detector counts](nanoprobe/projector_validation.md) for diffraction, imaging and HAADF reception. See [illumination controls and validation](nanoprobe/illumination_validation.md) for the upstream beam and its crossovers.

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
