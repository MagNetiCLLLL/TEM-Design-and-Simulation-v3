# Nanoprobe Normal relay optimisation

**Historical v2 study.** The active trial now uses [v3 column transport and currents](nanoprobe_hexapole_validation.md). The archived [v2 record](data/nanoprobe_relay_validation.json) retains the original trial settings. Running these commands with the current code evaluates v3.

11 December 2026 · 300 kV · Hard-Edge Lens FEM · linear iron · zero scan

**Use the relay trial as a simulation candidate.** With the same two independent sets of 4096 launches each, the mean geometric RMS radius fell from 17.28 to 4.33 nm and the mean D95 diameter from 65.96 to 15.08 nm. The two runs transmitted the same numbers of particles and the same current before and after the adjustment. The source image remains about 66 mm downstream of the nominal virtual DP12 plane.

## Using the candidate

Select **Nanoprobe Normal** in the FEM ray diagram. Open the field rebuild dialog and select **Load relay trial**. The editor previews the signed currents. Cancel to discard them or choose **Solve fields and trace** to create a separate working point. The original working point and C1 aperture control remain unchanged in excitation. The trial is unavailable on the C1 control because its electrode solution differs. The dialog retains manual edits.

The [trial file](../../configs/operating_modes/hard_edge_fem/nanoprobe/relay-trial.json) binds the excitation changes to the original field solution, per-winding response, electrode request, source and interpolation version. Both objective windings are in series. The comparisons below use linear superposition on the same mesh. A fresh independent 3D magnetic solve with the new excitation has yet to be compared with this prediction.

## Matched full-column validation

The emitting tip, 15 µA source current, apertures, geometry and magnetic basis were fixed. Angular samples 60–63 were excluded from fitting. The 1024-launch runs check sampling sensitivity. The summary above averages the two 4096-launch results without pooling their percentiles. Each arrow compares the original and trial currents using the **same corrected transport**.

| Seed | Launches | Arrivals, both | pA, both | RMS radius, nm | D95, nm | α95, mrad |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 1024 | 370 | 134.23 | 18.83 → 4.39 | 70.09 → 15.75 | 28.71 → 28.65 |
| 61 | 1024 | 342 | 123.78 | 17.17 → 4.35 | 69.55 → 15.88 | 28.14 → 28.13 |
| 62 | 4096 | 1408 | 136.74 | 17.46 → 4.25 | 66.36 → 15.15 | 28.70 → 28.63 |
| 63 | 4096 | 1410 | 143.25 | 17.09 → 4.42 | 65.56 → 15.01 | 28.39 → 28.40 |

RMS is current weighted about the centroid. D95 is twice the current-weighted 95th percentile radius. α95 uses the arctangent of the slope magnitude relative to the mean slope. The two larger runs have effective weight counts of 375 and 309 rays. The angular study holds the empirical radius and momentum distribution fixed. It does not establish emission-model convergence, mesh convergence, a calibrated aperture angle or wave-optical resolution.

The local projected RMS minima were +14 and +26 nm downstream of the specimen on seeds 62 and 63. The D95 minima were −61 and −88 nm upstream. These tangent estimates have different optima. Through-focus transport would be needed to determine the best physical plane for a selected imaging criterion.

## Separating model repair from current tuning

1. **Round magnetic field.** The old calculation interpolated the axial and radial components independently. The exported central difference at a short fringe could disagree with the derivative of the interpolated axial field. The new calculation integrates the azimuthal mean of Bz in squared radius to obtain the azimuthal vector potential, then uses its negative axial derivative for the round radial field at each Runge–Kutta evaluation. Only the azimuthal mean of the radial field is replaced. Particle, principal-ray and single-electron traces use the same correction. The original magnetic solution stays intact.
2. **Original currents.** On seeds 52 and 53, the old interpolation gave 30.13 and 30.83 nm RMS. The flux correction alone gave 17.63 and 18.04 nm. This change corrects the simulation and must be excluded from the gain attributed to tuning. Both 100,000-seed archived displays were refreshed by retracing the column from their unchanged, identity-checked gun endpoints. Those fixed displays still have only 38 specimen arrivals and 4.07 effective rays. Their 21.67 nm RMS is a different sampling result.
3. **Joint adjustment.** A coarse search on a current-stratified subset of seed 51 provided the starting estimate. The last fit used all 364 surviving rays from that seed's 1024 launches. It combined TL12, Mini, both objective packs, QPol, HP1, HP2, HPol and HPC. The objective penalised centroid-relative displacements and changes in each ray's slope magnitude (12 nm per mrad). TL12 and Mini fractional changes were regularised. A smaller spot obtained by collapsing the angular cone was discarded. The fit reached its five-evaluation refinement budget. The bounds and weights are exploratory numerical choices. No optimum or hardware limits are inferred.
4. **Step check.** With the same incident states at 1103 mm, halving the downstream integration step on seeds 52 and 53 moved individual arrivals by at most 0.0052 nm. The largest change in RMS was 0.00060 nm and in D95 was 0.0061 nm. This check excludes the upstream field, interception decisions and FEM discretisation.

## Constraints still worth checking

- The HP2 image is −0.12688 mm from HP1 with a magnification magnitude of 0.999938. The HP1 image is +0.29254 mm from the radial coma-free plane at the configured 20 mrad test angle. Both satisfy the existing project tolerances. The coma test now solves the complete four-dimensional map, including cases where its position-per-angle block is singular.
- The TL22/TL21 midpoint image falls at 1449.964 mm, or **+65.964 mm** from the virtual DP12 reference. On both held-out seeds 52 and 53 the finite-bundle waist was at 1450.765 mm. Both runs have the expected counts in all four surveyed intervals from TL22 exit to the surface. The upper scan coil overlaps the TL12 field. With zero scan drive there is no measurement of the actual pivot. Do not force a zero nominal offset without modelling the two scan-coil responses.
- The separate C1/C2 diagnostic maps two paraxial launch conditions from the gun exit onto the C2 foil, using the dimensionless row [A, B/L] with L = 315 mm. The two-current Jacobian has a condition number of about 44,766 in this scaling. A +0.05 A C2 perturbation is nearly cancelled by −0.08954 A at C1. This describes the near-axis transfer on the installed shared gap. It cannot establish independent control of current and focus at the specimen. Geometry, gun, C1, C2, C3 and ADL were held fixed throughout the trial.

## Reproduction

Run from the repository root in PowerShell. Commands run sequentially. The full calculations use CPU workers. Leave sufficient memory and other host headroom during the run.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '4'
$python = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$trial = 'configs/operating_modes/hard_edge_fem/nanoprobe/relay-trial.json'
$out = (New-Item -ItemType Directory -Path ('tmp/relay-' + [guid]::NewGuid())).FullName
& $python "$tools/condenser_response.py" "$out/condenser.json" --subdivisions 8
& $python "$tools/conjugacy.py" "$out/conjugacy.json" --relay $trial
& $python "$tools/sampling_study.py" "$out/nominal.json" --budgets 1024 4096 --repeats 2 --seed 60
& $python "$tools/sampling_study.py" "$out/trial.json" --budgets 1024 4096 --repeats 2 --seed 60 --relay $trial
& $python -m unittest discover -s tests
```

To explore a new fit from the packaged candidate, the command below creates a separate trial file. Its output is a training result. Recheck conjugacy and held-out launches with the new file before interpreting it.

```powershell
& $python "$tools/relay_fit.py" "$out/next.json" --start $trial --seed 51 --budget 1024 --evaluations 5
```

The [numerical validation record](data/nanoprobe_relay_validation.json) contains the paired measurements, field identities, axial response, relay images and step checks. The [optical review](nanoprobe_optical_review.md) describes the hardware references and earlier interpolation.
