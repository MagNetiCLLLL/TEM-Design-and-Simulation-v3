# Nanoprobe Normal at 300 kV with a regular near-axis field

11 December 2026 · Hard-Edge Lens FEM · linear iron · zero scan drive

**The new relay trial predicts a geometric RMS radius of 0.165 nm and a D95 diameter of 0.647 nm at the upper specimen surface.** These are means of two independent angular scrambles with 4096 launches each. The archival working point retains its original currents. The [trial excitation](../../configs/operating_modes/hard_edge_fem/nanoprobe/relay-trial.json) is a separate simulation candidate. The [measurement record](data/nanoprobe_hexapole_validation.json) contains individual results and the identities of the inputs.

## Where to see the trial

Open **Nanoprobe Normal** in the FEM ray diagram, open the field rebuild dialog and select **Load relay trial** to inspect the currents. Cancel to discard them. **Solve fields and trace** creates a separate working point. Both objective packs are in series. The C1 aperture control has a different electrode solution and cannot accept this trial.

The saved Normal and C1 control views still use the original drives. Both columns were retraced from the original 100,000-launch gun files after checking source, field, electrode and archive identities. Respectively 32,258 and 6,236 passed the gun, but only 38 reached the sample in each case. Their effective weight count is 4.07. Both views give ~21.18 nm RMS with those sparse endpoints. Use the independent angular study for comparisons.

## Matched full-column check

All settings except the indicated winding currents and interpolation were fixed. Each 4096-launch row below averages runs 62 and 63. The two sets have 1408 and 1410 arrivals and effective weight counts of 375.4 and 309.1. The earlier result is the [archived v2 calculation](data/nanoprobe_relay_validation.json). Both v3 cases were run from the tip.

| Transport | Excitation | RMS radius, nm | D95 diameter, nm | α95, mrad | Current, pA |
| --- | --- | ---: | ---: | ---: | ---: |
| v2 | Previous trial | 4.335 | 15.080 | 28.51 | 140.00 |
| v3 | Previous trial | 4.659 | 19.873 | 28.53 | 140.00 |
| v3 | New trial | 0.165 | 0.647 | 28.54 | 140.00 |

The old excitation produced a larger spot after the field correction. At fixed v3 transport, refitting the currents reduced RMS by 96.45% and D95 by 96.75%. The four matched sets retained the same arrival counts and represented currents. Their unchanged apertures and similar α95 argue against a gain obtained by clipping the outer beam.

| Seed | Launches | Arrivals | Current, pA | RMS, nm | D95, nm | α95, mrad | RMS minimum Δz, nm | D95 minimum Δz, nm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 1024 | 370 | 134.23 | 0.1679 | 0.7024 | 28.78 | -0.447 | +3.570 |
| 61 | 1024 | 342 | 123.78 | 0.1506 | 0.5641 | 28.19 | -1.372 | -2.224 |
| 62 | 4096 | 1408 | 136.74 | 0.1668 | 0.6554 | 28.70 | -0.581 | +2.368 |
| 63 | 4096 | 1410 | 143.25 | 0.1642 | 0.6384 | 28.38 | +0.006 | +2.552 |

Weights are the represented current. RMS is about the centroid, D95 is twice the weighted 95th percentile radius and α95 uses the arctangent of the slope magnitude relative to the mean slope. Offsets are local tangent estimates from the upper specimen surface at 1599.2 mm, positive downstream. Optimising RMS and optimising D95 can select different planes. The angle percentile cannot calibrate a diffraction-disc edge. None of these numbers demonstrates atomic resolution or Si [110] contrast.

## Why the previous search stalled

The bore grid has a radial pitch of 144 µm. Much of the beam in the two main hexapoles lies inside its first cell. In an axially uniform m = 3 test, the cylindrical finite difference equation reproduces a potential proportional to r³ + h²r/8. The original radial derivative adds another h² error. At the first ring these two effects overestimate radial and tangential amplitudes by 37.45% and 12.46%, respectively. A pure hexapole then acquires an unwanted Cartesian angular sideband.

- The transport evaluator extracts the complex third harmonic of the tangential field, removes the known leading bias at fixed vacuum wall potential and differentiates r³g(r²). It adds the change in the radial derivative to the existing field to retain the original edge impulse. The axial harmonic is scaled consistently. The gun overlap and the directly sampled outer ring are excluded. A stencil marker or a verified legacy table checksum selects this operation. The raw FEM solution and winding tables are unchanged.
- After round-field flux matching at the integration nodes, the evaluator reconstructs Cartesian components using regular angular harmonics through degree five. It uses the axis and three surrounding rings. The transition to the outer periodic cubic runs from 1.15 to 1.85 radial cells, with zero blend derivative at either end. The polynomial order and blend are numerical choices. Particle bundles, principal rays, single electrons and current fitting use the same evaluator.
- The independent [cylinder benchmark](../../src/temsim/physics/hexapole_stencil.py) recovers the uniform field to floating point precision. For a 10 mm axial wavelength, first-ring amplitude errors fall to about 0.43% radial and 0.46% tangential. At 2 mm the residual is still substantial. The solver retains finite axial pitch and the original window impulse. Exact non-axisymmetric flux closure and convergence of the 3D magnetic field remain unverified.

## How the trial was selected

A 2048-launch training population (seed 71) supplied 698 surviving states at 1108 mm. The search kept the upstream optics, apertures and geometry fixed. It varied TL12, Mini, the objective pair, both QPol components, HP1, HP2, HPol and HPC on the verified linear winding basis. A preliminary fit corrected the third harmonic. Subsequent fits used a local Cartesian expansion, first on 64 and then on 128 cumulative-current strata. The final least-squares run used nine evaluations, a 1.5 nm/mrad penalty for changing individual slope magnitudes and a penalty on TL12 and Mini fractional changes. Its evaluation budget was exhausted. No optimum, winding safety limit or saturation model was inferred.

The complete production integrator then checked the candidate from the emitter on seeds 60–63. The maximum step was also halved downstream of 1108 mm for two further 2048-launch samples (72 and 73) using fixed incident states. Their original RMS radii were 0.189 and 0.222 nm. The greatest absolute changes were 0.00064 nm in RMS, 0.0081 nm in D95 and 0.0048 nm for an individual landing. This only tests the downstream integrator. The angular scrambles preserve the empirical joint source distribution of radius and energy.

A separate numerical check increased the near-axis expansion to degree seven, using one additional ring on the same grid. The largest RMS change was 0.000040 nm and the largest landing displacement was 0.00085 nm. This checks sensitivity to truncation of the expansion, leaving radial mesh error untested.

## Optical requirements and remaining limits

| Check | Candidate result | Interpretation |
| --- | --- | --- |
| HP2 image at HP1 | −0.12615 mm, magnification magnitude 0.999914 | Passes the existing ±0.5 mm and ±0.02 checks |
| HP1 image relative to the nearest radial coma-free plane | +0.45258 mm at 20 mrad and 1 mrad tilt | Passes the configured check with 0.04742 mm to the boundary |
| Additional coma probes | +0.44576 mm at 28.54 mrad and +0.44435 mm at 30 mrad | Diagnostics only. The accepted angle in the configuration stays at 20 mrad |
| Doublet midpoint image relative to virtual DP12 | +65.92981 mm, image at 1449.92981 mm | Scan drive was zero. A calibrated pivot still needs both scan-coil responses |
| Sampled bundle minima on seeds 72 and 73 | 1208.254 and 1451.005 mm | All four surveyed counts agree with the design. The minima and conjugate images are different measurements |

The [manual review](nanoprobe_optical_review.md) explains why a weak C2 and a virtual intermediate image are compatible with Probe Normal. Keep separate checks for the real beam envelope, source conjugacy, pivot and angular calibration. The [independent C1/C2 geometry comparison](condenser_geometry_study.md) favours testing a split pole cartridge with the original outer yoke. Its 2D paraxial condition number at (−10, 0) A is about 10 versus 41,398 for the shared gap. This trial retains the installed shared gap. A new 3D solve and a full-column current sweep would be needed to qualify a different geometry.

The relay result uses superposition of the individual windings on one linear FEM solution. It is sensitive to excitation accuracy and unmodelled errors. A new mesh, independent 3D solution, measured source distribution and coherent imaging calculation remain necessary before interpreting the geometric spot as instrument performance.

## Reproduction

From the repository root, run each command sequentially in PowerShell. The angular study runs from the original tip distribution. The second command includes the two additional coma probes.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$python = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$trial = 'configs/operating_modes/hard_edge_fem/nanoprobe/relay-trial.json'
$out = (New-Item -ItemType Directory -Path ('tmp/hexapole-' + [guid]::NewGuid())).FullName
& $python "$tools/sampling_study.py" "$out/new.json" --relay $trial --budgets 1024 4096 --repeats 2 --seed 60
& $python "$tools/conjugacy.py" "$out/planes.json" --relay $trial --coma-angles 28.54 30
& $python -m unittest discover -s tests
```

To reproduce the old-current control on v3, extract the validated diagnostic trial embedded in the new measurement record and use the same angular scrambles.

```powershell
$record = Get-Content -Raw -Encoding utf8 'docs/nanoprobe/data/nanoprobe_hexapole_validation.json' | ConvertFrom-Json
$json = $record.full_column.previous_currents.relay_trial | ConvertTo-Json -Depth 12
[System.IO.File]::WriteAllText("$out/old-currents.json", $json)
& $python "$tools/sampling_study.py" "$out/control.json" --relay "$out/old-currents.json" --budgets 1024 4096 --repeats 2 --seed 60
```
