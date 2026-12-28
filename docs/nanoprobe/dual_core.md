# Normal B at 300 kV with four source scrambles

[Installed drives](../../configs/physics/dual_gap.json) · [Starting drives](data/dual_core/start.json) · [Insert and field model](dual_gap.md) · [Electron source](normal_gun.md) · [Previous study](dual_halo.md)

The selected w7 setting reduced wave D50 by 0.63 pm, D95 by 0.46 pm and FWHM by 0.18 pm relative to the matched four-scramble baseline. Specimen current rose in every scramble. The threefold geometric residual fell by 23.78% and the Si [110] HAADF midpoint dip rose from 49.07% to 56.13%. The halo result is mixed. Current beyond 1 nm fell by 0.10%, while the brightest remote peak rose by 3.81%.

## Illumination and projection

This section records the projection at commit `afc04e5`. The [updated projection study](project_b2.md) keeps the w7 incident field and replaces the imaging and diffraction calibrations. Use `--baseline` on the projector trace to reproduce the old calibration.

| Default 100,000 launches, seed 1249 | Previous B | Retuned B |
| --- | ---: | ---: |
| C1 current (A) | −7.27443176311454 | −7.274313999360218 |
| C2 current (A) | −1.012 | −1.013 |
| Current per series objective pack (A) | −11.95843905 | −11.96182210 |
| Gun exit trajectories | 87,662 | 87,662 |
| Through C2 / reaching the specimen | 76,578 / 76,578 | 76,584 / 76,584 |
| Specimen current (pA) | 769.757 | 770.247 |
| Geometric α95 (mrad) | 29.432 | 29.558 |
| Geometric D50 / D95 (pm) | 147.98 / 644.21 | 147.20 / 638.93 |
| Geometric RMS radius (pm) | 152.12 | 152.55 |
| Column crossovers | 4 | 4 |

The split return insert, common inner tube, C1 and C2 shells, objective poles and source stayed fixed. The linear field calculation neglects heating and saturation. The beam retains the 15 µA tip current and 1,000 / 100 / 4,000 µm apertures. Each launch carries its absolute current through the physical stops. No phase plate or energy selection was used. The search held the chromatic response fixed in the geometric steps. The final waves include the full transmitted energy distribution.

The four column waists lie near 599.03, 1034.02, 1212.03 and 1502.00 mm from the tip. A gun crossing occurs upstream. The [GUI handoff audit](data/dual_core/gui-check.json) compares the CPU replay with the independent 100,000-launch transport and verifies the source IDs and weights. All 76,584 ray IDs, parent IDs, absolute currents, energies, specimen states and axial fields matched exactly. The upstream entrance records differ slightly in precision, so the complete landing archives have different digests.

![Full Normal beam from tip to fluorescent screen](data/dual_core/Ray-Diagram.png)

![Full Normal beam from tip to camera in imaging mode](data/dual_core/Ray-Diagram-Imaging.png)

The [screen paths](data/dual_core/screen-paths.npz) and [camera paths](data/dual_core/camera-paths.npz) retain every open-beam landing coordinate, source ID and weight, plus 64 display paths. Sort by source ID for comparisons because the display subset comes first. Both receivers collected all 76,584 rays in their separate runs. At the camera the current-weighted radii about the optical axis at 50% and 95% were 1.0694 and 2.9365 mm. They describe the projected open beam with its full angular spread. They do not measure the specimen probe or a TEM wave point spread function.

The two full FEM views use separate calibrated projection currents. The illumination remains unchanged. Amber markers show images of the specimen. Each projection continues the same displayed electrons beyond the specimen. See the [screen ledger](data/dual_core/screen-projection.json), [camera ledger](data/dual_core/camera-projection.json) and [two-axis pencil tests](data/dual_core/projector.json).

In imaging mode three intermediate images lie at 1711.986, 2099.131 and 2365.001 mm. The cumulative absolute magnifications are 54.71×, 84.63× and 2189.53×. IL and P1 bracket a diffraction plane at 2115.399 mm. At the camera, two paraxial test points separated by 0.2 nm give 100000.0016×. The 30 mrad ray launched from the specimen centre lands 3.081 mm off axis. This single-ray displacement illustrates the finite-angle error that a paraxial magnification test cannot detect. The diffraction setting has two intermediate specimen images and a 50.000 mm paraxial camera length at the fluorescent screen. See [conjugate conditions and pixel sampling](projector_validation.md).

## Selecting the relay

The [C1/C2 scan](data/dual_core/pencil.json) varied C2 and solved for C1 on the starting slope-to-height branch at the 765 mm foil. The estimated paraxial current gain served only to nominate the pair. The physical C2 aperture determines transmission in every full trace.

The [relay search](../../tools/nanoprobe_total_field/dual_threefold_fit.py) used 3,072 antipodal pairs from the 100,000 training launches. A measured pupil transferred the local position and angular response to the remaining accepted rays. A 16-group quadratic approximation and a 128-group phase derivative guided the current changes. The objectives included geometric orders 5–9, the threefold residual, disk currents, a peak-centred half-height ring and remote lobes. A [second search](../../tools/nanoprobe_total_field/dual_core_fit.py) also minimized a two-site overlap estimate. Only independent multislice counts were used to evaluate HAADF resolution.

The [shortlist](data/dual_core/shortlist.json) preserves nine settings. The following pilot used 512 × 512 pixels at 12 pm pitch with 128 energy groups on the same training launch. The first two widths are current diameters and FWHM measures the central peak.

| Pilot | D50 (pm) | D95 (pm) | FWHM (pm) | Threefold RMS (pm) | Current beyond 1 nm (pA) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous B | 156.707 | 779.469 | 51.486 | 17.226 | 5.2802 |
| ag4 | 155.819 | 779.809 | 50.957 | 16.121 | 5.2823 |
| ca1 | 156.592 | 777.723 | 51.263 | 15.232 | 5.2818 |
| ca4 | 156.767 | 778.845 | 51.259 | 15.996 | 5.2623 |
| w7 | 156.076 | 778.749 | 51.078 | 13.130 | 5.2783 |

The narrowest pilot, ag4, missed the D95 constraint. The lowest pilot outer current, ca4, came with a wider D50. The selected w7 reduced all three pilot widths and had the smallest threefold geometric residual among these finalists. The operating point is a local solution.

## Paired 128-group verification

![Wave probes, encircled currents, geometric orders and detector profiles](data/dual_core/comparison.png)

Each setting used four scrambled Sobol populations of 131,072 weighted base launches. A rotational symmetry check through 860 mm permits 16 correlated azimuths per launch. Each surviving orientation is traced separately through the non-axisymmetric relay. The 8,388,608 quadrature trajectories per setting come from 524,288 base launches. The populations each represent the full source current, so their currents are averaged. The previous three sets of unchanged starting rays were reused after checking the field, gun and landing file digests. A fourth set was traced at the starting point. The new setting was retraced with all four sets. Both wave reconstructions were recomputed.

| 128-group wave verification | Previous B | Retuned B |
| --- | ---: | ---: |
| Current at the specimen, seed 29041 (pA) | 775.182 | 775.539 |
| Current at the specimen, seed 36960 (pA) | 771.957 | 772.152 |
| Current at the specimen, seed 44879 (pA) | 772.184 | 772.362 |
| Current at the specimen, seed 52798 (pA) | 773.826 | 774.021 |
| Specimen trajectories | 6,427,840 | 6,428,064 |
| Specimen current (pA) | 773.287 | 773.519 |
| Wave α95 (mrad) | 29.379 | 29.499 |
| D50 (pm) | 157.59 | 156.95 |
| D95 (pm) | 775.98 | 775.52 |
| FWHM (pm) | 51.09 | 50.90 |
| Geometric orders 5–9 RMS (pm) | 42.519 | 42.005 |
| Peak density beyond 1 nm (pA/nm²) | 2.5494 | 2.6466 |
| Current beyond 1 nm (pA) | 5.2121 | 5.2070 |
| Fraction of current beyond 1 nm | 0.67401% | 0.67315% |
| Current beyond 0.5 nm (pA) | 21.2420 | 21.1372 |
| Current beyond 2 nm (pA) | 2.1022 | 2.1069 |
| Minimum effective trajectories per channel | 5,637.6 | 5,637.6 |

| Geometric RMS and intensity harmonics | Previous B | Retuned B |
| --- | ---: | ---: |
| Order 5 (pm) | 42.46651 | 41.95279 |
| Order 6 (pm) | 0.18175 | 0.06872 |
| Order 7 (pm) | 1.74564 | 1.74064 |
| Order 8 (pm) | 0.01108 | 0.01188 |
| Order 9 (pm) | 1.17820 | 1.16358 |
| Threefold geometric residual (pm) | 17.263 | 13.159 |
| Sixfold geometric residual (pm) | 38.030 | 39.617 |
| Intensity third harmonic | 7.753% | 8.415% |
| Intensity sixth harmonic | 2.989% | 2.975% |

| Sensitivity at the original azimuths | Previous B | Retuned B |
| --- | ---: | ---: |
| Specimen trajectories | 401,740 | 401,754 |
| Specimen current (pA) | 773.287 | 773.519 |
| Wave α95 (mrad) | 29.374 | 29.497 |
| D50 (pm) | 157.20 | 156.57 |
| D95 (pm) | 775.27 | 774.29 |
| FWHM (pm) | 51.45 | 51.27 |
| Geometric orders 5–9 RMS (pm) | 42.586 | 42.074 |
| Peak density beyond 1 nm (pA/nm²) | 2.8709 | 3.0745 |
| Current beyond 1 nm (pA) | 5.3048 | 5.2922 |

The primary reconstruction sums 128 current-weighted intensities incoherently on a 1536 × 1536 grid at 4 pm pitch. The ray map, phase and energy-response orders are 9, 12 and 3. Continuous Fourier disk integrals give the diameters about the current centroid and the integrated current outside a **radius** of 1 nm. The remote peak is the largest sampled current density there. FWHM is the median first half-height chord through the main peak over 48 directions. The semiangle encloses 95% of the current. Geometric RMS displacements are mean-energy orthogonal polynomial residuals. They differ from individual polar aberration coefficients and from intensity harmonics.

All 128 channels contributed, with no sampling warnings in the pooled waves. Each setting had 8,448 CPU reference traces checked against CUDA FP64. The maximum difference at path checkpoints was zero. The geometric D95 on the pooled beam rose from 639.63 to 640.25 pm. The non-increase constraint applies to the wave D95 on the matched pooled beam.

Orders 5–9 combined fell by 1.21%. Orders 5, 6, 7 and 9 decreased, while the small eighth order grew. The geometric threefold residual fell, but the intensity third harmonic and the geometric sixfold residual increased. Outer current improved at 0.5 and 1 nm and increased by 0.0047 pA at 2 nm. The small reductions in probe width and integrated current are simulation results at fixed model settings.

The [ca1 drive set](data/dual_core/ca1.json) gave the smaller [pooled D95](data/dual_core/ca1-wave.json) of 774.61 pm, with a 157.41 pm D50, 51.13 pm FWHM and a 2.5469 pA/nm² remote peak. Its 5.2164 pA beyond 1 nm and FWHM both exceeded the starting values. The selected w7 prioritizes the simultaneous decrease in core width and outer current subject to the D95 limit.

The sensitivity check retains each base launch at its original azimuth and restores its full weight. It uses 1280 × 1280 pixels at 6 pm pitch with map, phase and energy orders 10, 14 and 5. This tests numerical sensitivity with the same source draws.

The [individual reconstructions](data/dual_core/per_seed.json) use each scramble's full set of transmitted azimuths on a 768 × 768 grid with 8 pm pitch and 128 energy groups. Each difference below is retuned minus previous. These paired estimates share the same physical source archive. All four give smaller widths and less outer current, with a higher local maximum outside 1 nm.

| Seed | ΔD50 (pm) | ΔD95 (pm) | ΔFWHM (pm) | ΔI beyond 1 nm (pA) | ΔPeak beyond 1 nm (pA/nm²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29041 | -0.4970 | -0.6351 | -0.1261 | -0.0103 | +0.0538 |
| 36960 | -0.6563 | -0.5287 | -0.1084 | -0.0125 | +0.0308 |
| 44879 | -0.6948 | -0.6376 | -0.0474 | -0.0077 | +0.1500 |
| 52798 | -0.6298 | -0.5596 | -0.0833 | -0.0084 | +0.1651 |

[Previous wave](data/dual_core/wave_before/report.json) · [Retuned wave](data/dual_core/wave_after/report.json) · [Comparison](data/dual_core/comparison.json) · [Original azimuths before](data/dual_core/unrotated_before.json) · [Original azimuths after](data/dual_core/unrotated_after.json)

## Si [110] HAADF

![Counted Si doublets and central profiles at matched dwell times](data/dual_core/haadf/after/comparison.png)

| HAADF measurement | Previous B | Retuned B |
| --- | ---: | ---: |
| Vacuum correction x, y (pm) | +19.039, +11.020 | +24.276, +11.305 |
| Incident electrons | 1,388,489,413 | 1,389,344,396 |
| Blocked electrons | 30,337 | 30,278 |
| Missed electrons | 1,387,388,586 | 1,388,233,737 |
| Unresolved electrons | 38,948 | 39,045 |
| Detected electrons | 1,031,542 | 1,041,336 |
| Detected current (pA) | 0.57187 | 0.57730 |
| Left / midpoint / right | 9,978 / 4,775 / 9,375 | 10,624 / 4,372 / 9,966 |
| Observed dip | 49.07% | 56.13% |
| Dip from expected counts | 48.16% | 55.93% |
| Single-scan interval | 46.31% to 49.95% | 54.34% to 57.47% |
| Nominal spacing (pm) | 136.093 | 136.093 |
| Both sites above all eight neighbours | True | True |

The scan uses the default 100,000-launch specimen distribution. Three current-weighted energy groups feed a separate multislice calculation. The 128-group probe study above uses the four larger populations. Both scans cover 17 × 17 positions at 17.012 pm spacing, 1 ms dwell per site and shot seed 4721. The calibrated annulus accepts 40.01–123.81 mrad at a 50 mm camera length. The specimen model comprises four elastic slices through 0.769856 nm of Si. The 768 × 768 grid has 4 pm pitch. A common shift from the vacuum probe peak defines the scan origin before the specimen. There is no fitted image translation.

The count at each pixel is the number of simulated Poisson events that reach the annulus after scattering and transport. Unresolved, blocked and missed electrons remain in the dose ledger. All 289 positions were recounted from the individual momentum channels. For an independent check on shot noise, each mode also retains the probability of detection and the spectra at the two nominal column sites and midpoint. The expected dip is one minus the expected midpoint count divided by the smaller expected site count. A 65,536-draw Poisson calculation gives the central 95% interval for one scan at these fixed sites. It excludes uncertainty in the illumination, sample and propagation model.

The observed dip rose by 7.06 percentage points. The change in the expected dip was 7.77 percentage points. Both sites are strict two-dimensional maxima at the nominal positions on this raster. The ca1 alternative gave 55.81% measured and 55.83% expected. The small difference between the two new scans is well within the variation predicted from shot noise alone. The probe and current comparisons determine the choice between them.

The separate geometric filter still fails. The 638.93 pm geometric D95 and 152.55 pm RMS radius exceed the 136 pm and 68 pm limits. A strong narrow peak can separate a particular pair of columns while the integrated probe remains broad. This thin-sample STEM test assumes ideal collection efficiency, omits phonons and readout noise, and infers pupil support from the sampled directions. The scan does not independently verify the physical aperture edge. These observations establish neither a general resolution limit nor TEM camera resolution.

[Starting count audit](data/dual_core/haadf/before/resolution.json) · [Selected count audit](data/dual_core/haadf/after/resolution.json) · [Alternative count audit](data/dual_core/haadf/ca1/resolution.json)

## Reproduction

Install the [pinned Windows dependencies](../hard_edge_lens_fem.md#reproduce-the-default-normal-beam) and run from the project root. The [paired driver](../../tools/nanoprobe_total_field/verify_dual_halo.py) launches fresh workers in sequence. It generates a new gun cache per seed and verifies that same cache for the paired retuned run. Full transport files are generated locally. Allow several GB of temporary storage and ample time for the full study.

```powershell
$py = ".\.venv\Scripts\python.exe"
$tools = "tools/nanoprobe_total_field"
$out = "tmp/dual-core-" + [guid]::NewGuid().ToString("N")
& $py "$tools/verify_dual_halo.py" $out --four
```

Use `--dry-run` to inspect commands or add `--cuda` with the optional CuPy FP64 backend. These results used GPU acceleration with CPU cross-checks for transport and multislice. For the shorter default scan use `tools/verify-normal.ps1`. To repeat the individual scramble sensitivity measurements or run an exploratory relay search after the paired verification, use fresh output locations.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
& $py "$tools/dual_seed_check.py" $out
$inputs = @("--start", "docs/nanoprobe/data/dual_core/start.json", "--gun-cache", "$out/gun1249.npz", "--pupil", "$out/before/1249")
& $py "$tools/dual_threefold_fit.py" "$out/threefold" @inputs --branches w7
& $py "$tools/dual_core_fit.py" "$out/alternatives" @inputs --branches ca1 ca4 ag4
```

Use the committed settings for cross-machine replay. Repeating the w7 search in a fresh process reproduced the condenser pair and changed some downstream drives by up to 8.51 µA. The optimizer uses numerical derivatives and a constrained nonlinear solve. Its output is a new proposal. The search leaves the installed configuration untouched.
