# Normal at 300 kV with 100,000 launches

The earlier [sixfold and halo beam](data/normal_sixfold/relay.json) delivers **137.105478 pA** to the specimen. The 100 µm C2 aperture, C1 and C2 excitation, objective, correction windings and full source bandwidth are unchanged from the [sixfold and halo fit](normal_sixfold.md). The calculation uses no phase plate or energy filter. The gun has one crossing and the column has four. Increasing the sampling resolves the launch-count failure. The geometric diameter and RMS radius still exceed the Si [110] limits.

![Geometric and wave containment, energy dependence, Si [110] detector image and central scan](data/normal_sixfold/check_100k/comparison.png)

## From the tip to the specimen

The [previous preview](data/normal_sixfold/preview/result.json) and [new trace](data/normal_sixfold/default_100k/result.json) use angular quadrature over the same empirical tip source. Each accepted trajectory retains its absolute current. The source integrates to 15 µA in both cases. Current at a stop is the sum over surviving trajectories. The number of traced samples alone cannot determine this current.

| Quantity | Previous preview | New default |
|---|---:|---:|
| Emitted trajectories | 4,096 | 100,000 |
| At gun exit | 3,596 | 87,662 |
| Through C2 and at specimen | 1,422 | 34,316 |
| Effective weighted arrivals | 311.1 | 9,388.6 |
| Effective source pairs | 125.3 | 316.1 |
| Specimen current (pA) | 143.635 | 137.105 |
| Geometric D50 (pm) | 112.91 | 111.41 |
| Geometric D95 (pm) | 498.72 | 436.36 |
| Geometric RMS radius (pm) | 111.18 | 112.29 |
| α95 (mrad) | 29.665 | 29.691 |

The 4.55% change in estimated current follows a change in the source quadrature. No lens, aperture or emission-current adjustment was made. The two largest independent nets give geometric D95 values of 417.94 and 474.68 pm. They both exceed the target by a wide margin. The spread also illustrates that D95 remains sensitive to sparsely sampled tails. The six unequal nets are parts of one estimate. Their results are combined by absolute weights. They are not six equal replicates.

## Why the geometric screen fails

The [unchanged screen](../../src/temsim/fem/probe_screen.py) evaluates current-weighted ray positions at the physical specimen surface. Both diameters are centred on the current centroid. The limits use the approximately 136 pm Si [110] column separation as a geometric design target.

| Check | Required | Measured | Result |
|---|---:|---:|---|
| Launch count | 100,000 | 100,000 | Pass |
| α95 | 27–33 mrad | 29.691 mrad | Pass |
| D95 | ≤136 pm | 436.36 pm | Fail |
| RMS radius | ≤68 pm | 112.29 pm | Fail |

**The core contains half the current within a 111.41 pm diameter.** At the 136 pm diameter limit it contains only 59.39%. The remaining 40.61% carries 55.68 pA and contributes 92.09% of the second moment. Even the 3.26% of current beyond a 250 pm radius contributes 40.95% of that moment. These tails explain why a relatively small D50 coexists with a large D95 and RMS radius.

A common tangent refocus would reduce the RMS radius to 111.17 pm at +0.729 nm. The smallest tangent D95 is 430.80 pm at +0.566 nm. These are local extrapolations at different planes. Neither meets the target. No refocus was applied to the measurement.

The weighted energy spread is 0.3351 eV RMS. Rays farther than one RMS energy from the mean carry 17.64% of the current and 56.82% of the second moment. A least-squares fit of centred position to the ray slope accounts for 1.99% of the second moment. Adding the centred product of energy offset and slope accounts for another 60.92 percentage points. The association is consistent with energy-dependent radial broadening. This diagnostic cannot uniquely separate chromatic aberration, source correlations and higher-order field errors. It leaves all energies, rays and currents intact. See the [per-net and radial measurements](data/normal_sixfold/check_100k/analysis.json).

## Wave at the specimen

The mapped-pupil reconstruction uses the 34,316 matched entrance and specimen states, including individual energies and absolute currents. It reconstructs the incident pupil at the physical surface and adds intensities incoherently across energy groups. Both grids are 1,536 × 1,536 at 4 pm per pixel. Each integrates to 137.105478 pA. No azimuthal populations were added.

| Energy groups | D50 (pm) | D95 (pm) | FWHM (pm) | α95 (mrad) | Smallest effective group |
|---|---:|---:|---:|---:|---:|
| [16](data/normal_sixfold/check_100k/wave16/report.json) | 111.41 | 591.21 | 38.51 | 29.671 | 119.8 |
| [128](data/normal_sixfold/check_100k/wave128/report.json) | 111.83 | 565.32 | 38.30 | 29.669 | 10.0 |

D50 changes by 0.42 pm and D95 by 25.89 pm. Of the 128 energy groups, 28 contain fewer than 100 effective weighted trajectories. The smaller group count has better angular coverage per group. The larger count resolves energy more finely. The difference is a sensitivity check. It does not establish convergence or provide a statistical error bar. The [earlier high-statistics study](normal_sixfold.md) used a different population. Its D50 and D95 remain separate measurements.

FWHM describes the height of the central peak, whereas D95 includes weak intensity far from the peak. The geometric screen uses the actual ray positions and never substitutes a wave measurement.

## Si [110] detector image

The [17 × 17 scan](data/normal_sixfold/check_100k/haadf/si110.png) uses the 34,316 weighted specimen arrivals from an independent tip replay. The two replays agree exactly on every specimen ID, source parent, weight, energy, coordinate, slope and the axial magnetic field. The wave replay also records the C3 entrance states. The detector image comes from Poisson-sampled electron populations propagated through the projector to the HAADF annulus.

The exposure uses a 50 mm camera length, 1,000 µs per position, shot seed 4721 and a static 0.770 nm thick Si model. The scan pitch is 17.0116 pm. The calibrated acceptance spans 40.01–123.80 mrad. The scattering calculation uses its own three energy groups and 512 × 512 grid with 4 pm sampling. Its pupil edge is inferred from sampled directions. The 128-group vacuum calculation above is an independent check. The detector simulation assumes unit efficiency and omits phonons, readout noise and detector blur.

| Outcome over all 289 dwells | Simulated electrons |
|---|---:|
| Incident on the specimen | 247,312,432 |
| Outside the resolved multislice bandwidth | 7,438 |
| Blocked in the projector | 5,703 |
| Missed the active annulus | 247,101,854 |
| Recorded at HAADF | **197,437** |

The [event recount](data/normal_sixfold/check_100k/haadf/audit.json) balances every pixel. The trajectory budget determines the illumination estimate. Current and dwell determine the much larger exposure population. The mean detected current is 0.10946 pA. See the [projected paths](data/normal_sixfold/check_100k/haadf/haadf_paths.png) and [calibration and count report](data/normal_sixfold/check_100k/haadf/si110.json).

### Why both peaks are visible but the nominal test fails

The [central-row test](../../src/temsim/fem/si110.py) compares the intensity at each nominal site with its immediate neighbours. The centre is index 8 and the nominal sites are indices 4 and 12. They record 2,543 and 2,313 electrons. The midpoint records 897, giving a 61.22% dip relative to the weaker nominal site. Both right neighbours are brighter.

| Central row | Left | Right |
|---|---:|---:|
| Nominal position (pm) | −68.05 | +68.05 |
| Sampled peak position (pm) | −51.03 | +85.06 |
| Sampled peak counts | 2,999 | 2,884 |
| Offset (pm) | +17.01 | +17.01 |

Both sampled peaks are strict local maxima. They are separated by **136.09 pm**, with the same one-pixel offset. The brightest pixels in the two halves of the full frame are also one row above the centre. The scan's three-group incident probe peaks at (−12, −12) pm relative to the optical axis. A common shift in the opposite direction in the sampled scan is consistent with this offset and a 17 pm pitch. One exposure cannot isolate its origin. The original image and nominal test retain the original coordinates. The visible dumbbell is a useful contrast measurement for this specimen and dose. It does not establish a general instrument resolution of 136 pm.

This scan used the geometric centroid. The [current Normal halo study](normal_halo.md) includes a control with the same convention and a second scan centered on the incident vacuum peak.

## Reproduction

These commands describe the historical default at [commit d3abfd4](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/d3abfd4826f922ee5c297b7d474cd8d35e464575). Use that revision for an exact replay. Start from the repository root with the [Windows environment](../hard_edge_lens_fem.md#reproduce-the-default-normal-beam). Use a new output directory. The mapped waves and counted scan can all read the same fresh specimen population.

```powershell
$py = ".\.venv\Scripts\python.exe"
$t = "tools/nanoprobe_total_field"
$out = "tmp/normal-check-" + [guid]::NewGuid().ToString("N")
& $py "$t/replay.py" "$out/beam"
& $py "$t/normal_default_wave.py" "$out/wave128" --illumination "$out/beam" --bins 128
& $py "$t/normal_default_wave.py" "$out/wave16" --illumination "$out/beam" --bins 16
& $py "$t/si110_image.py" "$out/haadf" --illumination "$out/beam"
& $py "$t/normal_default_check.py" $out --illumination "$out/beam"
& $py "$t/normal_default_plot.py" $out --illumination "$out/beam"
```

The [check](../../tools/nanoprobe_total_field/normal_default_check.py) verifies the field identity, compares all specimen IDs, source parents, energies, positions, slopes, weights and axial field, checks integrated wave current and reconstructs every detector pixel from the stored electron channels. The GUI and CLI both keep the reference excitation and other designs selectable independently.
