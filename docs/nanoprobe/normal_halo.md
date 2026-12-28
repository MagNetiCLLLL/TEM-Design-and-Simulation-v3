# Normal halo at 300 kV

**Hard-Edge Lens FEM → Nanoprobe Normal → Apply mode… → Default · Normal halo · 100 µm C2** uses the [new relay currents](data/normal_halo/relay.json). **Previous · Sixfold and halo** selects the [baseline](normal_default_100k.md). The two settings use the same installed field basis, tip, electrodes, apertures and specimen plane. C1 stays at −10 A and C2 at 0 A. Both original objective packs carry −11.9592825176 A in series. The model uses a linear magnetic response, full source bandwidth, no phase plate and no energy selection.

The 17 × 17 simulation resolves two local maxima on the nominal columns after calibrating the incident scan origin. The independent geometric screen still fails. Both the default and [larger population](#independent-sampling-check) show smaller wave diameters and less integrated current in the halo. Local sidelobe maxima do not decrease at every radius.

![Counted Si doublet before and after registration at the new working point, with the matched change in halo current](data/normal_halo/check_100k/halo_comparison.png)

## Matched default beam

The [100,000-launch trace](data/normal_halo/default_100k/result.json) reproduces all baseline specimen ray IDs, source parents, weights, energies and pre-C3 coordinates. The six angular nets use seeds 1249 through 1254. Of the 100,000 weighted launches, 87,662 exit the gun and 34,316 cross the 100 µm C2 opening. Every C2 survivor reaches the specimen. The sum of absolute weights is **137.105478 pA** for both settings. One gun crossing precedes four column crossovers at 598.015, 1030.060, 1212.033 and 1502.003 mm.

| Geometric measurement at specimen | Previous | Normal halo |
| --- | ---: | ---: |
| α95 (mrad) | 29.69055 | 29.69131 |
| D50 (pm) | 111.413 | 111.385 |
| D95 (pm) | 436.356 | 435.700 |
| RMS radius (pm) | 112.286 | 111.712 |

The **geometric screen still fails**. The population and angle pass. Only 59.61% of the current fits inside the 136 pm diameter used for the D95 limit. The other 40.39% contributes 91.89% of the radial second moment. The RMS radius limit is 68 pm. A tangent projection to the best local D95 focus still gives 426.11 pm. All reported diameters use the actual specimen plane. These tests have no adjustable threshold in the optimizer.

## Search and measurement

The [checkpoint](data/normal_halo/checkpoint.json) preserves a feasible intermediate relay from the previous setting, the accepted currents for two local refinements and their interpolation. The [refinement](../../tools/nanoprobe_total_field/normal_halo_fit.py) uses a 65,536-launch training trace at seed 28197 for current sensitivities. A ninth-degree spatial map with energy nuisance terms carries the changes onto the measured default entrance pupil. The local search keeps the 128 incident energy groups and their weights. It freezes derivatives of the energy-dependent phase and has no Cc objective.

The trial FFT uses 400 × 400 samples over 6.144 nm. Continuous disk integrals weight the D50 and D95 neighborhoods and radii from 0.5 to 2 nm. Outer maxima are located after Fourier interpolation, including points on the 1 nm boundary. The local step uses eight well-conditioned geometric directions and penalizes threefold displacement. The selected drives are 82% of the first solution plus 18% of the second. Only the excitation values are mixed. The final calculation transports every survivor again through one field.

The [paired audit](data/normal_halo/check_100k/halo.json) compares independently propagated 1536 × 1536 vacuum intensities at 4 pm pitch with 128 energy groups. D50 and D95 are current-containing diameters about the intensity centroid. The outer currents integrate the saved finite field beyond each **radius** using Fourier disk integrals. The peak search also considers the exact inner boundary. Orthogonal geometric RMS terms below refer to the mean-energy map over a uniform disk. A polar aberration coefficient and an intensity harmonic have different units and normalizations.

| Mapped vacuum probe | Previous | Normal halo |
| --- | ---: | ---: |
| D50, 128 groups (pm) | 111.829 | 111.649 |
| D95, 128 groups (pm) | 565.323 | 563.149 |
| FWHM, 128 groups (pm) | 38.305 | 37.960 |
| α95, 128 groups (mrad) | 29.6689 | 29.6698 |
| D50, 16 groups (pm) | 111.410 | 111.234 |
| D95, 16 groups (pm) | 591.211 | 590.337 |

Both groupings show a small reduction in D50 and D95. The D95 shift between groupings exceeds the improvement from the relay. Of the 128 groups, 28 have fewer than 100 effective angular samples. The extra digits enable matched numerical comparisons, without implying comparable physical accuracy. The [16-group](data/normal_halo/check_100k/wave16/report.json) and [128-group](data/normal_halo/check_100k/wave128/report.json) calculations retain the full measured spectrum and integrate to the same current.

| Mean-energy geometric RMS (pm) | Previous | Normal halo |
| --- | ---: | ---: |
| Order 5 | 50.55870 | 49.62127 |
| Order 6 | 0.42760 | 0.42361 |
| Order 7 | 1.07746 | 1.07673 |
| Order 8 | 0.02294 | 0.02274 |
| Order 9 | 0.776921 | 0.776919 |
| Orders 5–9 together | 50.57796 | 49.64085 |
| Sixfold, all orders | 46.18883 | 45.19059 |
| Threefold, all orders | 11.31994 | 13.20154 |

The fifth order accounts for most of the 1.85% reduction in the combined residual. The effective C50 from the ninth-order polar fit falls from 31.466 to 31.378 mm. The threefold increase is concentrated at orders two and four (4.082 → 5.028 pm and 10.550 → 12.199 pm). Threefold parts of orders six and eight decrease. The polar integration of wave intensity gives H3 of 6.614 → 7.642%, H6 of 2.604 → 2.590%, H9 of 1.505 → 1.341% and H12 of 4.784 → 5.435%. This setting prioritizes high geometric orders and distant current at the cost of some lower-order symmetry.

| Current outside radius (pA) | Previous | Normal halo |
| --- | ---: | ---: |
| 0.25 nm | 8.646475 | 8.577756 |
| 0.50 nm | 2.533808 | 2.529661 |
| 0.75 nm | 1.313376 | 1.310677 |
| 1.00 nm | 0.930061 | 0.929138 |
| 1.25 nm | 0.721175 | 0.720748 |
| 1.50 nm | 0.578878 | 0.578540 |
| 2.00 nm | 0.383835 | 0.383767 |

The interpolated maximum at or beyond 1 nm falls from **0.581451 to 0.578545 pA/nm²** (−0.50%). The new maximum is on the cut. A comparison of pixel centers alone (0.574683 → 0.554786 pA/nm²) overstates the suppression.

## Si [110] scan origin

The geometric ray centroid and the maximum of the incident three-group probe differ. A maximum left and below the centroid makes both apparent peaks shift toward positive scan coordinates. The [scan implementation](../../src/temsim/fem/si110.py) refines the vacuum maximum in two dimensions before building the specimen. A common Fourier translation of **(+13.935, +10.989) pm** centers the combined intensity, retaining relative displacements, residual source translations and absolute currents. The recalculated vacuum peak is within 0.00003 pm of the grid origin. This is a numerical centering check. The simulated scan pitch is 17.012 pm.

Both simulations use the same 17 × 17 coordinates, static four-slice Si potential, 512 × 512 grid at 4 pm pitch, 50 mm camera length, 1000 µs dwell and shot seed 4721. Both propagate a three-energy-group pupil fitted from the actual specimen directions. Its boundary is inferred from the sampled directions. The 128-group entrance-mapped probe is a separate vacuum diagnostic. The detector model uses Poisson electron counts, unit efficiency, and elastic scattering without phonons or readout noise. The source quadrature determines current. It does not set the integer dose per dwell.

The only change between [control](data/normal_halo/check_100k/unregistered/si110.json) and [registered scan](data/normal_halo/check_100k/haadf/si110.json) is the incident scan origin. Atomic coordinates, nominal index tests and output arrays stay in the same coordinate system. The optical correction does not use the observed column positions. The archived momentum channels permit a pixel-by-pixel recount of detected, missed, blocked and unresolved electrons.

| Measured detector result | Ray centroid | Vacuum peak |
| --- | ---: | ---: |
| Strongest pixels in the two halves, zero-based (x, y) | (5, 9), (13, 9) | (4, 8), (12, 8) |
| Offset of each peak (x, y) in pm | (+17.012, +17.012) | (0, 0) at this pitch |
| Nominal column counts on the central row | 2,570 and 2,408 | 3,564 and 3,369 |
| Midpoint counts | 923 | 833 |
| Midpoint dip relative to the weaker nominal column | 61.67% | 75.27% |
| Both nominal columns are local maxima | No | Yes |
| Simulated incident electrons, all dwells | 247,318,845 | 247,330,579 |
| HAADF hits, all dwells | 198,385 | 197,853 |

Both registered peaks exceed all eight immediate neighbors. Their separation is **136.09 pm** on this grid. The [audit](data/normal_halo/check_100k/analysis.json) reproduces the integer counts at all 289 pixels in both scans. The detector hit masks and stop coordinates are identical across origins. The 247,330,579 incident electrons in the registered exposure include 247,119,485 misses, 5,831 blocked electrons and 7,410 unresolved by the wave bandwidth. The equal expected dose permits Poisson count differences. Resolving these two sites in a static model does not establish a general experimental resolution limit.

![Wave and geometric containment, the relation between energy and displacement, detector counts and central profile](data/normal_halo/check_100k/comparison.png)

## Reproduce from the checkout

Use the [Windows setup](../hard_edge_lens_fem.md#reproduce-the-default-normal-beam) with abTEM installed. Run from the repository root. The replay verifies the fresh trace against the packaged one before the two scans.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_V3_ROOT = (Get-Location).Path
$py = ".\.venv\Scripts\python.exe"
$t = "tools/nanoprobe_total_field"
$out = "tmp/normal-halo-" + [guid]::NewGuid().ToString("N")
& $py "$t/normal_halo_fit.py" "$out/settings"
& $py "$t/replay.py" "$out/beam"
& $py "$t/normal_default_wave.py" "$out/wave128" --illumination "$out/beam" --bins 128
& $py "$t/normal_default_wave.py" "$out/wave16" --illumination "$out/beam" --bins 16
& $py "$t/normal_halo_audit.py" "$out/halo.json" --after "$out/beam" --after-wave "$out/wave128"
& $py "$t/si110_image.py" "$out/haadf" --illumination "$out/beam"
& $py "$t/si110_image.py" "$out/unregistered" --illumination "$out/beam" --no-register-peak
& $py "$t/normal_default_check.py" $out --illumination "$out/beam"
& $py "$t/normal_default_plot.py" $out --illumination "$out/beam"
& $py "$t/normal_halo_plot.py" $out
```

The default fit command recovers the stored drives exactly. To repeat the local numerical optimization, use a separate directory with `--refit --gun-cache <new-training-cache.npz>`. This starts at the saved intermediate relay. Numerical optimizers can converge to slightly different currents. For matched comparisons use the archived relay.

### Independent sampling check

The following check uses the three source scrambles from the [earlier wave study](normal_sixfold.md). Each of 393,216 base launches supplies 16 correlated azimuths, giving 6,291,456 weighted launches. The solver checks cylindrical symmetry upstream and transports each azimuth independently through the downstream multipoles. Source weights are divided across azimuths and averaged over the three scrambles. Compare the two settings **within** this population. Its current differs slightly from the default because the quadrature differs.

All **2,164,832** trajectories passing C2 reach the sample. The [matched independent audit](data/normal_halo/independent.json) gives the same **136.769971 pA** for both relays and four crossovers per run. At least 576 effective angular samples contribute to each of the 128 energy groups. The [wave reconstruction](data/normal_halo/wave_after/report.json) has no sampling warning. The [per-seed files](data/normal_halo/after/) retain the entrance and landing arrays. For each seed, 960 CUDA trajectories were cross-checked by CPU integration with no reported endpoint or path differences.

| Independent check | Previous | Normal halo |
| --- | ---: | ---: |
| Wave D50 (pm) | 113.012 | 112.838 |
| Wave D95 (pm) | 553.850 | 551.705 |
| Wave FWHM (pm) | 38.026 | 37.695 |
| Wave α95 (mrad) | 29.6256 | 29.6261 |
| Geometric D50 (pm) | 109.809 | 109.904 |
| Geometric D95 (pm) | 430.806 | 427.424 |
| Orders 5–9 RMS (pm) | 50.495 | 49.558 |
| Sixfold RMS (pm) | 46.129 | 45.131 |
| Threefold RMS (pm) | 11.321 | 13.203 |

The two wave diameters improve in both populations. The sign of the small geometric D50 change depends on the sampling. All seven integrated currents decrease. Selected **maxima** increase, particularly near the 1.5 nm cut. The comparison below uses the maximum over the entire region at or beyond each radius, including interpolation on the cut.

| Radius (nm) | Previous current (pA) | New current (pA) | Previous peak (pA/nm²) | New peak (pA/nm²) |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | 8.285352 | 8.210477 | — | — |
| 0.50 | 2.347241 | 2.342025 | 10.46954 | 10.07316 |
| 0.75 | 1.258457 | 1.255886 | 1.86223 | 1.71608 |
| 1.00 | 0.896405 | 0.895534 | 0.580535 | 0.583373 |
| 1.25 | 0.695721 | 0.695241 | 0.325158 | 0.333466 |
| 1.50 | 0.558676 | 0.558246 | 0.184998 | 0.201657 |
| 2.00 | 0.370152 | 0.370142 | 0.151233 | 0.138663 |

The change in the 1 nm peak reverses between the two populations. At 1.25 and 1.5 nm the default trace also shows higher peaks (0.32932 → 0.34056 and 0.19029 → 0.20316 pA/nm²). At 2 nm the default peak falls from 0.14739 to 0.13811 pA/nm². The data support a modest reduction in integrated halo current, with uneven changes in local peak intensity.

```powershell
$study = "$out/settings"
foreach ($seed in 67981, 86179, 62191) {
    & $py "$t/normal_transport.py" "$study/relay.json" "$study/after/$seed" --gun-cache "$out/gun-$seed.npz" --count 131072 --seed $seed --azimuths 16
}
& $py "$t/normal_wave.py" $study after
& $py "$t/normal_halo_audit.py" "$study/independent.json" --independent --after-wave "$study/wave_after"
```

The archived independent run used the double-precision CUDA relay with CPU checks. The command above defaults to CPU transport. Add `--cuda` to the transport command when CuPy and a compatible CUDA runtime are available.
