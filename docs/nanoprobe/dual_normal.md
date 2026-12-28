# Normal with the dual-gap B condenser

This study records the [previous B excitation](data/dual_halo/start.json) with its two condenser currents and all 16 downstream illumination winding values. See the [latest B refinement](dual_core.md) for the current GUI and command-line replay, including the complete tip-to-screen view. The original shared-gap **tecnai** preset and Large Angle remain separate. The [mechanical section and magnetic tests](dual_gap.md) describe the insert and the linear magnetic assumption.

## Fixed specimen surface

Both runs used a 300 kV gun, the same 15 µA source distribution, the same 1,000 / 100 / 4,000 µm aperture diameters and a specimen entrance at z = 1599.1999975 mm. The B return plate and 0.5 mm condenser mesh stayed fixed. All source energies remained in the calculation. No phase plate, energy selection, saturation or heating model was used. The search kept the energy-dependent phase derivatives fixed in its local objective. The final transport and reconstruction included the full energy distribution.

| Default launch, seed 1249 | Starting B | Retuned B |
| --- | ---: | ---: |
| C1 (A) | −7.2758379751 | −7.274667023878649 |
| C2 (A) | −1.00 | −1.01 |
| Emitted / through gun | 100,000 / 87,662 | 100,000 / 87,662 |
| Through C2 and at specimen | 76,534 | 76,566 |
| Specimen current (pA) | 768.040 | 769.203 |
| Geometric α95 (mrad) | 29.706 | 29.222 |
| Geometric D50 / D95 (pm) | 147.57 / 652.62 | 145.83 / 649.35 |
| RMS radius (pm) | 153.87 | 152.60 |
| Column crossovers | 4 | 4 |

The four retuned waists occur near 599.03, 1031.02, 1212.03 and 1502.00 mm. There is one additional crossing in the gun. Each surviving ray retains its absolute incident weight. The [GUI check](data/dual_normal/gui-check.json) compares the CPU replay with the independent validation transport. The two methods use different C3 entrance recording precision. The landing IDs, source parents, energy, absolute weights, final states and specimen axial field agree exactly.

[Historical illumination view](data/dual_normal/gui-rays.png) · [Current complete ray diagram](data/dual_core/Ray-Diagram.png)

## Wave verification

The retuned setting lowered both encircled-current diameters while maintaining current in each scramble. The strongest lobe beyond 1 nm became weaker. More current remained in the full outer region, and FWHM increased slightly. These measurements are for the simulated vacuum probe.

| Matched high-statistics measurement | Starting B | Retuned B |
| --- | ---: | ---: |
| Specimen quadrature trajectories | 3,212,448 | 3,213,760 |
| Specimen current, seed 29041 (pA) | 773.394 | 774.987 |
| Specimen current, seed 36960 (pA) | 769.767 | 771.567 |
| Pooled specimen current (pA) | 771.580 | 773.277 |
| Wave α95 (mrad) | 29.630 | 29.179 |
| Wave D50 (pm) | 156.48 | 155.30 |
| Wave D95 (pm) | 785.44 | 783.05 |
| Wave FWHM (pm) | 48.80 | 49.66 |
| Geometric D50 / D95 (pm) | 149.05 / 653.56 | 147.33 / 645.62 |
| Geometric orders 5–9 RMS (pm) | 51.18 | 46.63 |
| Threefold / sixfold geometric RMS (pm) | 13.13 / 45.23 | 12.20 / 40.83 |
| Peak beyond 1 nm (pA/nm²) | 2.845 | 2.673 |
| Current beyond 0.5 nm (pA) | 21.846 | 21.866 |
| Current beyond 1 nm (pA) | 5.221 | 5.335 |
| Current beyond 2 nm (pA) | 2.103 | 2.149 |

The combined high-order reduction of 8.88% is dominated by order 5 decreasing from 51.134 to 46.584 pm. Orders 6 and 9 also fell. Order 7 rose from 1.755 to 1.842 pm and order 8 rose from 0.0137 to 0.0145 pm. The intensity third harmonic fell from 5.90% to 5.01%. The sixth harmonic stayed near 2.5% and its small change depends on the pixel quadrature. All 128 energy channels contributed with at least 2,849 effective trajectories each. Neither reconstruction reported a sampling warning.

![Normal B wave, current, aberration and scan comparison](data/dual_normal/comparison.png)

The two images use one colour scale. The solid and dashed circles enclose 50% and 95% of current. Diameters use the continuous Fourier interpolation of the wave intensity around its current centroid. The graph of current beyond each radius uses 10 pm bins. The comparison table uses the continuous disk integral. The peak density is the largest sampled value at radius ≥1 nm.

The 5–9 aggregate is the norm of the orthogonal polynomial orders at mean energy on the incident disk. An order RMS has units of transverse displacement. It is distinct from an individual polar aberration coefficient. Signed threefold and sixfold contributions are also recorded. See the [starting report](data/dual_normal/wave_before/report.json), [retuned report](data/dual_normal/wave_after/report.json) and [comparison](data/dual_normal/comparison.json).

### Sampling and sensitivity

Each setting uses two independent scrambled Sobol populations of 131,072 weighted launches each, with seeds 29041 and 36960. The solver checks the round field through 860 mm and checks direct rotated launches from the tip, including C2 rejections. At each of 16 azimuth nodes per base launch the solver divides the original current by 16 and propagates the surviving entrance separately through the non-axisymmetric relay and objective. The two scrambles each represent the full source and receive equal weights in the pooled measurement.

This gives 4,194,304 quadrature trajectories from 262,144 base launches. Azimuths are correlated and share source parents. The per-channel effective sample counts measure weight concentration. They do not count independent source draws. A CUDA FP64 implementation was checked against full CPU replays on representative trajectories in every batch. Both settings used 128 energy channels, a 1536 × 1536 grid with 4 pm pitch and map, phase and energy-response spatial orders of 9, 12 and 3.

In the sensitivity check, each surviving base launch carries its full original weight at its original azimuth. The grid changes to 1280 × 1280 with 6 pm pitch and the three orders change to 10, 14 and 5. Both checks retain all 128 groups. See [original azimuths, starting B](data/dual_normal/unrotated_before.json) and [original azimuths, retuned B](data/dual_normal/unrotated_after.json).

| Original azimuths only | Starting B | Retuned B |
| --- | ---: | ---: |
| Specimen arrivals | 200,778 | 200,860 |
| D50 (pm) | 156.15 | 154.85 |
| D95 (pm) | 784.43 | 781.63 |
| Peak beyond 1 nm (pA/nm²) | 3.198 | 2.878 |
| Integrated current beyond 1 nm (pA) | 5.295 | 5.388 |

The direction of each change holds on the second grid. The two reconstructions share the same underlying source and cannot establish independent statistical confidence. The absolute outer peak is sensitive to the sampling and fit.

## Si [110] HAADF

![Counts at the HAADF receiver and central line scans](data/dual_normal/haadf/after/comparison.png)

The [detector check](data/dual_normal/haadf/README.md) uses the default 100,000-launch population for each setting. The scan uses 3 energy groups, a 768 × 768 multislice grid at 4 pm pitch, a 17 × 17 raster at 17.012 pm steps and 1 ms dwell. This separate scattering calculation uses a common vacuum-peak registration before the specimen. The larger grid accommodates all nonzero translation weights. A double-precision CPU check on three complete diffraction patterns per energy group verified the accelerated slice operators. The scan samples Poisson arrivals and records electrons reaching the calibrated annular detector. The sampled dose is distinct from the number of weighted transport trajectories.

| Counts and positions | Starting B | Retuned B |
| --- | ---: | ---: |
| Left / right nominal sites | 10,275 / 9,646 | 10,035 / 9,580 |
| Midpoint | 4,842 | 4,568 |
| Dip relative to weaker site | 49.80% | 52.32% |
| Peak spacing (pm) | 136.09 | 136.09 |
| Displacement on this grid | 0 steps | 0 steps |
| Total detector hits | 1,047,318 | 1,019,048 |
| Detector current (pA) | 0.58062 | 0.56495 |

Both sites exceed their eight neighbouring pixels in both images. The observed dip increased by 2.51 percentage points in this fixed-seed comparison. The sample current increased while collected current decreased. A single pair of scans does not determine subpixel registration error or a resolution limit. The independent geometric screen still fails. Geometric D95 exceeds 136 pm and the RMS radius exceeds 68 pm. A narrow intense core can produce two maxima even with substantial current at larger radii.

## Reproduce the measurements

Use the [project Python environment](../hard_edge_lens_fem.md#reproduce-the-default-normal-beam). The scripts below read the installed FEM inputs and write a fresh output tree. No archived landing file is required. The CPU path is available without CuPy. For a compatible GPU, append `--cuda` to the transport command and `--multislice cuda-fp64` to the imaging command. Run jobs sequentially to limit memory usage. The large trace retains per-plane positions for the crossover audit.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_V3_ROOT = (Get-Location).Path
$py = ".\.venv\Scripts\python.exe"
$tools = "tools/nanoprobe_total_field"
$out = "tmp/dual-normal-" + [guid]::NewGuid().ToString("N")
New-Item -ItemType Directory -Path $out | Out-Null
$drives = @{before="docs/nanoprobe/data/dual_normal/start.json"; after="docs/nanoprobe/data/dual_halo/start.json"}
foreach ($side in "before","after") {
    foreach ($seed in 1249,29041,36960) {
        $count = if ($seed -eq 1249) {100000} else {131072}
        $turns = if ($seed -eq 1249) {1} else {16}
        & $py "$tools/normal_transport.py" $drives[$side] "$out/$side/$seed" --dual-gap --count $count --seed $seed --azimuths $turns --gun-cache "$out/gun$seed.npz"
        if ($LASTEXITCODE) { throw "Transport failed" }
    }
    $compare = @()
    if ($side -eq "after") { $compare = @("--before","$out/beforewave/wave/report.json") }
    & $py "$tools/dual_normal_wave.py" "$out/$side" $drives[$side] "$out/${side}wave" @compare
    & $py "$tools/dual_normal_wave.py" "$out/$side" $drives[$side] "$out/check_$side" --unrotated
    & $py "$tools/si110_image.py" "$out/scan_$side" --illumination "$out/$side/1249" --register-peak --pixels 768 --bins 3
    & $py "$tools/haadf_resolution.py" "$out/haadf/$side" --illumination "$out/$side/1249" --scan "$out/scan_$side"
}
& $py "$tools/dual_normal_plot.py" "$out/beforewave/wave" "$out/afterwave/wave" "$out/haadf" "$out/comparison.png"
```

### Refit the drives

The [foil scan](data/dual_normal/pencil.json) varies C2 independently and solves for C1 on the same 765 mm slope-to-height branch using a 71 mm virtual source. The paraxial current gain is only a screening estimate. For the relay search, 4,096 antipodal gun-exit pairs gave 7,188 training rays after stops. The optimizer used six training energy groups, geometric response derivatives and an FFT intensity adjoint. The two objective windings always move together.

```powershell
& $py "$tools/dual_gap_fit.py" "$out/pairs" --c1 -7.2758379751 --c2 -1 --match-c2 -0.85 -1 -1.01 -1.02 -1.025 -1.05 -1.1 -1.15 -1.2 -1.35 -1.5
& $py "$tools/dual_gap_fit.py" "$out/fit" --gun-cache "$out/gun1249.npz" --c1 -7.263736083486915 --c2 -1.1 --branch target --pairs 4096 --bins 6 --steps 1
```

The selected 16 downstream values are the `relay_current_A` block of `fit/drives-1.json`. Repeating the fit at the training pair reproduced those values exactly on this machine. The final screen then held the relay fixed and selected the −1.01 A pair from the foil scan. The −1.10 A option delivered 790.54 pA in the 100,000-launch screen but increased the diameters. More aggressive geometric corrections broadened the central half-current diameter. The selected point is a local trade-off among the tested settings.
