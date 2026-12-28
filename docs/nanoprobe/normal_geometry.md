# Nanoprobe Normal at 300 kV

The [C50 and objective focus study](normal_focus.md) uses this setting as its reference and adds a separate preset with through-focus measurements.

The revised Normal excitation gives **D50 = 116.57 pm and D95 = 569.40 pm** in the full-bandwidth wave reconstruction. The wave semiangle containing 95% of the angular power is **29.726 mrad**. Each setting delivers **136.769971 pA** to the specimen through the same 100 µm C2 opening. The reference is the existing [FEM relay trial](data/relay_screen_trial.json) measured again on precisely the same input population.

In the GUI, select **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Nanoprobe Normal → Apply mode… → Experimental · Higher-order geometry · 100 µm C2**. This is an opt-in geometric preview. The [4,096-launch preview](data/normal_geometry/preview/result.json) uses seed 1249. The results below come from a separate, larger wave calculation. The earlier “Diffraction probe…” experiment uses other optics and is outside this comparison.

## Wave probe and delivered current

![Matched wave intensities and encircled current](data/normal_geometry/analysis/comparison.png)

Diameters enclose the stated fraction of the current about the intensity centroid. The primary calculation splits boundary pixels into 8 × 8 subpixels. A separate 32 × 32 check on both main images recovered 50% and 95% to within 0.002 percentage points. A smaller half-height width can coexist with substantial current in separate lobes. Use D50 and D95 to assess containment. The fitted spectral edge and the 95% semiangle describe different parts of the distribution.

| Metric | Relay reference | Normal correction | Change |
| --- | ---: | ---: | ---: |
| D50 (pm) | 214.71 | 116.57 | -45.71% |
| D80 (pm) | 397.73 | 266.53 | -32.99% |
| D95 (pm) | 768.93 | 569.40 | -25.95% |
| FWHM (pm) | 52.44 | 38.14 | -27.27% |
| D99, continuous integral (pm) | 1,646.75 | 1,413.56 | -14.16% |
| Wave α95 (mrad) | 28.675 | 29.726 | +3.67% |
| Wave α99 (mrad) | 29.356 | 30.512 | +3.94% |
| Spectral edge (mrad) | 29.810 | 31.041 | +4.13% |
| Third intensity harmonic (%) | 18.311 | 2.804 | -84.69% |
| Sixth intensity harmonic (%) | 6.889 | 2.605 | -62.18% |
| Current at specimen (pA) | 136.769971 | 136.769971 | +0.00% |

### Tails of the probe

The cutoff is a **radius** in nm. Integrated currents use continuous disk integrals of the sampled image. Peak densities use absolute current per pixel area beyond the stated radius on the 4 pm grid. Both measures include the entire remaining field of view. They do not assume a circular probe.

| Radius (nm) | Reference pA | Corrected pA | Current change | Reference peak (pA/nm²) | Corrected peak (pA/nm²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 17.42978 | 8.82715 | -49.36% | 432.3628 | 124.1506 |
| 0.50 | 3.78648 | 2.46574 | -34.88% | 27.1117 | 10.9258 |
| 0.75 | 1.61224 | 1.27267 | -21.06% | 6.9729 | 1.9339 |
| 1.00 | 1.01940 | 0.89880 | -11.83% | 1.9201 | 0.6514 |
| 1.25 | 0.76038 | 0.69289 | -8.88% | — | — |
| 1.50 | 0.59955 | 0.55680 | -7.13% | — | — |
| 2.00 | 0.39442 | 0.36857 | -6.56% | — | — |

![Angular residuals and probe metrics](data/normal_geometry/analysis/metrics.png)

The intensity harmonics sum the magnitudes of the third and sixth angular Fourier components in 25 pm annuli and divide by total current. Taking magnitudes before summing prevents cancellation across radii. For a pixel sampling check, splitting each pixel into 4 × 4 equal parts gives the following values.

| Metric | Relay reference | Normal correction | Change |
| --- | ---: | ---: | ---: |
| Third harmonic, split pixels (%) | 18.307 | 2.587 | -85.87% |
| Sixth harmonic, split pixels (%) | 6.791 | 2.392 | -64.77% |

The peak density outside 1 nm falls by about 66%, while current outside the same radius falls by only about 12%. At 2 nm the reduction in integrated current is about 7%. The improved central probe still has a diffuse outer tail.

## Geometric residuals

Full-bandwidth ray diameters and angular quantiles use the actual propagated endpoints and their current weights. To isolate geometric terms we fit the landing map on the entrance disk, allowing linear energy dependence through spatial degree three, and evaluate it at mean energy. Orthogonal polynomial degrees and signed angular harmonics of radial plus i times tangential error use uniform disk weights. The symmetry components overlap the degree decomposition, so the two partitions should be read separately.

| Metric | Relay reference | Normal correction | Change |
| --- | ---: | ---: | ---: |
| Geometric D50 (pm) | 213.93 | 112.48 | -47.42% |
| Geometric D95 (pm) | 658.42 | 457.90 | -30.46% |
| Ray α95 (mrad) | 28.690 | 29.754 | +3.71% |
| Degrees 1–9 RMS (pm) | 135.215 | 69.791 | -48.39% |
| Degrees 5–9 RMS (pm) | 99.265 | 55.660 | -43.93% |
| Threefold (±3) RMS (pm) | 45.790 | 7.278 | -84.11% |
| Sixfold (±6) RMS (pm) | 98.711 | 48.588 | -50.78% |
| Degree 1 RMS (pm) | 18.8710 | 17.4659 | -7.45% |
| Degree 2 RMS (pm) | 74.4525 | 26.8477 | -63.94% |
| Degree 3 RMS (pm) | 21.1740 | 26.4762 | +25.04% |
| Degree 4 RMS (pm) | 45.6287 | 6.7821 | -85.14% |
| Degree 5 RMS (pm) | 99.2568 | 55.6366 | -43.95% |
| Degree 6 RMS (pm) | 0.3802 | 1.0110 | +165.92% |
| Degree 7 RMS (pm) | 0.9436 | 0.9741 | +3.23% |
| Degree 8 RMS (pm) | 0.0223 | 0.0274 | +23.34% |
| Degree 9 RMS (pm) | 0.8045 | 0.7707 | -4.20% |

### Selected wave-aberration coefficients

The separate degree-nine fit projects the mean-energy ray map onto the gradient of W. Each term in W is Cₙₘ ρⁿ⁺¹ cos[m(θ − φ)] / (n + 1), where ρ is the canonical direction cosine relative to the central ray. The axial coefficients retain sign. Non-axial entries are amplitudes. The final columns show the contribution Cₙₘ × 0.030ⁿ along the corresponding radial maximum. These terms can cancel one another and depend on fit order. The [complete fit](data/normal_geometry/analysis/comparison.json) also records orientations and other truncations.

| Term | Reference | Corrected | Reference at 30 mrad (pm) | Corrected at 30 mrad (pm) |
| --- | ---: | ---: | ---: | ---: |
| C23 (µm) | 0.26091 | 0.026502 | 234.8 | 23.85 |
| C30 (µm) | -11.484 | -25.984 | -310.1 | -701.6 |
| C43 (mm) | 0.48555 | 0.048527 | 393.3 | 39.31 |
| C50 (mm) | 27.905 | 39.004 | 678.1 | 947.8 |
| C56 (mm) | 10.965 | 4.6551 | 266.4 | 113.1 |
| C63 (m) | 0.04991 | 0.0333 | 36.38 | 24.28 |
| C70 (m) | -32.185 | -24.047 | -703.9 | -525.9 |
| C76 (m) | 0.10302 | 0.23304 | 2.253 | 5.097 |
| C83 (m) | 52.903 | 48.264 | 34.71 | 31.67 |
| C90 (m) | 19259 | 13108 | 379.1 | 258 |
| C96 (m) | 13.795 | 26.766 | 0.2715 | 0.5268 |

The largest improvement comes from degree five. Degrees six, seven and eight rise from small initial values, as does degree three. The magnitude of the fitted C50 also rises. Reducing the combined fifth-to-ninth degree RMS and the sixfold harmonic does not imply a reduction in every polar coefficient. No chromatic coefficient or derivative with respect to energy was targeted.

## Installed column and four crossovers

![Matched column paths and the magnetic field along the axis](data/normal_geometry/analysis/column.png)

The original C1, C2 and objective geometries are unchanged. C1 stays at −10 A with a 1,000 µm aperture, C2 at 0 A with a 100 µm aperture. The two objective packs remain in series with a common fitted excitation. See the [signed currents](data/normal_geometry/relay.json) and the [on-axis field samples](data/normal_geometry/analysis/axial.csv). The field model uses linear superposition of the installed FEM responses without heating or saturation limits. Hardware feasibility at these currents has not been established.

The four column waists, measured from the tip, lie in the C1–C2 interval, the C3–ADL interval, the corrector and the final relay. No new waist appears between C2 and C3. The gun crossing is counted separately. Each row covers the full weighted population for that scramble. The digits identify the sampled planes. Adjacent planes bracket the minima at roughly 1 mm on either side. The final waist moves about 23 mm downstream and does not coincide with the virtual DP12 reference plane.

| Seed | Excitation | Waist 1 (mm) | Waist 2 (mm) | Waist 3 (mm) | Waist 4 (mm) | Ray α95 (mrad) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 67981 | before | 598.015 | 1010.021 | 1208.014 | 1451.005 | 28.6645 |
| 67981 | after | 598.015 | 1028.020 | 1215.033 | 1474.044 | 29.7314 |
| 86179 | before | 598.015 | 1010.021 | 1208.014 | 1451.005 | 28.7247 |
| 86179 | after | 598.015 | 1028.020 | 1215.033 | 1474.044 | 29.7791 |
| 62191 | before | 598.015 | 1010.021 | 1208.014 | 1451.005 | 28.6854 |
| 62191 | after | 598.015 | 1028.020 | 1215.033 | 1474.044 | 29.7505 |

At the specimen the simulated axial field changes from −2.49543 to −2.51146 T. This comes from changing the excitations on the existing winding basis. The on-axis plot cannot show the off-axis multipole fields.

| Lens or multipole | Reference A | Corrected A |
| --- | ---: | ---: |
| C1 | -10.0000000 | -10.0000000 |
| C2 | 0.0000000 | 0.0000000 |
| C3 | -4.2687272 | -3.9894766 |
| ADL | -40.3462051 | -10.1299493 |
| TL22 | -149.5642128 | -145.0881640 |
| TL21 | 155.7480199 | 142.0550631 |
| TL12 | -87.3465407 | -109.2274972 |
| Mini | 137.3401666 | 150.6095442 |
| OL | -11.7138398 | -11.7890917 |
| probe_hp2_hexapole | 7.6083326 | 9.8643243 |
| probe_hp1_hexapole | 6.9859351 | 6.0159870 |
| probe_hpol_hexapole_x | -62.6022881 | -12.3293672 |
| probe_hpol_hexapole_y | 25.3926849 | 12.3732288 |
| probe_hpc_hexapole_x | -42.2919762 | -43.0449408 |
| probe_hpc_hexapole_y | -48.8097351 | 20.1018350 |
| qpolx | 0.0196936 | 0.0123427 |
| qpoly | 0.0005008 | -0.0068494 |

## Choice of excitation

The search used 15 independent drive parameters. It started with 16,384 launches from seed 8371. Ten local steps reduced orthogonal geometric terms, controlled the semiangle and tracked the last waist. Seven wave-assisted steps used five groups, then six used nine groups. The smooth wave cost measured current outside radii of 60, 290, 250, 500, 750 and 1,000 pm, annular harmonics and sixth-power approximations of outer peaks. No phase plate, added pupil mask or energy selector was used. The incident energy spread was retained throughout.

A separate [screening run](data/normal_geometry/screening.json) used 65,536 launches from seed 28197, 22,618 arrivals and 17 energy groups. It compared four candidates to the reference. The selected X6 setting gave D50/D95 of 114.98/587.38 pm. Two more steps gave 114.88/587.05 pm but raised the peak beyond 1 nm from 0.634 to 0.711 pA/nm². X6 retained the lower outer peak. The choice was frozen before the paired 128-group measurements. This is a local trade-off. No global minimum is claimed.

The [checkpoint](data/normal_geometry/checkpoint.json) includes all accepted currents and search weights. Replaying the last excitation reproduces the stored [training field](data/normal_geometry/training.json) and the preview. A new 23-step search is sensitive to the numerical path. A separate fresh fit gave a training RMS of 55.25 pm for degrees 5–9, compared with 55.36 pm at the archived setting. All paired measurements here use the archived setting.

## Sampling and checks

| Seed | Base launches | Base gun exit | Base C2 exits | Specimen trajectories | Matched current (pA) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 67981 | 131,072 | 114,878 | 45,148 | 722,368 | 136.928000 |
| 86179 | 131,072 | 114,906 | 45,114 | 721,824 | 136.260966 |
| 62191 | 131,072 | 114,936 | 45,040 | 720,640 | 137.120946 |

Each side uses 393,216 base launches with antipodal pairing. The 16 azimuths per base launch represent 6,291,456 weighted launch directions. Of these, **2,164,832 weighted trajectories reach the specimen** from 135,302 base C2 survivors. These are correlated angular quadrature samples. They share 599 parent IDs with an effective source-pair count of 324.6. The calculation does not represent two million independent draws of source position and energy or a measured electron exposure.

The rotationally invariant upstream calculation uses directions kπ/16 and divides the weight by 16. Antipodal pairs complete the circle. Direct checks trace three sets of 48 rotated source samples per scramble. All retained directions are propagated separately from 860 mm through the non-axisymmetric fields by Lorentz integration. Each retained trajectory reaches the specimen. Before and after arrays match exactly for entrance state, ray ID, parent ID, energy and current. Scramble currents are averaged. The apparent current can differ from an older run using another source sample.

The reference run for seed 67981 used the CPU. The other five runs used the optional double-precision CUDA relay with 960 CPU cross-checks per run. The checked states and paths agreed exactly. The matching test also verifies the ordered energy and current of every group, trajectory and intensity archive hashes, aperture sizes, fixed excitations and crossover topology.

At 300.000544 keV mean energy and 0.328089 eV RMS spread, the pupil reconstruction uses **128 incoherently summed energy groups**. Each group uses its incident current. The map, phase and energy-response spatial orders are 9, 12 and 3. The 1536 × 1536 image has 4 pm pitch and a 6.144 nm field of view. The model uses a single mapped pupil, a local symmetric magnetic gauge and translations for residual spread. It does not simulate specimen scattering, camera response or Si resolution. Scan calibration and exact hexapole conjugacy were outside this fit.

### Numerical sensitivity

The Fourier–Bessel disk integral checks encircled current on the same wave image. The table of outer currents at the top uses this integral, while the plots use pixel centers. The [second reconstruction](data/normal_geometry/analysis/unrotated.json) keeps only the 135,302 original, unrotated arrivals with their full weights. It still uses 128 energy groups. It changes pitch to 6 pm, field width to 7.680 nm and orders to 10, 14 and 5 together. This is a sensitivity check on a subset of the same data, so it cannot establish independent statistical error bars.

| Evaluation | Reference D50 (pm) | Corrected D50 (pm) | Reference D95 (pm) | Corrected D95 (pm) |
| --- | ---: | ---: | ---: | ---: |
| Primary grid | 214.712 | 116.569 | 768.925 | 569.403 |
| Continuous disk | 214.699 | 116.514 | 768.899 | 569.348 |
| Original azimuths | 213.782 | 114.853 | 772.372 | 569.221 |

- **Primary, before** — Minimum effective samples per group 576.0. Multiple half-height lobes. FWHM describes only the dominant peak.
- **Primary, after** — Minimum effective samples per group 576.0. No reconstruction warnings.
- **Original azimuths, before** — Minimum effective samples per group 36.0. Sparse angular sampling within an energy channel. Multiple half-height lobes. FWHM describes only the dominant peak.
- **Original azimuths, after** — Minimum effective samples per group 36.0. Sparse angular sampling within an energy channel.

| Additional check | Reference | Corrected |
| --- | ---: | ---: |
| Current in outer grid strip (%) | 0.04288 | 0.04002 |
| Phase gradient residual RMS (pm) | 1.99579 | 2.47205 |
| Original azimuths, current beyond 0.50 nm (pA) | 3.81631 | 2.47721 |
| Original azimuths, current beyond 1.00 nm (pA) | 1.04080 | 0.92123 |
| Original azimuths, current beyond 2.00 nm (pA) | 0.43767 | 0.41285 |

On the larger grid the corrected D50 changes by 1.72 pm and D95 changes by 0.18 pm. The absolute current beyond 2 nm is sensitive to the field of view. The paired reduction remains close to 0.025 pA in both reconstructions. The strongest conclusions are the improved containment and reduced peak density. The farthest integrated tail shows a smaller improvement.

## Reproduction

The [comparison record](data/normal_geometry/analysis/comparison.json) contains group diagnostics and geometric fits. Each [reference](data/normal_geometry/wave_before/report.json) and [corrected](data/normal_geometry/wave_after/report.json) report has an adjacent `wave.npz` with coordinates in nm and current in µA per pixel. The six underlying trace directories contain independently checkable paths, endpoints, proposals and reports.

Run the following in PowerShell from the repository root in the project environment with its FEM and gun profiles installed. Use a fresh output directory. The default integration path runs on CPU. Adding `--cuda` to the transport commands uses CuPy with a compatible CUDA runtime. The optional prefix shares only the verified upstream trajectory through 700 mm.

```powershell
$env:PYTHONPATH = 'src;.;tools/nanoprobe_total_field'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$p = 'docs/nanoprobe/data/normal_geometry'
$ref = 'docs/nanoprobe/data/relay_screen_trial.json'
$out = 'tmp/normal-repeat'
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $py "$t/normal_fit.py" "$out/fit" --gun-cache "$out/train.npz" --replay "$p/checkpoint.json"
Copy-Item "$out/fit/relay.json" "$out/relay.json"
foreach ($seed in 67981,86179,62191) {
    $opts = @('--gun-cache', "$out/gun$seed.npz", '--count', 131072, '--seed', $seed,
              '--azimuths', 16, '--prefix', "$out/prefix$seed")
    & $py "$t/normal_transport.py" $ref "$out/before/$seed" @opts
    & $py "$t/normal_transport.py" "$out/relay.json" "$out/after/$seed" @opts
}
foreach ($side in 'before','after','compare') {
    & $py "$t/normal_wave.py" $out $side
    & $py "$t/normal_wave.py" $out $side --unrotated
}
& $py "$t/normal_column.py" $out
& $py "$t/normal_figures.py" $out
```

For a fresh optimization replace `--replay "$p/checkpoint.json"` with `--branch sixfold --extra 6` in a separate output directory. The [optimizer](../../tools/nanoprobe_total_field/normal_fit.py), [transport](../../tools/nanoprobe_total_field/normal_transport.py), [optional FP64 implementation](../../tools/nanoprobe_total_field/normal_vector.py) and [wave checks](../../tools/nanoprobe_total_field/normal_wave.py) are available in the project.
