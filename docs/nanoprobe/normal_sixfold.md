# Normal at 300 kV · Sixfold intensity and outer sidelobes

The selected excitation gives **D50 113.01 pm, D95 553.85 pm and α95 29.626 mrad** at the original specimen plane. The full 100 µm C2 opening delivers 136.769971 pA, the same current as the [previous C50 and focus setting](normal_focus.md). Both settings use the installed C1, C2 and objective geometry.

**Hard-Edge Lens FEM** opens with this [relay setting](data/normal_sixfold/relay.json). In **Nanoprobe Normal → Apply mode…**, it is **Default · Sixfold and halo · 100 µm C2**. The [GUI preview](data/normal_sixfold/default_100k/result.json) and [backend replay](../hard_edge_lens_fem.md#reproduce-the-default-normal-beam) use 100,000 weighted geometric launches. See the [new geometric, wave and HAADF check](normal_default_100k.md) for this population. The tables below use the separate higher-statistics wave calculations.

The peak beyond 1 nm falls by **13.25%**. The integral beyond that radius falls by just **0.085%**. The changes have the same sign in all three source scrambles. There are two important tradeoffs. Threefold modulation increases, and slightly more current lies beyond 1.25, 1.5 and 2 nm. The sixth harmonic is sensitive to pixel sampling. Direct polar integration gives a **5.54% reduction** on the primary grid and **5.04%** on the alternate grid.

## Paired wave results

![Probe current density, encircled current and sidelobes](data/normal_sixfold/analysis/comparison.png)

The [main comparison](data/normal_sixfold/analysis/comparison.json) uses the same entrance coordinates, trajectory and parent identifiers, energies, currents and 128 channel weights. D50 and D95 are diameters about the intensity centroid. Each encloses the indicated fraction of the entire computed current. α95 encloses 95% of the angular current.

| Quantity | Previous | Sixfold and halo | Change |
| --- | ---: | ---: | ---: |
| D50 (pm) | 115.500 | 113.012 | -2.154% |
| D80 (pm) | 264.682 | 259.501 | -1.957% |
| D95 (pm) | 563.253 | 553.850 | -1.669% |
| D99, continuous disk (pm) | 1407.968 | 1403.236 | -0.336% |
| FWHM (pm) | 38.682 | 38.026 | -1.697% |
| Wave α95 (mrad) | 29.656 | 29.626 | -0.104% |
| Spectral edge (mrad) | 30.783 | 30.783 | +0.003% |
| Sixth harmonic (%) | 2.8398 | 2.4460 | -13.868% |
| Sixth harmonic, 4 × 4 subpixels (%) | 2.6033 | 2.4397 | -6.284% |
| Third harmonic (%) | 2.5395 | 6.6141 | +160.452% |
| Third harmonic, 4 × 4 subpixels (%) | 2.3156 | 6.5237 | +181.724% |
| Current (pA) | 136.769971 | 136.769971 | +0.000% |

## Sixfold intensity and outer current

![Outer maxima and contributions to the sixth harmonic](data/normal_sixfold/analysis/sixfold.png)

For each 25 pm annulus, the sixth harmonic is the magnitude of the complex current weighted by exp(6iθ). These magnitudes are added and divided by total current. This keeps rings with different orientations from cancelling. The [annular data](data/normal_sixfold/analysis/sixfold.csv) use 4 × 4 subpixels. The pixel-center calculation is reported separately.

The current columns use Fourier–Bessel integration over the complement of each disk. Each radius includes the region beyond all larger radii. The peak columns use absolute density from the full sampled field outside the cut. The finite field is 6.144 nm wide. The images in the comparison plot use pixel-center cuts.

| Radius (nm) | Previous (pA) | Final (pA) | Current change | Previous peak (pA/nm²) | Final peak (pA/nm²) | Peak change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 8.620462 | 8.285352 | -3.887% | 149.288946 | 140.806455 | -5.682% |
| 0.50 | 2.400657 | 2.347241 | -2.225% | 10.200541 | 10.461351 | +2.557% |
| 0.75 | 1.264821 | 1.258457 | -0.503% | 1.904544 | 1.855000 | -2.601% |
| 1.00 | 0.897164 | 0.896405 | -0.085% | 0.662331 | 0.574568 | -13.251% |
| 1.25 | 0.695061 | 0.695721 | +0.095% | — | — | — |
| 1.50 | 0.557591 | 0.558676 | +0.195% | — | — | — |
| 2.00 | 0.369006 | 0.370152 | +0.311% | — | — | — |

A [local Fourier interpolation check](data/normal_sixfold/analysis/verification.json) refines up to 25 sampled outer maxima, including the 1 nm boundary. It gives 0.665945 → 0.580535 pA/nm² at radii 1.02274 → 1.00000 nm. It is a local refinement of sampled peaks. Current outside 1 nm changes by -0.759 fA.

The difference between the 1.00 and 1.25 nm cuts shows where the small net improvement comes from. Current in that annulus fell by 1.419 fA, while current beyond 1.25 nm increased by 0.660 fA. The brightest point at the 1 nm cut moved to the edge of the integration region. The peak outside 0.50 nm rose by 2.56%.

### Resolving the angular sampling dependence

The pixel-center estimate of the sixth harmonic falls on the 4 pm grid but rises on the 6 pm grid. The finite pixel size matters in the inner 25 pm rings. For the [polar integration check](data/normal_sixfold/analysis/polar.json) we doubled the sampling of each stored intensity by Fourier interpolation, integrated each annulus up to the boundary of the square image and retained the full beam as denominator.

| Angular integral | Previous | Before final trim | Final |
| --- | ---: | ---: | ---: |
| Sixth harmonic, main grid | 2.56301% | 2.03520% | 2.42105% |
| Sixth harmonic, alternate grid | 2.47555% | — | 2.35072% |
| Third harmonic, main grid | 2.32420% | 6.56395% | 6.54416% |

Increasing the angular samples from 1,536 to 2,048 and the radial quadrature from eight to ten nodes changed each sixth harmonic by less than 0.000003 percentage points. The finer integration recovered total current within 0.000002%. This checks the integration of a given reconstructed image. It does not remove the uncertainty of the pupil model. Both polar integrals and both subpixel measurements support a lower sixth harmonic. The coarse pixel-center measurement alone gives the opposite trend.

## Geometric residuals

![Orthogonal geometric orders, angular harmonics and tails](data/normal_sixfold/analysis/metrics.png)

| Quantity | Previous | Sixfold and halo | Change |
| --- | ---: | ---: | ---: |
| C50, fit through degree 5 (mm) | 21.64964 | 19.09794 | -11.786% |
| C50, fit through degree 7 (mm) | 16.56291 | 13.81085 | -16.616% |
| C50, fit through degree 9 (mm) | 35.88246 | 33.24011 | -7.364% |
| Sixfold RMS (pm) | 48.4140 | 46.1287 | -4.720% |
| Threefold RMS (pm) | 6.8227 | 11.3211 | +65.933% |
| Mean-energy RMS (pm) | 70.2502 | 68.1095 | -3.047% |
| Orthogonal degree 5 RMS (pm) | 53.6871 | 50.4784 | -5.977% |
| Orthogonal degree 6 RMS (pm) | 0.5187 | 0.4293 | -17.233% |
| Orthogonal degree 7 RMS (pm) | 0.9559 | 0.9437 | -1.279% |
| Orthogonal degree 8 RMS (pm) | 0.0206 | 0.0214 | +4.263% |
| Orthogonal degree 9 RMS (pm) | 0.7737 | 0.7749 | +0.159% |

The stated C50 uses the polar fit through degree nine on the mean-energy map. Lower fit orders illustrate sensitivity to truncation. The orthogonal orders are RMS displacements over a uniformly weighted entrance disk. The geometric sixfold residual combines the ±6 angular modes of the radial and tangential displacement. These quantities overlap. The wave intensity also depends on illumination, coherent interference and the energy distribution.

## Isolated objective adjustment

The series windings move from the prior -11.9311352656 A to -11.9596181587 A in the joint correction. The last adjustment adds 1.35 µA to both, ending at -11.9596168087 A. Only the series current changes between the [pre-trim](data/normal_sixfold/wave_pretrim/report.json) and [final](data/normal_sixfold/wave_after/report.json) traces. The same physical specimen surface and full population are used in both wave calculations. A separate local trajectory calculation in the reconstructed field places the minimum RMS radius +0.271590 nm and +0.600464 nm downstream of the surface, respectively. The measured focal displacement is +0.328874 nm.

| Quantity | Before trim | After trim | Trim effect |
| --- | ---: | ---: | ---: |
| D50 (pm) | 114.217 | 113.012 | -1.054% |
| D95 (pm) | 551.048 | 553.850 | +0.508% |
| C50 (mm) | 33.2400972 | 33.2401118 | +0.000% |
| Sixfold RMS (pm) | 46.12868 | 46.12874 | +0.000% |
| Sixth harmonic (%) | 2.0847 | 2.4460 | +17.328% |
| Peak outside 1 nm (pA/nm²) | 0.586881 | 0.574568 | -2.098% |
| Current outside 1 nm (pA) | 0.897805 | 0.896405 | -0.156% |

The final 1.35 µA trim exchanges 2.80 pm of D95 and some sixth-harmonic suppression for 1.20 pm less D50 and 1.40 fA less current outside 1 nm. The pre-trim excitation would exceed the prior operating point's current outside 1 nm. The selected setting improves both diameters and both 1 nm measures relative to the prior operating point.

The [through-focus calculation](data/normal_sixfold/analysis/focus.json) propagates both full populations in their respective local fields. Each column below is evaluated at a displacement relative to its **own** RMS waist. All geometric coefficients are refitted at each plane.

| Offset (nm) | C50 before trim (mm) | C50 after trim (mm) | Sixfold before trim (pm) | Sixfold after trim (pm) |
| ---: | ---: | ---: | ---: | ---: |
| -100 | 33.2400562 | 33.2400709 | 46.146223 | 46.146226 |
| -50 | 33.2400767 | 33.2400914 | 46.137427 | 46.137430 |
| -10 | 33.2400932 | 33.2401079 | 46.130390 | 46.130393 |
| -1 | 33.2400969 | 33.2401116 | 46.128806 | 46.128810 |
| +0 | 33.2400973 | 33.2401120 | 46.128630 | 46.128634 |
| +1 | 33.2400977 | 33.2401124 | 46.128455 | 46.128458 |
| +10 | 33.2401015 | 33.2401162 | 46.126871 | 46.126874 |
| +50 | 33.2401181 | 33.2401328 | 46.119834 | 46.119838 |
| +100 | 33.2401391 | 33.2401539 | 46.111038 | 46.111041 |

At the measured waists the isolated trim changes C50 by +0.01471 µm and the sixfold RMS by +0.0000031 pm. The joint winding adjustment accounts for nearly all the change in these two quantities. The RMS waist and the plane chosen to balance wave D50, D95 and halo need not coincide.

## Fixed opening, field and transport

![Four crossover positions and on-axis field](data/normal_sixfold/analysis/column.png)

The [axial field table](data/normal_sixfold/analysis/axial.csv) gives Bz for both settings. The installed magnetic responses are combined linearly without saturation or thermal corrections. The search adjusts installed windings. The two physical objective packs remain in series. C1 and C2 remain at −10 A and 0 A with 1,000 and 100 µm openings, respectively. There is no phase plate, energy selection, source reweighting or chromatic objective in the optimization. Propagation retains the source energy spread of 0.3281 eV RMS.

Each of three source scrambles starts with 131,072 base launches. Sixteen equally weighted azimuths of antipodal pairs sample the verified round upstream field. This gives 6,291,456 weighted launches and 2,164,832 specimen arrivals. Every C2 survivor reaches the specimen. There are 135,302 arrivals before angular replication, 599 distinct source parents and 324.56 effective source pairs. The rotated trajectories are correlated. They do not represent two million statistically independent electron draws.

The positions below are column waists measured from the tip. There is a separate gun crossing and no C2-to-C3 crossing. The reports link to the per-batch checks, including CPU comparisons against the double-precision GPU trajectories.

| Seed | C2 and specimen count | Sample (pA) | Ray α95 (mrad) | Four column waists (mm) |
| --- | ---: | ---: | ---: | --- |
| [67981](data/normal_sixfold/after/67981/result.json) | 722,368 | 136.928000 | 29.6218 | 598.015, 1030.060, 1212.033, 1502.003 |
| [86179](data/normal_sixfold/after/86179/result.json) | 721,824 | 136.260966 | 29.6855 | 598.015, 1030.060, 1212.033, 1502.003 |
| [62191](data/normal_sixfold/after/62191/result.json) | 720,640 | 137.120946 | 29.6447 | 598.015, 1030.060, 1212.033, 1502.003 |

## Sensitivity checks

The main calculation reconstructs one coherent angular pupil per energy group from the traced phase-space map. The wave model adds residual translations within that group and sums the 128 intensities incoherently. The underlying data are simulated rays. The result estimates wave intensity from a fitted pupil and does not count experimental impacts or include independent detector noise.

The primary grid has 1,536 × 1,536 pixels at 4 pm. The [alternate calculation](data/normal_sixfold/analysis/unrotated.json) uses the original 135,302 directions only, 1,280 × 1,280 pixels at 6 pm, a 7.68 nm field and higher fit orders. The alternate populations have sparse within-channel angular coverage. Compare each result to its matched reference.

| Alternate-grid quantity | Previous | Sixfold and halo | Change |
| --- | ---: | ---: | ---: |
| D50 (pm) | 113.807 | 111.492 | -2.034% |
| D95 (pm) | 562.952 | 553.537 | -1.672% |
| Sixth harmonic (%) | 3.0605 | 3.4564 | +12.934% |
| Sixth harmonic, 4 × 4 subpixels (%) | 2.5159 | 2.3726 | -5.694% |
| Peak outside 1 nm (pA/nm²) | 0.608027 | 0.499608 | -17.831% |
| Current outside 1 nm (pA) | 0.920387 | 0.918861 | -0.166% |

Each row below reconstructs one source scramble separately using 128 groups. It retains the same angular-frequency grid, uses a 3 pm translation mesh and interpolates the band-limited intensity from 512 to 1,536 pixels per axis. Values are final minus previous. Each scramble has its own energy grouping and pupil density estimate, so averaging these three differences need not give the pooled result.

| Seed | ΔC50 (mm) | ΔSixfold RMS (pm) | ΔD50 (pm) | ΔD95 (pm) | ΔSixth harmonic (percentage points) | ΔPeak beyond 1 nm (pA/nm²) | ΔCurrent beyond 1 nm (fA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [67981](data/normal_sixfold/analysis/paired_67981.json) | -2.65114 | -2.28484 | -2.45346 | -10.06190 | -0.28831 | -0.08130 | -0.77850 |
| [86179](data/normal_sixfold/analysis/paired_86179.json) | -2.63652 | -2.28523 | -2.44276 | -9.22659 | -0.44838 | -0.08770 | -0.79096 |
| [62191](data/normal_sixfold/analysis/paired_62191.json) | -2.63848 | -2.28495 | -2.45347 | -9.51455 | -0.33317 | -0.08146 | -0.82101 |

## Reproduce the calculation

The [saved currents and local steps](data/normal_sixfold/checkpoint.json) start from the prior Normal setting. The [search](../../tools/nanoprobe_total_field/sixfold_search.py) first refines geometric and wave penalties, then evaluates 24 trial energy groups on a 432 × 432 grid. Its angular map is held fixed within each local step. Fourier interpolation resolves the core harmonics in 25 pm rings up to 0.475 nm. Nine smoothed radial cuts target D50, D95 and the integrated tails. A 16th-power norm emphasizes the brightest lobes near the 1 nm boundary. These are search approximations. Final evaluation uses newly traced landing positions and the entire wave field. This is a local operating point selected from several branches.

Run these commands from the project root with the FEM profiles available. Use an unused output directory. The default replay writes the recorded drives. To repeat the local search add `--refit --gun-cache "$out/train.npz"` to the first Python invocation. Different numerical libraries may follow a different optimization path. The [transport](../../tools/nanoprobe_total_field/normal_transport.py) accepts `--cuda` for the optional double-precision CuPy backend. CPU replay requires no CUDA packages.

```powershell
$env:PYTHONPATH = 'src;.;tools/nanoprobe_total_field'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$out = 'tmp/normal-sixfold-repeat'
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $py "$t/sixfold_search.py" $out
foreach ($seed in 67981,86179,62191) {
    $opts = @('--gun-cache', "$out/gun$seed.npz", '--count', 131072, '--seed', $seed,
              '--azimuths', 16, '--prefix', "$out/prefix$seed", '--shifted-relay', "$out/shifted.json")
    & $py "$t/normal_transport.py" "$out/relay.json" "$out/after/$seed" @opts
    & $py "$t/sixfold_scrambles.py" $out $seed
}
foreach ($case in 'after','pretrim','check','focus','compare','figures') {
    & $py "$t/sixfold_validation.py" $out $case
}
& $py "$t/sixfold_polar.py" $out
```

The [validation](../../tools/nanoprobe_total_field/sixfold_validation.py) verifies paired energy groups, matching incoming trajectories and checksums before comparing the probes. The primary [wave archive](data/normal_sixfold/wave_after/wave.npz) stores the axis in nm and the current per pixel in µA. The secondary excitation is named `shifted.json` in the transport interface and represents the setting **before** the last 1.35 µA adjustment.
