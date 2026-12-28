# Normal at 300 kV · C50 and objective focus

The [next Normal study](normal_sixfold.md) uses this nominal setting as its reference for sixfold intensity and distant sidelobes.

At the original specimen surface the new excitation gives **D50 115.50 pm, D95 563.25 pm and α95 29.656 mrad**. The [previous Normal correction](normal_geometry.md) and the new one use the same 136.769971 pA. The ninth-order fit gives **C50 39.004 → 35.882 mm**.

There are two separate experiments. First, the entire relay and corrector are optimized, including the objective. Second, only the series objective current changes. The second experiment moves the minimum RMS radius downstream by **39.999971 nm**. At the two measured waists the corresponding change in C50 is **+1.9403 µm**. The relay optimization accounts for nearly all of the C50 reduction.

In **Hard-Edge Lens FEM → Nanoprobe Normal → Apply mode…**, select **Experimental · C50 and objective focus · 100 µm C2**. This loads the new nominal excitation. The [4,096-launch GUI preview](data/normal_focus/preview/result.json) displays geometric measurements. The 128-channel wave measurements and isolated focus shift are separate offline calculations. The previous preset and default settings remain available.

## Probe at the original specimen surface

![Comparison on a common current-density scale](data/normal_focus/analysis/comparison.png)

The paired [wave comparison](data/normal_focus/analysis/comparison.json) uses a 1,536 × 1,536 grid at 4 pm pitch. The illuminated field of view in the calculation is 6.144 nm wide. Diameters enclose current about the intensity centroid. The angular percentile α95 and outer spectral edge are reported separately.

| Measurement | Previous Normal | New Normal | Relative change |
| --- | ---: | ---: | ---: |
| D50 (pm) | 116.569 | 115.500 | -0.917% |
| D80 (pm) | 266.533 | 264.682 | -0.695% |
| D95 (pm) | 569.403 | 563.253 | -1.080% |
| D99, continuous disk (pm) | 1413.561 | 1407.968 | -0.396% |
| FWHM (pm) | 38.137 | 38.682 | +1.430% |
| Wave α95 (mrad) | 29.726 | 29.656 | -0.233% |
| Spectral edge (mrad) | 31.041 | 30.783 | -0.832% |
| Third angular intensity harmonic (%) | 2.804 | 2.539 | -9.420% |
| Third harmonic, 4 × 4 subpixels (%) | 2.587 | 2.316 | -10.485% |
| Sixth angular intensity harmonic (%) | 2.605 | 2.840 | +8.995% |
| Sixth harmonic, 4 × 4 subpixels (%) | 2.392 | 2.603 | +8.826% |
| Specimen current (pA) | 136.769971 | 136.769971 | +0.000% |

### Current outside a given radius

The integral is taken over all pixels outside a disk, with its boundary resolved by Fourier–Bessel integration. These regions overlap. The peaks below are the highest absolute current densities beyond each radius. The figure uses pixel-center cuts, which give slightly different integrals. The farthest currents depend on the finite image size.

| Radius (nm) | Previous pA | New pA | Current change | Previous peak (pA/nm²) | New peak (pA/nm²) | Peak change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 8.827153 | 8.620462 | -2.342% | 124.15056 | 149.28895 | +20.25% |
| 0.50 | 2.465744 | 2.400657 | -2.640% | 10.92575 | 10.20054 | -6.64% |
| 0.75 | 1.272668 | 1.264821 | -0.617% | 1.93392 | 1.90454 | -1.52% |
| 1.00 | 0.898804 | 0.897164 | -0.182% | 0.65145 | 0.66233 | +1.67% |
| 1.25 | 0.692889 | 0.695061 | +0.313% | — | — | — |
| 1.50 | 0.556796 | 0.557591 | +0.143% | — | — | — |
| 2.00 | 0.368568 | 0.369006 | +0.119% | — | — | — |

![Geometric orders, harmonics and absolute halo measurements](data/normal_focus/analysis/metrics.png)

The improvement in encircled current is largest inside the first 0.5 nm. Beyond 1 nm the primary integral falls by only 0.18%, while the strongest remaining peak rises 1.67%. Beyond 1.25, 1.5 and 2 nm the integrals rise slightly. The peak beyond 0.25 nm also increases. A smaller D95 does not guarantee a smaller maximum at every radius.

## Residuals at the same observation plane

The geometry fit separates the linear energy dependence up to spatial degree three, then evaluates the map at mean energy. Orthogonal degrees use uniform input-disk weights. The ±3 and ±6 entries are angular Fourier components of radial plus i times tangential displacement. They overlap the degree decomposition. The intensity harmonics above measure angular modulation of the reconstructed power in 25 pm annuli. Their numerical values need not follow the geometric harmonics.

| Measurement | Previous Normal | New Normal | Relative change |
| --- | ---: | ---: | ---: |
| Ray D50 (pm) | 112.481 | 112.580 | +0.089% |
| Ray D95 (pm) | 457.897 | 444.740 | -2.873% |
| Degrees 1–9 RMS (pm) | 69.79137 | 70.25016 | +0.657% |
| Degrees 5–9 RMS (pm) | 55.65963 | 53.70367 | -3.514% |
| Threefold RMS (pm) | 7.27792 | 6.82265 | -6.256% |
| Sixfold RMS (pm) | 48.58794 | 48.41396 | -0.358% |
| Degree 1 RMS (pm) | 17.465879 | 23.135377 | +32.460% |
| Degree 2 RMS (pm) | 26.847724 | 30.109734 | +12.150% |
| Degree 3 RMS (pm) | 26.476153 | 23.863573 | -9.868% |
| Degree 4 RMS (pm) | 6.782126 | 6.299922 | -7.110% |
| Degree 5 RMS (pm) | 55.636574 | 53.687082 | -3.504% |
| Degree 6 RMS (pm) | 1.010977 | 0.518729 | -48.690% |
| Degree 7 RMS (pm) | 0.974147 | 0.955905 | -1.873% |
| Degree 8 RMS (pm) | 0.027444 | 0.020551 | -25.117% |
| Degree 9 RMS (pm) | 0.770747 | 0.773696 | +0.383% |

The sixth-degree term drops by nearly half. The seventh-degree and sixfold components improve much less. All three scrambles agree in the direction of the changes in C50 and degrees 6–8. The ninth degree rises slightly, and increases in lower orders leave the total degree 1–9 RMS slightly higher. In the wave image, threefold modulation decreases while sixfold modulation increases. Splitting pixels preserves both trends.

### Coefficient fit

The degree-nine fit uses the same polar convention on both sides. W contains Cₙₘ ρⁿ⁺¹ cos[m(θ − φ)] / (n + 1), where ρ is the canonical direction cosine relative to the mapped central ray. A scalar gradient is projected onto the mean-energy landing map. Axisymmetric terms are signed. Other entries are amplitudes. The last two columns give Cₙₘ × 0.030ⁿ in pm. Individual terms can cancel, especially when refitting lower degrees.

| Coefficient | Previous value | New value | Previous at 30 mrad (pm) | New at 30 mrad (pm) |
| --- | ---: | ---: | ---: | ---: |
| C10 (nm) | 3.57234 | 2.89629 | 107.17 | 86.889 |
| C23 (µm) | 0.0265023 | 0.0299498 | 23.852 | 26.955 |
| C30 (µm) | -25.9839 | -22.9973 | -701.57 | -620.93 |
| C43 (mm) | 0.0485272 | 0.0554216 | 39.307 | 44.892 |
| C50 (mm) | 39.0038 | 35.8825 | 947.79 | 871.94 |
| C56 (mm) | 4.65511 | 4.6882 | 113.12 | 113.92 |
| C63 (m) | 0.0332997 | 0.0221065 | 24.275 | 16.116 |
| C70 (m) | -24.047 | -24.6192 | -525.91 | -538.42 |
| C76 (m) | 0.233043 | 0.201659 | 5.0966 | 4.4103 |
| C83 (m) | 48.2639 | 36.4063 | 31.666 | 23.886 |
| C90 (m) | 13107.9 | 13562.3 | 258 | 266.95 |
| C96 (m) | 26.7658 | 16.7056 | 0.52683 | 0.32882 |

### Dependence on fit order and source sample

Use the same row for each paired comparison. Changing the highest degree changes how the scalar fit allocates radial error among C30, C50, C70 and C90. The three source scrambles share a source model. Their spread is useful for checking sensitivity.

| C50 (mm) | Previous | New | Difference |
| --- | ---: | ---: | ---: |
| Fit through degree 5 | 24.85423 | 21.64964 | -3.20458 |
| Fit through degree 7 | 20.15992 | 16.56291 | -3.59700 |
| Fit through degree 9 | 39.00380 | 35.88246 | -3.12134 |

| Seed | Previous C50 (mm) | New C50 (mm) | Change (mm) | RMS shift (nm) | C50 shift at RMS waist (µm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [67981](data/normal_focus/analysis/paired_67981.json) | 37.59965 | 34.44140 | -3.15824 | 40.000040 | +1.86236 |
| [86179](data/normal_focus/analysis/paired_86179.json) | 40.01334 | 36.91741 | -3.09592 | 39.999930 | +1.99628 |
| [62191](data/normal_focus/analysis/paired_62191.json) | 39.57417 | 36.46852 | -3.10564 | 39.999940 | +1.97213 |

## Isolated objective adjustment

The original active specimen surface is at z = 1599.1999975 mm from the tip. Positive offsets are downstream. A 65,536-launch [calibration](data/normal_focus/calibration.json) estimated the movement of the geometric focus at 0.243873 nm per µA of signed objective current. The two objective packs remain in series. Increasing their common current by 164.017903 µA slightly reduces its magnitude. Every other excitation stays fixed for this experiment.

We locate each focus by setting the current-weighted covariance of position and slope to zero, then check for the least RMS radius in the physical scan. The wave D50 and D95 can have their minima at other planes. Every scan starts at the stored specimen-plane phase space and follows the relativistic Lorentz equations in the local installed field. The z coordinate and Bz used in the canonical angular fit are recomputed for each plane. This assumes the specimen moves to each plane with vacuum upstream.

![Through-focus comparison of the two objective excitations](data/normal_focus/analysis/focus.png)

The [full scan archive](data/normal_focus/analysis/focus.json) and [121-plane table](data/normal_focus/analysis/focus.csv) contain both scans at 5 nm spacing over ±100 nm, 0.5 nm spacing over ±4 nm, added ±0.25 nm samples and the original target planes. Nominal and displaced targets use matched positions 0 and +40 nm. The RMS comparison uses the measured minima, which are slightly downstream of both targets.

| Case | OL (A) | z offset (nm) | D50 wave (pm) | D95 wave (pm) | α95 (mrad) |
| --- | ---: | ---: | ---: | ---: | ---: |
| New Normal, target | -11.9311352656 | 0.000000 | 115.500 | 563.253 | 29.65636 |
| New Normal, RMS focus | -11.9311352656 | 0.437989 | 117.994 | 560.648 | 29.65636 |
| OL adjusted, target | -11.9309712477 | 40.000000 | 115.533 | 563.202 | 29.65542 |
| OL adjusted, RMS focus | -11.9309712477 | 40.437959 | 118.034 | 560.591 | 29.65542 |

### Are the aberrations different after refocusing?

The first two numerical columns show the isolated objective change at the original observation plane, including defocus. The next two show the same experiment at each current's own RMS focus. The last column subtracts the two focused values. The result includes the physical field and the local angular-coordinate convention. Small differences are numerical predictions and do not establish instrumental detectability.

| Metric | Nominal at 0 nm | Adjusted at 0 nm | Nominal focus | Adjusted focus | Difference at focus |
| --- | ---: | ---: | ---: | ---: | ---: |
| C10 (nm) | 2.8962930 | -37.0894384 | 3.3342819 | 3.3485211 | +0.01423924 |
| C30 (µm) | -22.9972624 | -23.0411185 | -22.9970434 | -23.0208999 | -0.02385653 |
| C50 (mm) | 35.8824625 | 35.8843863 | 35.8824627 | 35.8844030 | +0.00194033 |
| Degree 6 RMS (pm) | 0.5187295 | 0.5187280 | 0.5187294 | 0.5187262 | -0.00000326 |
| Degree 7 RMS (pm) | 0.9559047 | 0.9540659 | 0.9559249 | 0.9559304 | +0.00000556 |
| Degree 8 RMS (pm) | 0.0205509 | 0.0205980 | 0.0205504 | 0.0205506 | +0.00000022 |
| Threefold RMS (pm) | 6.8226505 | 8.4465879 | 6.8573368 | 6.8547870 | -0.00254982 |
| Sixfold RMS (pm) | 48.4139560 | 48.4229630 | 48.4138618 | 48.4142711 | +0.00040924 |
| RMS radius (pm) | 108.7170355 | 879.6223885 | 108.3051165 | 108.2878958 | -0.01722063 |

At the new waist the change in C50 is about +0.0054%. The signed C30 change is about −0.024 µm. The residual C10 at each waist is expected because the RMS criterion balances all angles and energies. Its optimum can differ from the plane at which a fitted paraxial defocus term vanishes.

### Moving the observation plane with the adjusted current held fixed

The offsets below are relative to the new RMS focus. C10 follows the axial displacement closely. Angular harmonics in the transverse landing map can change with defocus, particularly when the map from entrance angles to output angles is nonlinear. A variation across planes alone does not establish a change of the lens excitation.

| Offset (nm) | C10 (nm) | C30 (µm) | C50 (mm) | Degree 6 (pm) | Degree 7 (pm) | Degree 8 (pm) | Threefold (pm) | Sixfold (pm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -100 | -96.6514791 | -23.0708990 | 35.8843620 | 0.5187307 | 0.9513198 | 0.0206678 | 18.9211089 | 48.4357656 |
| -75 | -71.6514790 | -23.0583992 | 35.8843722 | 0.5187296 | 0.9524724 | 0.0206385 | 14.1882282 | 48.4303920 |
| -50 | -46.6514789 | -23.0458994 | 35.8843824 | 0.5187284 | 0.9536250 | 0.0206092 | 9.8607774 | 48.4250184 |
| -25 | -21.6514789 | -23.0333996 | 35.8843927 | 0.5187273 | 0.9547777 | 0.0205799 | 6.7672515 | 48.4196447 |
| -5 | -1.6514789 | -23.0233999 | 35.8844009 | 0.5187264 | 0.9556999 | 0.0205565 | 6.5221998 | 48.4153458 |
| +0 | 3.3485211 | -23.0208999 | 35.8844030 | 0.5187262 | 0.9559304 | 0.0205506 | 6.8547870 | 48.4142711 |
| +5 | 8.3485211 | -23.0184000 | 35.8844051 | 0.5187260 | 0.9561610 | 0.0205448 | 7.3172663 | 48.4131963 |
| +25 | 28.3485212 | -23.0084002 | 35.8844134 | 0.5187251 | 0.9570833 | 0.0205214 | 10.0405263 | 48.4088974 |
| +50 | 53.3485212 | -22.9959005 | 35.8844238 | 0.5187239 | 0.9582361 | 0.0204921 | 14.3968011 | 48.4035237 |
| +75 | 78.3485213 | -22.9834008 | 35.8844342 | 0.5187228 | 0.9593891 | 0.0204628 | 19.1404087 | 48.3981500 |
| +100 | 103.3485214 | -22.9709012 | 35.8844447 | 0.5187217 | 0.9605421 | 0.0204335 | 24.0431750 | 48.3927763 |

Step halving and reverse propagation were checked at ±250 nm for 2,048 endpoints per excitation. Maximum deviations were 3.32e-12 pm for refinement and 3.31e-12 pm for the round trip. A straight-line extension at 250 nm would differ by as much as 1.163 pm. These local tests do not measure error in the upstream magnetic field.

## Geometry, field and crossover checks

![Representative paths and axial field for the two nominal Normal settings](data/normal_focus/analysis/column.png)

The original C1, C2 and objective pole pieces and coil geometries are unchanged. The C1 current and opening remain −10 A and 1,000 µm. C2 remains at 0 A with the full 100 µm opening. No phase plate, additional aperture or energy selection is present. Heating and saturation are omitted under the linear FEM model. The [nominal relay](data/normal_focus/relay.json), [adjusted relay](data/normal_focus/shifted.json) and [sampled axial fields](data/normal_focus/analysis/axial.csv) record the settings. Physical hardware feasibility, scan calibration and exact corrector conjugacy were not verified.

| Seed | Excitation | C1–C2 (mm) | C3–ADL (mm) | Corrector (mm) | Output (mm) | Matched current (pA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 67981 | Previous | 598.015 | 1028.020 | 1215.033 | 1474.044 | 136.928000 |
| 67981 | New | 598.015 | 1029.040 | 1212.033 | 1496.004 | 136.928000 |
| 67981 | OL adjusted | 598.015 | 1029.040 | 1212.033 | 1496.004 | 136.928000 |
| 86179 | Previous | 598.015 | 1028.020 | 1215.033 | 1474.044 | 136.260966 |
| 86179 | New | 598.015 | 1029.040 | 1212.033 | 1496.004 | 136.260966 |
| 86179 | OL adjusted | 598.015 | 1029.040 | 1212.033 | 1496.004 | 136.260966 |
| 62191 | Previous | 598.015 | 1028.020 | 1215.033 | 1474.044 | 137.120946 |
| 62191 | New | 598.015 | 1029.040 | 1212.033 | 1496.004 | 137.120946 |
| 62191 | OL adjusted | 598.015 | 1029.040 | 1212.033 | 1496.004 | 137.120946 |

The column count excludes the gun crossover. No waist occurs between C2 and C3. The axial coordinates identify sampled observation planes with neighbors about 1 mm apart. The last waist moves about 22 mm downstream relative to the previous setting. A 40 nm movement of the final probe is far below the column survey spacing and is resolved separately by near-focus integration.

| Winding or series pair | Previous current (A) | New current (A) |
| --- | ---: | ---: |
| probe_hp1_hexapole | 6.0159869947 | 6.0046422877 |
| probe_hp2_hexapole | 9.8643243120 | 10.6426439370 |
| probe_hpol_hexapole_x | -12.3293672428 | -11.0848039261 |
| probe_hpol_hexapole_y | 12.3732288235 | 18.3139045266 |
| probe_tl21_lens | 142.0550630948 | 144.8864578112 |
| probe_tl22_lens | -145.0881640272 | -149.1405469220 |
| condenser_lens_3 | -3.9894765879 | -3.9783571442 |
| mini_condenser | 150.6095442023 | 147.1171457946 |
| objective_lens | -11.7890916642 | -11.9311352656 |
| adapter_lens | -10.1299493280 | -4.4406377893 |
| probe_tl12_lens | -109.2274971520 | -95.4713419398 |
| probe_hpc_hexapole_x | -43.0449408057 | -40.6194158745 |
| probe_hpc_hexapole_y | 20.1018350003 | 19.8741087347 |
| qpolx | 0.0123427158 | 0.0148816266 |
| qpoly | -0.0068493783 | -0.0065205656 |

## Search, sampling and numerical sensitivity

The [checkpoint](data/normal_focus/checkpoint.json) records 21 accepted updates in four stages of 3, 11, 4 and 3. The search used 15 independent controls and the original FEM basis. Its objective separates signed C50 from orthogonal degrees 6, 7 and 8. It also penalizes threefold and sixfold components, power outside six radii and distant peaks. The wave cost uses the transmitted energy distribution. Neither Cc nor an energy derivative appears in the cost.

The 65,536-launch search population (seed 28197) was also used to [screen candidates](data/normal_focus/screening.json) with 19 groups. A candidate with C50 near 33.93 mm gave a 6.14% third intensity harmonic on that grid. O3 reduced that harmonic to 1.95% with C50 near 35.75 mm. We selected O3 and applied a +0.85 µA objective trim to favor the central current in a local defocus check. The result is a compromise among the probe sizes, individual coefficients, symmetry and tails. The large paired sample was separate from the search. The physical scope is the simulated illumination at the specimen, independent of crystal or detector response.

The three paired scrambles contain 393,216 base launches with antipodal pairing. Angular quadrature uses 16 azimuths per base launch, including 135,302 base C2 survivors. Each excitation therefore represents **6,291,456 weighted input directions and 2,164,832 trajectories reaching the specimen**. Every retained direction was propagated individually through the non-round fields. There are 599 parent IDs, with an effective source-pair count of 324.6. These are correlated samples, so the trajectory count cannot be interpreted as independent source or energy draws.

The two new excitations share propagation through verified identical RK nodes to 1568.121079 mm. Both physical tails are then traced separately. Each GPU batch has 64 double-precision CPU controls for the shared interval and each tail. Source IDs, entry states, energies, current weights, grouping, current conservation and intensity hashes are checked independently. The previous Normal data are reused from the [archived run](data/normal_geometry/wave_after/report.json).

The primary calculation sums 128 mutually incoherent energy groups, retaining 0.328089 eV RMS spread. For the [alternate calculation](data/normal_focus/analysis/unrotated.json) we retain only the original azimuths with their full weights. The alternate changes the image width from 6.144 to 7.680 nm, pitch from 4 to 6 pm and spatial map, phase and energy response orders from 9/12/3 to 10/14/5 together. Differences can reflect all of these choices. Both grids use the same empirical single-pupil model and residual translations.

| Calculation | Previous D50 (pm) | New D50 (pm) | Previous D95 (pm) | New D95 (pm) | Previous beyond 1 nm (pA) | New beyond 1 nm (pA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | 116.569 | 115.500 | 569.403 | 563.253 | 0.898804 | 0.897164 |
| Main, continuous disk | 116.514 | 115.437 | 569.348 | 563.222 | 0.898804 | 0.897164 |
| Alternate | 114.853 | 113.807 | 569.221 | 562.952 | 0.921229 | 0.920387 |

- Main, before — Minimum effective rays per channel 576.0. No reconstruction warnings.
- Main, after — Minimum effective rays per channel 576.0. No reconstruction warnings.
- Alternate, before — Minimum effective rays per channel 36.0. Sparse angular sampling within an energy channel.
- Alternate, after — Minimum effective rays per channel 36.0. Sparse angular sampling within an energy channel.

The paired D50 gain is 1.069 pm on the primary grid and 1.046 pm on the alternate grid. The corresponding D95 gains are 6.150 and 6.269 pm. The alternate calculation changes the absolute D50 by more than the design improvement, so the paired differences are more informative than the last digits of any one estimate. For the four primary wave images a separate 32 × 32 boundary-pixel check recovered the reported fractions to within 0.003 percentage points. The two wave images at the measured RMS waists differ by about 0.04 pm in D50 and 0.06 pm in D95. Such small changes do not establish a practical resolution difference.

## Reproduction from the recorded currents

Use a new output directory in PowerShell from the project root with the project Python environment, FEM and gun profiles installed. The CPU path requires no CUDA packages. Add `--cuda` to the transport command to use CuPy on a compatible CUDA system. Replay verifies the prior Normal currents and recalibrates the series focus increment. A new local search with `--refit` can follow a different numerical path.

```powershell
$env:PYTHONPATH = 'src;.;tools/nanoprobe_total_field'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$out = 'tmp/normal-focus-repeat'
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $py "$t/normal_focus_fit.py" $out --gun-cache "$out/train.npz"
foreach ($seed in 67981,86179,62191) {
    $opts = @('--gun-cache', "$out/gun$seed.npz", '--count', 131072, '--seed', $seed,
              '--azimuths', 16, '--prefix', "$out/prefix$seed", '--shifted-relay', "$out/shifted.json")
    & $py "$t/normal_transport.py" "$out/relay.json" "$out/after/$seed" @opts
    & $py "$t/focus_scrambles.py" $out $seed
}
foreach ($case in 'after','target','reference','shifted','focused','moved','check','compare','finish') {
    & $py "$t/focus_validation.py" $out $case
}
```

The [search](../../tools/nanoprobe_total_field/normal_focus_fit.py), [paired transport](../../tools/nanoprobe_total_field/normal_transport.py), [local propagation](../../tools/nanoprobe_total_field/normal_planes.py) and [wave validation](../../tools/nanoprobe_total_field/focus_validation.py) implement these steps. Each of the four primary reports has a matching `wave.npz` containing coordinates in nm and current in µA per pixel.

- [Nominal at the original surface](data/normal_focus/wave_after/report.json)
- [Adjusted objective at +40 nm](data/normal_focus/wave_target/report.json)
- [Nominal at its RMS focus](data/normal_focus/wave_focused/report.json)
- [Adjusted objective at its RMS focus](data/normal_focus/wave_moved/report.json)
