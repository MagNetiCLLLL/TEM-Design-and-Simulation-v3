# Large Angle geometric correction at fixed transmitted current

The [C83, C90 and outer-current study](large_angle_outer.md) uses
this setting as the reference on four matched launch populations.

The revised FEM setting gives a simulated **D50 of 48.77 pm** and
**D95 of 351.40 pm** at **35.295 mrad** with **five column crossovers**.
Both settings deliver **248.98574 pA** through the same **2.85 µm C2**
aperture. The objective requires much stronger excitation in the linear
magnetic model. These values describe the incident wave at the specimen.

Against the same reference electrons, **D50 falls by 5.8% and D95 by
7.3%**. Combined geometric error in orders five through nine falls by
45.7%. Beyond a 1 nm radius, peak density drops by 35.7% and integrated
current by 7.1%. The most pronounced change in the halo is a reduction
of the bright directional lobes.

Select **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Experimental · Higher-order geometry · 200 µm C1**.
The GUI offers a seven-channel preview on 524,288 launches. The figures
below use the full three-scramble population with 128 channels. The
[previous objective coil setting](large_angle_coil.md) remains selectable.

## Probe and threefold structure

![Matched probes at the same density scale, enclosed current and sidelobes](data/large_angle_geometric/analysis/comparison.png)

| Quantity | Previous coil FEM | Geometric correction | Change |
| --- | ---: | ---: | ---: |
| Wave D50 (pm) | 51.79 | 48.77 | -5.8% |
| Wave D80 (pm) | 143.55 | 135.35 | -5.7% |
| Wave D95 (pm) | 379.06 | 351.40 | -7.3% |
| Wave FWHM (pm) | 32.19 | 31.34 | -2.7% |
| Third harmonic (%) | 2.097 | 1.895 | -9.6% |
| Third harmonic, 4 × 4 subcells (%) | 1.658 | 0.996 | -39.9% |
| Wave α95 (mrad) | 35.443 | 35.295 | -0.4% |
| Spectral edge (mrad) | 39.551 | 39.084 | -1.2% |
| Ray D50 (pm) | 41.16 | 38.33 | -6.9% |
| Ray D95 (pm) | 203.61 | 186.97 | -8.2% |
| Ray α95 (mrad) | 35.276 | 35.127 | -0.4% |

Diameters enclose the specified fraction of the full current about its
centroid at the fixed specimen plane (z = 1599.2 mm). FWHM is the median
half-height chord through the main peak. The semiangle α95 contains 95%
of the angular current about its mean direction. The spectral edge is
listed separately. No downstream refocus or angular cut was applied.

The intensity statistic sums the magnitudes of the third azimuthal
Fourier component in successive 25 pm annuli, divided by total current.
This prevents triangular features at different orientations from cancelling.
The second measurement splits each cell into 16 equal parts for both
azimuth and ring assignment. The geometric threefold metric below
measures displacement and has units of length.
The two intensity estimates agree on the direction of improvement.
Their different magnitudes show sensitivity to angular integration
near the center. We retain the original pixel convention for comparison.

## Distant sidelobes

Cuts are **radii** about the intensity centroid. Each entry runs from
the previous coil design to the revised one. The peak is the strongest
individual pixel outside the cut. The last column divides that peak by
the central maximum of the same image.

| Radius (nm) | Current outside (pA) | Change | Peak outside (pA/nm²) | Change | Peak ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 8.1613 → 7.3178 | -10.3% | 79.3820 → 58.5954 | -26.2% | 0.000625 → 0.000425 |
| 0.50 | 3.4485 → 3.2000 | -7.2% | 8.7252 → 5.6607 | -35.1% | 6.87e-05 → 4.11e-05 |
| 0.75 | 2.2526 → 2.0917 | -7.1% | 2.9316 → 1.6489 | -43.8% | 2.31e-05 → 1.2e-05 |
| 1.00 | 1.6627 → 1.5443 | -7.1% | 1.2854 → 0.8264 | -35.7% | 1.01e-05 → 6e-06 |

The [full comparison](data/large_angle_geometric/analysis/comparison.json)
includes absolute current, peak ratios and an 8 × 8 boundary-cell
integration for each cut. The [reference](data/large_angle_geometric/wave_before/wave.npz)
and [revised](data/large_angle_geometric/wave_after/wave.npz) arrays
store current per pixel in µA. Summing every pixel reproduces the specimen current.

## Geometric orders at the mean energy

![Matched incident disks and order-resolved displacements](data/large_angle_geometric/analysis/orders.png)

| Vector error | Previous RMS (pm) | Revised RMS (pm) | Change |
| --- | ---: | ---: | ---: |
| Order 5 | 10.516 | 6.080 | -42.2% |
| Order 6 | 6.979 | 3.404 | -51.2% |
| Order 7 | 3.922 | 1.708 | -56.5% |
| Order 8 | 0.964 | 0.309 | -67.9% |
| Order 9 | 0.507 | 0.474 | -6.6% |
| Orders 5–9 combined | 13.261 | 7.196 | -45.7% |
| All orders 1–9 | 21.246 | 17.509 | -17.6% |
| Threefold vector error | 10.204 | 6.433 | -37.0% |

The weighted model maps incident slopes to the measured specimen
coordinates. It includes terms through degree nine and separates the
linear response to energy through spatial degree three. At the mean
energy, increasing-degree orthogonalization on the uniformly weighted
incident disk removes all lower-order components from each row. The
combined value is the quadrature sum of orders five through nine.
The threefold row combines the +3 and −3 Fourier modes of the radial
and tangential error. It overlaps the order rows.

### Effective aberration coefficients

The scalar fit uses the gradient of
W = Σ Cₙₘ ρⁿ⁺¹ cos[m(θ − φₙₘ)] / (n + 1) on the mapped canonical pupil,
with ray orders through nine. Axisymmetric coefficients retain their
sign. Other entries are amplitudes. The last two columns scale each
coefficient by 0.035ⁿ to compare individual radial contributions.
The pupil is noncircular and the contributions can cancel.

| Term | Previous | Revised | Previous at 35 mrad (pm) | Revised at 35 mrad (pm) |
| --- | ---: | ---: | ---: | ---: |
| C30 (µm) | -5.4911 | -2.1714 | -235.430 | -93.098 |
| C50 (mm) | 2.0245 | 0.40202 | 106.329 | 21.115 |
| C70 (m) | 7.9057 | 5.0463 | 508.645 | 324.677 |
| C90 (m) | -1703.7 | -2056.3 | -134.280 | -162.072 |
| C23 (µm) | 0.057114 | 0.021858 | 69.965 | 26.776 |
| C43 (µm) | 387 | 186.86 | 580.735 | 280.402 |
| C63 (mm) | 471.04 | 276.87 | 865.901 | 508.967 |
| C83 (m) | 9.9853 | 67.701 | 22.486 | 152.453 |
| C56 (mm) | 0.89065 | 0.31878 | 46.779 | 16.743 |

The magnitudes of C83 and C90 increase in this projection. Each
orthogonal order from five through nine still decreases. The individual
monomials are correlated over the illuminated pupil and their amplitudes
cannot be added as independent RMS errors.

The fitted coefficients depend on the retained orders and weighting.
Truncating at ray order 5, 7 and 9 gives C50 in mm of **1.236, 7.148, 2.024**
for the reference and **1.169, 3.853, 0.402** for the revised design. The
[earlier fit convention](data/large_angle_geometric/geometric/comparison.json)
uses the full population at its original energies and a sixth-degree
phase. Under that convention C50 is 2.0574 → 1.9588 mm.
Use the orthogonal displacements and propagated intensities to assess
net performance. The [ray maps](data/large_angle_geometric/geometric/comparison.png)
and [full polar decompositions](data/large_angle_geometric/analysis/comparison.json)
include the relevant angular and spatial information.

## Equal-current test

The [reference trace](data/large_angle_geometric/before/result.json)
and [revised trace](data/large_angle_geometric/after/result.json)
use the same C1 and C2 currents, the same 200 µm C1 stop and the
same 2.85 µm C2 stop. Each setting uses **1,835,008 weighted launches**,
75% more than the previous study. All 1,605,732 verified gun exits were
propagated through the column. All **933,230** electrons transmitted by
C2 reached the specimen. Their launch IDs, parent IDs, entrance states,
energies and individual weights agree exactly across designs.

| Seed | Launches | Gun exits | Specimen arrivals | Standalone pA | Pool contribution (pA) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 302781 | 1,048,576 | 917,560 | 533,278 | 249.19680 | 142.39817 |
| 98731 | 524,288 | 458,782 | 266,620 | 248.74165 | 71.06904 |
| 69847 | 262,144 | 229,390 | 133,332 | 248.62970 | 35.51853 |

Each angular scramble initially represents the whole source. Its fraction
of total launch count sets its weight in the pool. The first scramble
reproduces the previous reference landings and 249.1968 pA on its own.
The small difference from the pooled estimate comes from angular sampling.
These are weighted simulated trajectories sharing the same source parents.
The effective sample sizes are 210,054 rays and
437.6 source pairs.

The full traces use 2,286 observation planes with eight integration
substeps on the refined objective grid. Each gun run shows one separate
crossover. The five column waist positions in mm are

- Previous coil FEM — 545.577, 772.250, 1013.020, 1204.054, 1510.043
- Geometric correction — 545.577, 772.250, 1005.281, 1205.014, 1510.043

The [96 antipodal launch pairs](data/large_angle_geometric/pairs.json)
also passed the upstream inversion and joint field-rotation checks.
Both members of 84 pairs reached the specimen and both members of
the other 12 stopped at C2.

## Wave reconstruction and sensitivity

The model fits the canonical pupil from the transmitted states and
propagates each energy group coherently. It then adds the intensities
incoherently with the original current weights and unresolved translation
spread. The baseline reconstruction uses a degree-nine angular map,
a degree-twelve phase, 128 energy groups and 1536 × 1536 samples at
4 pm pitch. Both beams have the same 0.3367 eV RMS energy
spread. The least populated group contains 363.6
effective rays. Neither primary reconstruction generated a sampling warning.

| Reconstruction | D50 (pm) | D95 (pm) | Third harmonic (%) | Current past 1 nm (pA) | Peak past 1 nm (pA/nm²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 groups | 50.87 → 47.90 | 379.17 → 351.67 | 2.023 → 1.801 | 1.6555 → 1.5376 | 1.276 → 0.824 |
| 128 groups | 51.79 → 48.77 | 379.06 → 351.40 | 2.097 → 1.895 | 1.6627 → 1.5443 | 1.285 → 0.826 |
| 128 groups, 9.216 nm field | 51.77 → 48.77 | 379.07 → 351.45 | 2.119 → 1.945 | 1.6819 → 1.5674 | 1.222 → 0.764 |
| 128 groups, higher orders | 51.79 → 48.78 | 379.01 → 351.35 | 2.104 → 1.904 | 1.6628 → 1.5444 | 1.285 → 0.827 |

The [64-group replay](data/large_angle_geometric/groups64.json)
tests energy grouping. The [2304 × 2304 replay](data/large_angle_geometric/wide.json)
enlarges the field at the same pitch, which also changes frequency spacing.
The [higher-order replay](data/large_angle_geometric/higher_order.json)
uses degrees 10 and 14 for the map and phase and degree 5 for the spatial
dependence of the linear energy term. The primary fit uses degree 3
for that term. These checks quantify model sensitivity on the same
electrons. They do not estimate experimental uncertainty.

For the revised design, changing the energy grouping from 64 to 128
shifts D50 by 0.87 pm. At 128 groups, the wider field and the higher
polynomial orders each shift D50 by less than 0.01 pm and D95 by less
than 0.05 pm. The reported digits allow comparisons between runs.

## Field and search

![Axial field and winding comparison](data/large_angle_geometric/field/profile.png)

The original condenser hardware, pole geometry, two series-connected
objective windings and seven annular sections are unchanged. The revised
[excitation file](data/large_angle_geometric/proposal.json) adjusts
the relay, multipoles, objective series current and auxiliary currents.
The [field samples](data/large_angle_geometric/field/profile.csv) and
[field summary](data/large_angle_geometric/field/profile.json) show
a shorter incoming half-field span (0.693 → 0.541 mm). The specimen
field changes from −11.532 to −14.555 T. The strongest on-axis field
is −31.940 T about 1.867 mm downstream of the gap center.

The model assumes a linear magnetic response without saturation or
thermal constraints. The fifth auxiliary section reaches approximately
316,936 A·turn and an average 380,476 A/mm². The maximum sampled bore
field reaches 111.37 T at radii up to 2.82 mm. This is a local numerical
result for the specified FEM mesh. It gives no assurance of winding
feasibility, calibration tolerance or reproducibility in hardware. The
downstream imaging and diffraction settings were outside this fit.

The [search](../../tools/nanoprobe_total_field/geometric_fit.py) used
16,384 launches with seed 8107. It penalized geometric displacement,
especially orders five to nine and threefold modes. Wave steps used
the intensity gradient to concentrate current, reduce the third harmonic
and penalize the outer current and strong peaks beyond 0.5 and 1 nm.
The merit excluded Cc, energy derivatives and energy filtering.
The source energy distribution remained active throughout propagation.
The legacy metadata key for dense waist sampling is retained.

The [15-step record](data/large_angle_geometric/checkpoint.json) stores
the accepted drives and the local response anchors. The
[training replay](data/large_angle_geometric/training.json) includes a
repeat of the last local step. The small training beam has sparse energy
groups. A separate [65,536-launch pilot](data/large_angle_geometric/pilot/result.json)
with seed 19271 checked the candidate before the full three-scramble run.
The accepted currents were fixed before that run.

## Reproduction

Run in PowerShell from the project root with a new output directory.
The first full trace builds or verifies all three gun caches. The second
reuses only the verified gun exits and propagates the entire column again.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$ref = 'docs/nanoprobe/data/large_angle_coil/proposal.json'
$out = 'tmp/repeat-geometry'
New-Item -ItemType Directory -Path $out
$gun = @("$out/gun302781.npz","$out/gun98731.npz","$out/gun69847.npz")
& $py "$t/geometric_fit.py" "$out/fit" --gun-cache "$out/training.npz" --repeat-step 15
$plan = "$out/fit/proposal.json"
& $py "$t/geometric_field.py" $ref $plan "$out/field"
& $py "$t/large_angle_aperture.py" $plan "$out/pilot" --gun-cache "$out/pilot.npz" --count 65536 --seed 19271
$a = "$out/before"
$b = "$out/after"
& $py "$t/geometric_population.py" $ref $a --gun-cache @gun
& $py "$t/geometric_population.py" $plan $b --gun-cache @gun
& $py "$t/geometric_wave.py" solve $a "$out/wave_before"
& $py "$t/geometric_wave.py" solve $b "$out/wave_after"
& $py "$t/geometric_wave.py" compare "$out/wave_before" "$out/wave_after" "$out/analysis"
& $py "$t/geometric_orders.py" $a $b "$out/analysis/comparison.json" "$out/analysis/orders.png"
& $py "$t/large_angle_report.py" $a $b "$out/geometric" --common-scale
& $py "$t/objective_grid.py" $a $b "$out/groups64.json" --bins 64
& $py "$t/objective_grid.py" $a $b "$out/wide.json" --bins 128 --pixels 2304 --field-nm 9.216
& $py "$t/objective_grid.py" $a $b "$out/higher_order.json" --bins 128 --higher-order
& $py "$t/c12_pairs.py" "$out/pairs.json" $b
~~~

For a wave-only repeat, set $a and $b to the two archived trace folders
in [the study directory](data/large_angle_geometric/) and start with the
two solve commands. Keep output paths separate from the archived folders.
