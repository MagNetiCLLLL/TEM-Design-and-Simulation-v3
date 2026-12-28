# Large Angle correction of C83, C90 and outer current

The selected setting gives a **48.50 pm D50** and
**348.25 pm D95** at **35.814 mrad** in the
128-group wave calculation. All five column crossovers are present.
Specimen current stays at **249.05325 pA** through the
unchanged **2.85 µm C2 aperture**.

The reference is the [previous geometric correction](large_angle_geometric.md)
on the same expanded population. C83 magnitude changes by -10.24%
and absolute C90 by -12.79% in the ninth-order projection.
These are incident-probe simulations using linear magnetic material.
The revised field needs extremely high auxiliary excitation.

**When to use this setting.** The revised probe reduces threefold
displacement by 13.68% and carries less integrated current outside each
tested radius from 0.25 to 2 nm. Its strongest peak outside 0.25 nm
falls by 3.83%. For experiments sensitive to isolated distant peaks,
the previous setting remains preferable. The maximum densities outside
0.50, 0.75 and 1.00 nm rise by 6.20%, 5.30% and 3.22% respectively.
The same pattern persists with more field of view and higher fit orders.

The correction also redistributes geometric error. C50 rises from
0.395 to 0.653 mm. Fifth-order displacement grows enough to raise the
combined RMS of orders 5–9 by 11.70% despite decreases in orders 6–9.
The revised preset is an optional local solution.

Choose **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Experimental · C83, C90 and outer current · 200 µm C1**.
The earlier choices remain available. The seven-group GUI preview uses
524,288 launches. Use the paired calculation below to reproduce the table.

![High-order terms, displacement, integrated current and peak density](data/large_angle_outer/analysis/metrics.png)

## Probe at the fixed specimen plane

![Two wave probes on one absolute intensity scale](data/large_angle_outer/analysis/comparison.png)

| Quantity | Previous geometry | Revised | Relative change |
| --- | ---: | ---: | ---: |
| Wave D50 (pm) | 48.771 | 48.503 | -0.55% |
| Wave D80 (pm) | 135.627 | 134.827 | -0.59% |
| Wave D95 (pm) | 351.820 | 348.252 | -1.01% |
| Wave FWHM (pm) | 31.334 | 30.929 | -1.29% |
| Third harmonic (%) | 1.854 | 1.747 | -5.76% |
| Third harmonic, 4 × 4 cells (%) | 0.988 | 0.781 | -21.01% |
| Wave α95 (mrad) | 35.295 | 35.814 | +1.47% |
| Spectral edge (mrad) | 39.084 | 39.635 | +1.41% |
| Ray α95 (mrad) | 35.129 | 35.657 | +1.50% |
| Ray D50 (pm) | 38.348 | 38.291 | -0.15% |
| Ray D95 (pm) | 187.183 | 186.549 | -0.34% |

Wave D50 and D95 enclose 50% and 95% of total current about the intensity
centroid. We used the previous 8 × 8 subcell convention at each crossing.
The ray diameters measure traced positions at the same plane. There is
no additional focus adjustment. The convergence semiangle α95 contains
95% of the angular current about the mean direction. It is distinct from
the spectral edge. The design window is 35 ± 1 mrad, so some of the
difference in probe size can come from the change in convergence.

The third harmonic sums the magnitude of each annulus's third Fourier
component, normalized to total current. Each annulus is 25 pm wide.
A second measurement divides each pixel into 16 subcells when computing
its radius and azimuth. Both conventions are shown because the brightest
central pixels can change the value appreciably.

## Outer current and sidelobe peaks

All cuts are radii from the centroid. Absolute peak density is the largest
individual pixel density remaining outside that cut. The peak ratio uses
the central maximum of each probe. Arrows run from reference to revised.

| Radius (nm) | Current outside (pA) | Change | Peak outside (pA/nm²) | Change | Peak ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 7.32678 → 7.17618 | -2.06% | 59.0706 → 56.8106 | -3.83% | 0.0004287 → 0.000404 |
| 0.50 | 3.19992 → 3.14634 | -1.67% | 5.6664 → 6.0179 | +6.20% | 4.112e-05 → 4.28e-05 |
| 0.75 | 2.09164 → 2.06109 | -1.46% | 1.6603 → 1.7483 | +5.30% | 1.205e-05 → 1.243e-05 |
| 1.00 | 1.54420 → 1.52077 | -1.52% | 0.8224 → 0.8489 | +3.22% | 5.969e-06 → 6.037e-06 |

These cumulative regions overlap. They cannot be added together. The
[comparison record](data/large_angle_outer/analysis/comparison.json)
also reports current fractions with split boundary pixels.

## Coefficients and geometric errors

The same mean-energy model fits specimen displacements and canonical
angles as polynomials of the incident slopes. It separates a linear
energy term through spatial degree three and then evaluates the geometry
at mean energy. A scalar wave aberration W is projected through ray degree
nine using uniform area on the incident disk. The convention is
W = Σ Cₙₘ ρⁿ⁺¹ cos[m(θ − φₙₘ)] / (n + 1).
The axisymmetric coefficients retain their signs. Other coefficients
give magnitudes. The final column rescales each coefficient by 0.035ⁿ.
This common reference radius facilitates comparison across orders.

| Term | Previous geometry | Revised | Change in magnitude | At 35 mrad (pm) |
| --- | ---: | ---: | ---: | ---: |
| C83 (m) | 67.7395 | 60.8054 | -10.24% | 152.541 → 136.926 |
| C90 (m) | -2060.82 | -1797.15 | -12.79% | -162.425 → -141.643 |
| C23 (µm) | 0.0218265 | 0.0232524 | +6.53% | 26.737 → 28.484 |
| C43 (µm) | 186.695 | 180.85 | -3.13% | 280.159 → 271.387 |
| C63 (mm) | 276.732 | 254.039 | -8.20% | 508.706 → 466.991 |
| C30 (µm) | -2.16596 | -2.46153 | +13.65% | -92.865 → -105.538 |
| C50 (mm) | 0.394502 | 0.653482 | +65.65% | 20.720 → 34.322 |
| C70 (m) | 5.05326 | 4.52186 | -10.52% | 325.123 → 290.933 |
| C56 (mm) | 0.31699 | 0.36352 | +14.68% | 16.649 → 19.093 |

C83 orientation changes from -1.179°
to -0.798° modulo 120°. Both quadratures
of C83 enter the merit, along with signed C90. The individual coefficients
are strongly correlated. Their values depend on projection order,
coordinate convention and pupil shape. These effective terms include
finite-source correlations.

![Spatial displacement maps and orthogonal order RMS](data/large_angle_outer/analysis/orders.png)

| Displacement | Previous RMS (pm) | Revised RMS (pm) | Change |
| --- | ---: | ---: | ---: |
| Threefold vector | 6.431 | 5.551 | -13.68% |
| Orders 1–9 | 17.516 | 17.865 | +1.99% |
| Orders 5–9 | 7.183 | 8.024 | +11.70% |
| Order 5 | 6.063 | 7.175 | +18.33% |
| Order 6 | 3.403 | 3.164 | -7.01% |
| Order 7 | 1.713 | 1.608 | -6.12% |
| Order 8 | 0.307 | 0.302 | -1.58% |
| Order 9 | 0.474 | 0.467 | -1.45% |

The degree decomposition removes all lower polynomial orders before
measuring the next order. The combined RMS is a quadrature sum. The
threefold vector error combines signed +3 and −3 angular modes of
radial and tangential displacement and overlaps the order decomposition.

## Numerical checks

| Wave calculation | D50 (pm) | D95 (pm) | Third harmonic (%) | Beyond 1 nm (pA) | Peak beyond 1 nm (pA/nm²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 groups | 47.931 → 47.613 | 352.123 → 348.593 | 1.765 → 1.674 | 1.53742 → 1.51396 | 0.8188 → 0.8434 |
| 128 groups | 48.771 → 48.503 | 351.820 → 348.252 | 1.854 → 1.747 | 1.54420 → 1.52077 | 0.8224 → 0.8489 |
| 128 groups, 8.192 nm field | 48.765 → 48.503 | 351.835 → 348.234 | 1.825 → 1.713 | 1.56200 → 1.53988 | 0.7754 → 0.7936 |
| 128 groups, higher polynomial orders | 48.777 → 48.510 | 351.753 → 348.180 | 1.867 → 1.758 | 1.54433 → 1.52090 | 0.8231 → 0.8495 |

The primary grid is 1536 × 1536 at 4 pm pitch. Each energy group
propagates coherently, followed by an incoherent sum with the measured
weights and the unresolved translation spread. The measured energy RMS
of 0.33708 eV remains in the wave reconstruction.
At least 422.8 effective rays contribute
to every group. The primary runs have no sampling warnings.

The [energy check](data/large_angle_outer/groups64.json) halves the
number of channels. The [wide grid](data/large_angle_outer/wide.json)
uses 2048 × 2048 pixels at fixed pitch. The [polynomial check](data/large_angle_outer/higher_order.json)
raises the map, phase and energy-response spatial orders from 9, 12 and
3 to 10, 14 and 5. All three checks use every arrival.

### Continuous integration

A separate [Fourier integration](data/large_angle_outer/analysis/continuous.json)
evaluates the current of the periodic intensity interpolant inside a
continuous disk. We center the spectrum at the measured current centroid
and integrate each spatial frequency using 2 J₁(kR)/(kR), with unit
limit at zero. This checks the effect of subpixel assignment on small
diameter changes. It uses the same fields of view and energies.

| Continuous integral | Previous | Revised | Change |
| --- | ---: | ---: | ---: |
| D50 (pm) | 48.571 | 48.252 | -0.66% |
| D95 (pm) | 351.792 | 348.228 | -1.01% |
| D99 (pm) | 1269.277 | 1249.617 | -1.55% |
| Beyond 0.25 nm (pA) | 7.33154 | 7.18057 | -2.06% |
| Beyond 0.50 nm (pA) | 3.19934 | 3.14556 | -1.68% |
| Beyond 0.75 nm (pA) | 2.09180 | 2.06123 | -1.46% |
| Beyond 1.00 nm (pA) | 1.54400 | 1.52059 | -1.52% |
| Beyond 1.25 nm (pA) | 1.20891 | 1.18922 | -1.63% |
| Beyond 1.50 nm (pA) | 0.97549 | 0.95933 | -1.66% |
| Beyond 2.00 nm (pA) | 0.65443 | 0.64290 | -1.76% |

Continuous integration gives reductions of 0.32 pm in D50 and 3.56 pm
in D95, compared with 0.27 pm and 3.57 pm using the subcell convention.
The absolute D50 shifts more between 64 and 128 energy groups than
between designs. The paired reductions persist in every check above.

## Validation population

| Scramble seed | Launches | Gun exits | Arrivals | Standalone pA | Pooled pA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 302781 | 1,048,576 | 917,560 | 533,278 | 249.19680 | 124.59840 |
| 98731 | 524,288 | 458,782 | 266,620 | 248.74165 | 62.18541 |
| 69847 | 262,144 | 229,390 | 133,332 | 248.62970 | 31.07871 |
| 54863 | 262,144 | 229,398 | 133,312 | 249.52579 | 31.19072 |

Both designs use **2,097,152** weighted launches, up from
1,835,008. All 1,835,130 gun survivors were propagated.
Every one of the 1,066,542 electrons that passed C2 reached
the specimen. The raw IDs, parent IDs, energies, entrance states and
absolute current weights agree element by element. Each scramble
contributes its share of total launch count. These samples share source
parents. The effective counts are 239,807 weighted
rays and 437.6 weighted source pairs.

The [reference](data/large_angle_outer/before/result.json) extends
the verified three-scramble reference by [one new scramble](data/large_angle_outer/before/fourth/result.json).
Only entrance and specimen data were combined. Each of the two
reference histories has its own five-waist check. The
[revised full trace](data/large_angle_outer/after/result.json) tracks
all four scrambles together. The two fields use the same 2,286
observation planes, eight objective integration substeps, original C1
and C2 drives, 200 µm C1 and 2.85 µm C2. The measured column waists in mm are

- Reference, original three scrambles — 545.577, 772.250, 1005.281, 1205.014, 1510.043
- Reference, fourth scramble — 545.577, 772.250, 1005.281, 1205.014, 1510.043
- Revised, all four scrambles — 545.577, 772.250, 1005.281, 1205.014, 1510.043

Each gun run had one separate upstream crossover.
The [96 antipodal launch pairs](data/large_angle_outer/pairs.json)
also passed the inversion and joint field-rotation checks.

## Selection and field

The [search](../../tools/nanoprobe_total_field/outer_fit.py) uses
16,384 training launches with seed 8107. It differentiates the scalar
projection with respect to changes in both the landing map and the
canonical pupil. The cost includes C83, C90, threefold vector error,
intensity containment and outer peaks. It additionally penalizes
integrated current outside 1 nm and includes a pupil boundary term
to account for variations in angular support. The boundary term is
a search approximation. Every reported wave uses the reconstructed
physical pupil. No Cc or energy sensitivity is an optimization target.
No aperture or energy selection is applied to the recorded arrivals.

The [10-step record](data/large_angle_outer/checkpoint.json) stores the
accepted drives, steering offsets and local weights. The small training
beam underestimates the negative C90 projection, so the search uses a
small positive steering offset. The [training replay](data/large_angle_outer/training.json)
includes a repeat of the final step. A [65,536-launch pilot](data/large_angle_outer/pilot/result.json)
with seed 19271 checked five waists and transmission before the
2,097,152-launch validation of the frozen setting. The training and
screening populations do not enter the final wave calculation.

![Objective field and winding settings](data/large_angle_outer/field/profile.png)

The [excitation file](data/large_angle_outer/proposal.json) changes
the relay, multipoles, series objective current and seven auxiliary
windings while retaining the same mechanical geometry. The
[axial samples](data/large_angle_outer/field/profile.csv) and
[field summary](data/large_angle_outer/field/profile.json) show a change
in specimen Bz from −14.555 T to −14.949 T. The strongest on-axis field
is −34.033 T at +1.890 mm relative to the center of the pole gap.

The calculation assumes linear magnetism and omits saturation and heating.
Ring 5 reaches 382,085 A·turn and 458,685 A/mm² in this model. The bore
field magnitude reaches 120.59 T on the sampled grid out to 2.82 mm.
The solution is local to the chosen FEM mesh and excitation basis.
It does not establish practical winding tolerances, hardware feasibility
or performance of the downstream camera and projector settings.

## Reproduction

From the project root in PowerShell, use a new directory for each replay.
The first population command prepares or verifies the gun caches. The
reference extension reads the previous three-scramble archive and
recomputes the fourth cohort. A full fresh four-scramble reference
can also be generated by passing the reference proposal to
geometric_population.py with the same four caches.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$ref = 'docs/nanoprobe/data/large_angle_geometric/proposal.json'
$out = 'tmp/repeat-outer'
New-Item -ItemType Directory -Path $out
$gun = @("$out/gun302781.npz","$out/gun98731.npz","$out/gun69847.npz")
$fourth = "$out/gun54863.npz"
& $py "$t/outer_fit.py" "$out/fit" --gun-cache "$out/training.npz"
$plan = "$out/fit/proposal.json"
& $py "$t/geometric_field.py" $ref $plan "$out/field"
& $py "$t/large_angle_aperture.py" $plan "$out/pilot" --gun-cache "$out/pilot.npz" --count 65536 --seed 19271
$a = "$out/before"
$b = "$out/after"
& $py "$t/geometric_population.py" --gun-only --gun-cache @gun --extra-gun-cache $fourth
& $py "$t/extend_reference.py" $a --gun-cache @gun --extra-gun-cache $fourth
& $py "$t/geometric_population.py" $plan $b --gun-cache @gun --extra-gun-cache $fourth
& $py "$t/c12_pairs.py" "$out/pairs.json" $b
& $py "$t/geometric_wave.py" solve $a "$out/wave_before"
& $py "$t/geometric_wave.py" solve $b "$out/wave_after"
& $py "$t/geometric_wave.py" compare "$out/wave_before" "$out/wave_after" "$out/analysis"
& $py "$t/geometric_orders.py" $a $b "$out/analysis/comparison.json" "$out/analysis/orders.png"
& $py "$t/outer_audit.py" "$out/wave_before" "$out/wave_after" "$out/analysis/continuous.json"
& $py "$t/outer_metrics.py" "$out/analysis/comparison.json" "$out/analysis/continuous.json" "$out/analysis/metrics.png"
& $py "$t/objective_grid.py" $a $b "$out/groups64.json" --bins 64
& $py "$t/objective_grid.py" $a $b "$out/wide.json" --bins 128 --pixels 2048 --field-nm 8.192
& $py "$t/objective_grid.py" $a $b "$out/higher_order.json" --bins 128 --higher-order
~~~

For the wave-only replay, select the two saved population folders in
[the study archive](data/large_angle_outer/) and begin at the solve
commands. The full [reference intensity](data/large_angle_outer/wave_before/wave.npz)
and [revised intensity](data/large_angle_outer/wave_after/wave.npz) arrays
use µA per cell.
