# Large Angle probe with a finite-element objective winding design

The [next Large Angle study](large_angle_geometric.md) uses this setting
as its reference for higher-order geometric correction at fixed current.

At **35.446 mrad** with five column crossovers,
the selected field gives simulated **D50 of 51.62 pm** and
**D95 of 378.23 pm**. Intrinsic Cc falls by
**26.5%** to **0.78174 mm**.
The **249.1968 pA** specimen current is identical in both
traces. The main limitation is the very large excitation of the added
windings in this linear model. The result assumes magnetic calibration
on the chosen mesh.

Open **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Experimental · Objective coil FEM · 200 µm C1**.
The previous boundary design is still selectable. The GUI preview uses
seven energy channels. The separate high-statistics reconstruction below
uses all arrivals at the specimen and preserves their absolute current.

## What changed

The [preceding study](large_angle_objective.md) prescribed a bore-wall
field. Here we keep the nine original iron sections, the two series windings,
the 5.4 mm pole gap, and the 2.88 mm clear bore radius. Seven additional
annular winding sections generate the new field. The experimental preset
substitutes the whole solved objective response for **both** archived OL
packs. The former wall perturbation is absent. The upstream FEM responses,
including all non-axisymmetric correction terms, remain active.

The [reference](data/large_angle_coil/reference.json) repeats the previous
boundary design at its exact currents on the same refined integration grid
as the [new proposal](data/large_angle_coil/proposal.json). This is important
because the old probe was sensitive to integration step. The comparison
does not refocus either column after the settings are frozen.
Both the winding field and the other downstream drives have changed.
The matched-beam improvement describes the combined adjustment.
The separate auxiliary-current sweep isolates the effect of field shape.

## Matched launch results

The [previous design](data/large_angle_coil/previous/result.json)
and [coil design](data/large_angle_coil/validation/result.json)
use 1,048,576 weighted launches at seed 302781. Of the
917,560 gun exits, **533,278** pass C2 and
reach the specimen in each case. The particle IDs, source parents, energy,
incident coordinates and individual current weights match exactly. No
energy selection, reweighting, computational refocusing or cropping of
tail current is applied to either trace.

![Probe power, enclosed current and distant tails](data/large_angle_coil/analysis/comparison.png)

| Metric | Previous boundary design | Coil FEM | Relative change |
|---|---:|---:|---:|
| C1 and C2 diameters (µm) | 200 and 2.85 | 200 and 2.85 | — |
| Specimen current (pA) | 249.19680 | 249.19680 | — |
| Intrinsic Cc (mm) | 1.063610 | 0.781738 | -26.50% |
| Mechanical α95 (mrad) | 35.104 | 35.292 | — |
| Wave α95 (mrad) | 35.258 | 35.446 | — |
| Wave D50 (pm) | 67.84 | 51.62 | -23.90% |
| Wave D95 (pm) | 418.27 | 378.23 | -9.57% |
| Geometric D50 (pm) | 59.72 | 41.21 | -31.00% |
| Geometric D95 (pm) | 255.50 | 203.74 | -20.26% |
| Dominant peak FWHM (pm) | 35.08 | 32.20 | -8.21% |
| Threefold geometric RMS (pm) | 18.25 | 10.21 | -44.06% |
| Third harmonic of intensity (%) | 9.445 | 2.198 | -76.72% |
| Phase-gradient mismatch (pm) | 0.321 | 0.248 | — |

The reported wave uses 128 energy channels. D50 and D95 are
diameters enclosing 50% and 95% of the absolute current about its centroid.
The semiangles enclose 95% of the current. The third harmonic sums
the magnitudes of the third azimuthal Fourier component in 25 pm
annuli and divides by total current. Its numerical value depends on
sampling near the core. The geometric metric uses the signed radial
and tangential harmonics of the ray landing errors.

The five observed waist positions in mm from the emitting tip are
545.577, 772.250, 1009.001, 1204.054, 1498.044 for the previous design and
**545.577, 772.250, 1013.020, 1204.054, 1510.043** for the coil setting. The gun has one separate
crossover in each run. The aperture diameters and both condenser
excitations are identical. The comparison has 119,667
effective weighted rays and 437.5 effective
source pairs.

## Distant sidelobes

All cuts are **radii** from the intensity centroid. Peak values use the
strongest pixel outside the cut, retaining the directional lobes.

| Radius (nm) | Previous current beyond radius (%) | New current beyond radius (%) | Previous peak (pA/nm²) | New peak (pA/nm²) | Peak change |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 3.7927 | 3.2763 | 115.172 | 77.616 | -32.61% |
| 0.50 | 1.4875 | 1.3898 | 12.638 | 8.845 | -30.01% |
| 0.75 | 0.9555 | 0.9079 | 4.436 | 2.973 | -32.99% |
| 1.00 | 0.7013 | 0.6702 | 2.169 | 1.285 | -40.78% |

The [full comparison](data/large_angle_coil/analysis/comparison.json)
also includes subpixel boundary integration and peak-to-center ratios.
The archived [previous map](data/large_angle_coil/analysis/wave_before.npz)
and [new map](data/large_angle_coil/analysis/wave_after.npz) give absolute µA
per pixel across the full square.

At 1 nm, the strongest outer peak falls by
40.8% while total current outside
that radius falls by 4.4%. The
larger 9.216 nm field gives reductions of
42.3% and
4.6% respectively.
The integrated improvement is smaller than the suppression of the
brightest directional lobes. The outer halo remains measurable.

## Geometric residuals and effective aberrations

![Current-weighted specimen landings on a common scale](data/large_angle_coil/geometric/comparison.png)

The [geometric fit](data/large_angle_coil/geometric/comparison.json) projects
all specimen landings onto a sixth-degree wave-aberration polynomial in
the centered canonical pupil at the mean energy. Its convention is
`W = Σ Cnm ρ^(n+1) cos(m(φ−φnm))/(n+1)`. Axisymmetric terms
retain their signs. Other rows give magnitude and orientation. These
effective whole-column terms include the source distribution and
energy spread. They differ from intrinsic monochromatic coefficients of
an individual lens. The main wave calculation fits a shared energy-dependent map
and recovers a higher-order phase separately for each group.

| Term | Unit | Previous | Coil FEM | Previous angle (°) | Coil angle (°) |
|---|---|---:|---:|---:|---:|
| C10 | nm | -1.0126 | -1.23 | — | — |
| C12 | nm | 0.33603 | 0.29139 | 6.01 | 35.45 |
| C21 | nm | 17.19 | 15.134 | -75.44 | -44.98 |
| C23 | nm | 55.498 | 44.045 | -9.95 | 13.49 |
| C30 | µm | 0.98219 | -0.07121 | — | — |
| C32 | µm | 0.89554 | 0.66713 | -74.36 | -49.04 |
| C34 | µm | 0.037254 | 0.030364 | -38.15 | -18.83 |
| C41 | µm | 6.9441 | 4.5152 | -94.08 | -66.63 |
| C43 | µm | 96.331 | 82.716 | 44.85 | -46.34 |
| C45 | µm | 0.50005 | 0.33131 | 1.54 | 26.45 |
| C50 | mm | 1.9269 | 2.0613 | — | — |
| C52 | mm | 0.15163 | 0.12152 | -83.15 | -57.17 |
| C54 | mm | 0.056211 | 0.046234 | 0.42 | 20.58 |
| C56 | mm | 0.56769 | 0.30908 | 16.00 | -18.35 |

The two threefold terms C23 and C43 both decrease. The positive
fifth-order spherical term C50 increases even as the magnitude of C30
falls. Several terms can cancel over a given aperture. The encircled
current and third harmonic test the resulting combination.

## Signed field and geometry

![Solved objective field, ring sections and incoming field comparison](data/large_angle_coil/field/profile.png)

| Quantity | Previous boundary design | Series packs alone at new current | Series packs and rings |
|---|---:|---:|---:|
| Main series current (A) | −22.7206 | −68.5009 | −68.5009 |
| Bz at specimen (T) | −7.119 | −14.455 | −11.532 |
| Upstream distance from specimen to half its field (mm) | 1.155 | 3.220 | 0.693 |
| Axial peak Bz (T) | −7.712 | −14.455 | −20.887 |
| Peak offset from gap center (mm) | +0.612 | 0.000 | +1.758 |

The [profile](data/large_angle_coil/field/profile.json) and
[axial samples](data/large_angle_coil/field/profile.csv) distinguish the
incident field from the downstream peak. The annuli counteract the
upstream fringe, produce a positive shoulder of 0.763 T, and shift the
strongest field downstream. Only the field through the upper specimen
surface contributes to the incident probe. The half-field distance above
uses the **specimen field** as its reference. The distance measured from
the **peak** to half its own amplitude actually increases from 1.681 to
1.885 mm.

Ring 4 requires +129.86 kA·turn over 0.833 mm², equivalent to a uniform
section current density of approximately 156 kA/mm². The sampled
vacuum region extends to r = 2.82 mm and reaches |B| = 68.55 T off axis.
Bz reverses sign in this region, ranging from −56.68 to +26.60 T.

For the new preset, the linear projector uses the downstream half of
the same solution at the same excitations. Only the window taper is
mirrored. Objective samples are at most 25 µm apart, with a local
transport step of at most 3.125 µm. Nonlinear projector excitation is
incompatible with this linear design. These checks concern the objective
transfer. This study does not establish a new camera calibration.

## Field calculation and limits

[Mesh and solve](../../tools/nanoprobe_total_field/objective_coil_solve.py)
uses a conforming triangular mesh in the meridional plane. Quadratic
shape functions represent the azimuthal vector potential. The weak
equation uses the axisymmetric weight r and both curl components,
`Br = −∂Aφ/∂z` and `Bz = ∂Aφ/∂r + Aφ/r`. Aφ vanishes on the axis and
at a box 260 mm beyond the outermost objective section. The armco iron
has constant relative permeability 18,302.82. All eight excitations use
the same matrix. The source integrals recover 580 turns per series pack
and one ampere-turn per unit auxiliary response.

The [main solution](data/large_angle_coil/basis.npz) stores the solved
Aφ on a radius of 2.82 mm at 4,096 axial points over 64 mm, together with
the exact sections, currents per unit excitation, node counts and linear
residuals. [Transport](../../src/temsim/fem/objective_coil.py) recovers
the vacuum field from 320 positive Fourier frequencies plus the regular
zero mode. For positive axial wave number k the radial continuation of Aφ
is proportional to I₁(kr). Evaluation uses both Br and Bz at every full
and half integration step. The outermost 0.06 mm of the bore table uses
a short outward continuation. The accepted probe travels close to the
axis. The applied field uses a 1 mm smooth ramp inside the original
objective window. Tapering Aφ also includes the radial term from the
window derivative. This numerical truncation preserves zero divergence
but can introduce effective currents in the ramp. The unsmoothed field
is the direct local vacuum solution inside the central part of the window.

This is a **local, axisymmetric, linear magnetic solve** of the objective
and its own return circuit. It neglects interaction with neighboring
return iron, saturation and heat. The added windings are defined as
uniform azimuthal current density over finite cross sections. Leads,
insulation, coil supports, forces, the tilt envelope and detector sight
lines have not been designed. The nearest bare ring leaves 0.32 mm to
the zero-tilt holder arm and 0.14 mm radially beyond the nominal bore.
The excitation magnitudes are a significant engineering limitation.
No achievable material, current density or hardware resolution is inferred.

An independent [air-core check](data/large_angle_coil/vacuum_check.json)
temporarily sets every relative permeability to one. The recovered
on-axis response agrees with direct Biot–Savart integration to within
0.110% of peak for the main packs and 0.00023% for each auxiliary.
This checks normalization and sign separately from the iron solution.

## Chromatic response

![Axial Cc sensitivities](data/large_angle_coil/cc_sections.png)

Intrinsic Cc is the signed zero-radius derivative of minimum-RMS
focus position with respect to energy, multiplied by 300 keV, at fixed
gun-exit position and direction. Three shrinking radii, eight azimuths
and two symmetric energy steps remove the leading finite-radius and
finite-difference errors. The [matched finite-angle test](data/large_angle_coil/cc_response.json)
also perturbs 511 distinct accepted trajectories
about their original energies. Its RMS landing response changes from
0.08474 to 0.06325 nm/eV.

In the [axial sensitivity test](data/large_angle_coil/cc_sections.json),
only the energy argument changes in each of six intervals. The final
39.2 mm contributes 0.70987 mm before and 0.47192 mm after, accounting
for 84.4% of the net decrease. Each
sensitivity includes the remaining downstream optics. The individual
derivatives sum to the global response to within
3.3e-09 mm.

### How much does the objective shape matter?

A separate [65-point sweep](data/large_angle_coil/sweep.json) varies all
seven ring currents proportionally. At every point a change in the
series current restores the same paraxial focus to within 0.0001 nm.
The 14 other drive groups stay at their final values. This control uses
the independent 65,536-launch gun sample to determine the effective
object position. The angle in the last column refers only to a small
pencil with a 0.125 µm exit radius.

| Auxiliary scale | Series current (A) | Cc (mm) | Small pencil RMS angle (mrad) |
|---:|---:|---:|---:|
| 0 | −11.978750 | 5.388410 | 0.077958 |
| 0.25 | −28.489112 | 3.021179 | 0.107999 |
| 0.50 | −43.809563 | 1.563132 | 0.163159 |
| 0.75 | −57.394906 | 0.929892 | 0.239742 |
| 0.953125 | −66.711552 | 0.771657 | 0.272675 |
| 1 | −68.500949 | 0.781738 | 0.264983 |

The ring-free point has a different angular transfer. Its Cc describes
a controlled field change at fixed paraxial focus, with no requirement
to preserve the full cone. It is unsuitable as a baseline for the probe.

We also [froze the lowest sampled Cc](data/large_angle_coil/minimum.json)
and [traced all 65,536 launches](data/large_angle_coil/minimum_trial/result.json)
at that setting. The 33,268 arrivals gave 249.122 pA. **This setting
failed the operating constraints.** A sixth waist appears at 1599.19995 mm
between the mini condenser and the specimen. The mechanical α95 is
36.473 mrad and the seven-channel wave gives 36.517 mrad with D50 of
763 pm and D95 of 2,922 pm. The extra geometric waist already rules
it out, independently of its wave reconstruction. Retaining the full
ring settings gives a smaller useful probe despite a slightly higher Cc.

## Diagnosis of the previous phase mismatch

The [original-grid audit](data/large_angle_coil/phase_audit.json)
holds the previous field, currents, sample and phase fit fixed. On
8,192 distinct equal-current strata from the original 524,288 launches,
subdividing only the last 6.2 mm gives the following result.

| Subdivisions | Phase-gradient RMS (pm) | Absolute reverse angular-momentum drift at 33 mrad (pm) |
|---:|---:|---:|
| 1 | 18.829 | 22.854 |
| 2 | 1.357 | 2.071 |
| 4 | 0.548 | 0.658 |
| 8 | 0.526 | 0.566 |

The second diagnostic integrates a linearized ray backward from the
specimen and measures violation of canonical angular momentum. Both
checks show that the previous 18.7 pm full-sample mismatch arose mainly
from numerical integration. The old estimate that treated the full
mismatch as incoherent displacement was therefore sensitive to the
discretization. The new comparison subdivides all original intervals
ending at or beyond 1592 mm by eight for both designs, retaining the
same 2,286 physical observation planes. This brings the maximum local
step to at most 7.5 µm. In particular, the previous 58.12 pm D50 and
424.69 pm D95 used the coarser integrator and a different sample.
Use the new paired baseline for relative changes.

On supported CPUs the full traces use eight parallel double-precision
lanes with the same operation order as the scalar integrator. The two
kernels gave bit-identical endpoints, first stop indices and path
coordinates for 1,027 gun exits per design over 29,943 intervals
with 2,305 sampled planes. This check includes 170 aperture losses
in each case. It used the training launch cache separately from the
full comparison.

### Fixed-current step check

A [second control](data/large_angle_coil/controls.json) uses 65,536
launches, 33,268 matched arrivals and 16 energy
channels. Both designs keep their currents fixed throughout this step test.
These smaller runs are separate from the million-launch comparison.

| Subdivisions | Previous D50 (pm) | New D50 (pm) | New D95 (pm) | New phase RMS (pm) | New Cc (mm) |
|---:|---:|---:|---:|---:|---:|
| 1 | 57.948 | 60.298 | 389.907 | 28.045 | 0.7817419 |
| 4 | 65.990 | 50.745 | 373.666 | 0.649 | 0.7817383 |
| 8 | 66.049 | 50.745 | 373.612 | 0.648 | 0.7817383 |
| 16 | 66.049 | 50.745 | 373.611 | 0.648 | 0.7817383 |

### Magnetic mesh sensitivity

The [coarse](data/large_angle_coil/coarse.npz), main and
[fine](data/large_angle_coil/fine.npz) solutions share the same geometry.
The raw Cc and incremental focus shift use unchanged currents. The last
three columns use the indicated series-current adjustment on the alternate
mesh to restore the primary paraxial focus. The main beam comparison uses
the middle mesh and zero trim.

| Pitch parameter (mm) | P2 nodes | Raw Cc (mm) | Raw focus change (nm) | Trim (mA) | Cc (mm) | D50 (pm) | D95 (pm) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.055 | 240,126 | 0.781760 | +116.957 | -5.00794 | 0.781629 | 50.812 | 371.706 |
| 0.040 | 444,435 | 0.781738 | +0.000 | +0.00000 | 0.781738 | 50.745 | 373.612 |
| 0.030 | 781,228 | 0.781731 | -58.201 | +2.49216 | 0.781797 | 50.764 | 374.775 |

The unadjusted fine mesh shifts focus by about −58 nm despite the
small change in Cc. At the chosen operating point, the paraxial
focus changes by approximately 23.35 nm per mA in the series windings.
The alternate-mesh diameters describe **calibrated** performance.
They do not establish convergence of the fixed-current spot across
magnetostatic meshes. Main-mesh currents need recalibration if the
magnetic field is solved on another mesh.

## Energy grouping and coherence

| Channels or variation | Previous D50 / D95 (pm) | New D50 / D95 (pm) | New third harmonic | Min. effective rays per group |
|---|---:|---:|---:|---:|
| 64 | 66.72 / 418.89 | 50.87 / 378.61 | 2.103% | 431.6 |
| 96 | 67.33 / 417.76 | 51.32 / 377.79 | 2.127% | 285.0 |
| 128 | 67.84 / 418.27 | 51.62 / 378.23 | 2.198% | 203.8 |
| Wider field | 67.87 / 418.35 | 51.62 / 378.25 | 2.318% | 203.8 |
| Higher orders | 67.83 / 418.25 | 51.62 / 378.20 | 2.210% | 203.8 |
| Full phase residual | 67.84 / 418.27 | 51.62 / 378.23 | 2.202% | 203.8 |

From 96 to 128 energy groups D50 changes by
+0.30 pm and D95 by
+0.44 pm in the selected design.
With 128 groups, the wider field changes those diameters by
-0.01 and
+0.02 pm.
These are numerical sensitivity checks. They give no statistical
confidence bounds.

The [wider field](data/large_angle_coil/wide.json) uses 2,304 × 2,304
pixels at the same 4 pm pitch, enlarging the square from 6.144 to
9.216 nm. The [higher-order reconstruction](data/large_angle_coil/higher_order.json)
increases spatial polynomial orders for the angular, phase and chromatic
fits from 9, 12 and 3 to 10, 14 and 5. The energy dependence stays
linear. The last row replaces the usual translation
residual with the full discrepancy from the scalar phase gradient.
All three variants use 128 groups. The energy spread is 0.33601 eV RMS.
A [single-electron check](data/large_angle_coil/pairs.json) also
passed all 96 antipodal launch pairs with the direct upstream and
rotated downstream symmetry criteria.

## Search and verification

The training set contains 16,384 weighted launches with seed 8107. We
first fit the previous incoming axial profile with a regularized combination
of the eight solved fields. Subsequent local steps varied all seven
auxiliaries, the series objective current and fourteen other downstream
drive groups. They used the response of landing positions, signed Cc,
convergence, chromatic displacement and both threefold ray terms.
A separate estimate of the last waist position steered the search away
from candidates that focus beyond the entrance to the mini condenser.
Final acceptance requires all interval checks from the full history.

The last steps hold the annular currents fixed and use the adjoint of
the propagated intensity. The cost includes cumulative current around
the core and in the halo, the azimuthal third harmonic and smooth
sixth-norm estimates of absolute current density beyond 0.5 and 1 nm.
The [starting point](data/large_angle_coil/start.json),
[settings](data/large_angle_coil/checkpoint.json) and
[local fit](data/large_angle_coil/training.json) record the final step.
[The fitting tool](../../tools/nanoprobe_total_field/objective_coil_fit.py)
also accepts `--shape-step 0.01` to try a further local decrease in Cc
in mm. Such a proposal requires independent validation. The reported
solution is a local tradeoff, with no claim of a global optimum.

Wave reconstruction estimates a canonical pupil from the field-free
entrance slopes and specimen positions. Each energy group propagates
coherently. Intensities add incoherently between groups. Residual
translations account for unresolved source and within-group spread.
The 1536 × 1536 grid has a 4 pm pitch and a 6.144 nm square field.
Aperture losses come from the original traced population. The wave
represents a model of partial coherence using those arrivals. It is
not an experimental measurement. The effective sample size is smaller
than the number of launches because rays have unequal weights and share
source parents.

## Reproduction

Run in PowerShell at the project root. Use a fresh output directory.
The two full beams share only a verified cache of gun exits. The
illumination and wave reconstructions are separate calculations.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$p = 'docs/nanoprobe/data/large_angle_coil'
$out = 'tmp/repeat-coil'
New-Item -ItemType Directory -Path $out
$gun = "$out/gun.npz"
$before = "$out/previous"
$after = "$out/validation"
$common = @('--gun-cache',$gun,'--count',1048576,'--seed',302781)
& $py "$t/large_angle_aperture.py" "$p/reference.json" $before @common
& $py "$t/large_angle_aperture.py" "$p/proposal.json" $after @common
& $py "$t/objective_wave.py" $before $after "$out/analysis" --bins 64 96 128 --pixels 1536 --pitch-nm .004 --phase-check
& $py "$t/large_angle_report.py" $before $after "$out/geometric" --common-scale
& $py "$t/objective_grid.py" $before $after "$out/higher_order.json" --bins 128 --higher-order
& $py "$t/objective_grid.py" $before $after "$out/wide.json" --bins 128 --pixels 2304 --field-nm 9.216
& $py "$t/cc_measure.py" $before $after "$out/cc_response.json" --gun-cache $gun
& $py "$t/cc_sections.py" "$out/cc_sections.json" --gun-cache $gun --coil --plot "$out/cc_sections.png"
& $py "$t/c12_pairs.py" "$out/pairs.json" $after
& $py "$t/objective_coil_plot.py" "docs/nanoprobe/data/large_angle_objective/proposal.json" "$p/proposal.json" "$out/field"
& $py "$t/objective_coil_checks.py" "$out/controls.json" --gun-cache "$out/check-gun.npz" --other "$p/coarse.npz" "$p/fine.npz"
& $py "$t/objective_coil_sweep.py" "$out/sweep.json" --gun-cache "$out/check-gun.npz"
& $py "$t/objective_coil_sweep.py" "$out/minimum.json" --pick-minimum "$out/sweep.json"
& $py "$t/large_angle_aperture.py" "$out/minimum.json" "$out/minimum_trial" --gun-cache "$out/check-gun.npz" --count 65536 --seed 19271
& $py "$t/objective_phase_audit.py" "$out/phase_audit.json" --gun-cache "$out/old-gun.npz"
& $py "$t/objective_coil_fit.py" "$out/fit" --gun-cache "$out/training-gun.npz"
```

To rebuild the three P2 responses, run the following in the same shell.
Compare the integrated turns, mesh statistics, residuals and physical
response. Mesh generators and sparse solvers can change the last digits
across platforms. Each fixed proposal binds the precise archived basis
by its SHA-256 checksum.

```powershell
& $py "$t/objective_coil_verify.py" "$out/vacuum_check.json"
& $py "$t/objective_coil_solve.py" "$out/coarse.npz" --pitch .055
& $py "$t/objective_coil_solve.py" "$out/basis.npz" --pitch .040
& $py "$t/objective_coil_solve.py" "$out/fine.npz" --pitch .030
```
