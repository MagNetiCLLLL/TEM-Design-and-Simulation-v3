# Large Angle objective field design

The [subsequent coil FEM study](large_angle_coil.md) tests this design at smaller
integration steps. It identifies the main cause of the phase mismatch below
and solves the field from auxiliary windings on the existing pole geometry.

## Result at a glance

With **524,288 weighted launches and 64 energy channels**, the fine
grid gives **D50 0.05812 nm** and **D95 0.42469 nm** at **35.257 mrad**.
The preceding setting gives 0.18132 and 0.62331 nm on the same grid.
The paired runs deliver exactly the same **248.74165 pA** to the
specimen and pass all five column crossover checks. Intrinsic Cc
decreases from **2.25053 to 1.06361 mm**.

**Main uncertainty.** The new wave has a larger mismatch between
the scalar phase gradient and the conditional landing map. Including
this displacement in the incoherent translation kernel gives D50
**0.07168 nm** and D95 **0.42684 nm**. The difference reflects the coherence
assumption. No statistical confidence interval is inferred. The fine grid uses 4 pm pixels and the standard display grid uses
6 pm pixels. The tables below distinguish both grids.

This is a simulated inverse design in the linear magnetic model. The
[preceding calibration](large_angle_flux.md) used the installed winding
fields alone. Here the new series current and all other winding settings
are combined with an additional **target field in the objective gap**.
The aperture diameters, C1 and C2 excitations, gun, physical stops,
energy distribution and specimen location are fixed.

**Hardware scope.** The installed packs cannot independently impose this
boundary condition. The wall field reverses off axis. Practical realization
would require a new magnetic circuit or auxiliary windings and a separate
field solution. The design assumes linear material response without
saturation or heating. Applying the listed currents alone would give a
different field and an unfocused beam.

Open **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Experimental · Objective field design · 200 µm C1**.
The GUI uses the standard seven-channel wave. The separate comparison
below uses finer energy grouping.

## Independent beam comparison on the 1024 × 1024 grid

Both columns use 524,288 weighted launches (seed 98731) and the same
458,782 gun-exit trajectories. The [previous](data/large_angle_objective/previous/result.json)
and [selected](data/large_angle_objective/validation/result.json)
runs deliver **the same 266,620 launch IDs** to the specimen at
**248.7417 pA**. Every electron transmitted by C2 reaches the
upper specimen surface in each run. Launch IDs, parent IDs, energies,
individual current weights and incident coordinates in the 860 mm
drift match exactly. There is no energy filter, crop, current
renormalization or post-trace change of focus.

![Probe irradiance, containment and tails](data/large_angle_objective/analysis/comparison.png)

The [comparison](data/large_angle_objective/analysis/comparison.json)
uses **64 incoherent energy channels**. The 1024 × 1024
maps have the same logarithmic scale in pA per square nm. The circles
mark current diameters about the centroid. Each diameter is twice the
radius enclosing the specified fraction of the absolute sample current.

| Metric | Previous | Selected |
|---|---:|---:|
| C1 and C2 diameters (µm) | 200 and 2.85 | 200 and 2.85 |
| Current on specimen (pA) | 248.7417 | 248.7417 |
| Energy spread RMS (eV) | 0.33845 | 0.33845 |
| Signed paraxial Cc (mm) | 2.250531 | 1.063611 |
| Mechanical α95 (mrad) | 34.334 | 35.116 |
| Wave α95 (mrad) | 34.473 | 35.257 |
| Wave D50 (nm) | 0.18132 | **0.05810** |
| Wave D95 (nm) | 0.62332 | **0.42468** |
| Dominant peak FWHM (nm) | 0.03613 | 0.03326 |
| Geometric RMS radius (nm) | 0.12633 | 0.06343 |
| Geometric D95 (nm) | 0.47334 | 0.25625 |
| Third harmonic of wave intensity | 7.186% | 4.480% |
| Threefold ray RMS (pm) | 46.20 | 17.10 |
| Energy-correlated ray RMS (pm) | 81.94 | 51.34 |

The fitted wave diameters fall by **67.96%
for D50** and **31.87% for D95**. The third
harmonic falls by 37.66%.
This statistic sums the absolute third azimuthal Fourier component in
each 0.025 nm annulus before dividing by total current. Its geometric
counterpart projects radial and tangential landing errors onto both
signed third harmonics. These measurements describe the residual
threefold pattern across the pupil.

The launch count doubled from the preceding study. The same empirical
source distribution is sampled with a different angular scramble, so
the absolute pA estimate can differ across studies. This paired
comparison counts every lost or gained launch directly. The effective
sample size is about 60,168 weighted rays and
437.2 effective parent pairs.

| Column crossover | Previous z (mm) | Selected z (mm) |
|---|---:|---:|
| C1 to C2 | 545.577 | 545.577 |
| C2 to C3 | 772.250 | 772.250 |
| C3 to ADL | 1004.801 | 1009.001 |
| Inside corrector | 1204.054 | 1204.054 |
| Downstream output | 1452.025 | 1498.044 |

The five locations are observation-grid minima measured from the gun
tip. The separate gun crossover also passes. Both mechanical and wave
semiangles use 95% of the current. The acceptance interval is 35 ± 1 mrad.

## Distant sidelobes on the 1024 × 1024 grid

The first percentage at each radius is integrated current beyond the
cut. The second is the largest intensity outside the cut divided by the
core peak. Absolute maxima in pA/nm² show whether a brighter center
alone changes the relative peaks.

| Radius (nm) | Current outside, previous → selected | Relative peak, previous → selected | Absolute peak (pA/nm²), previous → selected |
|---|---:|---:|---:|
| 0.25 | 7.559% → 3.868% | 1.28752% → 0.08750% | 296.195 → 97.580 |
| 0.50 | 2.206% → 1.473% | 0.12123% → 0.00980% | 27.889 → 10.927 |
| 0.75 | 1.225% → 0.949% | 0.04364% → 0.00342% | 10.039 → 3.818 |
| 1.00 | 0.866% → 0.697% | 0.02103% → 0.00170% | 4.838 → 1.896 |

The measurements use the full 6.144 nm square, including intensity
outside the displayed crop. Pixel-center and 8 × 8 subpixel area
fractions are both saved for each cut. No radial averaging is applied
to the reported maxima.

## Wave model sensitivity

The [previous wave map](data/large_angle_objective/analysis/wave_before.npz)
and [selected wave map](data/large_angle_objective/analysis/wave_after.npz)
store absolute current in µA per pixel. The model recovers a canonical
pupil from the angular coordinates at 860 mm and a scalar phase from
specimen positions. It propagates coherently within each energy channel,
averages over residual translations and sums intensities across
channels. The 1024 × 1024 grid spacing is 0.006 nm. This is a statistical
wave reconstruction from simulated trajectories. Its phase and partial
coherence are inferred.

| Energy grouping | D50 previous → selected (nm) | D95 previous → selected (nm) | Selected wave α95 (mrad) |
|---|---:|---:|---:|
| 7 | 0.18505 → 0.05916 | 0.60133 → 0.40470 | 35.247 |
| 32 | 0.18152 → 0.05789 | 0.62202 → 0.42142 | 35.256 |
| 64 | 0.18132 → 0.05810 | 0.62332 → 0.42468 | 35.257 |
| 64 with phase residuals | 0.18131 → 0.07171 | 0.62332 → 0.42685 | 35.257 |

The finest grouping retains at least 223.3 effective rays
per energy channel. The current-weighted RMS mismatch between the
fitted phase gradient and the conditional landing map is
0.85 pm for the previous field and
18.70 pm for the selected field.
The last row tests the effect of treating the full displacement from
the fitted phase gradient as incoherent translations. It replaces the
usual residual about the conditional landing map, counting each offset
once. This is a sensitivity test under a different coherence assumption.

## Fine sampling on the 1536 × 1536 grid and model checks

The [1536² reconstruction](data/large_angle_objective/grid.json)
keeps the 6.144 nm field of view and reduces the pitch from 6 to
4 pm. All rows below use 64 channels and the full paired populations.

| Reconstruction | Previous D50 / D95 (nm) | Selected D50 / D95 (nm) | Selected third harmonic | Selected RMS phase mismatch (pm) |
|---|---:|---:|---:|---:|
| Fine grid | 0.18132 / 0.62331 | 0.05812 / 0.42469 | 3.288% | 18.70 |
| [Higher fit orders](data/large_angle_objective/higher_order.json) | 0.18116 / 0.62330 | 0.05814 / 0.42457 | 3.304% | 18.70 |
| [Phase residuals as translations](data/large_angle_objective/phase_spread.json) | 0.18133 / 0.62331 | 0.07168 / 0.42684 | 5.834% | 18.70 |

With the fine grid, the decreases are **67.9%
in D50 and 31.9% in D95**. The third
harmonic falls from 6.932% to 3.288%.
The higher-order test increases the angular map degree from 9 to 10,
the phase degree from 12 to 14 and the chromatic fit degree from 3
to 5. The translation test changes only the residual reference.

The new field triggers a phase-gradient mismatch warning. The fitted
scalar phase does not reproduce every component of the conditional
landing map. This uncertainty matters most for D50. The calculations
are conditional model estimates and do not establish a unique physical
probe diameter from the arrival coordinates alone.

At 64 channels, decreasing the pitch from 6 to 4 pm changes the selected
D50 by about 0.03 pm and D95 by less than 0.01 pm. The measured third
harmonic changes more, from 4.48% to 3.29%. Pixels close to the centroid
carry high weight and have rapidly changing azimuths. Both grids show a
decrease compared with the corresponding previous field. With the extra
phase residuals included at 4 pm, the third harmonic falls from 6.94%
to 5.83%. The size of the reduction depends on the modeling choice.

On the fine grid the current beyond **0.50 nm radius** decreases from
2.2075% to 1.4729%, a relative decrease of 33.3%. The absolute maximum in that
region decreases from 27.82 to 11.18 pA/nm² (59.8%). Beyond **1 nm
radius**, current decreases from 0.8662% to 0.6974% and the absolute
maximum from 4.81 to 1.91 pA/nm². The improvement in these distant
features survives a change of grid. The model retains a weak halo.

A separate [single-electron symmetry test](data/large_angle_objective/pairs.json)
checked 96 antipodal launch pairs. Both legs reached the specimen
for 84 pairs, and C2 intercepted both legs for 12 pairs. None had
mismatched endpoints. This test checks direct inversion upstream of
the first odd field and simultaneous rotation of the field and launch
downstream. It allows the physical hexapole deflection.

## Objective field and feasibility

![Signed axial and wall fields and a bore cross-section](data/large_angle_objective/field/profile.png)

The [profile](data/large_angle_objective/field/profile.json) compares
three cases on the same installed mesh. The [CSV](data/large_angle_objective/field/profile.csv)
is in physical axial coordinates. The widths measure the distance from
the on-axis field peak to half that amplitude on the **incoming** side.
The exported field ends inside the working gap, 1.8 mm past the specimen,
so a full width on both sides would be unsupported.

| Quantity | Previous | Selected currents alone | Selected currents and target |
|---|---:|---:|---:|
| Series OL current (A) | −11.904848 | −22.720565 | −22.720565 |
| Axial Bz at specimen (T) | −2.536 | −4.840 | −7.119 |
| Signed axial peak (T) | −2.536 | −4.840 | −7.712 |
| Peak position relative to specimen (mm) | 0.000 | 0.000 | +0.612 |
| Incoming half-height distance from peak (mm) | 3.183 | 3.183 | 1.680 |

The zero of z in the plot is the physical specimen surface. The added
field weakens the upstream fringe and concentrates focusing near this
surface. The sampled total wall Bz ranges from **−35.36 T to +14.18 T**.
The opposite sign first appears at a sampled radius of 1.008 mm inside
the gap. At the edge of the original hard-edge window there is also a
weak upstream feature of +4.44 mT on axis. The harmonic addition has
its own decaying continuation upstream of the winding window.

The two original series packs share the same 5.4 mm gap and 2.88 mm
bore radius. The [design](data/large_angle_objective/proposal.json)
sets five overlapping squared-cosine changes in wall Bz. Each has
half-width 0.9 mm and vanishes with its first derivative at the ends.

| Offset from gap center (mm) | −1.8 | −0.9 | 0.0 | +0.9 | +1.8 |
|---|---:|---:|---:|---:|---:|
| Added wall field (T) | +20.431 | +9.725 | −30.244 | −1.424 | +1.512 |

The full-precision weights sum to zero. This keeps the integrated
magnetic potential drop of the **addition** at zero. The series drive
itself changes. For each positive axial Fourier frequency k, continue
the wall field into the vacuum bore with `I₀(kr)/I₀(kR)` for Bz and
`−i I₁(kr)/I₀(kR)` for Br using the `exp(ikz)` convention. This regular
axisymmetric solution satisfies the source-free divergence and curl
equations. It leaves the original non-axisymmetric FEM terms intact.
The vacuum model prescribes a boundary. It does not solve for the iron
or coil arrangement needed to produce it.

The field plot uses the native 0.25 mm samples. Tracking evaluates both
components of the addition directly at the Runge–Kutta nodes and half
steps, before constructing the near-axis Taylor coefficients. The FEM
background retains its original flux-consistent interpolation. The
addition uses 480 harmonics over 80 mm and starts 32 mm upstream, where
its on-axis amplitude is below 1 nT. Doubling the harmonic count or
doubling the period at fixed bandwidth changes the continuous addition
by less than 2 × 10⁻¹⁴ T at the checked radii up to 0.2 mm. The maximum
wall truncation error is 0.0262 T. These tests check the harmonic
solution, independent of errors in the underlying FEM mesh.

## Chromatic response and focus controls

The intrinsic Cc is the signed derivative `E₀ dz*/dE` for a 300 keV
electron at fixed gun-exit position and direction. Positive z points
downstream. The common virtual object comes from the gun-exit rays.
For each pencil we center the specimen positions and tangents, then
locate minimum RMS radius by `z* = −Σ(r·t)/Σ(t·t)`. We use eight
azimuths at three contracting radii and extrapolate both the radius
and the energy step to zero. The derivative covers illumination from
the gun exit through the objective at the upper specimen surface. It
excludes the gun emission law and subsequent projector lenses.

| [Numerical check](data/large_angle_objective/cc_convergence.json) | Previous Cc (mm) | Selected Cc (mm) |
|---|---:|---:|
| 28,403 integration steps | 2.25053111 | 1.06361120 |
| 56,806 integration steps | 2.25053131 | 1.06361020 |

The decrease is **1.18692 mm (52.74%)**. The integration test holds
the FEM field data fixed, so it does not bound magnetic mesh or
material errors.

For the [focus-matched control](data/large_angle_objective/objective_control.json)
we retained the selected currents except the objective, removed the
added boundary field and set the series objective to −11.958456 A to
restore the same paraxial focus. Cc rose to **3.89735 mm** and the
smallest test pencil's RMS angle changed from 0.2605 to 0.1066 mrad.
This control tests the contribution of the field shape with the new
relay. Its angular magnification differs, so it cannot replace the
paired beam comparison.

The same control compares direct evaluation with interpolation of the
combined native grid. At the selected current, the latter would shift
paraxial focus by −4.523 nm and change Cc by only +0.00000924 mm. A
small error in Cc alone would therefore have been a poor check of the
specimen focus. The independent direct-field construction reproduces
the accepted pencil exactly at the reported precision.

The [finite-aperture check](data/large_angle_objective/cc_response.json)
takes 512 distinct transmitted launches from equal-current strata. All
512 survive all five energy offsets in both settings. The RMS landing
derivative falls from **0.16804 to 0.08426 nm/eV**. The corresponding
finite-angle focal response changes from 2.24578 to 1.06240 mm.
This test perturbs each electron about its own energy and includes
higher orders over the sampled aperture.

![Six axial contributions and their changes](data/large_angle_objective/cc_sections.png)

In the [regional energy derivative](data/large_angle_objective/cc_sections.json)
all fields remain active. Only the kinetic energy argument in each
axial interval is perturbed. Its downstream trajectory is then continued
from the perturbed state. The sum of the six derivatives agrees with
global Cc to within 1.3 × 10⁻⁹ mm in both settings.

The final 39.2 mm upstream of the specimen accounts for **1.07227 mm
of the 1.18692 mm reduction (90.3%)**. Its contribution falls from
1.78214 to 0.70987 mm. The remaining regional contributions also fall.
They are sensitivities in the combined field, including the effects of
downstream magnification and overlapping fringes. They cannot be
assigned to individual coils.

## Search and reproducibility

The search used 16,384 launches with seed 8107. It preserved both
condenser drives, both stops, the specimen plane, source energies and
physical series wiring of the objective. The design variables were
15 downstream current groups and four independent redistributions of
the gap boundary. Each boundary variable transfers axial field between
one outer basis function and the central one.

1. Start from the preceding current-preserving setting. Estimate the
   response of the centered landing coordinates, mechanical semiangle
   and signed chromatic response to all 19 variables. Use paired
   current-stratified rays and angular samples to interpolate changes.
   In the initial screening, reuse the drift above C3, coarsen integration
   away from the objective and use a reduced energy pencil.
2. Decrease the target Cc in steps of up to 0.032 mm. Penalize the
   spatial RMS, energy dependence and both signed threefold ray terms.
   After each local solve, compensate nonlinear focus error using the
   physical series current. The lowest Cc trials broadened the core.
   A decrease in threefold **ray** error also sometimes increased the
   threefold **wave** component.
3. For the shortlisted boundaries, refine the physical drives against
   the propagated wave, including the core, the 0.19 nm radial region,
   the remote halo and third harmonic. Rebuild the landing response on
   the full integration grid. The last local model uses 12 energy
   channels. The final selection balances diameter, angle and the
   remote peak. This search establishes a local result.
4. A separate test revealed a roughly 4.52 nm shift of the focus if the
   harmonic field was first sampled on the original FEM export grid.
   Evaluate that field directly during propagation. On the training
   trajectories a **−68.405 µA** OL trim restores the geometric focus
   of the selected candidate. Freeze the complete
   [proposal](data/large_angle_objective/proposal.json) for validation.

The [checkpoint](data/large_angle_objective/checkpoint.json) records a
starting point for the final local wave step with the direct-field trim.
The [independent local refit](data/large_angle_objective/refit/training.json)
uses the full training population and shrinking pencils. It returns
Cc 1.063609 mm, seven-channel D50 0.05829 nm and D95 0.39107 nm.
Its [currents](data/large_angle_objective/refit/proposal.json) differ
slightly from the fixed proposal. The training reconstruction flags
sparse sampling and a phase-gradient mismatch. Only the independently
traced, fixed proposal is used for the comparison above.

The search is available in
[objective_fit.py](../../tools/nanoprobe_total_field/objective_fit.py).
Use `--start <proposal.json> --shape-step 0.01 --alpha 35` to try a
local 0.01 mm Cc reduction with all four boundary modes active. Omit
the shape step to refine the currents at fixed boundary. The training
solver checks losses, but its output requires full validation for
the column topology, current, angles and wave metrics.

## Reproduction

Run in PowerShell from the project root with an unused output folder.
Both column calculations use the same verified gun exits. The training
fit has its own cache. Use full precision from the proposal files.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$d = 'docs/nanoprobe/data'
$out = 'tmp/reproduce-objective'
New-Item -ItemType Directory -Path $out
$m = 'nano_probe_large_angle'
$before = "$out/previous/$m"
$after = "$out/selected/$m"
$gun = "$out/gun.npz"
$common = @('--mode',$m,'--count',524288,'--seed',98731,'--gun-cache',$gun)
& $py "$t/illumination.py" "$out/previous" @common --flux-large-angle
& $py "$t/illumination.py" "$out/selected" @common --objective-large-angle
& $py "$t/objective_wave.py" $before $after "$out/analysis" --bins 32 64 --phase-check
& $py "$t/objective_grid.py" $before $after "$out/grid.json"
& $py "$t/objective_grid.py" $before $after "$out/higher_order.json" --higher-order
& $py "$t/objective_grid.py" $before $after "$out/phase_spread.json" --phase-spread
& $py "$t/objective_profile.py" "$d/large_angle_flux/proposal.json" "$d/large_angle_objective/proposal.json" "$out/field"
& $py "$t/cc_measure.py" $before $after "$out/cc_response.json" --gun-cache $gun
& $py "$t/cc_convergence.py" "$out/cc_convergence.json" --gun-cache $gun --objective
& $py "$t/cc_sections.py" "$out/cc_sections.json" --gun-cache $gun --objective --plot "$out/cc_sections.png"
& $py "$t/objective_control.py" "$out/objective_control.json" --gun-cache $gun
& $py "$t/c12_pairs.py" "$out/pairs.json" $after
& $py "$t/objective_fit.py" "$out/refit" --gun-cache "$out/training.npz"
```
