# Large Angle correction at unchanged transmitted current

The [objective field design study](large_angle_objective.md) uses this
setting as the baseline and explores an extra field in the objective gap.

At a 2.85 µm C2 aperture the new fixed setting gives a simulated
**wave D50 of 0.1847 nm and D95 of 0.5964 nm** at the physical specimen.
Wave α95 is **34.46 mrad** and the five required column crossovers pass.
The same 133,332 electrons reach the specimen in both simulations,
carrying **248.6297 pA**. The improvements are 4.39% for D50 and
0.70% for D95. The largest changes are a 29.4% reduction in the third
angular harmonic of the wave intensity and a 28.4% decrease in the
relative outer peak.

Choose **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Installed · Current-preserving Cc correction · 200 µm C1**.
The [previous setting](large_angle_cc.md) remains selectable. For a
direct comparison select 262144 launches and seed 69847 for both.

![Wave intensity, enclosed current and maximum intensity by radius](data/large_angle_flux/analysis/comparison.png)

Both images use the same spatial and logarithmic intensity scales.
The solid and dashed circles enclose 50% and 95% of the transmitted
current around each current centroid. The lower left plot shows enclosed
current against diameter. The lower right retains the maximum in each
0.01 nm radial interval, including the directional sidelobes.

## Acceptance on a held-out sample

The [matched comparison](data/large_angle_flux/analysis/comparison.json)
uses 262,144 weighted launches, twice the previous validation size.
The gun emits one common source distribution with no energy filter.
229,390 trajectories reached the gun exit. Every surviving electron
was traced through the physical stops. Both runs use the upper specimen
surface at z ≈ 1599.200 mm. No detector crop, final focus shift or current
renormalization enters the probe sizes.

| Quantity | [Previous](data/large_angle_flux/previous/result.json) | [Selected](data/large_angle_flux/validation/result.json) |
|---|---:|---:|
| C1 / C2 clear diameters (µm) | 200 / 2.85 | 200 / 2.85 |
| C2 transmission / specimen arrivals | 133,332 / 133,332 | 133,332 / 133,332 |
| Specimen current (pA) | 248.6297 | 248.6297 |
| Fixed-exit paraxial Cc (mm) | 2.254338 | 2.250531 |
| Wave D50 (nm) | 0.19321 | 0.18473 |
| Wave D80 (nm) | 0.33004 | 0.31780 |
| Wave D95 (nm) | 0.60056 | 0.59637 |
| Dominant peak FWHM (nm) | 0.03797 | 0.03850 |
| Geometric RMS radius (nm) | 0.12939 | 0.12523 |
| Geometric D95 (nm) | 0.47475 | 0.46867 |
| Mechanical α95 (mrad) | 34.839 | 34.232 |
| Wave α95 (mrad) | 35.079 | 34.458 |
| Threefold ray error RMS (pm) | 49.16 | 46.26 |
| Third harmonic of wave intensity | 9.766% | 6.895% |
| Current beyond 0.25 nm radius | 7.685% | 7.438% |
| Maximum beyond 0.25 nm radius / peak | 2.092% | 1.497% |
| Current beyond 0.50 nm radius | 2.007% | 2.021% |
| Energy spread RMS (eV) | 0.33618 | 0.33618 |
| Energy-correlated landing RMS (pm) | 81.98 | 81.38 |

**Trade-offs.** D50 and D95 improve, but the dominant peak broadens by
0.53 pm at half maximum and the very faint halo beyond 0.50 nm radius
gains 0.014 percentage points. The smaller outer peak and integrated
current outside a 0.50 nm **diameter** therefore describe a specific
region. They do not imply weaker intensity at every radius.

The ±1 mrad acceptance band around 35 mrad uses the 95% current
semiangle in mechanical directions and in the wave angular spectrum.
The new setting meets both tests. Its angular distribution is slightly
narrower than the previous one. The energy spread and angular coordinates
at z = 860 mm are unchanged. The field changes below that plane
redistribute current in the specimen pupil.

| Column waist | Previous z (mm) | Selected z (mm) |
|---|---:|---:|
| C1 to C2 | 545.577 | 545.577 |
| C2 to C3 | 772.250 | 772.250 |
| C3 to ADL | 1002.500 | 1004.801 |
| Inside corrector | 1204.054 | 1204.054 |
| Downstream output | 1441.046 | 1452.025 |

The single gun crossing is counted separately. Each location is a waist
sampled on the column observation grid. The reported digits identify
the grid positions.

## Check against the previous launch sample

The difference between 248.63 pA and the previously reported 251.24 pA
comes from changing the sampled emission distribution. Within **each**
comparison the two beams transmit exactly the same current. No launch
is lost or gained. We checked equality of the launch IDs, parent IDs,
individual energies, absolute current weights and all four coordinates
of the incident state at 860 mm. Each wave integral agrees with the
sum of its arrival weights.

| Launch sample | Arrivals per setting | Current per setting (pA) | Wave D50 before → after (nm) | Wave D95 before → after (nm) |
|---|---:|---:|---:|---:|
| [262,144 launches, seed 69847](data/large_angle_flux/analysis/comparison.json) | 133,332 | 248.6297 | 0.19321 → 0.18473 | 0.60056 → 0.59637 |
| [131,072 launches, seed 43153](data/large_angle_flux/repeat_analysis/comparison.json) | 66,750 | 251.2361 | 0.19342 → 0.18486 | 0.60422 → 0.59930 |

The second line compares the [prior archived baseline](data/large_angle_cc/validation/result.json)
with the [new replay of the same launches](data/large_angle_flux/repeat/result.json).
The [second wave map](data/large_angle_flux/repeat_analysis/comparison.png)
shows the same trend at an independent angular scramble. Both samples
use the same empirical source. Unequal weights in the larger sample
give about 30,223 effective rays and 435 effective parent pairs.

## Wave and sampling checks

The [wave grid](data/large_angle_flux/validation/wave_probe.npz) stores
absolute current in µA per pixel. It was reconstructed from the
[physical arrivals](data/large_angle_flux/validation/landings.npz)
using the [previous wave model](large_angle_cc.md). The model fits
a noncircular canonical pupil and a scalar phase from the FEM states,
propagates coherently within each energy channel, averages over residual
translations and sums intensities incoherently across channels. The
phase and coherence are inferred. This is a simulated probe at the
specimen, without an experimental phase measurement.

The geometric threefold RMS projects the radial and tangential
landing error onto the signed third harmonics. For the wave we sum
third Fourier magnitudes in 0.025 nm annuli about the intensity
centroid and divide by total current. The fixed 0.25 nm radial cut
is a consistent way to compare outer lobes with different shapes.

| Energy channels | [Previous D50 / D95](data/large_angle_flux/energy_before.json) (nm) | [Selected D50 / D95](data/large_angle_flux/energy_after.json) (nm) | New wave α95 (mrad) |
|---|---:|---:|---:|
| 7 (standard) | 0.19321 / 0.60056 | 0.18473 / 0.59637 | 34.458 |
| 16 | 0.18965 / 0.61373 | 0.18135 / 0.61140 | 34.465 |
| 32 | 0.18965 / 0.62017 | 0.18122 / 0.61830 | 34.466 |

At 32 energy channels the third harmonic falls from 10.37% to 7.29%
and the outer peak ratio falls from 1.82% to 1.31%. D50 improves by
8.44 pm and D95 by only 1.87 pm. The change in absolute D95 from 7
to 32 channels is larger than its gain between settings. The gain
has the same sign across these checks, but its magnitude is sensitive
to the wave model. D95 below 0.60 nm is specific to the default
discretization.

The [previous](data/large_angle_flux/sampling_before.json) and
[selected](data/large_angle_flux/sampling_after.json) 262,144-launch
runs were each split into two 131,072-launch halves, preserving
antipodal pairs and sampling strata. D95 changed from 0.59831 to
0.59482 nm in one half and from 0.60432 to 0.59939 nm in the other.
These splits diagnose sensitivity to sampling within a scramble.
They cannot give independent experimental uncertainties.

At seven energy channels the [grid sensitivity check](data/large_angle_flux/analysis/sensitivity.json)
gives D50 between 0.18473 and 0.18479 nm and D95 between 0.59637
and 0.59670 nm across 768, 1024 and 1280 pixels per side. The change
in D95 across these grids is much smaller than the effect of refining
the energy distribution.

The [single-electron symmetry check](data/large_angle_flux/pairs.json)
tested 96 antipodal launch pairs. Both members of 84 pairs reached
the specimen and both members of the other 12 hit C2. No pair had
mismatched endpoints. This checks inversion upstream of the first
odd field and the simultaneous rotation of the field and the launch
downstream. Hexapoles can still give a threefold specimen pattern.

## What changed in the column

The gun, passive C1 and C2 inserts, C1 and C2 excitations, coil locations,
pole pieces and common gap are unchanged. The setting uses the installed
linear FEM winding responses at 300 keV with the full emission energy
distribution. Heating and saturation are excluded. High opposing
excitations remain an assumption of the model. This study gives no
hardware operating limits.

| Lens group | [Previous current (A)](data/large_angle_cc/proposal.json) | [Selected current (A)](data/large_angle_flux/proposal.json) |
|---|---:|---:|
| C1 | −15652.3401 | −15652.3401 |
| C2 | +8730.7338 | +8730.7338 |
| C3 | −4.99681 | −4.95467 |
| ADL | −4.50521 | −7.71901 |
| TL22 | +157.60644 | +157.67523 |
| TL21 | +153.37005 | +150.56533 |
| TL12 | −79.78148 | −82.94445 |
| Mini | +71.97224 | +62.19080 |
| Series objective | −11.88471853 | −11.90484759 |

Use the full-precision proposal for replay. It also contains all eight
corrector drives. The two objective packs remain in series. The
[checkpoint](data/large_angle_flux/checkpoint.json) stores the two
training vectors used in the last damped step and its physical series
objective adjustment of −2.455 µA.

## Choosing the correction

A 16,384-launch training scramble with seed 8107 was used for the
search. Both plans transmitted the same 8,314 trajectories in this
sample. Changing the upstream conjugates or asking for a larger Cc
reduction in the relay tended to broaden the tails. The chosen local
solution balances Cc, containment and the two measures of threefold
structure. A global minimum has not been established.

The search used 15 winding groups and the same signed field responses
as the final run. It proceeded in three steps.

1. Screen a range of C3 and relay magnifications, then fit the response
   of the centroid-referenced landing coordinates to changes in the
   drives. Use current-stratified and angular samples for the derivatives.
   The wave calculation uses the full weighted training population.
2. At fixed local pupil geometry, differentiate the phase fit and Fourier
   propagation with respect to all active currents. Apply the adjoint
   of the energy-channel translation and FFT to the intensity derivative.
   Smooth radial cuts near 0.085, 0.25 and 0.29 nm give weight to the core
   and tails. Also penalize the ring-wise third harmonic, the outer peak
   ratio, both signed threefold ray harmonics, energy dependence and
   the error in α95. The trial merit uses smooth approximations.
3. Constrain the linearized chromatic focal derivative, correct nonlinear
   landing errors, then apply 48% of the joint step and trim the series
   objective. Rebuild the complete mapped pupil and translation kernels
   to check the step. Freeze all currents, apertures and the specimen
   plane before the independent comparison.

The [training replay](data/large_angle_flux/training.json) uses the saved
vectors. The [fresh local fit](data/large_angle_flux/refit.json) starts at
the first vector and recomputes the constrained step using a shrinking
pencil in the full field. Synthetic pencil rays carry zero current and
are removed from the source sample before fitting the wave. The final
validation always uses the fixed proposal.

In the training replay, Cc was 2.250529 mm and wave D50 and D95 were
0.18342 and 0.58262 nm. The new local step gave 2.250535 mm, 0.18348 nm
and 0.58252 nm. Both training waves warn of sparse sampling within
an energy channel. The larger validation uses independent
scrambles and no fitted position or energy correction.

## Intrinsic chromatic response

Set the object plane from a common backward projection of the gun
exits. Hold the position and mechanical direction of each exit fixed.
For centered specimen positions **r** and slopes **t**, the local focal
displacement is `z* = −Σ(r · t) / Σ(t · t)`. The signed coefficient is
`Cc = E₀ dz*/dE` at 300 keV, with positive displacement downstream.
Use eight azimuths each at 0.5, 0.25 and 0.125 µm gun-exit radius.
Extrapolate the ±0.25 and ±0.125 eV differences to zero step and the
pencil result to zero radius. This measures the illumination column
from the gun exit through the objective. The gun emission law and the
projector lenses downstream of the specimen are outside this derivative.

| [Axial integration check](data/large_angle_flux/cc_convergence.json) | Previous | Selected |
|---|---:|---:|
| Cc at 28,403 steps (mm) | 2.25433839 | 2.25053094 |
| Cc at 56,806 steps (mm) | 2.25433859 | 2.25053115 |
| Absolute difference (mm) | 2.03 × 10⁻⁷ | 2.07 × 10⁻⁷ |

The Cc reduction of 0.00381 mm is small compared with the coefficient
itself. It is large compared with the observed integration error.
Both axial grids use the same magnetic tables. FEM mesh and material
uncertainties remain unquantified. Changes in wave intensity also depend
on the pupil shape, angular distribution and residual higher orders.

For the [finite-aperture test](data/large_angle_flux/cc_response.json),
we traced representatives of 512 equal-current strata of the transmitted
beam from the gun exit. We perturbed the energy about each trajectory’s
own nominal value while holding the exit position and direction fixed. Of these, 511 strata survived
all five energies in both settings. The RMS derivative of the landing
position dropped from **0.16960 to 0.16611 nm/eV** (2.06%). The
corresponding focal response fell from 2.26780 to 2.26376 mm.
These finite-angle results include the full transmitted distribution's
higher-order aberrations. The table above gives the paraxial limit.

### Which axial region dominates

![Axial contributions to Cc and signed changes](data/large_angle_flux/cc_sections.png)

In the [regional derivative calculation](data/large_angle_flux/cc_sections.json)
we vary the kinetic-energy argument of the Lorentz equation in one
interval at a time. The magnetic fields stay on. At each section face
the next integration starts from the preceding position and slope.
The six partial derivatives add to the global Cc within 5 × 10⁻⁹ mm
for both settings. No operating voltage step is implied by this test.

The last 39.2 mm upstream of the specimen contributes **1.78214 mm**
or **79.2%** of the selected Cc. The intervals from 1050 to 1560 mm
together improve by 14.31 µm. The two earlier intervals and the final
region add back about 10.50 µm, leaving a net improvement of 3.81 µm.
This assigns sensitivity by position in the complete field. An interval
can include overlapping fringes, and downstream magnification changes
the effect of an upstream error even when the upstream field is fixed.

## Reproduction

Use the project interpreter in PowerShell from the repository root.
Choose an unused output directory. The large traces share a verified gun
cache. The two fit checks share a separate training cache.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$out = 'tmp/check-flux'
New-Item -ItemType Directory -Path $out
$m = 'nano_probe_large_angle'
$before = "$out/previous/$m"
$after = "$out/selected/$m"
$common = @('--mode',$m,'--count',262144,'--seed',69847,'--gun-cache',"$out/gun.npz")
& $py "$t/illumination.py" "$out/previous" @common --cc-large-angle
& $py "$t/illumination.py" "$out/selected" @common --flux-large-angle
& $py "$t/threefold_report.py" $before $after "$out/analysis"
& $py "$t/cc_measure.py" $before $after "$out/cc_response.json" --gun-cache "$out/gun.npz"
& $py "$t/cc_convergence.py" "$out/cc_convergence.json" --gun-cache "$out/gun.npz" --flux
& $py "$t/cc_sections.py" "$out/cc_sections.json" --gun-cache "$out/gun.npz" --plot "$out/cc_sections.png"
& $py "$t/cc_sampling.py" $before "$out/sampling_before.json"
& $py "$t/cc_sampling.py" $after "$out/sampling_after.json"
& $py "$t/cc_sampling.py" $before "$out/energy_before.json" --energy-bins 16 32
& $py "$t/cc_sampling.py" $after "$out/energy_after.json" --energy-bins 16 32
& $py "$t/c12_pairs.py" "$out/pairs.json" $after
& $py "$t/flux_fit.py" "$out/training.json" --gun-cache "$out/train.npz" --rebuild
& $py "$t/flux_fit.py" "$out/refit.json" --gun-cache "$out/train.npz"
$repeat = @('--mode',$m,'--count',131072,'--seed',43153,'--gun-cache',"$out/repeat.npz")
& $py "$t/illumination.py" "$out/repeat_old" @repeat --cc-large-angle
& $py "$t/illumination.py" "$out/repeat" @repeat --flux-large-angle
& $py "$t/threefold_report.py" "$out/repeat_old/$m" "$out/repeat/$m" "$out/repeat_analysis" --compare-only
```
