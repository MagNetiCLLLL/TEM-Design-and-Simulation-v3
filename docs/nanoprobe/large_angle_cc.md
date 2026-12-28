# Large Angle probe with reduced Cc and sidelobes

The [current-preserving follow-up](large_angle_flux.md) holds these
apertures and condenser currents fixed and retunes the downstream column.

The wave reconstruction at the physical specimen gives **D50 = 0.193 nm**
and **D95 = 0.604 nm** at **35.10 mrad**. The new fixed setting reduces
those diameters by 23.0% and 29.1% relative to a fresh run of the
[previous setting](large_angle_threefold.md). All five column crossovers
remain. The fixed-exit paraxial Cc drops from 2.348 to 2.254 mm.

**The main cost is current.** The smaller C2 aperture and changed
magnification reduce the specimen current from 678 to 251 pA. Collecting
the same total charge takes about 2.70 times as long. The previous
setting remains available for work that needs higher beam current.

Choose **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Installed · Cc and sidelobe correction · 200 µm C1**.
The beam report distinguishes the fixed-exit Cc, the geometric rays
and the propagated wave.

![Specimen wave maps, enclosed current and ring maxima](data/large_angle_cc/analysis/comparison.png)

Both maps use the same logarithmic scale for current density normalized
by each beam's transmitted current. The circles enclose 50% and 95% of
the current around its centroid. The lower left plot includes all
pixels when normalizing. The lower right uses the brightest pixel in
each 0.01 nm radial interval relative to the peak in that map.

## Matched validation at the physical specimen

The [comparison](data/large_angle_cc/analysis/comparison.json) uses the
same 131,072 weighted launches for each fixed setting, twice the number
in the earlier study. Seed 43153 was held out from fitting. A total of
114,696 trajectories cleared the gun. Every survivor was propagated
through the signed FEM fields and physical stops. The wave includes
every arrival at the upper specimen surface, z ≈ 1599.200 mm.
Unequal quadrature weights give the new result about 14,703 effective
rays and 431 effective source pairs. These are simulated electron
trajectories sampled from the same empirical source.

| Observable | [Previous setting](data/large_angle_cc/previous/result.json) | [Lower Cc](data/large_angle_cc/validation/result.json) |
|---|---:|---:|
| C1 / C2 clear diameters (µm) | 200 / 4 | 200 / 2.85 |
| Arrivals at specimen | 97,466 | 66,750 |
| Transmitted current (pA) | 677.97 | 251.24 |
| Wave D50 / D80 / D95 (nm) | 0.2513 / 0.4479 / 0.8516 | 0.1934 / 0.3314 / 0.6042 |
| Dominant peak FWHM (nm) | 0.0519 | 0.0383 |
| Geometric D50 / D95 (nm) | 0.2449 / 0.6729 | 0.1850 / 0.4679 |
| Geometric RMS radius (nm) | 0.1805 | 0.1290 |
| Mechanical α95 (mrad) | 34.682 | 34.873 |
| Wave α95 (mrad) | 34.845 | 35.102 |
| Threefold ray error RMS (nm) | 0.05851 | 0.04905 |
| Third harmonic of wave intensity | 0.11949 | 0.09630 |
| Wave current beyond 0.25 nm radius | 15.99% | 7.78% |
| Brightest pixel beyond 0.25 nm radius / peak | 8.39% | 2.07% |
| Wave current beyond 0.50 nm radius | 3.38% | 2.01% |
| RMS energy spread (eV) | 0.3355 | 0.3373 |
| Energy-correlated landing RMS (nm) | 0.13176 | 0.08217 |

Each α95 encloses 95% of current in mechanical directions or in the
angular spectrum. The gun has one crossing, counted separately.
The five column waists move as follows.

| Interval | Previous z (mm) | New z (mm) |
|---|---:|---:|
| C1 to C2 | 546.717 | 545.577 |
| C2 to C3 | 776.929 | 772.250 |
| C3 to ADL | 1002.461 | 1002.500 |
| Inside corrector | 1203.034 | 1204.054 |
| Downstream output | 1433.006 | 1441.046 |

The previous probe has multiple half-height lobes. A local FWHM
omits some of that structure. We use fixed-radius cuts as a consistent
measure of outer sidelobes because a unique first minimum is hard to
define. The fraction outside the 0.50 nm diameter falls by 51.4% and
the maximum intensity there relative to the peak falls by 75.4%.

Threefold structure remains visible. For the wave, we sum the magnitudes
of the third angular Fourier coefficients over 0.025 nm annuli and
divide by total current. This prevents cancellation between orientations
at different radii. That measure falls by 19.4%. The geometric error
projects the radial and tangential landing errors onto the two signed
third harmonics on the incident disk. Its RMS falls by 16.2%.

## Separating aperture selection from chromatic response

The 66,750 arrivals in the new setting also reach the specimen in the
old setting. Restricting both reconstructions to these IDs matches
energies, parent identities, weights and 251.24 pA. This diagnostic
changes the old angular spectrum.

| Same launch IDs only | Previous | New |
|---|---:|---:|
| Wave α95 (mrad) | 19.17 | 35.10 |
| Wave D50 (nm) | 0.2999 | 0.1934 |
| Wave D95 (nm) | 0.6929 | 0.6042 |
| Threefold ray error RMS (nm) | 0.05625 | 0.04905 |
| Energy-correlated landing RMS (nm) | 0.07397 | 0.08217 |

An independent [energy perturbation check](data/large_angle_cc/cc_response.json)
holds gun-exit positions and slopes fixed and traces ±0.25 and ±0.125 eV
about each selected electron's energy. All 512 current strata survive
all five energies in each test. With each lens setting's full angular
acceptance, the focal response falls from 2.34374 to 2.25836 mm.
The RMS vector displacement per eV changes only slightly, from 0.17296 to
0.17208 nm/eV. On identical launch IDs the focal response falls from
2.32736 to 2.25836 mm but the displacement grows from 0.10138 to
0.17208 nm/eV as the angular spread increases.

The much larger reduction in the full-population energy-correlated
landing RMS includes the change in accepted source distribution and
angle-energy correlations. The narrower probe combines these effects
with the changed lens and multipole fields. The Cc reduction alone
does not explain the gain.

## How the lower-Cc setting was chosen

The [previous fit](large_angle_threefold.md) reduced the spread associated
with the emission distribution, but its fixed-exit response increased.
Here the first screening criterion was a **lower paraxial focal derivative
at fixed gun exit**. The original linear FEM solution supplies all signed
winding responses. The search followed a second combination of opposing
C1 and C2 drives that forms two upstream images with higher angular
magnification. This reduces the upstream share of the chromatic response
at the cost of accepting a smaller fraction of the source.

The [fixed currents](data/large_angle_cc/proposal.json) retain the original
pole pieces, gap, winding locations, and 200 µm C1 insert. A passive
2.85 µm insert replaces the 4 µm C2 insert at the same foil faces. The
electrode fields stay fixed. No energy filter is used. C1 and C2 have
equivalent excitations of −15.652 kA and +8.731 kA. HPc x and y use
−11.459 kA and −18.196 kA. Constant permeability, no saturation and no
heating were assumed. The large opposing currents amplify sensitivity to
field errors. These excitations have no hardware qualification.

A local near-axis search screened the two upstream conjugates, acceptance,
relay magnification and multipoles. Some settings that gave a smaller
core increased Cc. The selected [refinement checkpoint](data/large_angle_cc/checkpoint.json)
starts six joint steps on 15 winding groups. The objective includes
smoothed median and 95th-percentile radii, RMS radius, leakage beyond
0.25 nm radius, angular error, third harmonics and energy dependence.
The training wave was used to adjust the series objective by −6.140 µA.
This is a real change to the simulated field. There is no translation
of the measurement plane, refocusing, or subtraction of fitted errors
during validation. The new solution is a local trade-off.

The training sample used 16,384 weighted launches with seed 8107.
Repeating the final refinement from the saved checkpoint gave
8,314 arrivals and 34.966 mrad in the [refit](data/large_angle_cc/refit.json)
with a geometric D95 of 0.457 nm. The resulting current vector can
differ slightly with solver rounding. The independent runs use the
archived fixed plan.

## Intrinsic chromatic focal shift

The reference object at z = 70.982624 mm is the median backward
projection of gun exits within 50 µm radius. For the same object in both
plans, the solver launches eight azimuths per radius at 0.5, 0.25 and
0.125 µm from the axis at z = 450 mm. Each gun-exit position and
direction is held fixed as kinetic energy varies about 300,000 eV by
±0.25 and ±0.125 eV. The aperture stops remain active.

With centered specimen positions **r** and mechanical slopes **t**, the
local minimum-RMS focal displacement is
`z* = −Σ(r · t) / Σ(t · t)`. The convention here is
`Cc = E₀ dz*/dE`. Positive Cc means a higher-energy electron focuses
farther downstream. Centered differences at both energy steps and
symmetric pencil radii are extrapolated to zero step and zero radius.
This is a paraxial coefficient of the complete modeled illumination
column at a specified object plane. It excludes the response of the
electrostatic gun and any spread in the emission law.

| [Integration check](data/large_angle_cc/cc_convergence.json) | Previous | New |
|---|---:|---:|
| Cc with 28,403 axial steps (mm) | 2.34759261 | 2.25433861 |
| Cc with 56,806 axial steps (mm) | 2.34759254 | 2.25433881 |
| Absolute difference (mm) | 6.98 × 10⁻⁸ | 2.02 × 10⁻⁷ |
| Paraxial local focus at 300 keV relative to specimen (nm) | −34.99 | −27.22 |

The Cc decrease is **3.97%**. The step check re-interpolates the same
FEM magnetic tables at new RK nodes. It tests propagation accuracy only.
The magnetic mesh and material uncertainties remain unquantified.
The paraxial focus at 300 keV differs from the optimum of the complete
energy and angle distribution at the specimen.

## Wave reconstruction and numerical sensitivity

At z = 860 mm, the angular coordinates of the transmitted electrons
define an incident disk. A ninth-order map with a cubic angular term
linear in energy offset predicts positions and canonical wave vectors
at the specimen. The local symmetric gauge includes the axial magnetic
field. The mapped pupil is noncircular. We check for folds and fit a
twelfth-order scalar phase to the ray-derived gradients.

The default uses seven approximately equal-current energy channels.
Within each channel the pupil amplitude is the square root of the
current density corrected for the mapping Jacobian. A coherent Fourier
transform gives its image. A distribution of translations accounts for
the residual intercepts within that channel. The channel intensities
add incoherently. The resulting [wave array](data/large_angle_cc/validation/wave_probe.npz)
stores µA per pixel in `intensity_uA` and coordinates in `x_nm`.
Its integral equals the current of the [transmitted trajectories](data/large_angle_cc/validation/landings.npz).
The model infers the phase and source coherence from trajectories and
assumptions. These values are simulations, with no experimental phase
or probe measurement.

| Energy channels | [Previous D50 / D95](data/large_angle_cc/energy_before.json) (nm) | [New D50 / D95](data/large_angle_cc/energy_after.json) (nm) | New α95 (mrad) |
|---|---:|---:|---:|
| 7 (standard comparison) | 0.2513 / 0.8516 | 0.1934 / 0.6042 | 35.102 |
| 16 | 0.2480 / 0.8496 | 0.1899 / 0.6132 | 35.102 |
| 32 | 0.2467 / 0.8495 | 0.1897 / 0.6193 | 35.103 |

At 32 channels the third wave harmonic falls from 0.1172 to 0.0988
and the outer current fraction at 0.25 nm radius falls from 15.04%
to 7.84%. The improvement persists. The new D95 shifts by 0.0151 nm
from seven to 32 channels. A useful working estimate is about 0.19 nm
for D50 and 0.60–0.62 nm for D95 across these three reconstructions.

The [sensitivity sweep](data/large_angle_cc/analysis/sensitivity.json)
varies one setting at a time. At seven channels the 1024 × 1024 grid
with a 0.006 nm pitch yields a maximum phase step of 0.543 rad,
a gradient-fit RMS equivalent to 0.00092 nm and 0.052% of the current
in the boundary region. The 768 × 768 grid at 0.008 nm and 1280 × 1280
grid at 0.006 nm change D95 by less than 0.0003 nm. Order 10 for the
map, order 14 for the phase and reduced pupil smoothing each change D95
by at most 0.0012 nm. Four energy channels produce multiple half-height
lobes. The seven-, ten-, sixteen- and thirty-two-channel reconstructions
give no such warning for the new setting.

Each half of the same angular scramble contains 65,536 launches, with
the bands and antipodal pairs preserved. The [previous halves](data/large_angle_cc/sampling_before.json)
give D50 of 0.2524 and 0.2505 nm and D95 of 0.8741 and 0.8352 nm.
The [new halves](data/large_angle_cc/sampling_after.json) give D50 of
0.1938 and 0.1932 nm and D95 of 0.6109 and 0.5983 nm. The half currents
sum to the full value without rescaling. This split assesses sampling
sensitivity within one scramble. It cannot establish an independent
confidence interval.

## Single-electron and numerical checks

The [96 antipodal pairs](data/large_angle_cc/pairs.json) include 84 pairs
at the specimen and 12 pairs intercepted at C2. No pair lost just one
electron. Maximum position mismatch before the first odd field was
0.0000371 pm. Jointly rotating the launch and field by π gave at most
0.0000849 pm mismatch. The fixed hexapoles can give a nonzero vector
sum for a pair with opposite launch directions.

For large populations, the CPU propagation groups trajectories within
the existing near-axis Taylor interpolation region. The exact same RK4
nodes, inner polynomial coefficients, physical stops and observation
planes are used. If any stage leaves that region, its trajectory is
retraced from the gun exit with the general solver. A batch check on
1,024 actual gun survivors compared endpoints, intercepts and all 1,354
observation planes byte for byte. The thin-lens and ideal-coil methods
retain independent controls and physics.

## Reproduction

From the repository root, use a fresh output directory in PowerShell.
The two arms share the verified gun launches, weights and stop identity.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$out = 'tmp/check-cc'
New-Item -ItemType Directory -Path $out
$mode = 'nano_probe_large_angle'
$previous = "$out/previous/$mode"
$selected = "$out/selected/$mode"
$common = @('--mode',$mode,'--count',131072,'--seed',43153,'--gun-cache',"$out/gun.npz")
& $py "$t/illumination.py" "$out/previous" @common --threefold-large-angle
& $py "$t/illumination.py" "$out/selected" @common --cc-large-angle
& $py "$t/cc_measure.py" $previous $selected "$out/cc_response.json" --gun-cache "$out/gun.npz"
& $py "$t/cc_convergence.py" "$out/cc_convergence.json" --gun-cache "$out/gun.npz"
& $py "$t/threefold_report.py" $previous $selected "$out/analysis"
& $py "$t/cc_sampling.py" $previous "$out/sampling_before.json"
& $py "$t/cc_sampling.py" $selected "$out/sampling_after.json"
& $py "$t/cc_sampling.py" $previous "$out/energy_before.json" --energy-bins 16 32
& $py "$t/cc_sampling.py" $selected "$out/energy_after.json" --energy-bins 16 32
& $py "$t/c12_pairs.py" "$out/pairs.json" $selected
& $py "$t/higher_order_fit.py" "$out/refit.json" --cc --gun-cache "$out/training.npz"
```
