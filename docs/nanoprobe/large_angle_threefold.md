# Large Angle probe after threefold and chromatic correction

The subsequent [Cc and sidelobe study](large_angle_cc.md) repeats this
setting on 131,072 launches and compares it with a lower-current option.

At the specimen, the reconstructed wave contains half the current in a
**0.251 nm diameter** and 95% in **0.845 nm**. Relative to the previous
higher-order fit those diameters fell by 44.6% and 30.0%. The wave
convergence semiangle is 34.85 mrad. All five column crossovers passed.
The probe still has threefold structure and several half-height lobes.

Choose **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Installed · threefold and chromatic correction · 200 µm C1**.
The beam report distinguishes geometric landing statistics from the
reconstructed wave. The previous [higher-order fit](large_angle_higher_order.md)
remains available for comparison.

![Reconstructed current density and enclosed current at the specimen](data/large_angle_threefold/analysis/comparison.png)

Both maps use the same log density scale and spatial scale. Each circle
is centered on that map's current centroid. The lower graph includes
the full field of view when normalizing current. D50 and D95 are
diameters, with no Gaussian assumption. The local FWHM is the median
first half-height chord through the strongest maximum across 48
directions. Using it alone would omit other peaks and the outer halo.

## Matched independent replay

A 16,384-launch angular sample with seed 8107 was used for fitting.
Each fixed plan was then traced from the same 65,536 launches with
seed 19271, including the gun stops and physical C2 faces. No lens
current, focus plane or energy window was adjusted during this comparison.
All sizes refer to the physical upper surface at z = 1599.200 mm.

| Observable | [Previous fit](data/large_angle_threefold/previous/result.json) | [New fit](data/large_angle_threefold/validation/result.json) |
|---|---:|---:|
| Launches / gun exits | 65,536 / 57,352 | 65,536 / 57,352 |
| C1 / C2 clear diameter (µm) | 200 / 13 | 200 / 4 |
| Specimen arrivals | 48,516 | 48,724 |
| Transmitted current (pA) | 660.317 | 676.936 |
| Wave D50 / D80 / D95 (nm) | 0.453 / 0.714 / 1.207 | 0.251 / 0.447 / 0.845 |
| Dominant peak FWHM (nm) | 0.0523 | 0.0507 |
| Geometric D50 / D95 (nm) | 0.443 / 0.968 | 0.243 / 0.674 |
| Geometric RMS radius (nm) | 0.281 | 0.179 |
| Mechanical α95 (mrad) | 34.431 | 34.483 |
| Wave α95 (mrad) | 34.605 | 34.846 |
| Threefold ray residual RMS (nm) | 0.12954 | 0.05882 |
| Third angular harmonic of wave intensity | 0.1783 | 0.1193 |
| RMS energy spread (eV) | 0.3337 | 0.3307 |
| Energy-correlated landing RMS (nm) | 0.15338 | 0.12973 |
| Gun crossings / column waists | 1 / 5 | 1 / 5 |

The two α95 values enclose 95% of current in mechanical directions
and in the reconstructed angular spectrum respectively. Both meet
the study's 35 ± 1 mrad band. The mechanical value would miss a
±0.5 mrad band by 0.017 mrad. The launches carry unequal currents.
The new trace has about 7,819 effective rays and 681 effective parent
pairs. The independent scramble still uses the same empirical emitter.

**Same-current check.** The [comparison record](data/large_angle_threefold/analysis/comparison.json)
checks field, launch, stop and specimen identities. The C2 insert changes
which electrons survive. Reconstructing both waves from the 48,512
shared IDs alone gives exactly the same input weights, parent IDs and
energies, totaling 659.927 pA in each arm. D50 falls from 0.453 to
0.250 nm, D95 from 1.202 to 0.835 nm, and energy-correlated RMS from
0.1526 to 0.1287 nm. This subset is a diagnostic. The headline sizes
use every arrival in the respective physical configuration.

## Column and correction

The C1 and C2 pole pieces, common gap, winding locations and magnetic
materials retain their original geometry. The two currents jointly move
the source images. A 4 µm passive concentric C2 insert replaces the
previous 13 µm insert at the same foil faces. The electric field of
the foil is held fixed. The new conjugates transmit 2.52% more current.
C3 and the relay control the accepted angular distribution. Mini and
the series objective packs participate in bringing the beam to the
physical surface.

| Interval | Previous waist (mm) | New waist (mm) |
|---|---:|---:|
| C1 to C2 | 550.000 | 546.717 |
| C2 to C3 | 818.027 | 776.929 |
| C3 to adapter | 1002.041 | 1002.461 |
| Internal corrector | 1202.014 | 1203.034 |
| Downstream output | 1379.008 | 1433.006 |

All other checked column intervals have zero waists. The independent
gun crossing is counted separately. The [single-electron check](data/large_angle_threefold/pairs.json)
traces 96 antipodal pairs. Both members of every pair arrive. The
largest position mismatch before the first odd field is 0.0000403 pm.
Jointly rotating the launch and field gives at most 0.000104 pm mismatch.
In the fixed hexapole field the unrotated pair vector sum can reach
235 pm, so that sum alone cannot diagnose a broken symmetry.

The search varied the two condenser conjugates and C2 diameter, then
adjusted 15 windings or series groups including HP1, HP2, HPOL, HPc,
quadrupoles, relay, C3, Mini and OL. A local near-axis field expansion
accelerated candidate searches. The [checkpoint](data/large_angle_threefold/checkpoint.json)
records the start of the nine final steps, with penalties for RMS
radius, the upper current quantile, angular error, third harmonics and
energy dependence. The full signed field replay determines acceptance.
This is a local fit. Two trials emphasizing the separate fixed-exit
sensitivity increased probe width and failed to improve on the previous
fixed-exit response.

The [fixed plan](data/large_angle_threefold/proposal.json) lists every
winding. C1 and C2 use −5012.60 A and +2772.54 A. The HPc x/y excitations
are approximately −15.66 and −24.98 kA. These are equivalent simulation
currents with constant permeability, no saturation and no heating.
Opposing large currents make the result sensitive to the solved field
basis. Hardware feasibility and magnetic mesh convergence remain open.

## Threefold residual and energy response

The fit uses the measured round entrance directions at 860 mm. A
ninth-degree position map and energy terms through cubic order separate
angular and energy dependence. Rotating the complex displacement into
radial and tangential components converts Cartesian orders −2 and +4
to azimuthal orders −3 and +3. The area-weighted RMS of those two
components over 18 radial nodes and 64 azimuths falls by **54.6%**.
A second diagnostic integrates the absolute third Fourier component
of the wave intensity in 0.025 nm annuli and divides by total current.
It falls by **33.1%**. No fitted residual is subtracted from a probe image.

Energy dependence has three distinct measurements.

| Test | Previous (nm/eV) | New (nm/eV) | Support |
|---|---:|---:|---|
| Conditional slope across the actual beam | 0.4597 | 0.3922 | All arrivals |
| Tip perturbation, ±0.04 eV | 1.268 | 0.708 | 502 of 512 |
| Tip perturbation, ±0.02 eV | 1.382 | 0.803 | Same 502 |
| Fixed gun exit, ±0.25 and ±0.125 eV | 0.15275 | 0.16863 | 511 of 512 |

* Multiplying the conditional slope by the measured energy spread gives a
  **15.4%** decrease in energy-correlated RMS. Source correlations enter
  this quantity. The simulation keeps the entire emitted energy distribution.
* The [tip test](data/large_angle_threefold/emission.json) changes only
  local normal momentum at fixed position and tangential momentum. It
  retraces both gun and column. The figures are RMS centered differences
  over current-stratified launches transmitted at all four energies in
  both configurations. With a [fourfold finer gun step](data/large_angle_threefold/emission_fine.json)
  479 strata survive, and the ±0.02 eV response changes from 1.393 to
  0.801 nm/eV. The sets differ. The [very small step test](data/large_angle_threefold/emission_small_step.json)
  at ±0.001 and ±0.0005 eV is numerically unresolved. Even the larger
  steps give appreciable differences between response vectors. These
  finite perturbations support the direction of the change only.
* The [fixed gun-exit test](data/large_angle_threefold/chromatic.json)
  holds position and direction fixed at the entrance to the column and
  changes kinetic energy. This downstream sensitivity **increased 10.4%**.
  The RMS difference between the two step estimates is below
  1.3 × 10⁻⁸ nm/eV in both configurations. The smaller whole-beam
  energy contribution does not establish a lower intrinsic lens Cc.

## Wave reconstruction and sensitivity

The [previous wave](data/large_angle_threefold/previous/wave_probe.npz)
and [new wave](data/large_angle_threefold/validation/wave_probe.npz)
contain x coordinates in nm, current in µA per pixel indexed by y and x,
and a digest of the corresponding specimen states. Each reconstruction
uses the actual accepted weights and energies. The transfer map includes
the axial magnetic field in a local symmetric gauge. Its noncircular
pupil follows the mapped entrance disk. The solver rejects sampled folds
or unresolved inversions and includes the angular Jacobian in the density.

A scalar phase through degree 12 is fitted so its frequency gradient
reproduces the mapped landings. The phase-gradient RMS mismatch falls
from 0.00887 to 0.00253 nm. Within each of seven approximately equal
current energy bands the complex pupil is propagated coherently by FFT.
The remaining conditional landing spread translates that band's image.
The bands then add incoherently. This model infers the phase from rays
and assumes one coherent pupil per band. A ray archive alone cannot
determine a unique mutual coherence function.

The 1024 × 1024 grid has 0.006 nm pitch. The new maximum adjacent phase
step is 0.688 rad. The outer grid strip contains 0.0545% of total current.
Every band has at least 938 effective rays. The absolute sum of pixel
currents matches the specimen current. A synthetic circular aperture
also reproduces the reference Airy FWHM and encircled diameter in tests.

| Reconstruction choice | D50 (nm) | D95 (nm) |
|---|---:|---:|
| 768², 0.008 nm pitch | 0.25093 | 0.84506 |
| 1024², 0.006 nm pitch | 0.25091 | 0.84503 |
| 1280², 0.006 nm pitch | 0.25093 | 0.84498 |
| 4 energy bands | 0.25874 | 0.81944 |
| 10 energy bands | 0.24885 | 0.84961 |
| 16 energy bands | 0.24758 | 0.84763 |

The [sensitivity sweep](data/large_angle_threefold/analysis/sensitivity.json)
also changes the map and phase orders and angular smoothing. These
variations test the reconstruction with fixed rays. They are not a
confidence interval for an instrument. The dominant peak FWHM changes
from 0.0846 to 0.0469 nm across the energy-band sweep.

## Reproduction

Run in PowerShell from the repository root. Choose a fresh output folder.
The two replays share a verified gun cache. The field solver and the
reconstruction run independently of the thin-lens and ideal methods.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$plan = 'docs/nanoprobe/data/large_angle_threefold/proposal.json'
$out = 'tmp/check-threefold'
New-Item -ItemType Directory -Path $out
$mode = 'nano_probe_large_angle'
$base = "$out/before/$mode"
$new = "$out/after/$mode"
$shared = @('--mode',$mode,'--count',65536,'--seed',19271,'--gun-cache',"$out/gun.npz")
& $py "$tools/illumination.py" "$out/before" @shared --higher-order-large-angle
& $py "$tools/illumination.py" "$out/after" @shared --threefold-large-angle
& $py "$tools/threefold_report.py" $base $new "$out/analysis"
& $py "$tools/c12_pairs.py" "$out/pairs.json" $new
& $py "$tools/threefold_chromatic.py" $base $plan "$out/chromatic.json" --gun-cache "$out/gun.npz"
& $py "$tools/threefold_emission.py" $base $plan "$out/emission.json"
& $py "$tools/threefold_emission.py" $base $plan "$out/emission_fine.json" --gun-step .125
& $py "$tools/threefold_emission.py" $base $plan "$out/emission_small_step.json" --delta .001
```

To repeat the final local refinement from the checkpoint, use a
separate training cache. Numerical solver differences can move the
result. Verify any new plan with the full independent replay.

```powershell
& $py "$tools/higher_order_fit.py" "$out/refit.json" --threefold --gun-cache "$out/train.npz"
& $py "$tools/large_angle_aperture.py" "$out/refit.json" "$out/refit-replay" --count 65536 --seed 19271 --gun-cache "$out/gun.npz"
```
