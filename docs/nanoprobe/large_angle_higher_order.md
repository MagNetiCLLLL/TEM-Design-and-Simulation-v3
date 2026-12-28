# Higher-order Large Angle correction

The [next Large Angle study](large_angle_threefold.md) reconstructs the wave probe for this fit and compares it with new condenser settings and a 4 µm C2 insert.

On a fresh 65,536-launch sample, the new fixed currents reduced the geometric
D95 at the specimen by **23.1%** and D99 by **33.9%**. Both trials passed
the five column crossover tests. The corrected mechanical α95 was 34.43 mrad,
0.57 mrad below the nominal 35 mrad. The comparison uses the existing
35 ± 1 mrad evaluation band. This result would miss a stricter ±0.5 mrad band.

Select **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Large Angle →
Apply mode… → Installed · higher-order correction · 200 µm C1**. This replays
the [fixed currents](data/large_angle_higher_order/proposal.json) with no
feedback or refocusing. The other designs remain selectable. For a matched
comparison, select **Installed · fixed currents · 200 µm C1** with the same
65,536 launches and seed 19271. The coordinated C1/C2 design still uses the
[earlier fit](large_angle_correction.md).

## Matched independent evaluation

![Before and after at a common scale](data/large_angle_higher_order/analysis/comparison.png)

The dashed circles contain 95% of the current around each centroid. The
two histograms use identical spatial bins and a shared logarithmic scale.
The lower plots show the enclosed current and RMS radius in each 2 mrad
angular bin. The threefold outer structure remains visible. The 32–36 mrad
bins have a larger RMS radius after correction, while the outermost bins
improve substantially.

| Quantity | [Previous fit](data/large_angle_higher_order/previous/result.json) | [Higher-order fit](data/large_angle_higher_order/validation/result.json) |
|---|---:|---:|
| Launches / gun exits | 65,536 / 57,352 | 65,536 / 57,352 |
| Arrivals at specimen | 48,516 | 48,516 |
| Specimen current (pA) | 660.317 | 660.317 |
| Geometric D50 (nm) | 0.495 | 0.443 |
| Geometric D95 (nm) | 1.258 | 0.968 |
| Geometric D99 (nm) | 2.239 | 1.479 |
| RMS radius (nm) | 0.348 | 0.281 |
| Mechanical α95 (mrad) | 35.121 | 34.431 |
| Gun crossings / column crossovers | 1 / 5 | 1 / 5 |

The [comparison record](data/large_angle_higher_order/analysis/comparison.json)
checks the source, seed, physical stops, transmitted IDs, parent IDs and
absolute ray weights. The specimen energies are identical too. The fit
moved some current to lower angles. The fraction above 38 mrad fell from
1.86% to 0.98%. Its contribution to the mean squared radius fell from
0.02197 to 0.00212 nm². These are weighted geometric results at the actual
surface. Neither a fitted residual nor a shifted focus plane supplies the
reported probe diameter.

| Column interval | Previous waist (mm) | New waist (mm) |
|---|---:|---:|
| C1 to C2 | 550.000 | 550.000 |
| C2 to C3 | 818.027 | 818.027 |
| C3 to ADL | 1010.021 | 1002.041 |
| Internal corrector | 1202.014 | 1202.014 |
| Downstream output | 1372.048 | 1379.008 |

Distances are measured from the tip on the observation grid. The third
minimum is bracketed by 1001.021 and 1003.001 mm, close to the upstream
interval boundary of 1000 mm. Recheck that interval after any change to
C3. These counts use the weighted beam before each downstream stop and
both transverse directions. The gun crossing is counted separately.

## Residual aberrations

The same sixth-degree phase-gradient fit was applied to both sets of
specimen arrivals. The coefficients describe the full polychromatic pupil
in the local symmetric gauge. The circular terms have a sign and the
noncircular terms are amplitudes. Several terms can cancel. The [full
fit](data/large_angle_higher_order/analysis/comparison.json) includes their
azimuths, fit conditioning and residuals.

| Effective coefficient (mm) | Previous | Higher-order |
|---|---:|---:|
| C30 | −0.1677 | −0.0933 |
| C41 | 0.2333 | 0.2794 |
| C43 | 12.703 | 8.823 |
| C45 | 0.2109 | 0.1351 |
| C50 | −114.891 | −90.865 |
| C52 | 5.070 | 4.942 |
| C54 | 3.294 | 1.285 |
| C56 | 90.437 | 54.334 |

The fitted C41 increased. The weighted residual after fitting phase through
degree six fell from 0.286 to 0.235 nm RMS. The [96 antipodal single-electron
pairs](data/large_angle_higher_order/pairs.json) all reached the specimen.
The maximum residual for joint rotation of launch and field was below 0.000303 pm.
With the original hexapole orientation, opposite launches can have a finite
vector sum after entering the first odd field.

## Fit and independent checks

The C1 and C2 physical assembly, currents and insert diameters of 200 and
13 µm were held fixed. The fit varied C3, ADL, TL22, TL21, TL12, Mini and
OL together with two main and four auxiliary hexapole drives and two
quadrupole components. Both OL packs use the same current. C3 changed from
−5.33926 to −5.47200 A and Mini from −0.01020 to +28.62264 A.

A radial and azimuthal search produced a [local starting point](data/large_angle_higher_order/checkpoint.json).
The final refinement used 16,384 launches with seed 8107. The derivative
model sampled the incoming pupil at 860 mm, before the varied windings.
It used degree-11 Chebyshev products for the two slopes and additional
terms for kinetic energy and finite source displacement. Seven updates
minimized a smoothed current quantile and RMS radius with an angular penalty.
The current-sensitive OL adjustment was part of training only. All final
traces use the full signed FEM field, aperture stops and original launch
weights. No wave phase plate or fitted landing correction was inserted.

The [training replay](data/large_angle_higher_order/training/result.json)
gave D95 0.934 nm, α95 34.842 mrad and five column waists. The [matched
training comparison](data/large_angle_higher_order/training_comparison/comparison.json)
uses all 12,112 arrivals. No independent sample was used to adjust the currents.

The [second independent run](data/large_angle_higher_order/repeat/result.json)
used another angular scramble at the same fixed currents and apertures. The
two independent runs reproduced all five waist positions on the measurement
grid and gave D95 values within 0.0012 nm of one another. The angle difference
between the two samples was 0.228 mrad.

| Launches | Seed | Arrivals | Specimen current (pA) | D95 (nm) | RMS radius (nm) | α95 (mrad) | Column waists |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 27361 | 24,280 | 675.677 | 0.9690 | 0.2845 | 34.658 | 5 |
| 65,536 | 19271 | 48,516 | 660.317 | 0.9678 | 0.2814 | 34.431 | 5 |

The 65,536-launch result has about 7,791 effective weighted arrivals and
667 effective source pairs. Several launches can share an original source
pair. The checks vary the angular sampling of the same tip distribution.
They do not establish convergence of the FEM mesh, emission energy model
or wave-optical resolution.

The model uses constant permeability without saturation or heating. The
auxiliary HPc x and y excitations are approximately −42.4 and −77.6 kA.
These simulation currents have no hardware qualification. This is a local
solution for the installed linear field basis.

## Reproduction

Run from the repository root in PowerShell with a new output directory.
The verified gun cache is shared only across matched launches and stops.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$out = 'tmp/higher-order-check'
New-Item -ItemType Directory -Path $out
$mode = 'nano_probe_large_angle'
$matched = @('--mode',$mode,'--count',65536,'--seed',19271,'--gun-cache',"$out/gun.npz")
& $py "$tools/illumination.py" "$out/before" @matched --fixed-large-angle
& $py "$tools/illumination.py" "$out/after" @matched --higher-order-large-angle
& $py "$tools/large_angle_report.py" "$out/before/$mode" "$out/after/$mode" "$out/analysis" --common-scale
& $py "$tools/c12_pairs.py" "$out/pairs.json" "$out/after/$mode"
& $py "$tools/illumination.py" "$out/repeat" --mode $mode --higher-order-large-angle --count 32768 --seed 27361
```

To rerun the final numerical refinement from the quadrature checkpoint,
use a separate cache for the training sample. Solver roundoff can change
the final currents slightly. Validate a new fit by full replay before use.

```powershell
& $py "$tools/higher_order_fit.py" "$out/refit.json" --gun-cache "$out/training.npz"
& $py "$tools/large_angle_aperture.py" "$out/refit.json" "$out/refit-validation" --count 65536 --seed 19271 --gun-cache "$out/gun.npz"
```
