# Large Angle aberration correction

For the next fixed-current fit and a matched independent check with 65,536
launches, see [Higher-order Large Angle correction](large_angle_higher_order.md).

The fitted relay reduces geometric D95 at the specimen from **31.892 nm to 0.920 nm**
with **34.755 mrad** current-weighted α95 and **five column crossovers** on the
4,096-launch calibration set. A second set of 16,384 launches at unchanged currents
gives **1.232 nm** and **35.262 mrad**. The second set needs a 200 µm C1 insert to
reproduce the five-waist envelope. Use that setting for the independent check.

## Workbench

In **Ray Diagram → Column Rays → Hard-Edge Lens FEM**, select **Large Angle**
and **Apply mode…**.

- **Installed · coordinated C1/C2** uses the original C1 and C2 assembly, 13 µm
  C2 opening, weighted waist feedback, fitted multipoles and OL refocusing. Use
  4,096 launches for the matched comparison. Clear **Apply Large Angle aberration
  correction** for the previous relay.
- **Installed · fixed currents · 200 µm C1** replays the fitted currents with
  a concentric C1 insert and the same C2 opening. Its default is 16,384 launches
  with seed 8107. It performs no beam feedback or refocusing.
- **Beam & crossovers…** shows the actual transmitted beam. The single electron
  symmetry check also uses the C1 insert when it is selected.

## Matched comparison

![Current-weighted Large Angle probe comparison](data/large_angle_corrected/analysis/comparison.png)

Both plots use the current centroid. The dashed circles enclose 95% of the
transmitted current. Each panel has its own spatial scale.

| Quantity | [Original relay](data/installed_c12/nano_probe_large_angle/result.json) | [Corrected relay](data/large_angle_corrected/nano_probe_large_angle/result.json) |
|---|---:|---:|
| D50 at the specimen (nm) | 18.462 | 0.474 |
| D95 at the specimen (nm) | 31.892 | 0.920 |
| RMS radius (nm) | 9.370 | 0.298 |
| Mechanical α95 (mrad) | 35.580 | 34.755 |
| Sample current (pA) | 658.617 | 658.617 |
| Weighted trajectories reaching the specimen | 3,014 | 3,014 |
| Gun crossings / column waists | 1 / 5 | 1 / 5 |

The [comparison data](data/large_angle_corrected/analysis/comparison.json) use
the exact same surviving launch IDs, parent IDs and emitted current weights at
seed 1249. The corrected column waists occur at 550.000, 818.027, 1010.021,
1202.014 and 1372.048 mm from the tip. The specimen is an endpoint.
D95 decreases by a factor of 34.68. It is measured directly from the landed
rays at the specimen surface. Neither the tangent best-focus plane nor a
subtracted aberration fit is used for this number.

## Fitting and interpretation

The original relay already had nearly zero full-beam RMS focus offset.
The phase-gradient fit gave an effective C30 of +1.145 mm. The residual RMS
after fitting up to degree three in phase was 9.348 nm. Including degree four
reduced the regression residual to 0.090 nm, indicating a large spherical term.
Simply moving the specimen focus could not correct its angular dependence.

The search kept the source, original C1/C2 poles and windings, C1–C3 settings
and C2 opening fixed. It varied both main hexapoles, four auxiliary hexapole
components, the two quadrupole components, ADL, TL22, TL21, TL12, Mini and OL.
The selected solution reverses TL22 relative to the original relay.
The [fitted signed currents](data/large_angle_corrected/fit.json) are bound to the
original source, linear winding basis, electrode request and interpolation.

The local search reused the accepted entrance states at 1040 mm and the signed
unit-field responses. It screened multiple current polarities with a near-axis
Lorentz integrator. It used radial and angular quadrature to fit the relay, then
refined the current-weighted 95th percentile and RMS radius on the accepted
population with a penalty on angular drift. The final check recomputed propagation
from the gun exits using the full polar field, original aperture stops and
two-directional crossover tests. It kept the entire transmitted population for
the final OL adjustment. The saved calibration is a local solution.

The post-correction phase fit gives an effective C30 of −0.168 mm. Higher terms
are substantial. The degree-six fit still leaves 0.246 nm RMS. These coefficients
describe a finite, energy-spread pupil at a single mean energy and can change
with fit order. The near-axis round-lens pencil omits the powered multipoles.
Its 23.92 mrad edge prediction differs from the actual 34.755 mrad percentile.
Use the measured α95 and measured crossover table to assess the full beam.

**Model limits.** The simulation keeps permeability constant and excludes
saturation and heating. The auxiliary HPc x and y currents are about −58.9 kA
and −106.0 kA in this model. They are numerical excitations with no hardware
qualification. These diameters quantify geometric particle landings. Wave-optical
probe width and atomic resolution require a separate coherent imaging calculation.

## Independent launch test

The fixed-current tests use the same 16,384 launches, seed 8107 and magnetic
field. Only the C1 stop changes. The passive insert changes the clear radius
between 444.9 and 445.1 mm while leaving both solved fields unchanged.

| C1 opening | Gun exits | Column waists | Specimen arrivals | D95 (nm) | α95 (mrad) |
|---|---:|---:|---:|---:|---:|
| [1,000 µm](data/large_angle_corrected/holdout_open/result.json) | 14,374 | 3 confirmed, fail | 12,112 | 1.232 | 35.262 |
| [200 µm](data/large_angle_corrected/holdout_c1/result.json) | 14,336 | 5, pass | 12,112 | 1.232 | 35.262 |

With the full opening, a high-current pair traverses C2 and distorts the
weighted envelope before downstream interception. The C2–C3 and C3–ADL
intervals fail to confirm the required waists. The C1 insert intercepts 38
additional peripheral rays before the gun exit. All 12,112 specimen states,
energies, launch and parent IDs, and absolute weights are bit-identical between
the two independent-set runs. The resulting sample current is 646.853 pA.
The accepted C1-insert run reproduces all five calibrated waist positions on
the observation grid. The change in D95 from 0.920 to 1.232 nm occurs across
launch samples. It is an indication of sampling sensitivity.

For both the [original opening](data/large_angle_corrected/pairs.json) and
[200 µm insert](data/large_angle_corrected/holdout_pairs.json), the 96 antipodal
pairs reached the specimen without any one-sided losses. The maximum position
residual under joint launch and field rotation was 0.000333 pm. The powered
hexapoles break simple inversion symmetry downstream of the first odd field.

## Reproduce the full traces

Run in PowerShell from the project root. Each output folder must be new.
The split relay, Normal, Microprobe and the saved instrument stay unchanged.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$out = 'tmp/large-angle-check'
New-Item -ItemType Directory -Path $out
$match = @('--mode','nano_probe_large_angle','--coupled','--count',4096,'--seed',1249,'--gun-cache',"$out/gun.npz",'--focus-lens','OL')
& $py "$tools/illumination.py" "$out/before" @match --baseline-large-angle
& $py "$tools/illumination.py" "$out/after" @match
& $py "$tools/large_angle_report.py" "$out/before/nano_probe_large_angle" "$out/after/nano_probe_large_angle" "$out/analysis"
& $py "$tools/illumination.py" "$out/repeat" --mode nano_probe_large_angle --fixed-large-angle --count 16384 --seed 8107
& $py "$tools/large_angle_aperture.py" "$out/after/nano_probe_large_angle/proposal.json" "$out/open" --gun-cache "$out/open-gun.npz" --c1-um 1000
& $py "$tools/c12_pairs.py" "$out/pairs.json" "$out/after/nano_probe_large_angle" "$out/repeat/nano_probe_large_angle"
```
