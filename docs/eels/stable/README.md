# Native EELS at 1,048,576 launches

Open **Hard-Edge Lens FEM → EELS · Column…** and select **Si [110]**. Choose **retuned zero loss** for the high-dispersion measurement, **retuned Si survey** for the wider spectrum or **retuned Si band** for mechanical selection. The original presets are still available. Use **Open run…** on a run folder under [runs](runs) with the adjacent `chunks` directory present.

[Full GUI ray diagram](survey-ray-expanded.png) · [Linear scale](survey-ray-diagram.png) · [Survey spectrum](survey-spectrum.png) · [Zero-loss spectrum](high-spectrum.png) · [Selected band](band-spectrum.png) · [Blade stops](band-ray-stops.png) · [Joint field](survey-field.png)

## What changed

We used separate winding schedules for zero-loss detail and for selection of the silicon plasmon band. Both apply to the same 31-drive magnetic circuit. The new [installed currents](../../../configs/physics/eels_stable.json) specify optical settings only. We generated the particle histories, field solution, calibration and noise afresh. No response inversion, smoothing, truth-based hit selection or changes to the detector PSF were used.

- The high-dispersion fit uses horizontal position, both incident slopes, cubic and slope–energy terms. It allows the slit image to defocus in this survey, with the same 22 µm guard opening as the control. Scaling the field for 0.15 eV more kinetic energy at the strip centre puts more of the high-energy tail on the strip. A pencil sweep references all channels back to the common projector energy. Electron energies never receive a correction based on their source labels.
- The 480 µm/eV selection focuses pencils from a virtual object 2.45 mm upstream of the nominal entrance. This accounts for position and slope correlations around the Si plasmon. Both faces of the 1 mm blades enter the fit. Blade trims changed from −0.06/−0.03 µm to −0.51/−0.34 µm. The physical gap grew from 16.0164 to 16.1549 µm. Both are scored at **16.7 ± 1.6 eV**.
- The detector has 2,048 channels of 14 µm pitch. Each active-area hit contributes exactly one primary count. We integrate the two-Gaussian point spread over the finite pixels (2.5193 px combined FWHM), then add signed read noise of 0.437 electron RMS per channel. There is no second Poisson draw. The energy-dependent broadening and local ripples from the finite emission population remain visible.

## Independent validation

The [training run](training/runs) used 131,072 emissions, gun scramble 69203 and scattering seed 90307. We selected the settings on this run with a small pilot. The validation run used **1,048,576** emissions, scramble **39017** and scattering seed **92017**. Its upstream transport ran in parallel with tuning. We froze the currents and blades before acquiring its spectra. All six validation exposures use the same upstream IDs and fields for paired comparisons. Their counts should never be added to estimate the number launched.

The unchanged Normal B gun delivered **919,148** exits. **803,654** passed the 100 µm C2 aperture and arrived at the sample (775.0934 pA, α95 29.4787 mrad, four crossovers). The geometric Si resolution screen failed, with D50 0.14855 nm and D95 0.64286 nm. This run evaluates energy separation. It makes no claim of resolving Si columns in real space.

The 10.0081 nm projected Si [110] model produced 759,699 zero-loss and 43,955 inelastic histories. All 803,654 propagated through the 200× FEM relay to the filter entrance. The full GUI diagram displays 64 selected paths. Spectra use the entire active detector population, with **zero uncalibrated hits**. Particle counts are unweighted. Currents retain the absolute angular-quadrature weights. Shared discrete source parents limit the effective sample size. Independent randomizations test reproducibility for this specific simulated source.

| Setting | Original | Retuned |
|---|---:|---:|
| High dispersion (µm/eV) | 12,000.001 | 13,279.994 |
| Detector arrivals, high dispersion | 753,607 | 755,910 |
| Weighted current (pA) | 726.6362 | 727.9714 |
| Out-of-strip losses | 5,105 | 2,799 |
| Outer half-height span (meV) | 345.245 | 309.344 |
| Local interpolated FWHM (meV) | 177.411 | 183.141 |
| Median absolute single-hit error (meV) | 1.361 | 1.620 |
| Survey arrivals, 480 µm/eV | 796,364 | 796,359 |
| Survey 12–22 eV arrivals | 32,122 | 32,137 |
| Selected arrivals | 17,740 | 17,824 |
| Selected current (pA) | 17.2100 | 17.2631 |
| Kinetic purity / transmission | 100% / 89.3388% | 100% / 89.7618% |
| Si-loss purity / transmission | 98.5118% / 87.1230% | 98.6367% / 87.6464% |
| Current-weighted kinetic purity / transmission | 100% / 89.7202% | 100% / 89.9974% |
| Current-weighted Si purity / transmission | 98.3990% / 88.0097% | 98.5475% / 88.4149% |

The outer span fell **10.40%**. It measures the distance between the first and last calibrated channels at or above half of the measured maximum, including all gaps. The local FWHM follows the two nearest interpolated crossings. The local width and median single-hit error increased. The 480 survey is a control for the selected-band focus. Its outer span rose from 349.88 to 408.19 meV. Use the high-dispersion setting for the narrow-band test.

Kinetic loss equals the projector reference energy minus final kinetic energy. Si loss is the actual sampled inelastic transfer in the specimen. The source spread makes these definitions differ. In the selected run, 17,824 of 19,857 kinetic targets reaching the slit were recorded. Under the Si definition, 17,581 of 20,059 targets were recorded, with 243 other hits. The control recorded 17,476 Si targets and 264 others. Purity divides target hits by all hits. Transmission divides target hits by physical targets at the slit. The changes are paired point estimates for this realization.

Comparing launch IDs, the retuned high-dispersion strip gained 2,305 arrivals and lost two. The selected band gained 351 and lost 267. A [Windows Qt repeat](gui-replay.json) using the same upstream trajectories and field reproduced all 41 high-dispersion arrays and both output files byte for byte.

[All detector channels](check/spectrum.csv) · [Recount](check/verification.json) · [Original controls](check-old/verification.json) · [Training recount](training/check/verification.json)

## Controlled 0.50 eV doublet

The natural Si spectrum and the resolution test are separate experiments. For the latter, we partitioned all 759,699 zero-loss histories at the sample into three non-overlapping groups by antithetic launch pair. We assigned a controlled extra 0.50 eV loss to half of each group, without seeing impact coordinates. A shifted history replaces its original in the doublet and never contributes twice.

We applied the extra loss at the **specimen exit** and traced the shifted electrons through the entire projector and spectrometer again. The **entrance** check applies the same shift after the projector, using the same IDs. These checks share groups. Each also has a blank with no extra loss. The reported separation concerns a controlled pair of lines, not a newly identified Si excitation.

The detector readout must yield two significant peaks with spacing 0.50 ± 0.05 eV. We find the minimum channel between them, take the median of all channels within ±5 meV of it and divide by the weaker peak height. The full window must fit between the peaks and the ratio must be ≤20%. We require the original nearest-peak test and a second test using the strongest significant maximum within 60 meV of each expected position. Blanks must produce no resolved doublet.

| Added loss at | Group | Retuned hits | Retuned separation (eV) | Original median ratio | Retuned median ratio |
|---|---:|---:|---:|---:|---:|
| Specimen | 1 | 252,681 | 0.50424 | 17.93% | 16.31% |
| Specimen | 2 | 252,547 | 0.49273 | 22.33% | 18.30% |
| Specimen | 3 | 252,545 | 0.50424 | 20.35% | 17.63% |
| Entrance | 1 | 252,680 | 0.50424 | 20.46% | 17.18% |
| Entrance | 2 | 252,547 | 0.49273 | 22.59% | 18.56% |
| Entrance | 3 | 252,545 | 0.50424 | 21.41% | 17.73% |

The retuned system passed in **all three groups at both injection points**. The original system passed in one group at the specimen and none at the entrance. All blanks were negative. The median used nine native channels in each case. Both peak-selection checks gave the same ratios. All 379,848 shifted electrons reached the spectrometer after the second projector trace. The worst retuned median ratio was 18.56%, leaving 1.44 percentage points of margin for this experiment. Neither these three groups nor the numerical mesh lock guarantee the result for another electron source or a physical instrument.

[Specimen-exit test](specimen/stability.json) · [Entrance test](entry/stability.json) · [Native readouts](resolution.png)

## Mesh and reproducibility

The installed illumination, round projector, transfer and spectrometer mesh checks ran before the comparisons. The projector uses 369,520 triangles and 1,990,980 transfer cells. The spectrometer used 1,249 transverse nodes, 321 planes, 714,880 macro-prisms and 4,096 subdivisions per span. The joint linear solve residual was 3.0 × 10⁻¹⁴. The mesh identities and connectivity receipts are in each result. Fixed discretization controls the comparison. Mesh convergence and experimental instrument performance remain unverified.

The following commands assume the project environment, a new output directory, and `PYTHONPATH=src;.` in PowerShell. Directories in the repository contain measured evidence only. Use a fresh output root to run the calculation.

```powershell
$env:PYTHONPATH = 'src;.'
$python = '.venv/Scripts/python.exe'
$work = 'tmp/fresh-eels-validation'
New-Item -ItemType Directory -Path $work
& $python -m temsim.fem.eels_volume "$work/field.npz"
& $python -m tools.nanoprobe_total_field.eels_column "$work/column" --emitted 1048576 --source-seed 39017 --seed 92017
$base = @('--column', "$work/column", '--field', "$work/field.npz")
& $python -m tools.nanoprobe_total_field.eels_joint "$work/original" @base --dispersion 480
& $python -m tools.nanoprobe_total_field.eels_joint "$work/old" @base --dispersion 480 --centre-ev 16.7 --slit-ev 3.2 --blade-trim-um -0.06 -0.03
& $python -m tools.nanoprobe_total_field.eels_joint "$work/survey" @base --dispersion 480 --stable-focus
& $python -m tools.nanoprobe_total_field.eels_joint "$work/band" @base --dispersion 480 --stable-focus --centre-ev 16.7 --slit-ev 3.2
& $python -m tools.nanoprobe_total_field.eels_joint "$work/reference" @base --dispersion 12000
& $python -m tools.nanoprobe_total_field.eels_joint "$work/high" @base --dispersion 13280 --stable-focus
& $python -m tools.nanoprobe_total_field.eels_stability "$work/field.npz" "$work/specimen" "$work/reference" "$work/high"
& $python -m tools.nanoprobe_total_field.eels_stability "$work/field.npz" "$work/entry" "$work/reference" "$work/high" --at-entrance
```

The optional `tools.nanoprobe_total_field.eels_stable_match` command takes a field and a new output JSON. It regenerates the pencil fit. Production uses the installed currents to avoid numerical variations in an underdetermined inverse fit. Mesh locks, focus checks and an independent channel calibration are still required.

To verify this checkout, run `python docs/eels/stable/verify.py` with the same Python environment. The verifier reconstructs each compressed packet byte for byte, checks its checksum, recounts the strip endpoints, replays the detector and recomputes the calibration decisions. Common NPZ members are stored once per bundle. The native GUI can read both the bundles and ordinary exposure directories. To redraw the comparison run `python docs/eels/stable/report.py docs/eels/stable tmp/resolution.png`.
