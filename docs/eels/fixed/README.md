# Si [110] EELS with fixed-current checks

**A 200,000-launch Normal B simulation gives 151,766 survey hits and a best zero-loss readout width of 0.2923 eV in a separate narrow exposure.** The 0.75 eV calibration doublet passes on the operating grid. The two-mesh fixed profile passes on both grids used in the fit. **An independent transverse grid fails badly.** These resolution estimates remain conditional on the discretization.

Open **Hard-Edge Lens FEM → Si [110] EELS… → Open run…** and select [survey](survey/), [narrow](narrow/), [band](band/), [paired](paired/) or [zoom](zoom/). A fresh run starts with 100,000 launches unless you select 200,000. The two settings marked **fixed** load the signed currents from configuration. The other dispersion settings match the orbit and focus on the chosen field.

![Full GUI diagram with 64 matching detector paths](survey-ray-expanded.png)

The abscissa follows the 4,417.96 mm reference orbit from the emitting tip through the bend. The expanded transverse scale uses a signed inverse hyperbolic sine. The GUI follows 61 elastic and three inelastic survivors in this view. Enable **Show stops** for intercepted histories. All detector histograms use the entire population.

[Linear scale](survey-ray-diagram.png) · [Magnetic field](survey-field.png) · [Fixed high-dispersion paths](zoom-ray-expanded.png)

## Locked operating mesh

The standard GUI and command line now use [one versioned mesh](../../../configs/physics/fem_inputs/eels-mesh-v1.npz) for all Si EELS settings. Its ordered transverse section has 1,249 nodes and 2,234 triangles. The same 321 axial planes define 320 spans with 4,096 equal finite-element sublayers per span. The condensed system retains 400,929 nodes and 714,880 macro prisms. Three BLAS threads are requested for the magnetic solve.

The file stores the transverse coordinates and connectivity, axial planes, winding boundaries, bend radius and the interpolation stencil for the outer vacuum field. A new exposure solves for the potentials and recomputes the magnetic field. The solver checks the file digest and the magnetic input identity before use. Reusing a 3D field additionally requires the locked mesh version, matching subdivisions, node coordinates, connectivity, planes and boundary mask. Rebuild older fields once. Previously saved detector results can still be opened as references.

The lock removes remeshing from routine runs. The transverse sensitivity documented below remains a limitation. To test another discretization, use the explicit `--experimental-mesh` switch on the research commands below. [Mesh export](../../../tools/nanoprobe_total_field/eels_freeze_mesh.py) creates a separate candidate from the geometry for review. It cannot replace the installed mesh automatically.

## Si spectrum from actual simulated impacts

![Detector hits and electronic readout in the GUI](survey-spectrum.png)

[High dispersion](narrow-spectrum.png) · [Fixed high dispersion](zoom-spectrum.png) · [Selected band](band-spectrum.png) · [2,048 channels](spectrum.csv) · [Independent recount](verification.json)

The [column model](../column.md) retains Normal B at 300 kV, the 100 µm C2 aperture, four column crossovers and the 200× spectroscopy relay. The sample has α95 = 29.536 mrad, geometric D50 = 0.1490 nm and D95 = 0.6400 nm. The geometric Si spatial screen still fails. The source sample and optics are common to all five exposures.

| Location | Simulated histories | Weighted current |
|---|---:|---:|
| Emitting tip | 200,000 | 15,000 nA |
| Gun exit | 175,334 | 202.241 nA |
| C2, specimen, projector exit and spectrometer entrance | 153,262 | 774.137 pA |
| Survey strip | 151,766 | 766.456 pA |
| Narrow strip | 145,070 | 732.448 pA |
| Selected strip | 3,475 | 17.681 pA |

The 10.008 nm specimen produced 144,877 zero-loss and 8,385 nonzero-loss histories. The model samples elastic diffraction, bulk losses and an effective ionisation tail. The projection relay receives each outgoing state with its remaining kinetic energy. At 480 µm/eV, 1,135 histories stopped on blades, 233 at the transfer bore and 128 missed the strip. The 151,766 arrivals include 6,889 with a nonzero specimen loss. None fell outside calibrated channels.

Every registered endpoint increments its channel by one. Angular quadrature gives unequal trajectory weights, so the current is summed separately. Integer counts describe this simulation. A specified exposure duration would require a dose model. The [indirect detector model](../detector.md) integrates a two-Gaussian point spread (2.519 pixels FWHM) over finite 14 µm channels and adds an independent signed read noise of 0.437 electron equivalents RMS per channel. These are model assumptions. We kept the response and noise parameters unchanged and used no deconvolution or extra draw of primary counts.

There are 6,066 impacts in the 12–22 eV survey region. The maximum is at 16.488 eV on the projector reference scale (300,000.55108 eV), or 16.211 eV above the measured asymmetric zero-loss maximum at +0.277 eV. The narrow strip extends only about ±9.14 eV, so the Si low-loss maximum requires a separate survey.

| Setting | Actual µm/eV | Gap | Raw zero-loss FWHM | FWHM after spread and noise |
|---|---:|---:|---:|---:|
| Survey | 479.992 | 400 µm | 0.2756 eV | 0.4002 eV |
| Narrow | 1,599.590 | 160 µm | 0.2394 eV | 0.2923 eV |
| Fixed narrow | 1,599.014 | 160 µm | 0.2376 eV | 0.2967 eV |

The previous [100,000-launch survey](../joint/README.md) gave 0.3974 eV at 480 µm/eV. The narrower readout comes mainly from increasing dispersion to 1,600 µm/eV (0.00875 eV/channel). The new 480 µm/eV survey has a slightly broader peak than the earlier survey.

### Selection at 16.7 ± 1.6 eV

The selection uses the survey currents and a 15.987 µm physical gap centred at −83.465 µm. The corrected fit includes both blade faces. All 3,475 surviving IDs land on their original survey channels. There is no retrospective energy cut.

* By final kinetic energy relative to the projector, 3,475 of 3,744 target histories at the slit reached the detector (92.815%). No out-of-band event was observed in 3,475 hits. This finite sample cannot exclude leakage. The previous survey observed two out-of-band events in 1,828 hits.
* By energy lost in the specimen alone, 3,393 of 3,475 were in range (97.640%). The other 82 reflect the difference between incident energy and the common reference. Current-weighted specimen purity was 98.322%.

## Independent two-line calibration

![0.75 eV calibration with spread and read noise](doublet.png)

The [calibration](../../../tools/nanoprobe_total_field/eels_doublet.py) samples 120,000 distinct zero-loss entrance histories without replacement (seed 8231). It subtracts 0.75 eV from the kinetic energy of alternating members before spectrometer propagation. It retains the entrance coordinates, angles and original energy spread. The hypothetical equal-population doublet tests spectrometer resolution separately from the Si measurement. Neither peak is inserted into the Si spectrum.

| 0.75 eV input | Detector hits | Peak spacing | Valley / lower peak | Result |
|---|---:|---:|---:|---|
| 480 | 120,000 | 26 channels | 32.30% | Fail |
| 1,600 | 120,000 | 87 channels | 16.95% | Pass |
| Fixed 1,600 on 1,249 nodes | 120,000 | 89 channels | 19.20% | Pass |
| Same fixed 1,600 on 1,670 nodes | 120,000 | 89 channels | 19.17% | Pass |

A pass requires separate maxima at least three channels apart with the valley at or below 20% of the weaker peak. For the single-mesh narrow fit the maxima lie at 0.3022 and 1.0657 eV. The 12,000-history controls at 0.50, 0.75 and 1.00 eV gave 33.29%, 17.28% and 8.52%. The 0.50 eV control fails. [Calibration record](doublet.json) · [Raw and noisy channels](doublet.csv) · [Fixed currents](zoom-doublet/doublet.json) · [Fixed currents after transverse remesh](zoom-refined/doublet.json)

## What converged at fixed excitation

The [joint solver](../../../src/temsim/fem/eels_volume.py) couples one prism and ten multipoles in the same 3D air and iron domain. A symmetric triangulation removes asymmetric numerical bias while preserving the physical taper. [Layer condensation](../../../src/temsim/fem/eels_layers.py) solves the interior linear finite elements including the end-winding ramp. It keeps the same 321 observation planes, 1,249 transverse nodes, 400,929 retained nodes and 714,880 macro prisms for both axial levels. The intervals have 2,048 or 4,096 sublayers, with maximum thicknesses of 5.493 and 2.747 µm. The field sampling planes and the polynomial bore reconstruction stay fixed in this comparison.

The [replay](../../../tools/nanoprobe_total_field/eels_refinement.py) freezes the 31 currents, blades, reference energy, channel calibration and all 153,262 entrance states. It does no orbit recentering or refocusing. The small linear system residual (about 3 × 10⁻¹⁴) checks equilibrium on each grid. Discretization errors require separate measurements.

| Axial comparison | Gained / lost | Median / maximum shift, pixels | Changed integer channels |
|---|---:|---:|---:|
| [480 survey](axial-survey.json) | 0 / 0 | 0.00613 / 0.00876 | 898 |
| [1,600 narrow](axial-narrow.json) | 0 / 0 | 0.02040 / 0.03046 | 2,970 |
| [Selected](axial-band.json) | 0 / 0 | 0.00698 / 0.00876 | 31 |

The same IDs reach the detector on both axial meshes. Small shifts across channel boundaries still change some bins. Separately halving the maximum transport step from 0.5 to 0.25 mm gives [151,766 hits and 0.40020 eV](steps-survey.json), [145,070 hits and 0.29236 eV](steps-narrow.json) and [3,474 selected hits](steps-band.json). One selected history crosses a blade threshold.

### Transverse sensitivity and the two-mesh experiment

Changing the transverse discretization is much more consequential. The [field integrals](field-error.json) compare spline-integrated responses per ampere. With 1,791 nodes in place of 1,249, the on-axis prism integral changes by −81.53 ppm and the ten normal gradient integrals by +0.36% to +0.43%. This moves the orbit before the slit. With the ordinary narrow currents the [unmodified fine meshes](narrow-cross.json) detect only 506 and 8 events. The [ordinary survey stress test](stress.json) also shows substantial displacement on a systematic 1-in-19 subset.

The optional [two-mesh fit](../../../tools/nanoprobe_total_field/eels_match_meshes.py) optimizes the orbit, both dispersed foci, angular response and higher-order terms using pilot pencils. It fits one shared vector per setting, never using specimen hits in the fit. The 1,249- and 1,670-node grids enter the objective. The 1,791-node grid is held out. Both current sets are experimental and stored in [survey configuration](../../../configs/physics/eels_matched.json) and [narrow configuration](../../../configs/physics/eels_matched_narrow.json).

| Fixed excitation | 1,249 nodes | 1,670 nodes | Median / 95th / max shift on common hits, pixels | 1,791 nodes held out |
|---|---:|---:|---:|---:|
| [480](paired-fixed.json) | 151,264 | 151,265 | 0.0157 / 0.1113 / 1.733 | [6,981](paired-third.json) |
| [1,600](zoom-fixed.json) | 144,984 | 144,984 | 0.0193 / 0.1631 / 1.609 | 74 |

For the fixed narrow setting, all 144,984 IDs agree on the two calibration meshes. The widths are 0.29670 and 0.29688 eV. The held-out mesh moves the slit coordinate by a median 248.84 µm, beyond the 80 µm half-gap. An additional [808-node stress check](paired-stress.json) also fails. **The fit reduces sensitivity on two specified meshes only. Independent transverse convergence remains unresolved.** A small on-grid residual or a successful two-line calibration cannot establish predictive accuracy under a new remesh.

### Sensitivity to numerical libraries

The shipped profiles used three BLAS threads for the magnetic solve. This is now the default in both the GUI and command line. A two-thread rebuild of the 1,249-node coarse field moved the fixed high-dispersion zero-loss pilot to +0.226 pixels. This exceeds the 0.1-pixel calibration limit. The same pilot on the three-thread coarse field was at +0.0195 pixels. The check remains in effect. The calibrated positions at 0 and 0.75 eV also use a nonlinear energy sweep, since the dispersion quoted near zero is a local derivative. On another BLAS build, use the ordinary matched profile if alignment fails, or open the recorded results for an exact recount.

The original held-out 1,791-node solve used four threads. Repeating it with the same three threads as the two fitted grids still fails. The [survey](control-paired.json) gives 7,245 hits and [high dispersion](control-zoom.json) gives 113. In the latter, the median displacement at the slit is 229.54 µm. The unit-current prism integral differs by [−71.93 ppm](control-fields.json) relative to the working grid. Finite precision in the field solve also contributes to the uncertainty.

### Recalibration control on the held-out grid

After recording the failed frozen-current comparison we independently refocused the 1,791-node mesh. The [narrow setting](refit/refit.json) then registered 145,133 hits with a 0.29365 eV width. The [0.75 eV doublet](refit/doublet.json) passed at 18.79% and 85 channels. The [480 survey](refit/refit480.json) registered 152,074 hits at 0.40052 eV. The [selected exposure](refit/refit-band.json) retained 3,469 hits, including 33 outside the kinetic window. Its [recount](refit/verification.json) gives 99.05% kinetic purity and 96.60% by specimen loss. This control shows the effect of changing currents after remeshing. It does not enter the fixed-current results. The control folder contains reports and channel data only.

## Reproduction from the repository root

With the project dependencies installed, use the following PowerShell commands. The first command after setup launches the gun, traces the specimen and projector, solves the joint field and records the survey. Later exposures explicitly use the same new column and field. The GUI **Reuse column…** and **Reuse 3D field…** controls do the same. The large intermediate field archives are generated locally.

```powershell
$env:PYTHONPATH = "src;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:TEMSIM_CPU_THREADS = "6"
$env:NUMBA_NUM_THREADS = "6"
$py = ".venv/Scripts/python.exe"
$run = "tmp/eels-" + [guid]::NewGuid().ToString("N")
$task = "tools.nanoprobe_total_field.eels_joint"
& $py -m $task "$run/survey" --emitted 200000 --dispersion 480
$column = "$run/survey-column"
$field = "$run/survey-volume.npz"
& $py -m $task "$run/narrow" --column $column --field $field --dispersion 1600
& $py -m $task "$run/band" --column $column --field $field --dispersion 480 --centre-ev 16.7 --slit-ev 3.2
& $py -m $task "$run/paired" --column $column --field $field --dispersion 480 --paired
& $py -m $task "$run/zoom" --column $column --field $field --dispersion 1600 --paired
& $py -m tools.nanoprobe_total_field.eels_audit "$run/survey" "$run/band" "$run/audit"
$lines = "tools.nanoprobe_total_field.eels_doublet"
& $py -m $lines "$run/survey" "$run/narrow" $field "$run/doublet"
& $py -m $lines "$run/paired" "$run/zoom" $field "$run/zoom-doublet"
```

Reproduce the frozen comparisons. The refinement command uses the original setting even if an alternate grid misses the detector.

```powershell
$vol = "temsim.fem.eels_volume"
$test = "tools.nanoprobe_total_field.eels_refinement"
& $py -m $vol "$run/coarse.npz" --experimental-mesh --scale 1 --section-scale 2
& $py -m $vol "$run/b.npz" --experimental-mesh --scale 2 --section-scale 2.5
& $py -m $vol "$run/c.npz" --experimental-mesh --scale 2 --section-scale 2.75 --threads 4
& $py -m $vol "$run/control.npz" --experimental-mesh --scale 2 --section-scale 2.75 --threads 3
& $py -m $vol "$run/stress.npz" --experimental-mesh --scale 2 --section-scale 1
foreach ($mode in "survey","narrow","band") {
    & $py -m $test "$run/$mode" "$run/axial-$mode.json" "$run/coarse.npz"
    & $py -m $test "$run/$mode" "$run/steps-$mode.json" $field --step 0.25
}
& $py -m $test "$run/paired" "$run/paired-fixed.json" "$run/b.npz" "$run/coarse.npz"
& $py -m $test "$run/paired" "$run/paired-third.json" "$run/c.npz"
& $py -m $test "$run/paired" "$run/control-paired.json" "$run/control.npz"
& $py -m $test "$run/zoom" "$run/control-zoom.json" "$run/control.npz"
& $py -m tools.nanoprobe_total_field.eels_field_error "$run/control-fields.json" $field "$run/control.npz" "$run/c.npz"
& $py -m $test "$run/zoom" "$run/zoom-fixed.json" "$run/b.npz" "$run/coarse.npz" "$run/c.npz"
& $py -m $test "$run/narrow" "$run/narrow-cross.json" "$run/b.npz" "$run/c.npz"
& $py -m $test "$run/survey" "$run/stress.json" "$run/stress.npz" "$run/b.npz" --stride 19
& $py -m $test "$run/paired" "$run/paired-stress.json" "$run/stress.npz" --stride 19
& $py -m $lines "$run/paired" "$run/zoom" "$run/b.npz" "$run/zoom-refined" --fixed-remesh
& $py -m tools.nanoprobe_total_field.eels_field_error "$run/field-error.json" $field "$run/coarse.npz" "$run/b.npz" "$run/c.npz" "$run/stress.npz"
```

Recalibrate the held-out field for the separate control.

```powershell
& $py -m $task "$run/refit" --experimental-mesh --column $column --field "$run/c.npz" --dispersion 1600
& $py -m $task "$run/refit480" --experimental-mesh --column $column --field "$run/c.npz" --dispersion 480
& $py -m $task "$run/refit-band" --experimental-mesh --column $column --field "$run/c.npz" --dispersion 480 --centre-ev 16.7 --slit-ev 3.2
& $py -m $lines "$run/refit480" "$run/refit" "$run/c.npz" "$run/refit-test"
& $py -m tools.nanoprobe_total_field.eels_audit "$run/refit480" "$run/refit-band" "$run/refit-audit"
```

Optionally calibrate the two fields together without changing the shipped settings or reading historical detector outputs.

```powershell
$fit = "tools.nanoprobe_total_field.eels_match_meshes"
& $py -m $fit $field "$run/b.npz" "$run/fit480.json"
& $py -m $fit $field "$run/b.npz" "$run/fit1600.json" --dispersion 1600 --start-profile "$run/fit480.json"
```

Calibration paths can vary with the triangulation and numerical libraries. For an exact recount on another machine, use the committed records. Run `python -m tools.nanoprobe_total_field.eels_audit docs/eels/fixed/survey docs/eels/fixed/band tmp/recount` with a new output directory and compare with [verification.json](verification.json).
