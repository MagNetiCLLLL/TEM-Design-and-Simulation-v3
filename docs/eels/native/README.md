# Native EELS resolution with 524,288 Normal B launches

The 12,000 µm/eV setting passed the existing **0.50 eV** doublet test in three assignments without deconvolution. The result is marginal. The median signal in a ±5 meV neighborhood around the minimum was above the same 20% threshold in all three. The broader **0.55 eV** test cleared both valley checks in one assignment. The two tallest local maxima alone did not reliably identify the two lobes. See the [assignment and blank checks](scan.json).

The 480 µm/eV selected band gained **11 arrivals** on the same incident beam. Kinetic-energy purity stayed at 100% and the number of out-of-band specimen losses stayed at 116. This small increase was measured on the tuning ensemble and needs independent replication.

## Gun to spectrometer

![Full Windows Qt ray diagram with expanded transverse scale](survey-ray-expanded.png)

[Linear scale](survey-ray-diagram.png) · [Selected-band stops](band-ray-stops.png) · [Joint 3D field](survey-field.png)

The GUI displays 64 matched trajectories along the full 4,417.96 mm path. The path axis follows the bent optical axis after the entrance aperture. The expanded view uses an inverse hyperbolic sine transverse scale. Both plots use the actual tracked paths.

| Station | Simulated electrons |
| --- | ---: |
| Gun emission | 524,288 |
| Gun exit | 459,568 |
| 100 µm C2 aperture | 401,786 |
| Si [110] specimen | 401,786 |
| EELS entrance after 200× projection | 401,786 |
| Through the 480 µm/eV entrance aperture | 401,785 |
| Through the 400 µm survey guard | 398,757 |
| Active strip in the survey | 398,050 |

The specimen and projector exit each carried 774.741 pA. Normal B retained four illumination crossovers with α95 of 29.49 mrad. The independent Si real-space geometric screen still failed (D50 0.149 nm and D95 0.645 nm). No illumination changes were made. The specimen produced 22,069 nonzero losses. The survey recorded 18,333 of them, with 16,085 total arrivals in the calibrated 12–22 eV channels. The readout maximum in that region was 16.478 eV on the kinetic reference axis. The aperture, strip boundaries and hardware stops determine the spectra.

![Si low-loss survey and raw detector arrivals](survey-spectrum.png)

## Physical slit at 16.7 ± 1.6 eV

The target window stays fixed. At 480 µm/eV, setting left and right blade offsets to **−0.06 and −0.03 µm** translates the centre by −0.045 µm and increases the physical opening by 0.030 µm. Positive offsets point toward +x. Dispersion at the slit is negative. The nominal mid-plane calibration alone misses the finite blade thickness and the inclined chief ray. This run changed the two edge positions while retaining the same currents and detector.

| Quantity | [Nominal](old/result.json) | [Trimmed](band/result.json) |
| --- | ---: | ---: |
| Physical gap (µm) | 15.9864 | 16.0164 |
| Active strip hits | 8,851 | 8,862 |
| Current (pA) | 16.77574 | 16.80002 |
| Kinetic transmission, 9,990 target electrons at the blades | 88.5986% | 88.7087% |
| Kinetic purity | 100% | 100% |
| Current-weighted kinetic transmission | 87.8743% | 88.0015% |
| True specimen-loss transmission, 10,101 targets at the blades | 86.4766% | 86.5855% |
| True specimen-loss purity | 98.6894% | 98.6910% |
| Current-weighted specimen-loss purity | 98.6192% | 98.7603% |

The settings share 8,838 arrivals. Moving the blades admitted 24 and removed 13. Kinetic loss is the projector reference energy minus final kinetic energy. The initial energy spread makes this different from the Si energy transfer. Both references are used only to score the finished readout. Neither controls acceptance.

A separate 8,192-launch pilot guided the search. An initial −0.26/−0.19 µm trial admitted 8,867 electrons but lowered specimen-loss purity to 98.613%. We rejected that setting. A search over physical face coordinates in 0.01 µm steps on the full beam located the smaller offsets, followed by a fresh traversal of the entire filter with those offsets. This establishes the comparison for these IDs only. It does not establish a statistically significant gain or a real actuator tolerance.

![Selected Si band](band-spectrum.png)

## Native zero-loss response

The independent high-dispersion exposure uses a 22 µm guard. It measures the zero-loss region only. It cannot show the 16.7 eV plasmon. Continuation from 4,800 µm/eV constrains the two foci, detector gain, transverse angular response and sensitivity to entrance displacement. A 50 nm horizontal displacement is equivalent to approximately 9.5 meV at the slit. The full tracker also checks the ±0.1 mrad pair at +0.50 eV on the outer mesh.

| Quantity | [Earlier focus](narrow/result.json) | [New focus](high/result.json) |
| --- | ---: | ---: |
| Measured local dispersion (µm/eV) | 4,786.757 | 12,000.001 |
| Local sampling (meV/channel) | 2.925 | 1.167 |
| Local PSF contribution (meV FWHM) | 7.368 | 2.939 |
| First and last channel (eV) | −2.910 to +2.926 | −1.162 to +1.168 |
| All hits | 379,750 | 376,681 |
| Zero-loss arrivals out of 379,717 | 100% | 99.2005% |
| Current (pA) | 731.892 | 725.283 |
| Median absolute channel error on common zero-loss IDs (meV) | 5.470 | 1.365 |
| 95th percentile absolute error (meV) | 51.645 | 11.716 |
| Local readout FWHM (eV) | 0.25255 | 0.17731 |
| Disconnected regions above half height | 3 | 12 |
| Outermost half-height channel span (eV) | 0.28081 | 0.34524 |
| Interquartile span on common zero-loss impacts (eV) | 0.37150 | 0.36773 |

The paired transfer errors use the same 376,681 impacts and the calibrated pixel centres before signal spread. The FWHM uses the nearest half-height crossings in the complete noisy readout. The header value is local. It cannot represent the entire distribution. There are only 1,389 distinct zero-loss entrance energies at 1 µeV precision. Finer dispersion exposes structure in that finite source population. The outer half-height span increased and the common interquartile span changed little. Wider transmission of the selected Si band and narrower acceptance of the high-dispersion strip are separate outcomes.

![Native high-dispersion zero-loss spectrum](high-spectrum.png)

## Two-line test without deconvolution

For each calibration, draw 327,680 distinct zero-loss IDs from the real Si exit and projector survivors without requiring a detector hit. Apply a known extra 0.50 eV loss to alternating entries of a random permutation **at the EELS entrance**, then propagate and read the finite strip. This tests the spectrometer using the measured source spread. The doublet is a calibration input and is never added to the Si spectrum.

![Native-channel twin-line controls](doublet.png)

The existing test finds significant local maxima, associates them with the calibration lines and requires at least three channels between them and a valley no greater than 20% of the weaker maximum. The first assignment used the same IDs at both settings. Its valley ratio fell from 28.74% (327,680 hits) to 16.68% (326,324 hits). The latter pair was measured 0.48354 eV apart. The 1.00 eV small-sample control would place the second maximum outside the narrow strip and was excluded.

| Assignment seed | Hits | Measured separation (eV) | Minimum / weaker peak | Median in ±5 meV / weaker peak |
| --- | ---: | ---: | ---: | ---: |
| 8231 | 326,324 | 0.48354 | 16.68% | 21.74% |
| 8232 | 326,355 | 0.50047 | 17.23% | 22.90% |
| 8233 | 326,317 | 0.50047 | 16.28% | 21.13% |

The three unshifted controls gave zero false positives. Assignments share histories and differ in their assignments and noise draws. All three gave isolated-dip and tallest-peak warnings. The ±5 meV median is a sensitivity check on the same native channels. It does not change the measurement. In the 0.55 eV check the two ratios were 12.85% and 17.33%. The result at 0.50 eV is criterion-dependent.

[Detector recount](verification.json) · [Paired metrics](comparison.json) · [Calibration counts and readouts](doublet.csv) · [Doublet report](doublet.json) · [Repeated assignments and controls](scan.npz)

The Windows Qt dialog repeated the 12,000 µm/eV and trimmed 480 µm/eV measurements using the newly traced column and solved field. All 41 arrays in each run and the corresponding metadata matched the command-line exposures exactly.

## Reproduce the measurements

From the repository root, activate the project environment and put `src` and the repository root on `PYTHONPATH`. Choose a new output directory. The commands below use PowerShell.

```powershell
$env:PYTHONPATH = 'src;.'
$root = 'tmp/native-reproduction'
New-Item -ItemType Directory -Path $root
python -m temsim.fem.eels_volume "$root/field.npz"
python -m tools.nanoprobe_total_field.eels_column "$root/column" --emitted 524288
$shared = @('--column', "$root/column", '--field', "$root/field.npz")
python -m tools.nanoprobe_total_field.eels_joint "$root/survey" @shared --dispersion 480
python -m tools.nanoprobe_total_field.eels_joint "$root/old" @shared --dispersion 480 --slit-ev 3.2 --centre-ev 16.7
python -m tools.nanoprobe_total_field.eels_joint "$root/band" @shared --dispersion 480 --slit-ev 3.2 --centre-ev 16.7 --blade-trim-um -0.06 -0.03
python -m tools.nanoprobe_total_field.eels_joint "$root/narrow" @shared --dispersion 4800
python -m tools.nanoprobe_total_field.eels_joint "$root/high" @shared --dispersion 12000
python -m tools.nanoprobe_total_field.eels_doublet "$root/narrow" "$root/high" "$root/field.npz" "$root/pair" --n 327680 --spacing-ev 0.5
python docs/eels/native/scan.py "$root/high" "$root/field.npz" "$root/scan"
python -m tools.nanoprobe_total_field.eels_audit "$root/survey" "$root/band" "$root/check" --controls "$root/narrow" "$root/high" "$root/old"
python docs/eels/native/compare.py "$root"
```

The 12,000 µm/eV entry uses [31 signed currents](../../../configs/physics/eels_native.json). The profile contains no fields or electron histories. Each run checks the mesh, design energy, winding inputs, orbit, focus and monotonic dispersion on the solved field. For a separate refit, run the following command with the reference energy quoted to retain its precision. The continuation follows a local solution and can select a different set of currents across numerical libraries. For paired comparisons use the installed currents.

```powershell
python -m tools.nanoprobe_total_field.eels_native_match "$root/field.npz" "$root/refit.json" --reference-ev '300000.5510803412'
```

For a faster check after cloning, point **Open run…** in **Hard-Edge Lens FEM → Si [110] EELS…** at any exposure directory below this page. To recount all five records without running a new FEM solve, set `$root = 'docs/eels/native'` and run the final two commands above with a new writable audit output path.

## Scope

The operating mesh and boundary data are locked for the [illumination column, projection system and EELS](../meshes.md). The joint field solve uses 1,249 transverse nodes, 321 observation planes and 4,096 axial subdivisions per span. The 400,929 condensed nodes and 714,880 macro prisms are unchanged. The magnetic residual tests the discrete system. Agreement at a fixed discretization does not establish mesh convergence or hardware performance.

The illumination calculation uses a single scrambled angular Sobol net with antithetic pairs (seed 1249) and fixed total emission current. Source parent states can recur. Detector channels count simulated arrivals once each. Current uses absolute particle weights, with no renormalization after stops. The Si [110] layer is about 10 nm thick. The projected multislice order probabilities, stochastic plural losses and 200× spectrometer relay use the same settings in all five exposures. The material model contains no prescribed 0.50 eV doublet.

All detector results use the original 2,048-channel strip with 14 µm pitch, finite two-Gaussian response (2.519 pixels FWHM) and 0.437 electron RMS signed noise per channel. Noise is applied once to each integrated readout. The [channel table](spectrum.csv) keeps integer counts, dispersed signal, noisy readout and current separate. The archives are evidence for replay, never calibration inputs.
