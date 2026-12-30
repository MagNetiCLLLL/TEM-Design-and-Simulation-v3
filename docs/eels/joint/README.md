# Si [110] EELS from the emitter to the detector

This archive used the first joint solver at commit `86afd5b`. The [current study](../fixed/README.md) uses a new volume discretization, twice as many launches and an additional high-dispersion setting. Current software can open the historical exposures. Rerunning these historical commands with the newer solver will give different results.

**75,936 of 100,000 simulated launches hit the active strip.** The measured zero-loss full width at half maximum (FWHM) is **0.3974 eV** including the point spread and one electronic read. The high-dispersion survey retains 3,609 electrons with a nonzero specimen loss. A separate exposure with blades set for 15.1–18.3 eV passes 1,828 electrons. Of these, 1,826 are inside the selected band by final kinetic energy.

Open **Hard-Edge Lens FEM → Si [110] EELS… → Open run…** and choose the [high](high/) or [selected](selected/) directory. Both contain the acquired electron records and the calibration. Opening a result checks the data and recomputes the readout. A new run generates a new beam and magnetic solve unless the operator explicitly chooses reusable inputs.

![Full GUI ray diagram from the emitting tip to the EELS strip](full-ray.png)

The horizontal scale follows the reference orbit through the 90° bend. The transverse scale uses a signed inverse hyperbolic sine to make the column legible. [Linear view](linear-ray.png) · [Axial field in the GUI](field.png) · [Mechanical sections](../README.md#mechanical-and-field-model)

The plot follows 64 matching source IDs, including one inelastic path. **Show stops** also displays the retained intercepted paths. The full population is used for the detector and all counts below.

![Raw impacts and noisy readout in the EELS GUI](spectrum.png)

[Selected band](selected.png) · [240 µm/eV overview](overview.png) · [All 2,048 channels](spectrum.csv) · [Independent endpoint recount](verification.json) · [Controls and settings](comparison.json) · [Numerical checks and doublets](fixed-currents.json)

## Measurement

The [gun, specimen and projector](../column.md) use the 300 kV Normal B illumination, a 100 µm C2 aperture and a dedicated 200× spectroscopy relay. The first of three intermediate real images stays at the retracted SA plane. Screen and TEM camera are retracted. The 10.008 nm Si [110] model combines tilt-dependent elastic multislice probabilities with sampled bulk plasmon and effective core losses. It transfers one outgoing state per source ID with its actual lower kinetic energy through the projector.

| Plane or event | Trajectories |
|---|---:|
| Gun emission | 100,000 |
| Gun exit | 87,662 |
| C2, specimen, projector exit and EELS entrance | 76,584 |
| Nonzero loss at the specimen | 4,257 |
| Passed the survey slit | 76,053 |
| Active strip | 75,936 |
| Of those, zero loss / nonzero loss | 72,327 / 3,609 |

Four trajectories hit a multipole bore, 527 hit a blade, 66 hit a transfer bore and 51 missed the active strip. None left the modelled field domain. All detected hits were inside calibrated channels. The source uses unequal angular quadrature weights. Each simulated impact counts once. The independent weighted estimate falls from 770.247 pA at the specimen to 762.100 pA at the detector. The integer spectrum describes the simulated histories. Predicting counts at a specific physical exposure time would require the weighted rates and an exposure model.

The [finite strip model](../detector.md) integrates a two-Gaussian point spread with a 2.519-pixel FWHM at each impact and adds one electronic read with 0.437 primary-electron equivalents RMS per channel. At 14 µm pitch, the measured dispersion of 479.996 µm/eV gives 0.02917 eV/channel near zero. The 75,936 integer hits give 75,935.78 electron equivalents after edge losses and 75,927.02 after read noise. The raw zero-loss FWHM is 0.2809 eV.

The calibrated axis uses the current-weighted reference of 300,000.55108 eV. The asymmetric, unweighted source distribution gives a zero-loss maximum at +0.277 eV. The noisy maximum between 12 and 22 eV is at **16.513 eV** on that axis, or **16.236 eV above the measured zero-loss maximum**. This interval contains 3,184 impacts. The Si model uses a damped bulk resonance with a 16.7 eV characteristic energy. The maximum of this finite histogram can differ from that parameter. An energy window around zero also contains some scattered electrons. The number in that window differs from the number without a specimen loss.

## Energy resolution and blade selection

Each row uses the same 76,584 projector survivors. The final columns refer to a second exposure with the same requested 3.2 eV window centred at 16.7 eV. Only physical transmission changes the measured population.

| Configuration | Survey impacts | Readout FWHM | Selected impacts | Kinetic-energy purity | In-band transmission |
|---|---:|---:|---:|---:|---:|
| 65 µm/eV, sextupoles off | 76,432 | 0.8673 eV | 1,807 | 99.557% | 91.089% |
| 240 µm/eV, corrected | 76,081 | 0.5003 eV | 1,785 | 99.776% | 90.177% |
| 480 µm/eV, corrected, survey guard | 75,936 | 0.3974 eV | 1,828 | 99.891% | 92.456% |

Dispersion and the slit-plane focus changed together. The wide corrected control gives 0.8662 eV FWHM, so the improvement mainly comes from higher dispersion. Both wide surveys have one hit outside the calibration interval. The high-dispersion setting trades away the core-loss range. Use 65 µm/eV for wide surveys. The effective core tail is unsuitable for chemical shifts or edge fine structure.

At 480 µm/eV, the full 12.5 mm opening admitted three electrons with specimen losses between 711 and 732 eV that folded back onto the low-loss strip. The **400 µm physical survey gap** covers roughly ±40 eV at 5 µm/eV at the slit, wider than the strip's roughly ±30 eV field. It blocks all three folded hits before the final relay. Every other surviving pixel ID is unchanged. The [control record](comparison.json) lists their IDs and apparent energies under `high_full_gap`. No software energy cut removes an impact from the spectrum.

The selected exposure replaces the survey gap with a **15.977 µm** opening. Of 1,975 target electrons at the blade entrance, 1,826 reach the detector along with two outside the window. The detector receives 16.112 pA. The measured kinetic-energy purity is 99.891% by count and 99.866% by current. Reclassifying by the energy lost **inside the sample alone** gives 1,780 of 1,828, or 97.374% by count and 95.560% by current. The two definitions differ because the incident beam has a finite energy spread. This specimen-only count purity is similar to the wide control and slightly below the 240 µm/eV case. These comparisons use one fixed scatter draw.

### Separation check

A separate calibration takes 12,000 distinct zero-loss entrance states and shifts the kinetic energy of half by the test spacing. This preserves the source energy spread and the entrance angles. These test electrons never enter the Si histogram. The protocol requires two maxima at least three channels apart with a valley no higher than 20% of the weaker peak.

| Test spacing | Valley / weaker peak | Verdict |
|---|---:|---|
| 0.50 eV | 60.5% | Fail |
| 0.75 eV | 33.1% | Fail |
| 1.00 eV | 18.4% | Pass |
| 1.50 eV | 3.8% | Pass |
| 2.00 eV | 0.8% | Pass |

One eV is the smallest passing spacing tested. The FWHM measures a single peak. A noise realization and the choice of valley criterion affect the separation test.

## Joint 3D field and limits

The [volume solver](../../../src/temsim/fem/eels_volume.py) uses a [T–Ω magnetostatic formulation](https://maxwell.sze.hu/~kuczmann/Anouar/Book_Paper/Kuczmann_Ivanyi_FEM_20081101.pdf#page=30). The curved sector, ten twelve-pole assemblies, pole shoes, return iron, distributed closed windings with end turns and external air share one 3D stiffness matrix. The curved axial scale factor is 1 + x/R. The scalar potential is odd across the horizontal median plane. The exterior air box has a zero normal flux boundary. The iron uses a constant relative permeability of 4,000 with no saturation or thermal calculation. Electrode drives are grounded.

The fine domain has 345,396 nodes, 604,160 triangular prisms and 284,085 free potentials. Block Cholesky solves 31 coupled winding loads with maximum relative linear residual 5.32 × 10⁻¹⁴. Linear superposition allows the solver to adjust the prism and the dipole, quadrupole and sextupole modes of all ten carriers. The high setting needs 1.02834 A in the prism and reaches 15.359 mT on the reference orbit. The [stored drives](high/result.json) include the trims. This joint domain covers the spectrometer. Upstream FEM domains hand over individual positions, slopes, energies and currents at the retracted camera. The 39.25 mm adapter is retraced with spectrometer fringe fields. Mutual reaction of the complete microscope and spectrometer iron is outside this calculation.

Tracking differentiates a smooth odd-in-Y fit to the solved 3D bore potential within 5.8 mm and uses sampled volume fields farther out. The combined relative potential fit error on nodes inside 6.1 mm is 3.13%, reaching 11.0% for the worst individual winding basis. RK intervals end at field spline knots and mechanical faces. These approximations, finite air boundaries and assumed hardware dimensions limit absolute accuracy.

* On a fixed-current subset of 3,330 trajectories, halving the step from 0.5 to 0.25 mm retained all 3,291 hits. The median displacement was 0.0168 pixel and the maximum 0.0416 pixel. Sixty-four changed integer channels.
* Independently rematching at 0.25 mm produced 75,935 hits and 0.3987 eV FWHM. A total of 9,033 pixel assignments changed, including the lost hit. A close peak width alone does not imply identical trajectories.
* Applying fine-grid currents to the coarse mesh lost every active-strip hit in the same subset. Rematching the coarse field restored 75,960 hits and 0.4001 eV FWHM, with 11 hits outside the calibration interval. **Absolute winding settings have not converged across meshes.** Rematch after any mesh change. These are simulated settings and engineering estimates.

## Reproduce

Use the [project FEM environment](../../hard_edge_lens_fem.md#reproduce-the-default-normal-beam) including abTEM. Start in the repository root. The first command below the setup creates the entire beam, specimen, projection, 3D field and detector result. The second explicitly reuses the same upstream data and field for a paired slit test. All output names must be new.

```powershell
$env:PYTHONPATH = "src;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:TEMSIM_CPU_THREADS = "6"
$py = ".venv/Scripts/python.exe"
$run = "tmp/eels-" + [guid]::NewGuid().ToString("N")
$worker = "tools.nanoprobe_total_field.eels_joint"
& $py -m $worker $run --dispersion 480
$reuse = @("--column", "$run-column", "--field", "$run-volume.npz")
& $py -m $worker "$run-band" @reuse --dispersion 480 --centre-ev 16.7 --slit-ev 3.2
& $py -m tools.nanoprobe_total_field.eels_audit $run "$run-band" "$run-audit"
& $py -m $worker "$run-wide" @reuse --dispersion 65 --no-sext
& $py -m $worker "$run-overview" @reuse --dispersion 240
& $py -m $worker "$run-full-gap" @reuse --dispersion 480 --full-gap
& $py -m $worker "$run-half" @reuse --dispersion 480 --step 0.25
& $py -m $worker "$run-coarse" --column "$run-column" --scale 1 --dispersion 480
& $py -m tools.nanoprobe_total_field.eels_joint_checks $run "$run-volume.npz" "$run-coarse-volume.npz" "$run-checks.json"
& $py -m unittest tests.fem.test_eels_joint tests.fem.test_eels_column tests.fem.test_eels_sensor tests.gui.test_eels_column
```

The GUI uses the same worker. Choose **Fine** and **480 µm/eV** for the illustrated survey. For the paired exposure enable **Select band** and set centre 16.7 eV and width 3.2 eV. The default 240 µm/eV setting gives a broader energy overview. In the independent GUI replay, the regenerated column and field and 19 checked arrays matched the command-line result exactly on the test machine. A different numerical library or hardware can change the fitted orbit. Use the included archives to inspect the original exposure.
