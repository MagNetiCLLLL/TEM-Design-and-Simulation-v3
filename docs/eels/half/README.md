# Si [110] EELS on fixed column and selector meshes

**The measured zero-loss width fell from 0.2927 to 0.2526 eV. The smallest tested spacing passing the native two-line criterion was 0.65 eV.** At 0.50 eV the two maxima are visible, but the valley is 28.09% of the weaker peak. The 20% test passes only after separate software response correction at the full calibration population.

In **Hard-Edge Lens FEM → Si [110] EELS… → Open run…**, select [survey](survey/), [high](high/), [band](band/), [narrow](narrow/) or [standard](standard/). These are fresh simulation results. The GUI can also run 400,000 launches from the gun.

## From the tip to the detector

![Full Windows GUI with 64 matched paths and the bent EELS axis](survey-ray-expanded.png)

[Linear transverse scale](survey-ray-diagram.png) · [Magnetic field](survey-field.png) · [Selected beam and stopped rays](band-ray-stops.png)

The screenshot shows 64 representative paths over 4,417.96 mm, with signed asinh expansion of the transverse scale. The spectrometer coordinate follows the bend. Each display path retains the launch ID through the sample and projector. Changing the display sample cannot change the detector histogram.

| Stage | Trajectories | Weighted current |
| --- | ---: | ---: |
| Emitting tip | 400,000 | 15 µA |
| Gun exit | 350,656 | 198.641 nA |
| C2 and Si [110] incidence | 306,552 | 774.866 pA |
| EELS entrance after the projectors | 306,552 | 774.866 pA |
| Survey detector | 303,707 | 766.858 pA |
| High-dispersion detector | 289,755 | 731.726 pA |
| Selected detector | 6,690 | 16.592 pA |

The detector rows are separate exposures of the same entrance population. The underlying launch uses 300 kV, the existing dual-gap Normal B currents, a 100 µm C2 aperture and the original angular quadrature with seeds starting at 1249. Four measured waists occur at 599.035, 1034.020, 1212.033 and 1502.003 mm. The 95th-percentile semi-angle is 29.507 mrad. The existing geometric probe screen fails its fixed 100k population, D95 and RMS limits. This experiment measures energy resolution and does not establish atomic spatial resolution.

The Si [110] model is 10.0081 nm thick. The scattering calculation produced 289,728 zero-loss and 16,824 inelastic histories. The dedicated 200× relay images the specimen on the selector entrance with the camera and screen out. Its paraxial B term is 1.41 × 10⁻¹² mm. No projectile was lost in this relay.

The gun and column launch began during the mesh-lock implementation. We independently reconstructed the illumination field, checked both C1/C2 unit solutions and verified the installed meshes. An independent locked projector solve and Si replay reproduced [all 21 arrays](relay-replay.json) exactly. The archived detector results use this locked replay. The full installed column magnetic solution was reused. The clipped electrostatic solve was checked separately, and the joint projector and 31-mode EELS solutions were recomputed. The EELS relative residual was 3.00 × 10⁻¹⁴. [Mesh identities](../meshes.md) control comparisons. They do not resolve the previously observed transverse-mesh sensitivity.

## Si spectrum and zero-loss width

![Si spectrum from unweighted impacts with PSF and signed read noise](survey-spectrum.png)

The survey recorded 289,728 zero-loss and 13,979 inelastic hits. There were 12,219 hits from 12 to 22 eV. The largest readout in this interval is at 16.562 eV on the calibrated kinetic-energy axis. The initial energy spread shifts the zero-loss maximum away from nominal zero. No truth label was used to assign an impact to a detector channel.

| Exposure | Measured µm/eV | Guard gap | Hits | Readout FWHM | Median absolute energy error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Survey | 479.99 | 400 µm | 303,707 | 0.4008 eV | 8.38 meV |
| Previous narrow focus | 1,599.59 | 160 µm | 290,066 | 0.2927 eV | 3.64 meV |
| High dispersion | 4,786.76 | 50 µm | 289,755 | 0.2526 eV | 5.54 meV |

The new multipole match continues the 1,600 µm/eV focus in small current steps with intermediate aberration fits. It limits the test energy to keep the off-energy pencil inside the relay during matching. The high setting provides about 2.925 meV per channel near zero and a calibration interval of ±3.055 eV. It retains every zero-loss trajectory. The narrower width comes with a smaller energy span and a larger median single-electron error than the 1,600 setting. Both width and peak heights are sensitive to fine structure in the sampled source distribution.

![High-dispersion Windows GUI](high-spectrum.png)

Each finite intercept contributes one count in the 2,048-channel, 14 µm-pitch detector. A second array integrates the two-Gaussian spread over the finite strip, with 2.519 px FWHM. A separate signed readout adds 0.437 electron RMS electronic noise. Currents retain the angular quadrature weights. These unweighted simulated counts do not predict shot statistics at a specified dwell time. See the [detector model](../detector.md). The Windows GUI repeated the high setting using the same column and 3D field. All 41 arrays and the result metadata matched the command-line calculation.

## Selection at 16.7 ± 1.6 eV

The field fit changes the chief-ray inclination across the physical blades. The separation of the two face intersections grows from about 1.60 to 2.50 µm at 16.7 eV. The requested energy window remains 3.2 eV with a calibrated opening of about 15.99 µm. Finite thickness reduces the effective acceptance. No software gate removes out-of-band hits.

| Blade focus | Hits | Kinetic-energy purity | Kinetic transmission | Actual Si loss purity | Actual Si loss transmission |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 7,021 | 100% | 93.39% | 98.020% | 90.27% |
| New | 6,690 | 100% | 88.99% | 98.625% | 86.54% |

Neither finite exposure recorded a kinetic outlier. This does not imply zero leakage at arbitrary dose. The independent specimen-loss check counts 92 out-of-band hits, down from 139. Incident energy spread explains why the two definitions differ. The new setting rejects more edge trajectories and gives up 331 detected electrons. The current-weighted specimen purity changes from 97.375% to 97.934%. [Recount including weights](verification.json) · [Every channel](spectrum.csv)

![Selected Si energy band](band-spectrum.png)

## Separate two-line calibration

This experiment tests the spectrometer with the real simulated entrance phase space. We draw 240,000 distinct zero-loss IDs without replacement. Half receive an additional known kinetic-energy loss at the selector entrance. Both groups then pass through the entire selector and detector response. The imposed test pair is absent from the Si survey. The test requires two measured maxima at least three detector channels apart with the intervening minimum at most 20% of the weaker maximum.

![Measured two-line controls before response correction](doublet.png)

| Input spacing | Valley / weaker maximum at high dispersion | Native verdict |
| ---: | ---: | --- |
| 0.50 eV | 28.09% | Fail |
| 0.55 eV | 26.15% | Fail |
| 0.60 eV | 21.52% | Fail |
| 0.65 eV | 16.44% | Pass |
| 0.75 eV | 16.31% | Pass |

The 0.50 eV baseline was 33.73% at 1,600 µm/eV. At high dispersion, two further randomized assignments gave 29.02% and 29.05%. They share the same entrance population. A 12,000-ID subset gave 18.75% and would give an optimistic verdict on its own. Local minima on a noisy strip are sensitive to sample size. [Native comparison](doublet.json) · [Native counts](doublet.csv) · [Spacing checks](scan.json) · [Channel arrays](scan.npz)

**Response correction** uses 40,000 additional unshifted IDs disjoint from the test set. A regularized [Richardson–Lucy estimate](https://www.sciencedirect.com/science/article/pii/S0304399103001037) uses the measured reference only, with 10 meV bins, ±1 eV kernel support and one-bin Gaussian regularization per iteration. No spacing or peak count enters the inversion. At 16 iterations the two maxima are 0.500 eV apart and the valley ratio is 5.85%. Eight and 24 iterations give 18.32% and 2.76%. The unshifted single-line control retains a small satellite at 1.62% of the dominant peak after 16 iterations. Recovered peak heights are biased. This diagnostic cannot establish 0.50 eV native resolution or quantitative intensities. [Binned signals and estimates](response.csv)

![Separate response estimate and unshifted control](response.png)

## Reproduce from the checkout

Use the project Python environment with the repository root and `src` on the import path. Choose a fresh output directory. The first exposure solves the locked magnet and starts the 400,000-launch trace. Subsequent commands share those inputs. All detector archives above can also be verified without retracing by pointing the audit at the corresponding folders.

```powershell
$env:PYTHONPATH = "src;."
$env:TEMSIM_CPU_THREADS = "6"
$env:NUMBA_NUM_THREADS = "6"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$run = "tmp/eels-400k-reproduction"
python -m tools.nanoprobe_total_field.eels_joint "$run/high" --emitted 400000 --dispersion 4800
$field = "$run/high-volume.npz"
$shared = @("--column", "$run/high-column", "--field", $field)
python -m tools.nanoprobe_total_field.eels_joint "$run/narrow" @shared --dispersion 1600
python -m tools.nanoprobe_total_field.eels_joint "$run/survey" @shared --dispersion 480
python -m tools.nanoprobe_total_field.eels_joint "$run/band" @shared --dispersion 480 --centre-ev 16.7 --slit-ev 3.2
python -m tools.nanoprobe_total_field.eels_joint "$run/standard" @shared --dispersion 480 --centre-ev 16.7 --slit-ev 3.2 --standard-focus
python -m tools.nanoprobe_total_field.eels_audit "$run/survey" "$run/band" "$run/check" --controls "$run/narrow" "$run/high" "$run/standard"
python -m tools.nanoprobe_total_field.eels_doublet "$run/narrow" "$run/high" $field "$run/pair" --n 240000 --spacing-ev 0.50 --response-count 40000
python docs/eels/half/scan.py "$run/high" $field "$run/scan"
```
