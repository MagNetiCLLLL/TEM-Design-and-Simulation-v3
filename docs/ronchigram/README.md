# Nanoprobe aberrations and carbon Ronchigrams

In **Hard-Edge Lens FEM**, select **Nanoprobe** and **Diffraction**, **Focus at screen** and **Readout → Flu screen**. Choose **Amorphous carbon** on **Sample**. Observe the current diffraction pattern on **Flu screen** in Column Rays or **Illuminating Image → Camera / screen**. See the [live column example](../column_screen/README.md). Retract the specimen with **Inserted** to observe vacuum.

**Probe aberrations** measures the incident states before the specimen. On a supported installed B relay, **Include axial controls** adds two independent monoenergetic fits and writes a CSV. Asterisks flag sensitivity to source groups or fitted order. See the [aberration report](aberrations.md) for all 34 terms.

## Separate offline reference calculation

The results below are from the earlier command-line comparison at a fixed 300 mm camera length with a wide camera adapter. That study uses its own controls and vacuum reference. The live GUI uses the selected receiver and active projector instead.

## Reading the images

- GUI default angular source [focus series](carbon-default.png) · [raw counts](gui-default-counts.png) · [normalized view](gui-default.png)
- Regulated Cold FEG [focus series](carbon.png) · [raw counts](gui-counts.png) · [normalized view](gui.png)
- [Count audit for both sources](measurement.json) · [Independent camera check](angular-crosscheck.json)

The first two panels share one linear count window. The remaining panels use the same carbon/vacuum scale. The six bright regions on the vacuum rim are visible without a film. The current-weighted incident pupil and projector contribute to the intensity, even without specimen scattering. Inspect a matching vacuum reference before attributing a feature to an aberration. A [Ronchigram](https://www.jeol.com/words/emterms/20121023.111557.php) helps diagnose aberrations in a convergent probe. This implementation fits coefficients independently from the pre-specimen field transport. No single frame uniquely determines all coefficients.

Each set of five [native TIFFs](counts/) holds one unsigned count per 28 µm pixel. Names starting with `default-` use the GUI source. Names starting with `camera-` use the regulated Cold FEG. Row zero is negative camera Y. Each simulation also exports an NPZ containing the native frame and the occupied pixel addresses with integer multiplicities. The GUI verifies those records against the TIFF before display. **Disk contrast** changes black and white levels. **Divide by vacuum** masks a reference pixel below 25 electrons or 2% of the peak. Neither operation modifies counts. The [3D carbon coordinates](counts/carbon.npy) are in nm from the box corner. Frame order is vacuum, carbon, negative and positive C10 increments, then C12.

## Conditions and limits

- The five-frame series reuses the verified matched Murphy–Good Cold FEG incident population with 100,000 launches and 80,582 arrivals. The wave, film and exposures were computed for this study. The default GUI angular source is a different working point. A fresh 100,000-launch run checks that case separately. Both use 100 µm C2.
- The carbon foil uses 34,068 atoms in 9.216 × 9.216 × 4 nm at 2.0 g/cm³. Random 3D packing has a minimum spacing of 0.13 nm. A single seeded volume is reused for all energies, positions and offsets. Eight slices use abTEM Lobato independent-atom projected potentials at 0.009 nm sampling. The model is elastic with static nuclei, periodic transverse boundaries and no bond relaxation. [Density context](https://doi.org/10.1016/S0304-3991(01)00069-9).
- The complex incident pupil is reconstructed from the delivered current, phase-space map and canonical directions. A centroid approximation represents the residual translations within each energy group. The single-valued pupil, finite source quadrature and static specimen are approximations. Each mode propagates coherently through the film. The diffraction plane uses squared Fourier amplitudes. Different energy groups and residual source positions add incoherently.
- The 300 mm landing map interpolates fixed-excitation FEM rays in momentum and energy. The [independent check](angular-crosscheck.json) traces 9,720 rays at 299,998 and 300,002 eV, 12 azimuths, 81 radii and five offsets. The maximum discrepancy is 0.00232 pixel within 30 mrad and 0.06253 pixel within 75 mrad. The map assumes one angular path to each pixel, with no coherent interference between different projector branches. The implemented band ends at 140 mrad. Antialiasing of the carbon wave limits its represented band earlier, near 73 mrad. All unrepresented flux is reported separately.
- The ideal integrating camera collects seeded Poisson counts after energy averaging and pixel integration. No read noise, saturation, gain or detector blur is applied. A 1 s dose is inferred from the simulated specimen current. The 100,000 weighted trajectories set the entrance distribution. The much larger shot counts represent the exposure, without tracking billions of trajectories. The HAADF doublet statistic is also evaluated separately after recording and verifying the DF hits.
- Diagnostic ΔC10 and ΔC12 apply to the incident complex phase at the specimen entrance. A positive ΔC10 adds forward Fresnel phase. The C12 angle is in object X,Y axes. These are controlled wave perturbations, with no physical winding retune. Pixels and nominal angular scales use camera axes after projector rotation.

## GUI default exposure series

With a fresh 100,000-launch trace, 87,662 reached the gun exit, 76,584 passed C2 and all of those reached the physical specimen surface. The incident current was 770.247 pA at a measured ray α95 of 29.558 mrad. The vacuum and working-focus TIFFs from a separate two-frame calculation using the same seeds agreed byte for byte with the first two frames of the five-frame calculation. The 25–30 mrad annulus reaches weak vacuum pixels, so the full-ring normalized harmonic is left undefined. The 25 mrad RMS remains measurable.

| Setting | Recorded electrons | Outside wave band | RMS difference |
|---|---:|---:|---:|
| Vacuum | 4,807,491,275 | 0 | — |
| Working focus | 4,806,966,416 | 528,275 | 4.27% |
| ΔC10 −60 nm | 4,806,823,760 | 601,539 | 7.29% |
| ΔC10 +60 nm | 4,806,892,497 | 598,520 | 7.39% |
| ΔC12 +35 nm at 30° | 4,806,942,629 | 598,035 | 6.73% |

## Regulated Cold FEG exposure series

| Setting | Recorded electrons | Outside wave band | RMS difference |
|---|---:|---:|---:|
| Vacuum | 11,258,584,522 | 0 | — |
| Working focus | 11,257,172,274 | 1,417,475 | 1.82% |
| ΔC10 −60 nm | 11,257,044,737 | 1,438,820 | 4.03% |
| ΔC10 +60 nm | 11,257,147,112 | 1,437,015 | 4.06% |
| ΔC12 +35 nm at 30° | 11,257,219,008 | 1,441,095 | 3.41% |

Both series had zero blocked and zero missed counts within the represented band. For equal doses, the displayed RMS within nominal 25 mrad is the square root of the nonnegative part of `sum((I−V)^2−I−V)/sum(V^2−V)`, where I and V are the independent sample and vacuum counts. The subtraction removes the expected contribution of Poisson noise. The sixfold intensity amplitude is `2 |sum(I exp(6iφ))| / sum(I)` in the nominal 25–30 mrad annulus, also evaluated with I/V.

| Energy groups × source nodes | Working-focus RMS | Raw sixfold | Sixfold after division |
|---|---:|---:|---:|
| 7 × 12 | 1.82% | 2.54% | 0.150% |
| 14 × 16 | 2.00% | 2.36% | 0.239% |
| 28 × 16 | 2.10% | 1.94% | 0.163% |

The vacuum rim alone has 2.44% sixfold amplitude at 7 × 12. The working-focus pattern is less modulated than either defocus control. Sampling sensitivity remains, so neither an absolute C56 nor a finely optimized defocus can be inferred from these numbers.

## Reproduction

Run from the repository root with the project interpreter. Use fresh output paths. The optional camera cache holds the fixed-mesh transfer only.

```text
python -m tools.nanoprobe_total_field.illumination tmp/beam-mg --mode nano_probe --split-return --mg-feg --count 100000 --seed 82671
python -m tools.nanoprobe_total_field.ronchigram tmp/carbon --illumination tmp/beam-mg/nano_probe --camera-cache tmp/camera.npz --controls --axial-controls
python -m tools.nanoprobe_total_field.ronchigram tmp/medium --illumination tmp/beam-mg/nano_probe --camera-cache tmp/camera.npz --bins 14 --nodes 16
python -m tools.nanoprobe_total_field.ronchigram tmp/fine --illumination tmp/beam-mg/nano_probe --camera-cache tmp/camera.npz --bins 28 --nodes 16
python -m tools.nanoprobe_total_field.illumination tmp/beam-default --mode nano_probe --split-return --count 100000 --seed 1249
python -m tools.nanoprobe_total_field.ronchigram tmp/standard --illumination tmp/beam-default/nano_probe --camera-cache tmp/camera.npz --axial-controls --controls
python docs/ronchigram/check_camera.py tmp/beam-mg/nano_probe tmp/camera-check.json --camera-cache tmp/camera.npz
python docs/ronchigram/figures.py tmp/beam-mg/nano_probe tmp/carbon tmp/figures --compare tmp/medium tmp/fine --standard tmp/beam-default/nano_probe tmp/standard
python docs/ronchigram/qt_capture.py tmp/beam-default/nano_probe tmp/standard tmp/figures
python docs/ronchigram/qt_capture.py tmp/beam-mg/nano_probe tmp/carbon tmp/figures
```
