# Optical checks by illumination and projection

The illumination trace measures the beam delivered to the object plane. The selected projection determines what to measure next. Legacy geometric screens are read only to check old files. Their Si spacing and exact launch count have no role in qualifying a new exposure.

| FEM mode | Measurement | Current result |
| --- | --- | --- |
| Nanoprobe diffraction | Registered Si [110] scan, actual HAADF front-face counts | Two distinct local maxima with a 23.54% central dip |
| Nanoprobe imaging | Vacuum, same ray IDs at the object and fluorescent screen | 80,582 of 80,582 arrived. The geometric mapping error was 86.45 pm RMS |
| Microprobe diffraction | Spot separation and counts, with the incident cone reported separately | All 3 references detected, measured maximum 0.57105 mrad |
| Microprobe imaging | Specimen-free weak-phase response at the selected magnification and sensor pitch | At 100,000× the installed camera cannot sample 0.20 nm periods |

The [machine-readable results](measurements.json) include both incident landing digests. The simulated exposures use the delivered current, dwell time or exposure time, and Poisson counting. A launch of 100,000 weighted source rays is independent of the number of electrons counted during an exposure. Both B beams use a 100 µm C2 opening. The FEM meshes and shipped excitation defaults are unchanged.

## Nanoprobe

Use **Apply mode → Cold FEG (MG) · B · Dual-gap** with seed 82671 and 100,000 launches to reproduce these checks. The matched regulated source is an option alongside the original B preset. Both the screen and scan use the same verified object-plane population, 1.80383 nA with α95 of 30.3434 mrad.

**Diffraction.** Open **Si [110] HAADF**. The [recorded scan](haadf.png) uses 17 × 17 positions, 1 ms per dwell, 50 mm camera length, three energy groups, elastic multislice and an ideal annular detector. The source translations required a 1152 × 1152 wave grid at 4 pm pitch. The vacuum peak sets the scan origin before scattering. All 289 dwell totals were recounted from the exit channels. The central row has 12,277 and 12,899 hits at the two registered sites and 9,387 at their midpoint. The dip is relative to the weaker peak. Both sites must be local maxima above the midpoint and pass two one-sided conditional binomial comparisons with a 5% family-wise bound. This result describes one simulated dose. The physical pupil edge is inferred, and phonons and electronic readout noise are omitted.

**Imaging.** Select **Imaging · fluorescent screen**. Use **Apply mode → Probe corrector and C3** for signed winding adjustments. The [full GUI ray diagram](flu-screen.png) uses the calibrated 50,000× screen branch with four intermediate real images. It plots 64 matching through-rays. Statistics use every hit. The screen D50/D95 are 12.104/58.374 µm. Inverting the measured signed two-dimensional magnification gives 0.2421/1.1675 nm, compared with 0.2492/0.9816 nm at the object. This geometric comparison excludes scintillator blur. The residual includes energy and finite-angle effects.

Tune the upstream probe corrector against the actual object-plane beam. Calibrate the downstream relay independently. The [separate 4,096-launch check](screen_probe.json) found an 84.79 pm RMS mapping error with energy spread and 6.11 pm when retracing the same arrivals at the design energy. A virtual cubic perturbation optimized against the screen increased the object-plane RMS radius from 0.2274 to 0.2401 nm compared with the object-plane optimum. This sensitivity test did not change any winding. It does not attribute the entire residual to spherical aberration. See [JEOL's description of probe and image Cs correction](https://www.jeol.com/words/emterms/20121023.021059.php).

## Microprobe

Use the parallel B Microprobe with seed 1249 and 100,000 launches. It delivered 87,500 rays and 1.86574 nA. The 1.374 µm D95 describes illuminated area. Neither TEM mode requires a comparison with the Si dumbbell separation.

**Diffraction.** The largest measured positive-current angle relative to the current-weighted mean slope was 0.57105 mrad, with 112 rays carrying 0.7024% of the current at or above 0.5 mrad. The 95% and 99% angles were 0.41732 and 0.48580 mrad. The 0.5 mrad value is a reference for describing the measured distribution. The spot verdict depends only on the recorded counts and separation. No incident rays are removed at that reference angle. Thin and coil optics also report α95 separately from the sampled maximum.

The [historical diffraction exposure](strict.png) uses a Si [110] test crystal for spot positions only. Its older screenshot and measurement file retain the former angular verdict for provenance. The 50 mm camera recorded 1,920,983 simulated hits in 10 s. The three tracked disks contained 82,648, 63,733 and 21,564 hits. Their centroids were within 0.102 pixel of prediction. The test compares each disk with the surrounding annulus at a 1% family-wise false-alarm bound. The exposure uses the central FEM current density and the coherent parallel-wave model. It does not model the full angular distribution of the wide illuminated field. A vacuum direct spot cannot establish Bragg visibility.

**Imaging.** After camera calibration, open **HRTEM transfer**. [The installed camera](hrtem.png) and [a hypothetical fine-pixel control](tem-transfer.png) were evaluated at 100,000×, 30 µm objective aperture and zero underfocus. For each sensor, 2,940 pupil rays sampled 49 frequencies, 12 azimuths and five current-weighted energy groups. The model integrates radial object-referred ray errors, combines opposite pupil arms and averages the complex response over energies before pixel integration. The installed 28 µm pixels sample 0.28 nm per pixel. The Nyquist period is 0.56 nm, and the peak mean response in this band is 0.0894. At unchanged excitation, simulated 2.5 µm pixels give a mean response of 0.7645 at 4.981 nm⁻¹. This is a transfer estimate. It omits source angular coherence, detector blur and readout noise. No specimen or Si image is needed.

## Reproduction

Use the project Python environment with the repository and `src` on the import path. Choose new output directories. The recorded HAADF run used CuPy 13.6 and CUDA FP64, checked against abTEM CPU FP64. Use `--multislice cpu-fp64` for a CPU run. Small numerical differences can affect individual Poisson draws.

```powershell
$env:PYTHONPATH = 'src;.'
$r = 'tmp/mode-check'
$n = "$r/nano/nano_probe"
$m = "$r/micro/micro_probe"
python -m tools.nanoprobe_total_field.illumination "$r/nano" --mode nano_probe --split-return --mg-feg --count 100000 --seed 82671
python -m tools.nanoprobe_total_field.projector_trace "$r/flu" --incident $n --mode imaging --detector flu_screen --target 50000
python -m tools.nanoprobe_total_field.si110_image "$r/haadf" --illumination $n --samples 17 --pixels 1152 --bins 3 --register-peak --multislice cuda-fp64
python -m tools.nanoprobe_total_field.illumination "$r/micro" --mode micro_probe --tem-b --count 100000 --seed 1249
python -m tools.nanoprobe_total_field.tem_camera "$r/strict" --illumination $m --mode diffraction --target 50
python -m tools.nanoprobe_total_field.tem_hrtem $m "$r/verified-hrtem.json" --fine-control
python -m tools.nanoprobe_total_field.screen_probe_check "$r/bias"
python docs/validation_modes/figures.py $r $n
```

The last command audits the raw data and regenerates the summary and transfer comparison. The Qt screenshots come from the FEM page and its dialogs. The independent bias check writes `probe.json` in its output directory.
