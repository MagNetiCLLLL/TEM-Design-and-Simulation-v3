# Vacuum EELS resolution with a matched object-plane beam

The simulated spectrometer and detector resolve a **6.785 meV FWHM** monoenergetic line when driven by the actual projector exit positions and directions. Starting the monoenergetic calibration at the empty object plane includes the projector and gives **7.258 meV FWHM**. Restoring the source energy spread produces a **176.660 meV** local FWHM and a **309.344 meV** total half-height span. These are native readouts with pixel integration, point spread and electronic noise.

![Native electron counts and detector signals](comparison.png)

[Mono GUI ray diagram](mono-expanded.png) · [Linear](mono-linear.png) · [Mono spectrum](mono-spectrum.png) · [Source-spread GUI ray diagram](spread-expanded.png) · [Linear](spread-linear.png) · [Source-spread spectrum](spread-spectrum.png)

## What reached the strip

One fresh run launched 1,048,576 trajectories from the tip. Of those, 919,148 exited the gun and 803,654 passed C2 and reached the empty object plane at 1,599.20 mm. Its current was 775.0934 pA, its convergence semiangle α95 was 29.4787 mrad and there were four illumination crossovers. The Normal B geometry and excitation settings were unchanged. The optional upstream geometric Si resolution screen still fails at D95 = 0.64286 nm and RMS radius = 0.15202 nm. That check does not scatter the rays. There is no spatial Si resolution claim.

The projector delivered all 803,654 arrivals to the selector input at 3,625.90 mm in both integrations. The detector lies at 4,417.96 mm along the reference path. The diagrams show 64 matched detector paths. All active hits contributed to the spectra.

| Energy assignment | Active hits | Current (pA) | Local FWHM (meV) | Outer span (meV) | Peak coordinate (meV) |
|---|---:|---:|---:|---:|---:|
| Mono at selector input | 803,654 | 775.0934 | 6.785 | 5.275 | −0.629 |
| Mono at empty object plane | 803,654 | 775.0934 | 7.258 | 6.330 | −0.629 |
| Actual spread | 799,644 | 769.8347 | 176.660 | 309.344 | +325.890 |

Only the spread arm lost electrons downstream of the object plane. The guard stopped 1,058 and 2,952 missed the active strip. The selector collected 99.501% by count and 99.322% by current. The three acquisitions share trajectories and must not be added to count launches.

## Source spread and asymmetry

The local FWHM grew by 24.34× and the outer span by 48.87× relative to the object-plane calibration. In the spread exposure the readout has ten disjoint regions above half height. The tallest unbroadened histogram spike alone is just 1.807 meV wide, far smaller than the 307.249 meV span of that raw histogram. The empirical tip population contributes repeated energy values. Its incident beam samples 1,416 distinct source parents. The fine spikes are sensitive to this discretization. The actual measurement includes all hits without fitting away those spikes.

| Distribution | Median to Q10 (meV) | Median to Q90 (meV) | Imbalance |
|---|---:|---:|---:|
| Incident at empty plane, actual spread | 536.294 | 200.535 | −0.456 |
| Initial energies of accepted IDs only | 525.199 | 200.109 | −0.448 |
| Actual spread after PSF | 527.235 | 198.838 | −0.452 |
| Object-plane mono after PSF | 5.821 | 5.716 | −0.009 |
| Selector-input mono after PSF | 5.907 | 5.788 | −0.010 |

The asymmetry already exists at the object plane. The high kinetic energy tail is slightly shortened by detector acceptance. The 21,510 electrons landing within 5 meV of the measured maximum on either side had a median reference-minus-kinetic energy of +326.073 meV before the projector. The +325.890 meV peak coordinate therefore reflects the gun distribution relative to the chosen reference. No energy was lost to a specimen.

The incident energy standard deviation was 320.721 meV. Selecting the actual detected IDs gives 307.200 meV at the object plane and 307.229 meV on their raw calibrated channels. The channel error standard deviation was 4.301 meV. The [analysis](../../../tools/nanoprobe_total_field/eels_line_response.py) checks the full variance identity with the measured covariance on these same IDs. It does not subtract non-Gaussian FWHMs in quadrature.

The matched current schedule produced 13,279.994 µm/eV, about 1.054 meV per channel. With mono input at the object plane, the raw position histogram has 4.985 meV FWHM. The PSF raises it to 7.25814 meV and signed read noise gives 7.25811 meV. At this dose the noise has little effect on the width. A separate point impact at the calibrated zero gives 2.968 meV after PSF and pixel integration alone. The two mono conditions have different input correlations at the selector. Their width difference is not an independent projector FWHM.

## Evidence and reproducibility

[All 2,048 channels](channels.csv) · [Measurements and variance check](comparison.json) · [Selector control impacts](entrance.npz) · [Windows GUI replay](gui-replay.json)

The illumination, projector and EELS mesh identities and interpolation rules were checked. The fresh joint magnetic solve used 400,929 nodes, 714,880 macro-prisms and 4,096 subdivisions per span with a relative residual of 3.0 × 10⁻¹⁴. A Windows Qt repeat of the mono spectrometer exposure from the same fresh column and field matched the backend's 42 arrays and metadata. The paired runs and selector-control impacts are bundled for independent recounting.

## How to run the comparison

In **Hard-Edge Lens FEM → EELS · Column…**, choose **Vacuum · mono at object plane** and **13280 µm/eV · retuned zero loss**. Set 1,048,576 launches with source seed 39017. For the second exposure, choose **Vacuum · no specimen**. Use the same seed and count. Each new GUI run with **Run from gun** generates its own illumination trace. The paired command below computes the identical upstream rays once.

For immediate inspection, select **Open run…** and open [mono](runs/mono) or [spread](runs/spread). Keep [chunks](runs/chunks) alongside the two directories. The GUI verifies electron files and reconstructs the detector readout. **Full detector** shows the entire active strip. The default mono view uses meV on a narrower axis.

Run in PowerShell from the project root with the project Python environment. Choose a new output directory.

```powershell
$env:PYTHONPATH = 'src;.'
$python = '.venv/Scripts/python.exe'
$work = 'tmp/new-mono-comparison'
& $python -m tools.nanoprobe_total_field.eels_mono $work --emitted 1048576 --source-seed 39017
& $python -m tools.nanoprobe_total_field.eels_line_response $work "$work/entrance.npz" "$work/stats" --field "$work/field.npz"
& $python docs/eels/mono/figures.py $work "$work/stats" "$work/gui"
```

To recount the committed impacts and replay the signed sensor response without solving again, use a new verification directory. The third control reuses its recorded impact coordinates, validated against the specific spread exposure. Supplying `--field` instead traces that control afresh and writes a new NPZ.

```powershell
$docs = 'docs/eels/mono'
& $python -m tools.nanoprobe_total_field.eels_line_response "$docs/runs" "$docs/entrance.npz" 'tmp/new-mono-recount'
```

## Calibration and scope

1. A fresh Normal B run traces the gun and the complete illumination column with the installed source distribution and a 100 µm C2 aperture. The paired exposures share launch IDs, absolute current weights, object coordinates and directions. The two energy vectors are retained in the mono packet. The zero-loss calibration sets all kinetic energies to 300,000.5510803412 eV at the empty object plane. No electron is removed to narrow the line. This is a numerical intervention at the object plane. It cannot describe a monochromator's transmission or a fresh monochromatic launch at the tip.
2. Each arm independently integrates the full post-objective projector, its physical stops, the 200× relay and the 3D spectrometer. The same 31 winding currents, 22 µm guard, detector and energy calibration apply. The third control keeps every entrance coordinate and slope of the spread arm and assigns the reference energy at the selector input. That control isolates the downstream response for the delivered distribution. Its input handoff includes the spectrometer's upstream leakage model.
3. The two full-column spectra count each active hit once, then integrate the two-Gaussian PSF over 2,048 finite pixels of 14 µm pitch and 0.8 mm active height. The continuous PSF width is 2.5193 pixels. The electronic noise is 0.437 electron RMS per channel. The same signed noise vector is used in all three measurements. No second Poisson draw, smoothing, spectral inversion, dose renormalization or energy selection in software is applied.
4. Local FWHM uses the nearest linearly interpolated crossings of half the peak maximum. The outer span uses the centres of the first and last measured channels at or above half height and includes gaps. Even a smooth single peak can have a smaller outer span than interpolated FWHM because the outer span excludes both crossing fractions.
5. For line asymmetry, compute the energy quantiles of the nonnegative PSF signal before read noise, interpolating within channels. This avoids turning zero-mean signed noise into positive background. The left and right widths are Q50 − Q10 and Q90 − Q50. The reported imbalance is (right − left) / (right + left). The horizontal coordinate is reference minus kinetic energy. A high-kinetic-energy tail appears on the left and has negative imbalance. [The measurement file](comparison.json) also gives the shape of the raw hits and the current-weighted histogram.
6. Trajectories use angular quadrature and discrete source parents. Counts are unweighted simulated detector hits. Currents retain the trajectory weights. These results apply to this modeled beam, detector and fixed discretization. They do not demonstrate mesh convergence or hardware performance. There is no specimen, inelastic scattering or doublet in this experiment.
