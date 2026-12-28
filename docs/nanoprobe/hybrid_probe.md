# Nanoprobe Normal optical design and validation

For a working point using only the original magnetic optics with the full source bandwidth, see the [100 µm C2 Normal correction](normal_geometry.md). The augmented experiment below uses a different optical configuration.

**The augmented design passes the geometric Si [110] screen on both independent populations.** It requires two ideal elements beyond the installed 300 kV Hard-Edge FEM column. The installed currents, saved trajectories, thin-lens model and ideal-coil settings are unchanged. The calculated wave probe has a median half-height width of 35.7–35.8 pm and a 95% angular power radius of 28.95–28.99 mrad. The aperture edge remains an estimate.

Open **Ray Diagram → Hard-Edge Lens FEM → Nanoprobe Normal → Diffraction probe…** for the saved design. The ordinary ray view and its Retrace button continue to use the selected instrument. Use the command below to evaluate the design with a new population.

![Probe intensity, angular spectrum and Si doublet](Si-110-probe.png)

## Optical plan and executed checks

1. Verify the field solution, winding basis, stops, interpolation and paired emitter. Trace 100,000 angular samples with absolute currents. Keep the physical upper specimen surface fixed at 1599.1999975 mm from the tip and check gun and column crossovers separately.
2. Search the existing lens currents, check the two hexapole conjugacies, and decompose the residual into aperture-dependent and chromatic terms. Retain a conjugate baseline. Compare against a control that relaxes conjugacy.
3. Fit a single static, conservative phase gradient at the exit of the C2 aperture on a separate training set. Test the plate and an upstream energy selector alone and together. Freeze all controls before re-emitting validation populations.
4. Use the angular spectrum at the specimen to fit a scalar wavefront for each energy group. Propagate complex amplitudes within each group and sum translated intensities across the residual source and energy distribution. Check current conservation, grid size, energy bins and phase order.
5. Compare with an independent abTEM probe and a Si [110] line scan. Keep geometric screening, wave metrics, and image contrast separate.

## What the installed optics can do

At 300 kV, the same 100,000 weighted launches (initial seed 421) yield the following specimen results. The single integrated gun history has a median of one crossing. Each column meets the Normal crossover counts. The archived desktop trace instead uses the original unrefined azimuths, with only 38 landings and 4.07 effective rays. It is unsuitable for comparing sub-nanometre differences.

| Excitation | Current (pA) | RMS radius (nm) | D95 (nm) | α95 (mrad) |
|---|---:|---:|---:|---:|
| Installed | 138.83 | 16.87634 | 63.92780 | 28.725 |
| Load relay trial | 138.83 | 0.17552 | 0.68337 | 28.755 |
| [Separate relay baseline](data/relay_screen_trial.json) | 138.83 | 0.16766 | 0.66029 | 28.677 |

Even at their individual tangent minima, the last row gives 0.16763 nm RMS and 0.65259 nm D95 at different offsets (+0.152 and −0.426 nm). A refocus cannot close the gap. An additional [15-control search](data/current_search.json) under the conjugacy constraint gave 0.14335 nm RMS, 0.55164 nm D95 and 27.117 mrad on 16,384 held-out launches. Relaxing conjugacy also failed the spot criteria and moved the image planes beyond tolerance. These searches provide no proof of a global optimum.

The fifth-order radial and sixfold terms and energy-dependent focus dominate the residual. On 16,384 launches with seed 1331, a displacement fit through order four left 0.12958 nm RMS. Including fifth order left 0.08890 nm. Adding energy times angle left 0.00550 nm. These numbers describe a regression. No fitted landing error is subtracted from any validation particle.

## Frozen design

The [machine-readable design](../../configs/operating_modes/hard_edge_fem/nanoprobe/plate-design.json) contains the complete signed current map, aperture and gun settings, all 27 phase coefficients in radians, the relay trial, launch provenance and field hashes. It depends on the [original field profile](../../configs/operating_modes/hard_edge_fem/nanoprobe/working-point.json). The comparison uses linear superposition on its verified 3D winding solution, with the same uniform accelerator, 100 nm tip, 5° cone half angle and zero scan. No new pole or electrode field was solved.

| Setting | Value |
|---|---|
| Gun lens relative to tip, gun exit | 0.700 kV, 450 mm |
| C1, C2, C3 aperture diameters | 1,000, 100, 4,000 µm |
| C1, C2, C3 winding currents | −10, 0, −4.26872720936 A |
| Adapter, TL22, TL21, TL12 | −40.346205096, −149.564212805, 155.748019881, −87.346540675 A |
| Mini, both series objective packs | 137.340166613 A, −11.713839804 A each |
| HP1, HP2 | 6.985935091, 7.608332585 A |
| HPol x, y | −62.602288086, 25.392684918 A |
| HPC x, y | −42.291976245, −48.809735095 A |
| QPol x, y | 0.0196936484, 0.0005008401 A |
| Ideal energy selector at gun exit | Absolute kinetic energy 300000.30–300000.50 eV inclusive, unit transmission in band |
| Ideal C2 phase plate | z = 765.1 mm, radius R = 50 µm, phase spread about 25.04 rad across the clear disk |

Use the JSON precision for computation. The selector rejects current without rescaling or changing the transmitted phase space. Its finite dispersion, optical relay, drift and efficiency are unmodelled. The plate assumes continuous phase, perfect centring and unit transmission. It omits supports, charging, scattering and engineering constraints. See [Ribet et al.](https://doi.org/10.1093/micmic/ozad111) for physical electrostatic correctors and the trade-off between support masks and probe tails.

The [calibration](../../src/temsim/fem/pupil_corrector.py) traces 16,384 launches with seed 531, of which 2,146 reach the plate in band. For each ray the full column supplies the two displacement responses to direction-cosine perturbations of ±10⁻⁸. Solve a current-weighted linear least-squares problem for one scalar phase

\[
\Phi(x,y)=\sum_{n=1}^6\sum_{i=0}^{n} b_{ni}(x/R)^i(y/R)^{n-i}.
\]

The coefficient ordering is increasing n then increasing i. At the foil exit, add \(\lambda\nabla_\perp\Phi/(2\pi)\) to the transverse direction cosines. Restore the positive longitudinal component at the same energy and integrate all subsequent Lorentz steps including apertures. The plate receives only the local position and energy. Each ray keeps its source ID and current. Repeating the entrance trace without a plate provides a control for splitting the integration grid.

## Independent measurements and controls

The [validation record](data/plate_validation.json) includes per-plane counts, gun histories, signed offsets, the geometric criteria and the individual mode fits. Distinct scrambled nets reuse the same empirical energy and radius distribution. They test angular integration only.

| Seed and elements | Arrivals | Current (pA) | RMS radius (nm) | D95 (nm) | α95 (mrad) | Geometric screen |
|---|---:|---:|---:|---:|---:|---|
| 711, bare relay | 34,470 | 136.63 | 0.16735 | 0.65049 | 28.718 | Fail |
| 711, selector only | 12,984 | 46.36 | 0.14137 | 0.56082 | 28.666 | Fail |
| 711, plate only | 34,470 | 136.63 | 0.11117 | 0.46620 | 28.721 | Fail |
| 711, both | 12,984 | 46.36 | 0.01791 | 0.06869 | 28.667 | Pass |
| 811, both | 13,052 | 46.86 | 0.01809 | 0.06860 | 28.612 | Pass |
| Required at one plane | | | ≤0.068 | ≤0.136 | 27–33 | |

The selector retains 33.93% of the bare relay's specimen current on the matched comparison. The plate leaves the arrival count unchanged. Both validations have one gun crossover and pass the eight column intervals. The relay gives HP2→HP1 displacement −0.12615 mm and magnification 0.999914. The HP1 image lies +0.35101 mm from the radial coma-free plane at 20 mrad. The +65.945 mm offset of the doublet image from virtual DP12 remains unresolved for scan-pivot calibration.

## Diffraction and contrast

The [wave model](fem_diffraction.md) uses the measured Bz of −2.49543 T with a local symmetric gauge. The 1024² grid has 4 pm pitch. Three energy groups produce separate coherent pupils. The coherent mode in [probe.npz](../../configs/operating_modes/hard_edge_fem/nanoprobe/probe.npz) represents the largest-current group. Only the intensity and far-field arrays represent the full mixture.

| Seed | FWHM (pm) | D50 (pm) | D80 (pm) | D95 (pm) | Angular α95 (mrad) | Occupied spectral edge (mrad) |
|---|---:|---:|---:|---:|---:|---:|
| 711 | 35.79 | 41.09 | 90.49 | 268.62 | 28.945 | 29.764 |
| 811 | 35.68 | 41.27 | 92.70 | 275.58 | 28.994 | 29.772 |

FWHM describes the central peak. The wave D95 includes diffraction tails. Even an ideal uniform circular 30 mrad aperture at 300 kV gives a 257 pm D95. The earlier 136 pm geometric threshold does not define a wave-resolution limit. The occupied spectral edge estimates the outer angular extent under the inferred circular support. α95 encloses 95% of angular power relative to the mean direction. A calibrated physical cutoff is unavailable, and the snapshot retains its warning.

The [sensitivity series](data/plate_sensitivity.json) changes the pitch, field of view, polynomial order, smoothing and number of energy groups. On seed 711, increasing from three to five groups changes FWHM from 35.79 to 35.09 pm. A single group gives 40.96 pm. At 4 pm pitch, increasing the grid from 1024 to 1536 changes the width by 0.12 pm. Only about 93 effective source pairs support each validation, so source-law uncertainty remains.

The [abTEM check](abtem_probe_check.md) reproduces the representative complex pupil and finds two local maxima separated by 0.13609 nm on a static, 0.770 nm thin Si [110] specimen. The independent full-intensity line is a projected point-scatterer approximation. A physical qualification would require calibrated illumination, independent field and source refinements, a realizable corrector, a scan-pivot fit, multi-mode multislice over thickness, phonon averaging and detector dose/noise. The current result is a design prediction.

## Reproduction

Run from the repository root with a fresh directory. No wave is propagated from the emitting tip. After one particle pass, wave-only variations reuse the saved specimen states. The optional cache stores gun exits and verifies its physics identity before reuse.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '12'
$py = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$design = 'configs/operating_modes/hard_edge_fem/nanoprobe/plate-design.json'
$relay = 'docs/nanoprobe/data/relay_screen_trial.json'
$out = (New-Item -ItemType Directory -Path ('tmp/plate-' + [guid]::NewGuid())).FullName
& $py "$tools/hybrid_probe.py" "$out/train" --calibrate $relay --seed 531
foreach ($seed in 711,811) {
    & $py "$tools/hybrid_probe.py" "$out/run$seed" --design $design --seed $seed --gun-cache "$out/gun-$seed.npz"
}
foreach ($variant in 'neither','slit','plate') {
    & $py "$tools/hybrid_probe.py" "$out/$variant" --design $design --seed 711 --gun-cache "$out/gun-711.npz" --variant $variant --particles-only
}
& $py "$tools/conjugacy.py" "$out/planes.json" --relay $relay --coma-angles 28.68 30
& $py "$tools/hybrid_sensitivity.py" "$out/run711/landings.npz" "$out/grids.json"
& $py "$tools/abtem_probe_check.py" "$out/abtem.json" --probe "$out/run711/probe.npz" --si110
```

The [bundled landings](../../configs/operating_modes/hard_edge_fem/nanoprobe/plate-landings.npz) can replace the landings argument for the sensitivity command. Energies are in eV, positions in metres, slopes are dimensionless and absolute current is in µA. The arrays use one row per surviving ray. Do not mix fields from different optical methods.
