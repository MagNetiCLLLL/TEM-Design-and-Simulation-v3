# Vacuum EELS beam path

The vacuum survey recorded **all 76,672 electrons** delivered by the projector. At high dispersion, opening the 22 µm guard fully recovered **zero** additional detector hits. The finite detector width limits acceptance for the high-energy tail of this source.

[Full GUI path](high-expanded.png) · [Linear scale](high-linear.png) · [Including stops](high-stops.png) · [High-dispersion spectrum](high-spectrum.png) · [Survey path](survey-expanded.png) · [Survey spectrum](survey-spectrum.png) · [Channel CSV](spectrum.csv) · [Recount](verification.json)

## Direct-beam test

The fixed Normal B source emitted 100,000 electrons. Of these, 87,648 left the gun and 76,672 passed C2. All 76,672 crossed the empty object plane at 1,599.20 mm and passed the 200× projector to the EELS entrance at 3,625.90 mm. The EELS detector is at 4,417.96 mm along the optical path. All three measurements used this same population, with an incident current of 775.855 pA. The four illumination crossovers and α95 of 29.524 mrad were retained. The Normal geometric screen in the upstream diagnostic log checks geometric probe size only. It adds no specimen or scattering.

The empty plane preserved every ray's coordinates, directions, kinetic energy, ID and current weight. No Si elastic orders or inelastic losses were sampled. The installed illumination, projector and EELS mesh identities were checked. The joint magnetic solve used 400,929 nodes and 714,880 elements. The relative residual was 3 × 10⁻¹⁴. This comparison does not establish mesh convergence.

| Dispersion (µm/eV) | Gap (µm) | Slit stops | Transfer bore stops | Outside active strip | Active hits | Current (pA) |
|---:|---:|---:|---:|---:|---:|---:|
| 480 | 400 | 0 | 0 | 0 | 76,672 | 775.855 |
| 13,280 | 22 | 96 | 0 | 283 | 76,293 | 771.174 |
| 13,280 | 12,500 | 0 | 1 | 378 | 76,293 | 771.174 |

The high-dispersion setting collected 99.506% of the electrons and 99.397% of the current entering the spectrometer. Currents use angular-quadrature weights. Raw spectra count each accepted electron once. With the blades fully open, 95 of the 96 previously blocked electrons missed the left edge of the strip at −14.336 mm. One hit the transfer bore. All 378 strip misses were on the same side. The detected IDs, pixels and noisy readout were identical across both high-dispersion measurements.

## Zero-loss reference

The high-dispersion spectrum uses the projector reference kinetic energy of 300,000.55108 eV minus the calibrated detector energy. Its maximum is at +0.32589 eV. The 2,030 electrons within ±5 meV of this peak already had a median incident energy offset of +0.32607 eV on this scale. Every specimen loss is exactly zero. The source energy distribution and choice of origin explain the offset.

The noisy high-dispersion measurement gave a 309.344 meV outer half-height span and a 176.556 meV local interpolated FWHM. It includes the finite source spread, a 2.5193-pixel point spread and signed read noise of 0.437 electron RMS per channel. An independent comparison of each active hit's calibrated channel with its incident energy gave a median absolute error of 1.429 meV before signal spreading. This error describes individual impacts. The measured peak width includes the source. Neither number alone measures the response to a monoenergetic pencil.

The GUI plots 64 matched detector histories with optional stopped rays. The spectrum uses all detector arrivals. A native Qt run from the same fresh column and field reproduced all 41 high-dispersion arrays and the result metadata.

## Run a new vacuum measurement

In **Hard-Edge Lens FEM → EELS · Column…**, select **Vacuum · no specimen** and **13280 µm/eV · retuned zero loss**. Select **100,000** launches and set the source seed to **39017**. Choose **Run from gun**. The default specimen for ordinary Si work remains Si [110]. A reused column supplies its own object-plane setting. Clear reuse before switching the specimen.

The following PowerShell commands use the project interpreter in a fresh folder. The guard comparison uses the same beam, magnet currents and 3D field in both exposures. Only the blade opening changes. The lower-dispersion survey uses its own matched currents.

```powershell
$env:PYTHONPATH = 'src;.'
$python = '.venv/Scripts/python.exe'
$root = 'tmp/new-vacuum-test'
New-Item -ItemType Directory -Path $root -ErrorAction Stop
& $python -m temsim.fem.eels_volume "$root/field.npz"
& $python -m tools.nanoprobe_total_field.eels_column "$root/column" --emitted 100000 --source-seed 39017 --vacuum
$common = @('--column', "$root/column", '--field', "$root/field.npz", '--stable-focus')
& $python -m tools.nanoprobe_total_field.eels_joint "$root/high" @common --dispersion 13280
& $python -m tools.nanoprobe_total_field.eels_joint "$root/open" @common --dispersion 13280 --full-gap
& $python -m tools.nanoprobe_total_field.eels_joint "$root/survey" @common --dispersion 480
& $python docs/eels/vacuum/verify.py $root
```

Each of the three output directories can be opened with **Open run…**. The [verification script](verify.py) matches object-plane coordinates, directions, energies, IDs and current weights to the fresh incoming beam. It checks the locked meshes and the 3D field identity, recounts the active strip from impact positions, replays the detector response and compares the high-dispersion channel of every shared hit. It writes `verification.json` and `spectrum.csv` into the run folder.
