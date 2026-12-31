# Observing the Nanoprobe diffraction screen

The screenshots and numerical comparison below document the earlier round diffraction relay. For the current fixed-corrector pair and the 2D angular map, see [independent controls](../independent_controls/README.md).

1. Open **Ray Diagram → Column Rays**. Select **Hard-Edge Lens FEM**, **Nanoprobe Normal** and **Diffraction**, **Focus at screen** and **Readout → Flu screen**. The installed Normal B example uses 50 mm.
2. In **Sample**, choose **Amorphous carbon**. This inserts a 4 nm film. The Sample tab is the only place to edit the material, insertion state, thickness and film seed. A selection made before projector calibration finishes determines the first exposure.
3. Read **Flu screen** on the right of Column Rays, or open **Illuminating Image → Camera / screen** for the larger view. Double-click **Fluorescent Screen** in the assembly tree to open that view with the screen already selected. **Files** opens the current count archive.
4. In **Sample**, clear **Inserted** to return to vacuum. Check it again to reinsert the same volume. An unchanged illumination, projector, receiver and foil can reuse the verified exposure within that projection. Changing the beam or projector clears the association.

Column Rays and Camera / screen show the sample information recorded with the exposure. Changes to the holder on the Sample tab update both views automatically. The recorded angular distribution changes when the specimen changes. The screen only accumulates arrivals. The Ronchigram is the resulting convergent-beam diffraction pattern. **Probe aberrations** measures the incident probe upstream and is independent of observing the screen.

[Full column and screen](column.png) · [Sample holder](sample.png) · [Vacuum](vacuum.png) · [Carbon](carbon.png) · [Carbon with screen blur](psf.png)

## What is measured

The GUI run used the verified 100,000-launch Normal B population at the specimen. The GUI calibrated the projector with the specimen inserted before calibration finished. A second GUI run reused that verified projection and recorded the screenshots after moving all specimen controls to Sample. Both vacuum and carbon TIFFs matched the first run byte for byte. The current-weighted illumination provided 76,584 specimen arrivals at 770.247 pA. The geometric ray overlay and Position X-Y show the open-beam reference. They do not count the scattered wave a second time.

The installed projection measured 49.9999995 mm camera length with the fluorescent screen at Z = 3314.15 mm. The active disk radius is 40 mm. The last vacuum bore limits accessible positions to a 10 mm radius. Its diameter spans 2048 numerical landing bins, each 9.765625 µm wide. These bins describe a continuous screen.

| Specimen | 1 s incident dose | Detected | Detected current | Unresolved | Blocked or missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Vacuum TIFF](vacuum.tif) | 4,807,491,275 | 4,807,491,275 | 770.245 pA | 0 | 0 |
| [4 nm carbon TIFF](amorphous_carbon.tif) | 4,807,491,275 | 4,806,308,423 | 770.056 pA | 1,182,852 | 0 |

Counts are samples from a Poisson incident dose and a multinomial partition over measured angular intensities, physical stops, misses and unresolved bandwidth. Both observations use the same random seed for reproducibility. The launch population supplies weights, phase and directions. The billions of electrons in the modeled dose were sampled by landing address. They were not individually tracked through the gun. The receiver checks every pixel against an address and multiplicity ledger and the native TIFF. Row zero is negative Y. See the [exposure records](exposures.json).

**Contrast** adjusts each view's display range. The underlying TIFFs contain raw counts. Within a nominal 25 mrad disk, the RMS of the carbon-minus-vacuum counts divided by the mean vacuum count is 4.41%. The same measure falls to 1.22% after the **Phosphor PSF** response. Its Gaussian σ of 0.6 mm is a provisional simulator setting. Compare the two unprocessed frames before attributing particular features to probe aberrations. A vacuum pattern can already have strong structure.

## Numerical scope

- The incident pupil is reconstructed from the current traced distribution, including energy and transverse source spread. The GUI example uses five energy groups and eight source positions per group. Each mode interferes coherently. Intensities add across modes.
- The carbon example uses 15,141 static atoms in a 6.144 nm wide volume, eight slices, a 512 × 512 wave grid and 0.012 nm pitch. Elastic multislice uses independent-atom potentials. It excludes inelastic scattering. The exit flux is never renormalized. If the discretized film produces excess flux, the worker retries once with twice the wave sampling on both axes at fixed width and atomic positions. A second failure rejects the exposure. The column and EELS FEM meshes stay fixed.
- The ordinary projector solve records the angular transfer at the active excitation and receiver. The readout interpolates each on-axis diffraction direction through that map, including rotation, stops and energy dependence. This earlier comparison used an axisymmetric diffraction projector with unpowered multipoles. Folded or unsampled bands are excluded from recorded hits. The downstream step maps angular intensities and does not solve a second coherent field propagation through the projector.
- For FEM Nanoprobe imaging and diffraction, see [independent projection, sample, scan and readout controls](../independent_controls/README.md). Other optical methods retain their own specimen controls. A change to an unsupported projection invalidates the live frame. The GUI never starts a focus sweep, divides by vacuum, or substitutes another camera length.

## Run the current configuration from the repository root

Use fresh output directories. The first command traces the default Normal B beam and records the active projection. The remaining commands reproduce the two holder states separately for verification. The GUI requests only the state the operator has selected.

```powershell
$py = ".venv/Scripts/python.exe"
& $py -m tools.nanoprobe_total_field.projector_trace tmp/live --mode diffraction --detector flu_screen --target 50 --record-receiver
& $py -m tools.nanoprobe_total_field.column_receiver tmp/film --illumination tmp/live-illumination --projection tmp/live --specimen amorphous_carbon --thickness-nm 4 --seed 731
& $py -m tools.nanoprobe_total_field.column_receiver tmp/vacuum --illumination tmp/live-illumination --projection tmp/live --specimen vacuum
```
