# FEM projector calibration and Si [110] counting

See the [installed lens viewer and validation](installed_projector.md) for the 400,000× imaging and 500 mm diffraction checks, two mesh pitches, symmetry diagnostics and the separate count of axial turns.

Open **Ray Diagram → Column Rays → Hard-Edge Lens FEM**. The default **Diffraction · fluorescent screen** mode calibrates DL, IL, P1 and P2 for a 50 mm camera length at the inserted screen. The screen is an 80 mm disk with its front face 2,714.15 mm from the tip. HAADF is retracted. Selecting camera diffraction, camera imaging or HAADF diffraction starts a separate solve for that receiver. After editing a target, press **Calibrate**. Hover over the measured scale to read signed currents. **Projection files** opens the numerical report and paths.

## Full Normal B ray diagram

[The FEM page](data/project_b3/Ray-Diagram.png) shows both the complete trajectory in millimetres and an enlarged view of the illumination in micrometres. Both horizontal axes give millimetres from the emitting tip. Green dashed lines in the detail plot mark measured waists. Clear **Specimen arrivals only** to inspect where additional rays were intercepted. **Illumination only** selects a diagnostic view ending at the specimen.

The gun and column traces must share the same particle IDs, interception groups and exit coordinates at 450 mm. The projector checks the specimen landing file digest, the source IDs and coordinates at the handoff, and the weighted detector census. A trace without gun history requires a fresh launch for a full diagram. The fluorescent screen terminates the trajectory at the first active surface. The camera at 2,986.65 mm requires a separate calculation with the screen retracted.

Reproduce the [screen calibration and current ledger](data/project_b3/screen-projection.json) and GUI capture with fresh output directories. The standalone projector defaults to the camera for compatibility with existing camera workflows, so specify the screen explicitly.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
& $py "$t/replay.py" tmp/normal-gui
& $py "$t/projector_trace.py" tmp/normal-screen --incident tmp/normal-gui --detector flu_screen --target 50
& $py "$t/whole_ray_diagram.py" tmp/normal-gui tmp/normal-screen tmp/Ray-Diagram.png
& $py "$t/projector_trace.py" tmp/normal-camera --incident tmp/normal-gui --mode imaging --detector camera --target 100000
& $py "$t/whole_ray_diagram.py" tmp/normal-gui tmp/normal-camera tmp/Ray-Diagram-Imaging.png --imaging
```

The main diagram follows an **open beam**. All specimen arrivals contribute to its current ledger. The plot continues the displayed subset by source ID, using the saved positions and slopes. Green trajectories hit the receiver and purple trajectories miss or intercept a stop. The reference landing file lacks an energy column, so it uses the design energy. New illumination trials retain individual energies. When the reference or geometry changes the previous projection is invalidated.

![Complete Normal B trajectory from the emitting tip to the inserted screen](data/project_b3/Ray-Diagram.png)

The [earlier comparison of 536 specimen arrivals](projector_modes.png) used separate upstream and downstream panels. The current `plot_projector.py` shows complete tip-to-camera paths in both diffraction and imaging, with one enlarged illumination panel.

## Two transfer conditions and three receiver settings

An intermediate image need not fall in every gap. In the FEM page amber markers identify the intermediate real images of the specimen. Hover over the calibration to inspect their cumulative scales and the diffraction planes. The count of green illumination waists describes the incident beam. Even downstream, a waist of the displayed envelope alone cannot establish conjugacy.

The [paired pencil measurements](data/project_b3/pencils/audit.json) check symmetric transverse object displacements along x and y and several incident momenta in the laboratory frame. The [full camera view](data/project_b3/Ray-Diagram-Imaging.png) uses the imaging currents. The [corrected projection](project_b3.md) preserves the intermediate image between IL and P1 and models the downstream OL trim plus a multipole equivalent in imaging. The [diffraction camera view](data/project_b3/Ray-Diagram-Diffraction.png) uses a separate calibration. All distances below are measured from the emitting tip.

| Mode and receiver | Intermediate specimen images in mm | Final condition |
| --- | --- | --- |
| Imaging, camera | 1711.986, 2098.932, 2200.550, 2368.922 | B ≈ 0 at 2986.65 mm |
| Diffraction, camera | 1711.986, 2125.337, 2339.867 | A ≈ 0 at 2986.65 mm |
| Diffraction, fluorescent screen | 1711.986, 2123.926, 2333.572 | A ≈ 0 at 2714.15 mm |

Two specimen sites at ±0.1 nm give an on-axis camera scale of 100000.0017× from continuous ray coordinates. The separation at the camera is about 20 µm, below the 28 µm pixel pitch. With the post-field trim and ideal multipole equivalent active, the energy-weighted RMS object displacement for a 30 mrad axial pencil is 0.122 nm, down from 30.690 nm with the previous relay. The design-energy result is substantially smaller and sensitive to the field mesh. This single-angle measurement is distinct from image resolution. The Si [110] STEM doublet is measured in scan coordinates using an annular detector.

At the camera the objective image and diffraction pattern correspond to different conjugate planes. See [ETH Zürich on TEM imaging and diffraction](https://scopem.ethz.ch/education/EM-ken/basics_theory/TEM_image-formation/TEM-imag-diff.html). In the rotating frame the first-order detector position is A times specimen position plus B times normalized canonical transverse momentum. The specimen sits in a magnetic field, so momentum includes the vector potential. Imaging targets B = 0 and the requested magnification |A|. Diffraction targets A = 0 and the requested camera length |B|.

For the full-bandwidth trial below, OL stayed at −11.7138398041 A for both series packs. The four downstream lens currents were fitted together. The camera and HAADF have different axial positions and require separate fits. These values describe numerical experiments only. Manufacturer calibration, magnetic saturation, available power and heating remain unverified.

| Plane and mode | DL (A) | IL (A) | P1 (A) | P2 (A) | Independent scale | Residual |
|---|---:|---:|---:|---:|---:|---:|
| Camera diffraction | 7.217560 | 6.887467 | 1.948855 | 2.608657 | 49.9999992 mm | A norm 5.39 × 10⁻⁶ |
| Camera imaging | 6.369954 | 9.739372 | 21.383512 | 8.849001 | 100,000.0014 × | B norm 0.00116 mm |
| HAADF diffraction | 7.143763 | 8.710992 | 6.505983 | 3.774987 | 49.9999998 mm | A norm 6.63 × 10⁻⁶ |

The [numerical report](data/projector_validation.json) includes unrounded currents, rotation, scale, independent Jacobians and stop counts. The calibration checks a finer axial integration and then traces four opposing pairs of infinitesimal rays in both lab directions. An obstruction, a relative scale error above 0.1%, an A residual above 0.001 in diffraction or a B residual above 0.020 mm in imaging rejects the solution. The paraxial check does not certify finite-angle resolution. For example the 100,000× full-bandwidth open beam has a current-weighted RMS radius of 0.286 mm at the camera. Lens aberrations, energy spread and finite incident phase space remain in the nonlinear traces.

The original 3-D field table stops inside the objective. The extension checks the two pack and pole sections for symmetry and compares the 1.8 mm of overlapping 3-D field before reflecting the objective. DL, IL, P1 and P2 use a joint axisymmetric magnetic vector potential solve with the FEM winding geometry, permeability, pole pieces, return iron, shields and field windows. The lens labels mark on-axis field maxima. The transport integrates the radial flux to obtain the vector potential, then advances the relativistic canonical equations through the fringe fields. A wall interception is localized to an integration step. The solve reads the active FEM reference and its trial excitation only. The thin-lens and ideal-coil methods retain independent state.

The sample surface is at 1,599.20 mm from the tip. The grounded liners have successive radii of 2.50, 2.88 and 10 mm. The fixed DPA has a 6 mm radius at 2,586.9 mm. HAADF is an annulus of radii 2 and 11 mm at 2,594.15 mm. The 2,048² camera has 28 µm pitch and a half-width of 28.672 mm at 2,986.65 mm. Earlier receivers are retracted. The objective and selected-area inserts default to out. A trajectory passing through the HAADF hole contributes zero signal.

| Open beam at 300 kV | At specimen | Camera diffraction, 50 mm | Camera imaging | Magnification |
|---|---:|---:|---:|---:|
| Original reference | 38 | 38 | 38 | 100,000 × |
| 60 µm relay trial | 536 | 536 | 536 | 100,000 × |
| Split Normal | 3,262 | 3,262 | 3,262 | 100,000 × |
| Split Large Angle | 3,580 | 3,580 | 3,580 | 100,000 × |
| Split Microprobe | 3,584 | 3,584 | 3,584 | 10,000 × |

The split trials used 0.75 mm condenser mesh pitch. At 100,000× the Microprobe beam lost 1,946 rays at the liner and 1,138 at the DPA. Only 500 reached the camera. Microprobe therefore defaults to 10,000×. Users can override the magnification. The 536-ray relay trial delivers 44.725 pA at the camera and zero open-beam hits on HAADF.

## Detector-count image

Open **Si [110] HAADF…**. Use the saved full-bandwidth scan, select the augmented archive, or reuse the current illumination trial. Set dwell, shot seed, HAADF camera length and optional objective aperture diameter. **Run scan** recalculates the diffraction transfer at the annulus even when the open-beam view shows camera imaging. **Scattered paths** toggles between the image and a plot of actual populated channels. **Open results** exposes the raw data.

![Full-bandwidth integer detector counts on the native scan grid](data/si110_hits_relay/si110.png)

![Selected occupied rings and all transmitted electrons by landing radius](data/si110_hits_relay/haadf_paths.png)

The specimen scan uses 17 × 17 positions, 17.01 pm pitch, 1 ms dwell and shot seed 4721. Three energy-resolved pupils reconstructed from the FEM arrivals illuminate 0.770 nm of static Si [110]. Elastic abTEM multislice uses a 512² grid at 4 pm spacing. The source translations use positive bilinear weights. At each dwell the source mean is current times dwell divided by elementary charge. Poisson sampling allocates integer electrons to exit momenta **before** projector transport.

The specimen translates under a fixed axial probe. The post-specimen column treats each scattered wave as emerging from the axis. Equal-radius Fourier bins at one energy have the same outcome for the centred circular optics and annulus. The calculation follows 7,510 distinct radii per energy, carrying each ring's population for each dwell. This approximation requires the centred axial source and round transfer system. Off-axis scanning, non-round elements or a pixel-resolved camera image would require the full transverse distribution. The measured bounds of accepted momentum radii are approximately 39.98–123.14 mrad at this setting. The code applies physical apertures and the detector boundary to the propagated endpoints.

| Scan or control | Incident | Outside wave bandwidth | Intercepted | Missed active area | Detected |
|---|---:|---:|---:|---:|---:|
| [Full bandwidth](data/si110_hits_relay/si110.json) | 80,666,217 | 2,453 | 2,002 | 80,621,821 | 39,941 |
| [Ideal energy slit and phase plate](data/si110_hits_augmented/si110.json) | 83,617,672 | 2,765 | 2,089 | 83,545,095 | 67,723 |
| Full bandwidth with 50 µm objective insert | 80,666,217 | 2,453 | 314,360 | 80,349,404 | 0 |

The full-bandwidth central line has 574 and 606 hits at the nominal columns, 136.09 pm apart. The midpoint has 149 hits, a 74.04% dip relative to the weaker column. The [augmented image](data/si110_hits_augmented/si110.png) uses 12,984 specimen arrivals from 100,000 launches and gives a 94.96% dip. The [full-bandwidth audit](data/si110_hits_relay/audit.json) and [augmented audit](data/si110_hits_augmented/audit.json) independently recount all 289 positions per scan. The control replays the identical full-bandwidth electron populations with frozen lens currents and only the 50 µm aperture added. A fresh run with automatic recalibration also records zero detections.

Halving the 0.05 mm axial field sampling interval changes none of the 22,530 channel decisions. Reducing the projector mesh pitch from 0.5 to 0.375 mm at unchanged current violates conjugacy and shifts HAADF counts by +2.31%. A local retune of the four downstream currents at fixed OL restores the count in every pixel. Recalibrate for each mesh, objective or receiver change.

Counts assume unit detection efficiency. There is no phonon scattering, detector readout noise, modulation transfer or hardware acquisition. The pupil edge is inferred and the full-bandwidth reconstruction flags sparse angular sampling in one energy mode. The resolved doublet is a simulation result at the stated dose and specimen thickness.

## Reproduce from the checkout

Use fresh output directories. Replace `--incident $beam` with `--reference` for the archived FEM reference. Optional `--objective-um` and `--selected-area-um` values are clear diameters.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$relay = 'docs/nanoprobe/data/relay_screen_trial.json'
& $py "$t/illumination.py" tmp/beam --mode nano_probe --count 4096 --seed 1249 --aperture-um 60 --relay $relay
$beam = 'tmp/beam/nano_probe'
& $py "$t/projector_trace.py" tmp/planes/diffraction-camera --incident $beam --mode diffraction --target 50
& $py "$t/projector_trace.py" tmp/planes/imaging-camera --incident $beam --mode imaging --target 100000
& $py "$t/projector_trace.py" tmp/planes/diffraction-haadf --incident $beam --mode diffraction --detector haadf
& $py "$t/plot_projector.py" tmp/planes tmp/modes.png --illumination $beam
& $py "$t/si110_image.py" tmp/scan --variant neither --aperture-um 60 --dwell-us 1000 --shot-seed 4721
& $py "$t/si110_image.py" tmp/filtered --archived
& $py "$t/si110_image.py" tmp/stopped --illumination $beam --objective-um 50
& $py -c "from temsim.fem.detector_counts import audit_channels; print(audit_channels('tmp/scan'))"
```

The image is `detected[y,x]` in `si110.npz`. At every dwell, `incident = unresolved + blocked + missed + detected`. Each `channels/mode-*.npz` stores the integer population cube, energy, canonical momentum radii, stop identities, axial endpoints, landing radii and hit mask. The audit checks the archives and reconstructs every category from stop ownership and landing radius. A recheck of the saved data does not require a new multislice calculation.
