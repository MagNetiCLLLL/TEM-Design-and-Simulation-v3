# Si [110] on the TEM camera

For the default **Current Normal B probe**, see [convergent Si imaging at 100,000× and diffraction at 50 mm](project_b8.md). The camera runs a fresh exposure from the matching specimen arrivals. The 2.5 µm sensor samples a 51.2 nm object field at 25 pm per pixel. Use `--pitch-um 28` for the wide imaging chip. Diffraction retains the 28 µm pitch. The single-exposure GUI uses three energy groups. The [128-group multi-position run](project_b8.md#reproduction) uses the same projector with a dedicated command-line workflow. The [Si and vacuum check](data/project_b8/tem/reconstruction.png) measures the fixed column positions in the actual integer frames.

## Parallel Microprobe examples

The linear camera also offers an [installed C1/C2 Microprobe example](installed_c12.md)
and can trace a newly adjusted Microprobe trial. The figures and counts below refer to
**Split C1/C2 · reference**. Select the matching illumination to reproduce those frames.

Open **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Si [110] TEM…**. Select **TEM imaging** or **TEM diffraction**. The saved examples use the same crystal, coherent illumination and incident dose. **Run exposure** computes a new frame. **Open results** opens the output directory. Changing a control clears the previous frame. **Restore defaults** reloads the verified example.

![Si [110] real-space image and indexed diffraction pattern](tem_camera_modes.png)

| Camera result | Real space | Diffraction |
|---|---:|---:|
| Native counts | [32-bit TIFF](data/tem_imaging/camera.tif) | [32-bit TIFF](data/tem_diffraction/camera.tif) |
| Calibrated view | [Image and centre detail](data/tem_imaging/camera.png) | [Indexed reflections](data/tem_diffraction/camera.png) |
| Exposure and field records | [Imaging JSON](data/tem_imaging/camera.json) | [Diffraction JSON](data/tem_diffraction/camera.json) |
| Raw pixel records | [Imaging NPZ](data/tem_imaging/camera.npz) | [Diffraction NPZ](data/tem_diffraction/camera.npz) |
| Projector target | 400,000 × | 500 mm |
| Objective aperture diameter | 30 µm | Retracted |
| Pupil limit | 10.833 mrad | 19.982 mrad |
| Camera sampling | 70 pm/pixel | 0.02844 nm⁻¹/pixel near the axis |
| Incident electrons | 1,830,160 | 1,830,160 |
| Outside the resolved exit wave | 2,037 | 2,037 |
| Intercepted | 232,553 | 22,943 |
| Transmitted outside the active square | 0 | 0 |
| **Camera hits** | **1,595,570** | **1,805,180** |

The images show central crops of a 2,048 × 2,048 camera with 28 µm pixels. TIFFs and NPZ arrays retain every pixel, including zeros. Row zero corresponds to negative camera Y. The plots place positive Y upwards. Diffraction uses logarithmic colour to reveal weak spots while retaining the transmitted beam. Use the linear integer data for measurements.

## From specimen to camera

**Illumination.** The [bundled Microprobe trial](data/tem_illumination/result.json) supplies field identity and weighted current. Its 500 central rays carry 42.389 pA within 100 nm radius with 0.041 mrad RMS slope. Sparse arrivals cannot estimate the flux directly within a few nanometres. The model approximates this central region by a uniform current density. The flat-phase wave has a raised-cosine edge, a 2.335 nm flat radius and an effective area of 21.734 nm². Its estimated incident current is 0.029325 pA. Both examples use 10 s exposures and seed 4721. A matching Microprobe trial is selectable in the dialog. A converged STEM probe requires the [separate scanning calculation](projector_validation.md).

**Crystal.** The calculation reads the bundled Si CIF, aligns X with [001], Y with [1,−1,0] and the beam with [110]. A 300 kV coherent wave propagates by elastic abTEM multislice through 16 repeats, 32 atomic slices and 6.159 nm thickness. The wave grid has 1,024² samples of 8 pm. Both exposures verify the same complex exit-wave digest. The simulation uses a nominal single energy and static atoms.

**Projection.** Imaging and diffraction select different conjugate planes, as described by [ETH Zürich](https://scopem.ethz.ch/education/EM-ken/basics_theory/TEM_image-formation/TEM-imag-diff.html). The FEM solver keeps the objective at −11.714 A and fits DL, IL, P1 and P2 independently for each mode. It traces canonical exit momenta through the radial fields, liners, aperture faces and DPA to the camera at 2,986.65 mm. The original search runs first. At high image magnification a second search brackets zeros of the angular transfer coefficient on higher lens excitation branches. The archived solution is a numerical setting. Power supplies, heating and magnetic saturation have not been validated.

- **Imaging** uses the measured transverse ray error in object units. Integrating its radial component over spatial frequency gives the phase aberration. The code subtracts the quadratic underfocus term, applies the physical pupil to the complex exit spectrum and coherently recombines transmitted waves. It integrates the rotated intensity over physical pixels. The inferred leading spherical aberration is 1.794 mm. The default underfocus is 70 nm, implemented in the wave transfer at the calibrated image plane. See the [abTEM contrast transfer guide](https://abtem.readthedocs.io/en/main/user_guide/walkthrough/contrast_transfer_function.html).
- **Diffraction** uses the signed nonlinear landing map with its magnetic rotation. Each camera pixel is integrated back over the accepted angular region with a change of area determined by the measured radius and its derivative. A fine Fourier grid preserves complex phase during interpolation. A folded transfer map or an unresolved pupil causes the calculation to stop.
- **Electron counting** draws the incident population from the current and exposure. A multinomial draw distributes it among bandwidth loss, interception, missed area and camera hits. The last population receives physical pixel addresses according to integrated flux. The count image accumulates these addresses. Equal addresses are stored together in `pixel_id` and `multiplicity`. Lost electrons never return to the frame. Counts describe simulated arrivals at unit detection efficiency, with no measured camera gain, scintillator spread, saturation or read noise.

The coherent transfer assumes approximate shift invariance across the small illuminated area. At 95% of the pupil and below, the largest measured field error at the edge was 0.214 camera pixel in imaging and below 0.001 pixel in diffraction. The camera axis in the instrument manifest has an uncalibrated identity orientation. The labels refer to the simulated instrument coordinates. No excitation is imported from the thin-lens or ideal-coil model.

## Validation

The [independent checks](data/tem_camera_validation.json) use the original count arrays. The stored landing records reconstruct all 4,194,304 pixels of each exposure. Repeating the dose draw from the saved absolute probabilities also reproduces each frame exactly.

| Reflection | CIF spacing | Measured from opposite diffraction spots |
|---|---:|---:|
| (1 −1 1) | 0.314292 nm | 0.314253 nm |
| (1 −1 −1) | 0.314292 nm | 0.314257 nm |
| (2 −2 0) | 0.192464 nm | 0.192433 nm |
| (0 0 4) | 0.136093 nm | 0.136069 nm |

The independent check uses the signed paraxial scale, camera pitch, CIF and rotation. It measures opposite centroids in 15-pixel disks. The largest spacing discrepancy is 0.018%. The displayed table uses 0.45 nm⁻¹ disks around nonlinear predictions. In the [20 µm aperture control](tem_aperture_check.png), the same nominal dose gives 1,471,278 hits. The 111 disk remains populated. The 220 and 004 disks contain zero hits.

The two independent 111 fringe spacings in the real-space counts are 0.31463 and 0.31459 nm. The 004 scattering angle of 14.47 mrad exceeds the imaging pupil. The 136 pm doublet spans only 1.94 camera pixels. This exposure demonstrates lattice contrast without establishing resolved Si dumbbells.

In a vacuum control the relative RMS variation inside the central window falls from 33.52% to 0.18% before counting. Changing underfocus changes image contrast while retaining transmitted flux. Doubling the real-space integration density changes the probability distribution by 0.029% in relative total variation. Increasing diffraction integration from 3 × 3 to 5 × 5 Gauss points per pixel changes it by less than 0.0001%.

## Reproduce from PowerShell

Use a fresh output directory for every exposure. The paired command writes two subdirectories and a comparison plot.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
& $py "$t/tem_camera.py" tmp/tem-pair --mode both
& $py "$t/tem_camera.py" tmp/tem-image --mode imaging --target 400000 --underfocus-nm 70 --objective-um 30
& $py "$t/tem_camera.py" tmp/tem-diff --mode diffraction --target 500
& $py "$t/tem_camera.py" tmp/tem-control --mode diffraction --target 500 --objective-um 20
& $py "$t/illumination.py" tmp/tem-source --split --pitch-mm .75 --mode micro_probe --count 4096 --seed 1249
& $py "$t/tem_camera.py" tmp/tem-fresh --illumination tmp/tem-source/micro_probe --exposure-ms 10000 --cells 16 --seed 4721
```

To verify a frame from Python, call `temsim.fem.tem_camera.load_camera(directory, profile, repeat_draw=True)` with the loaded FEM profile. The loader checks the reference, CIF, plot and raw file digests, the exact TIFF values and the integer balance. The projected pupil and terminal stop records are in `transfer.npz`.
