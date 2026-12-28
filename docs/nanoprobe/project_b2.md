# Normal B at 300 kV · imaging and diffraction

This study records the untrimmed four-image branch at commit `0fa565f`. See [post-objective correction](project_b3.md) for the current default. To replay this study on the current version, the following commands explicitly select the previous branch.

[Installed projector drives](../../configs/physics/normal_projector.json) · [Incident beam](dual_core.md) · [Angle and mesh data](data/project_b2/pencils/audit.json) · [Integer camera comparison](data/project_b2/tem/comparison.json)

The 100,000× imaging branch forms a real image in each of the four intervals from OL to P2. The 50 mm diffraction branches reduce the largest position error within the incident cone on the camera and on the fluorescent screen. The improvement in object displacement at 30 mrad in imaging is only **1.69 pm** on the nominal mesh. The fixed objective already produces nearly all of the residual before DL.

## What changed

Only DL, IL, P1 and P2 were retuned. The installed linear model uses the individual FEM pole sections and ignores saturation and heating. OL remained at −11.961822103187144 A. The B cartridge, 100 µm C2 opening, corrector, focus and electron source are unchanged. In a fresh launch 100,000 weighted trajectories left the emitter, 87,662 left the gun and 76,584 passed C2 and reached the specimen. The specimen carried 770.246972 pA with α95 = 29.558 mrad and four illumination crossovers. The field and landing file hashes match the prior Normal B launch.

The program recognizes the installed B relay, excitation, design voltage, objective, detector and target. For these three settings it reads the new drives from `configs`, then restores the two first-order conditions on the actual mesh by a least-norm current correction. It checks a finer axial integration and opposing ray pairs along both laboratory axes. Other targets, HAADF, Microprobe, other incident optics, compact geometry and nonlinear models retain their separate calibrations. The `--baseline` option on the projector and camera tools invokes the previous solver on fresh data.

| Receiver | DL (A) | IL (A) | P1 (A) | P2 (A) | Independent scale | Residual conjugacy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Imaging camera](data/project_b2/imaging-projection.json) | 8.347756 | 11.285854 | 11.886560 | 10.752511 | 100000.001674× | ‖B‖ = 0.001236 mm |
| [Diffraction camera](data/project_b2/diffraction-projection.json) | −7.231089 | 6.530752 | 9.550227 | −2.850247 | 49.99999977 mm | ‖A‖ = 0.00000595 |
| [Diffraction screen](data/project_b2/screen-projection.json) | −7.233143 | 6.849208 | 9.763945 | −1.252733 | 49.99999967 mm | ‖A‖ = 0.00000541 |

The imaging solution has signed A = −100,000 in the rotating frame. The old solution had positive A. Orientation includes the Larmor rotation and the sign of A or B. The exposure uses the new laboratory mapping, so pixel differences include changes in orientation. The diffraction fits assume that DL and P2 can reverse polarity. These are model currents. Hardware compatibility has not been established.

## Image positions

An intermediate specimen image is an internal zero of B. Positions are measured from the emitting tip and magnifications are cumulative. The nominal camera plane sits at 2986.65 mm with the screen retracted. The inserted screen intercepts rays at 2714.15 mm.

| Interval | Old imaging z (mm) | New imaging z (mm) | Absolute magnification | Distance to nearer field peak (mm) |
| --- | ---: | ---: | ---: | ---: |
| OL to DL | 1711.986 | 1711.986 | 54.707× | 112.786 |
| DL to IL | 2099.131 | 2098.932 | 84.584× | 8.050 |
| IL to P1 | — | 2200.550 | 782.581× | 50.626 |
| P1 to P2 | 2365.001 | 2368.922 | 1660.188× | 8.050 |

The [imaging search](data/project_b2/imaging-search.json) solves B = 0 upstream of IL and P2 and matches the signed detector transfer by shooting from both ends. At minimum clearances of 6.05, 8.05, 10.05 and 12.05 mm the object errors at normalized transverse momentum u = 0.030 are 30.806719, 30.808109, 30.809860 and 30.811761 nm. We selected 8.05 mm to leave 8 mm plus one axial sampling step between an image and a peak. This design choice costs 1.39 pm relative to 6.05 mm. Peak offsets describe optical placement only. They do not establish mechanical access, field-free space or a global optimum.

The [diffraction fits](data/project_b2/diffraction-search.json) enforce A = 0, |B| = 50 mm and both coordinates of a nonlinear pencil near 30 mrad. The pencil lies halfway in u between sin(0.030) and 0.030. The new camera branch has intermediate real images at 1711.986, 2125.257 and 2340.115 mm. For the screen these positions are 1711.986, 2123.804 and 2334.096 mm. The final plane in these modes maps angles.

## Finite-angle tests

For an axial point at design energy, u = sin(θ). The historical u = 0.030 test corresponds to 30.00450 mrad. We also traced exactly 30 mrad. Imaging error is the camera radius divided by the absolute magnification. Diffraction error is the magnitude of the vector difference from the ideal signed, rotated 50 mm mapping in the detector plane. A 50 mm camera length is a paraxial scale. Dividing a diffraction displacement by 100,000 would give an invalid object error.

| Paired measurement | Previous | Retuned |
| --- | ---: | ---: |
| Object displacement at θ = 30 mrad | 30.795929 nm | 30.794240 nm |
| Object displacement at u = 0.030 | 30.809800 nm | 30.808109 nm |
| Object displacement at the first image, u = 0.030 | 30.890055 nm | 30.890055 nm |
| Camera error at θ = 30 mrad | 4.505491 µm | 0.000072 µm |
| Camera maximum through u = 0.030 | 4.508973 µm | 0.095565 µm |
| Screen maximum through u = 0.030 | 0.887406 µm | 0.050323 µm |
| Camera maximum through u = 0.100 | 321.808 µm | 24.359 µm |
| Screen maximum through u = 0.100 | 24.591 µm | 27.565 µm |

The 30 mrad endpoint is close to the fitted pencil. The maximum over the 0.0001-spaced grid and mesh changes are better measures of robustness. The retuned camera peaks near u = 0.0229 inside the main cone. The screen worsens near u = 0.100. This is a tradeoff of prioritizing the main cone. Displacements are single-ray quantities, distinct from a probe diameter or Si resolution.

![Object and detector displacement as the ray angle changes](data/project_b2/pencils/angles.png)

Each of the four paired meshes uses a new calibration at fixed OL. The table reports the same u = 0.030 comparison and the largest camera error through that u.

| FEM pitch (mm) | Axial step (mm) | Old object (nm) | New object (nm) | Change (pm) | New diffraction maximum (µm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.500 | 0.050 | 30.809800 | 30.808109 | −1.691 | 0.0956 |
| 0.500 | 0.025 | 30.810142 | 30.808450 | −1.691 | 0.0955 |
| 0.375 | 0.050 | 30.829167 | 30.827827 | −1.340 | 0.1520 |
| 0.375 | 0.025 | 30.829507 | 30.828168 | −1.339 | 0.1522 |

The direction of the imaging change persists. Its magnitude is below the absolute shift caused by the FEM pitch. The simulation supports better conjugate placement and angular mapping. It does not establish a measurable improvement in real-space resolution.

## Full GUI captures

These are captures of the Qt FEM page with 64 continuous display rays matched by source ID. All 76,584 open-beam trajectories reach each selected receiver, retaining 770.246972 pA. The upper plot covers the whole column. The lower plot enlarges illumination only. Amber lines mark B zeros. The geometric Si warning refers to the incident probe screen. The exposures below use separate specimen scattering, stops and pixel integration.

![Tip to the imaging camera](data/project_b2/Ray-Diagram-Imaging.png)
![Tip to the diffraction camera](data/project_b2/Ray-Diagram-Diffraction.png)
![Tip to the fluorescent screen](data/project_b2/Ray-Diagram.png)

## Si [110] on the camera

Open **Hard-Edge Lens FEM → Si [110] TEM… → Current Normal B probe** after the default replay. Choose **Installed · linear, no saturation** and run each mode. The [imaging GUI](data/project_b2/tem/camera-ui-imaging.png) and [diffraction GUI](data/project_b2/tem/camera-ui-diffraction.png) show the two verified exposures. The separate parallel Microprobe examples remain available.

![Logarithmic view of integer counts from the two camera exposures](data/project_b2/tem/tem_camera_modes.png)

The calculation uses the same weighted specimen arrivals for all four exposures. The convergent probe is registered at its vacuum maximum for one position on static Si [110]. The source has three incoherent energy groups and eight covariance-matched translations per group. The incident support is estimated from sampled directions. Each state propagates through two [110] periods (0.769856 nm, four elastic multislice slices, 768² samples at 4 pm). All exposures share the same exit wave digest. The energy-dependent pupil is traced through the fixed currents. The 100 and 280 µm post-specimen objective apertures admit the full sampled incident cone in the respective modes. They stay the same in the before and after comparison.

In imaging the phase comes from integrating the radial component of the FEM ray displacement. The largest unmodelled tangential term in the new solution is about 0.027 nm at the edge of the transmitted pupil. A 9408² image grid covers approximately 126 nm to accommodate the large shifts. Diffraction uses the full rotated, nonlinear direction mapping. After wave transfer, integration over 2048² square pixels and loss accounting, the model draws a Poisson dose for 1 ms with seed 4721. It records integer pixel events and loss counts. These are simulated detector arrivals under an ideal pixel response. The 100,000 weighted launch trajectories estimate the current and incident state. They are distinct from the number of physical electrons represented by a 1 ms dose.

| Quantity per exposure | Imaging | Diffraction |
| --- | ---: | ---: |
| Aperture diameter and approximate acceptance | 100 µm, 36.33 mrad | 280 µm, 101.42 mrad |
| Incident electrons | 4,807,221 | 4,807,221 |
| Unresolved | 217 | 217 |
| Intercepted | 8,576 | 549 |
| Outside active camera | 0 | 0 |
| Recorded, before and after | 4,798,428 | 4,806,455 |
| Occupied pixels, before → after | 55,092 → 55,221 | 19,151 → 19,061 |
| R95 about the camera axis, before → after | 3.00247 → 3.00247 mm | 1.49492 → 1.48914 mm |
| Native 32-bit counts | [Imaging TIFF](data/project_b2/tem/imaging/camera.tif) | [Diffraction TIFF](data/project_b2/tem/diffraction/camera.tif) |
| Events and probabilities | [Imaging NPZ](data/project_b2/tem/imaging/camera.npz) | [Diffraction NPZ](data/project_b2/tem/diffraction/camera.npz) |
| Calibration and accounting | [Imaging JSON](data/project_b2/tem/imaging/camera.json) | [Diffraction JSON](data/project_b2/tem/diffraction/camera.json) |

[Previous exposures](data/project_b2/tem/before/tem_camera_modes.png) and [paired recount](data/project_b2/tem/comparison.json) show unchanged total counts at this dose and seed, with different pixel distributions. The audit checks the stored event multiplicities, every TIFF pixel, each dose redraw and the common source and exit wave. Radii use occupied pixel centres and are sensitive to sampling. Static elastic scattering, a finite number of energy and translation nodes and an ideal camera limit the interpretation.

At 100,000× each 28 µm pixel spans 280 pm at the specimen. The Nyquist period is 560 pm. The 136 pm Si doublet cannot be resolved here. The image shows a single illuminated region. The convergent diffraction disks overlap, so isolated Bragg intensities cannot be assigned from this frame. For a separate STEM scan see the [Normal B HAADF study](dual_core.md).

## Reproduce on a fresh checkout

After the CPU setup, use a new output root in PowerShell. Run the tools from the repository root. The output paths below are local to this run. Git contains the selected input currents, the comparison records and the exported images. All simulations start from the installed inputs. The comparison uses the fresh landing file.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$r = 'tmp/normal-b-projector'
$beam = "$r/gui"
& $py "$t/replay.py" $beam
& $py "$t/projector_image_fit.py" $beam "$r/imaging-search.json" --gap-mm 8.05
& $py "$t/projector_diffraction_fit.py" $beam "$r/diffraction-search.json"
& $py "$t/normal_projection_audit.py" $beam "$r/pencils"
& $py "$t/projector_trace.py" "$r/screen" --incident $beam --detector flu_screen --target 50 --previous
& $py "$t/projector_trace.py" "$r/imaging" --incident $beam --mode imaging --detector camera --target 100000 --previous
& $py "$t/projector_trace.py" "$r/diffraction" --incident $beam --mode diffraction --detector camera --target 50 --previous
& $py "$t/whole_ray_diagram.py" $beam "$r/screen" "$r/Ray-Diagram.png"
& $py "$t/whole_ray_diagram.py" $beam "$r/imaging" "$r/Ray-Diagram-Imaging.png" --imaging
& $py "$t/whole_ray_diagram.py" $beam "$r/diffraction" "$r/Ray-Diagram-Diffraction.png" --diffraction-camera
& $py "$t/tem_camera.py" "$r/before" --illumination $beam --baseline
& $py "$t/tem_camera.py" "$r/after" --illumination $beam --previous
& $py "$t/normal_camera_audit.py" "$r/comparison.json" --illumination $beam --before "$r/before" --after "$r/after"
```

The fit tools report local solutions from approximate seeds. The run-time branch always reads the installed inputs and recalibrates. Floating-point libraries, platform fonts and compression can affect file hashes across machines. Use the paired audit within each fresh run and compare scales, counts and radii. Replaying the committed probability arrays with the same generator is a separate check of the integer frames.
