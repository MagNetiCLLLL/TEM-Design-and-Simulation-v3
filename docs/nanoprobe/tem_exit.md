# TEM Microprobe imaging through the P2 outlet

This study describes the original imaging upgrade. The subsequent [TEM camera switching study](tem_switch.md) extends the same exit hardware to the calibrated parallel TEM diffraction presets and supersedes the separate diffraction model described below.

In **Ray Diagram → Column Rays → Hard-Edge Lens FEM**, select **B · Dual-gap · Microprobe · Parallel TEM**, **Installed · linear, no saturation** and **Imaging · camera**. Select a magnification next to the projector controls. The GUI marks the DPA from the actual transport stop. Its tooltip gives both faces. Recalibrate earlier Microprobe projections before overlaying them.

## What changed

The limiting diameter of the previous drift was 20 mm up to the downstream face of BF. The last 112 mm opened to 28 mm. The fixed differential pumping aperture (DPA) was only 12 mm across. The 57.344 mm square camera was consequently underfilled. The previous high-angle Nanoprobe currents also produced substantial distortion with parallel illumination.

- Only 50,000× and 100,000× get new TEM currents in the [zoom table](../../configs/physics/normal_projector_zoom.json). We fitted the five round transfer windings and DL, IL, P1 and P2, including signed polarity choices. The final 50,000× setting reverses P1 and the 100,000× setting reverses P2. Both leave the five installed multipole drives at zero. The field basis still includes the joint 3D insert and wound objective cartridge. The down-column round lenses use the joint axisymmetric FEM solution. The main OL current, source, condenser system, C2 opening, specimen and fixed SA slide are unchanged.
- The same [proposed nonmagnetic camera outlet](../../src/temsim/fem/camera_adapter.py) is installed at every TEM imaging magnification. All dimensions below are in millimetres from the emitter. The original R10 liner continues to 3080. The next R16 liner, with 0.75 wall, sits inside the R22 flared P2 exit. The last active P2 field sample is near 3011.26. The transport rejects a nonzero round field, spline fringe or multipole field anywhere in the wider drift.
- The replacement fixed DPA is at the original Z of 3186.9. Both faces at 3186.8 and 3187.0 are transport boundaries. The plate has radius 16 and a clear radius of 14. The holder must change. The downstream R41 tube with 0.75 wall fits inside the R90 chamber and reaches the unchanged chip at 3586.65. Its radius covers the 40.55 mm half-diagonal. Detector stations ahead of the camera are retracted.
- This is an optical and axial envelope study. It assumes nonmagnetic grounded walls and linear magnetic materials. The larger DPA has 5.44 times the original open area. Differential pumping capacity, detector side pockets, screen retraction, support details and CAD interference still need engineering checks. The separate Nanoprobe and diffraction models retain their existing hardware. Switching these models in software does not describe a motorized exchange.

## Full-column measurements

One fresh launch of 100,000 weighted trajectories at seed 1249 yielded 87,662 gun exits and 87,500 arrivals through C2 and at the specimen. The current at the specimen was 1,865.738 pA, D95 was 1.37446 µm and α95 was 0.417321 mrad. The SA foil was retracted during this open-beam measurement. The illumination and 100 µm C2 opening were held fixed. Each setting continued the same 87,500 arrival IDs, energies and absolute weights. The [launch and image checksums](data/tem_exit/run.json) and [weighted census](data/tem_exit/arrivals.csv) document the run. The GUI shows 64 matched trajectories for clarity. Counts use the full beam without specimen scattering.

### Comparison at the two highest settings

| TEM setting | Clear diameter (µm) | Wall | DPA | Other stops | Off chip | Camera hits | Camera pA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50,000× previous | 0.494771 | 21,468 | 10,691 | 0 | 0 | 55,341 | 289.681 |
| 50,000× new | 1.146880 | 102 | 8 | 0 | 1,840 | 85,550 | 1,647.334 |
| 100,000× previous | 0.125322 | 39,922 | 27,934 | 0 | 0 | 19,644 | 69.651 |
| 100,000× new | 0.573440 | 10,378 | 0 | 0 | 9,248 | 67,874 | 495.143 |

In both [matched comparisons](data/tem_exit/matched.csv) every previous camera hit was retained. The same-ID, current-weighted RMS object-coordinate error fell from 0.2464 to 0.0965 nm at 50,000× and from 0.2550 to 0.0601 nm at 100,000×. Including newly admitted off-axis rays raises the overall RMS to 0.2726 and 0.3281 nm respectively. RMS is measured against the nominal laboratory scale and rotation without recentering. It includes field distortion and energy spread.

In the nominal circular field, the camera [detected all 84,026 actual rays at 50,000× and all 62,816 at 100,000×](data/tem_exit/comparison.csv). The 50,000× setting was selected for corner accuracy. It accepts 14 fewer rays than a trial limited to the inscribed circle, while bringing the square grid from 1,021 to 1,089 passing points. At 100,000× the R2.88 upstream liner intercepted 7,266 rays starting at a specimen radius of 0.47681 µm or more, beyond the nominal chip half-diagonal of 0.40548 µm at this scale. These upstream losses are excluded from the exit projection. Another 3,112 hit the camera tube. Neither DPA nor liner clipped the tested useful field.

Both settings passed 1,089/1,089 points across the full square, including all four corners, with 53,361/53,361 test rays transmitted per setting. Peak sampled chief-ray errors inside the inscribed circle were 0.0708% and 0.0459° at 50,000×, and 0.1622% and 0.0380° at 100,000×. The largest offsets from the corresponding chief ray at the measured α95 on the circular rim were 0.01773 and 0.00376 nm at the specimen. These offsets measure the spread around a chief ray, separate from its distortion.

Of the trajectories entering the wider drift, zero were lost that would otherwise have reached the active square. With the new currents and the previous outlet, the same independent drift calculation predicts just 55,516 and 20,218 hits. The largest DPA radii among actual camera arrivals were 11.8822 and 11.7999 mm. All ten magnifications had relative on-axis error below 2.47 × 10⁻⁸. The span in axial rotation was 0.00000674°. The independent first-image pencil error was below 1.18 nm in all ten imaging settings.

### Full GUI captures from the emitting tip to the camera

| Setting | Measured gain | Rotation (°) | Clear Ø (µm) | Camera hits | Camera pA |
|---|---:|---:|---:|---:|---:|
| [LM 100×](images/tem_exit/LM-100x.png) | 100.000001 | -105.3373613 | 25.513176 | 87,500 | 1,865.738 |
| [LM 200×](images/tem_exit/LM-200x.png) | 200.000000 | -105.3373613 | 25.982036 | 87,500 | 1,865.738 |
| [LM 500×](images/tem_exit/LM-500x.png) | 500.000002 | -105.3373620 | 26.049581 | 87,500 | 1,865.738 |
| [Mi 1,000×](images/tem_exit/Mi-1000x.png) | 1,000.000002 | -105.3373616 | 13.756603 | 87,500 | 1,865.738 |
| [Mi 2,000×](images/tem_exit/Mi-2000x.png) | 2,000.000006 | -105.3373619 | 15.084890 | 87,500 | 1,865.738 |
| [Mi 5,000×](images/tem_exit/Mi-5000x.png) | 5,000.000095 | -105.3373649 | 6.288717 | 87,500 | 1,865.738 |
| [SA 10,000×](images/tem_exit/SA-10000x.png) | 10,000.000247 | -105.3373651 | 3.467617 | 87,500 | 1,865.738 |
| [SA 20,000×](images/tem_exit/SA-20000x.png) | 20,000.000438 | -105.3373657 | 1.776405 | 87,500 | 1,865.738 |
| [SA 50,000×](images/tem_exit/SA-50000x.png) | 50,000.000661 | -105.3373626 | 1.146880 | 85,550 | 1,647.334 |
| [Mh 100,000×](images/tem_exit/Mh-100000x.png) | 100,000.000097 | -105.3373589 | 0.573440 | 67,874 | 495.143 |

The [series and exact drive currents](data/tem_exit/series.csv) include all intermediate planes, local gains, laboratory rotation and crossover counts. Each of the ten settings has four real intermediate images. The first is conjugate to the unchanged SA slide at Z = 1715.120346 mm. With a separate 20 µm foil inserted at this station, all 16 inside test rays passed the foil and all 16 outside test rays stopped at it for each setting. See the [foil tests](data/tem_exit/foil.csv), which also include the separate 50 mm diffraction presets. Finite-beam RMS waists can differ from conjugate planes.

| Setting | Image 1 (mm) | Image 2 (mm) | Image 3 (mm) | Image 4 (mm) | Successive gains to chip |
|---|---:|---:|---:|---:|---|
| 50,000× | 1715.120346 | 2137.617133 | 2702.920510 | 2906.277325 | 70.55293 × 2.59254 × 2.19375 × 14.48642 × 8.60162 |
| 100,000× | 1715.120346 | 2123.154294 | 2685.978137 | 2927.821436 | 70.55293 × 2.54898 × 6.69265 × 6.73542 × 12.33548 |

## What the field tests mean

The [ring survey](data/tem_exit/rings.csv) requires every chief ray to hit the active square, with radial error at most 1% and polar error at most 0.1° relative to the requested scale and common rotation. The reported clear diameter additionally requires transmission through the measured Microprobe cone. The high-magnification checks use 16 specimen azimuths plus the four directions normal to the rotated chip edges, 83 chief-ray radii before refinement, and 32 pupil azimuths at one third, two thirds and all of α95 on five field rings. The zero-slope and finite-pupil measurements use the reference energy. Actual arrivals retain their individual energies.

The independent [exit audit](data/tem_exit/exit.csv) repeats the tracking with two observation planes at the start of the field-free drift. A straight continuation predicts where an intercepted ray would have landed. For rays reaching the camera plane, the prediction must agree with the integrated position to within 0.0000001 mm. The stock counterfactual uses both plate faces and every tube end. The norm of a line segment is convex, so these endpoints suffice for a cylindrical drift. Predicted arrivals never contribute to measured currents. The same audit checks a 33 × 33 grid across the full square, each position with a chief ray and 48 inclined rays. A grid point passes if all 49 arrive and its chief ray meets both error limits. These finite tests cannot certify unsampled points.

## Reproduce

Run in the project environment with new output paths.

~~~powershell
python -m tools.nanoprobe_total_field.zoom_ray_diagrams tmp/tem-exit --tem-b --count 100000
python -m tools.nanoprobe_total_field.zoom_exit tmp/tem-exit/illumination tmp/tem-exit/exit.csv
python -m tools.nanoprobe_total_field.sa_station_check tmp/tem-exit/illumination tmp/tem-exit/foil.csv
~~~

The run shared the freshly solved winding basis between settings. Large trajectory batches used a local double-precision CUDA implementation of the same integration steps. The first 16 trajectories of each accelerated batch were compared with the CPU solver, including recorded positions and stop assignments. The commands above use the repository CPU path. Floating-point reductions and GUI rasterization can vary across machines. For the comparison, the projection code and currents from commit `deefb8e` were rerun against this same launch. No saved beam, fitted image rotation or adjusted incident weights enter the measurement.
