# Switching between TEM imaging and diffraction

In **Ray Diagram → Column Rays → Hard-Edge Lens FEM** choose **B · Dual-gap · Microprobe · Parallel TEM** and **Installed · linear, no saturation**. Switch between **Imaging · camera** and **Diffraction · camera**. The projector bar shows the next preset and the current change before switching. The linked values below open full GUI captures from the emitting tip to the detector, with the receiver plane on the right.

## What Auto match does

**Auto match** starts enabled on the projector bar. For example, 50,000× selects 5,000 mm. A direct return restores 50,000×. Several settings can share a destination. Starting at 100× selects 200 mm and a direct return restores 100×. Selecting 200 mm independently gives 2,000×. Changing the destination starts a fresh search. With matching off, each mode remembers its own target. Custom values disable matching until both selectors are back on presets. The Si [110] camera dialog offers the same option, initially off to preserve its independent exposure settings.

The [two-way comparison](data/tem_switch/matches.csv) minimizes the Euclidean norm of the signed changes in amperes across the independent transfer lenses, multipoles, DL, IL, P1, P2 and post-objective coils. The main OL current is fixed. Reversing a supply counts as a change through zero. The LM post-objective coil change is included. This is a minimum over available opposite presets, with no claim of a unique physical relation between magnification and camera length. There is no model of inductance, hysteresis or settling time. Each GUI choice was checked against all alternatives using the actual mesh-refined currents.

Changing the projection continues the existing specimen arrivals. The session can reuse a completed camera projection after checking its source, calibration, SA foil and files. **Calibrate** forces a new solve. Fluorescent screen, HAADF, general custom targets and other illumination or material models are outside the automatic pairing.

## Full-column verification

A fresh launch with seed 1249 emitted 100,000 weighted trajectories. Of these, 87,662 exited the gun, 87,500 passed C2 and 87,500 reached the specimen with 1,865.738 pA, D95 1.374464 µm and α95 0.417321 mrad. Every setting continued the same particle IDs, energies and absolute weights. The GUI draws 64 matched trajectories. All counts use the full open beam with the SA foil retracted and no specimen scattering. These checks address camera optics and dose transport. They do not measure crystal resolution.

The shared [hardware and run record](data/tem_switch/run.json) fixes the source, 100 µm C2, specimen, main OL, correction hardware, transfer windings, DL through P2, SA slide and [wide exit](tem_exit.md). The fixed Ø28 mm DPA at Z = 3186.9 mm feeds a grounded R41 mm tube to a 57.344 mm square chip at 3586.65 mm. The model uses the joint 3D insert and objective cartridge response with axisymmetric round-lens FEM and linear material response. Magnet saturation and heating are excluded. The proposed outlet still requires pumping and mechanical checks. No component is exchanged during a calibrated camera switch.

The independent X and Y canonical pencils measure the full signed two-dimensional blocks in laboratory axes. Imaging targets B = 0 and measures magnification and rotation from A. Diffraction targets A = 0 and measures length and rotation from B. The fit includes the 180° reversal of a negative gain. There is no display rotation to equalize the results. The target is −105.3373595°. Across 21 camera settings the rotation span was 0.00000674°, with maximum relative scale errors of 2.47e-08 in imaging and 1.66e-08 in diffraction.

Every first intermediate image is conjugate to the fixed SA station at Z = 1715.120346 mm. The largest independent axial pencil error was 1.1757 nm for the camera. A separate [20 µm foil test](data/tem_switch/foil.csv) sent 16 rays at 90% and 16 at 110% of the selected specimen radius in each setting. All inner rays passed the foil and all outer rays hit it. The selected diameter is 0.70690 µm in LM and 0.28348 µm in the other camera settings. Changing the first-stage gain can change selected area even at the same foil position.

### Imaging to diffraction

| Image and GUI | Measured × | Rotation ° | Clear Ø µm | Hits | pA | Nearest mm | ΔI norm A |
|---|---:|---:|---:|---:|---:|---:|---:|
| [LM 100×](images/tem_switch/LM-100x.png) | 100.000001 | -105.3373613 | 25.513176 | 87,500 | 1,865.738 | 200 | 33.936 |
| [LM 200×](images/tem_switch/LM-200x.png) | 200.000000 | -105.3373613 | 25.982036 | 87,500 | 1,865.738 | 200 | 33.991 |
| [LM 500×](images/tem_switch/LM-500x.png) | 500.000002 | -105.3373620 | 26.049581 | 87,500 | 1,865.738 | 200 | 31.398 |
| [Mi 1,000×](images/tem_switch/Mi-1000x.png) | 1,000.000002 | -105.3373616 | 13.756603 | 87,500 | 1,865.738 | 2,000 | 11.600 |
| [Mi 2,000×](images/tem_switch/Mi-2000x.png) | 2,000.000006 | -105.3373619 | 15.084890 | 87,500 | 1,865.738 | 500 | 3.771 |
| [Mi 5,000×](images/tem_switch/Mi-5000x.png) | 5,000.000095 | -105.3373649 | 6.288717 | 87,500 | 1,865.738 | 300 | 1.730 |
| [SA 10,000×](images/tem_switch/SA-10000x.png) | 10,000.000247 | -105.3373651 | 3.467617 | 87,500 | 1,865.738 | 300 | 15.445 |
| [SA 20,000×](images/tem_switch/SA-20000x.png) | 20,000.000438 | -105.3373657 | 1.776405 | 87,500 | 1,865.738 | 1,000 | 13.577 |
| [SA 50,000×](images/tem_switch/SA-50000x.png) | 50,000.000661 | -105.3373626 | 1.146880 | 85,550 | 1,647.334 | 5,000 | 11.777 |
| [Mh 100,000×](images/tem_switch/Mh-100000x.png) | 100,000.000097 | -105.3373589 | 0.573440 | 67,874 | 495.143 | 50 | 9.402 |

All ten imaging settings retain four real intermediate images. [Stage gains and fields](data/tem_switch/series.csv), [sampled rings](data/tem_switch/rings.csv) and [arrival counts](data/tem_switch/arrivals.csv) give the detailed results. All actual trajectories inside the reported clear circles reached the camera. The high-magnification fields are smaller than the full illuminated specimen. The loss columns distinguish bore interception, DPA, other stops and rays that land outside the square.

### Diffraction to imaging

The 50–800 mm camera settings have five intermediate real images. The 1,000–5,000 mm settings have four. Both branches keep the first image on the SA slide. The final detector is an angular plane in diffraction. The extra intermediate image changes the sign of the radial transfer, which must be included in the rotation constraint.

| Length and GUI mm | Measured mm | Rotation ° | Transmitted mrad | Chief mrad | Clear mrad | Peak radial error | Peak polar error ° | Nearest image | ΔI norm A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [50](images/tem_switch/DP-50mm.png) | 49.9999999 | -105.3373599 | 214.3998 | 97.1155 | 97.1155 | 0.9982% | 0.09156 | 100,000× | 9.402 |
| [100](images/tem_switch/DP-100mm.png) | 99.9999999 | -105.3373605 | 222.0109 | 106.5743 | 106.5743 | 0.9990% | 0.08375 | 100,000× | 11.051 |
| [200](images/tem_switch/DP-200mm.png) | 200.0000002 | -105.3373613 | 142.3898 | 111.9025 | 111.9025 | 0.9930% | 0.09999 | 2,000× | 4.714 |
| [300](images/tem_switch/DP-300mm.png) | 300.0000050 | -105.3373646 | 95.2839 | 95.2839 | 94.1673 | 0.8504% | 0.03641 | 5,000× | 1.730 |
| [500](images/tem_switch/DP-500mm.png) | 500.0000004 | -105.3373616 | 57.2813 | 57.2813 | 56.4981 | 0.1296% | 0.08492 | 2,000× | 3.771 |
| [800](images/tem_switch/DP-800mm.png) | 800.0000011 | -105.3373617 | 35.8247 | 35.8247 | 35.0550 | 0.1335% | 0.09771 | 2,000× | 6.411 |
| [1,000](images/tem_switch/DP-1000mm.png) | 1,000.0000021 | -105.3373617 | 28.6641 | 28.6641 | 28.1043 | 0.8257% | 0.09263 | 20,000× | 13.577 |
| [1,500](images/tem_switch/DP-1500mm.png) | 1,500.0000024 | -105.3373615 | 19.1123 | 19.1123 | 18.4591 | 0.8285% | 0.09194 | 5,000× | 11.982 |
| [2,000](images/tem_switch/DP-2000mm.png) | 2,000.0000009 | -105.3373610 | 14.3350 | 14.3350 | 13.6491 | 0.8273% | 0.09169 | 1,000× | 11.600 |
| [3,000](images/tem_switch/DP-3000mm.png) | 3,000.0000005 | -105.3373610 | 9.5570 | 9.5570 | 8.8197 | 0.8007% | 0.05595 | 10,000× | 17.387 |
| [5,000](images/tem_switch/DP-5000mm.png) | 5,000.0000555 | -105.3373595 | 5.7343 | 5.7343 | 4.9727 | 0.8221% | 0.08416 | 50,000× | 11.777 |

All eleven diffraction camera settings collected 87,500 of 87,500 specimen trajectories and 1,865.738 pA from the unscattered beam. This central beam samples only a small fraction of the detector. The [angular survey](data/tem_switch/angles.csv) independently probes the available angular field at reference energy. The chief semiangle ends at the last contiguous passing ring up to the inscribed sensor radius. It requires all 20 sampled azimuths to arrive within 1% of L tan(θ) in radius and 0.1° of the common azimuth. The two peak errors in the table are for accepted chief rings.

The clear semiangle additionally requires transmission at the sampled central and eight rim points of the measured D95 circle, each with zero and eight edge slopes at α95. Each test ring covers 1,620 rays. The transmitted column tests chief-ray arrivals alone. At 50 mm, chief rays still reach the chip out to 214.40 mrad, but the 1% radial limit is reached near 97.12 mrad. Distortion limits the useful angle before clipping does. A long camera length magnifies the finite angular spread, reducing the margin at the chip edge. No 30 mrad Nanoprobe criterion is imposed on parallel TEM. Finite tests do not certify unsampled angles, full-square corners or scattering distributions.

The [50 mm fluorescent screen](images/tem_switch/screen-50mm.png) intercepts the same tube earlier at 3314.15 mm. The separately calibrated screen measured 49.9999998 mm, -105.3373617°, SA axial error 121.624 nm and 87,500 hits. The [complete measurements](data/tem_switch/measurements.csv) include intermediate real images, RMS waists, receiver currents and losses. Waists of the transmitted beam need not coincide with image planes.

## Reproduce

All 21 starting presets were exercised in Qt using the newly computed files. The check intercepted the worker request to inspect its target, loaded the corresponding full projection, switched back to the exact starting preset and repeated the transition from the session cache. Each transition reused the same specimen data. This tests the GUI selection and stored results separately from the full particle calculation.

Use a new output path and a desktop Qt session with fonts. The [imaging](../../configs/physics/normal_projector_zoom.json) and [diffraction](../../configs/physics/tem_diffraction_zoom.json) tables provide starting currents. The solver refines the projector drives and tests the results on a finer mesh.

~~~powershell
$env:PYTHONPATH = "src;."
.venv/Scripts/python.exe -m tools.nanoprobe_total_field.tem_switch tmp/tem-switch
.venv/Scripts/python.exe -m tools.nanoprobe_total_field.sa_station_check tmp/tem-switch/illumination tmp/tem-switch/foil.csv
~~~

The reproduction command uses the standard CPU tracking path. For this run a local double-precision CUDA implementation accelerated large projection batches after a fresh joint field solve. Each accelerated batch compared 16 paths, final positions and stop outcomes with the CPU implementation. An [independent CPU spot check](data/tem_switch/cpu.csv) re-ran 978 trajectories across all 22 settings, including energy extremes, hits at large radius, random particles and samples of misses and stops where present. All outcomes agreed. The largest measured coordinate difference was 0 mm. CPU-only results and screenshots can differ in last digits, file hashes and fonts. Numerical tolerances and particle counts are the relevant checks.
