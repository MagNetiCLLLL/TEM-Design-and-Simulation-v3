# Normal B · joint image correction and projector crossovers

[Current field and energy study](project_b7.md) · [Historical settings](../../configs/physics/normal_projector_joint.json) · [Magnetic model](data/project_b5/joint/README.md) · [Positions from tip and specimen](data/project_b5/crossovers.csv) · [Camera comparison](data/project_b5/tem/comparison.json) · [Reproduction](#reproduction)

This page records the joint insert at commit `c16f512`. Use that revision for the reproduction commands below. Its joint insert was active for the Normal B linear FEM column at 100,000× on the camera and 50 mm on the camera or fluorescent screen. At 30 mrad, the on-axis object error falls from **45.105 to 0.581 pm RMS at 300 keV**, or **140.54 to 133.33 pm with 64 energy groups**. The same setting increases sensitivity to field position. The finite-bandwidth camera test does not show improved concentration in the four central pixels. These tests measure different properties.

## Image-side design

The [CEOS CETCOR](https://www.ceos-gmbh.de/en/produkte/temcorrectors/cetcor) and [CEOS discussion of residual aberrations](https://www.ceos-gmbh.de/de/produkte/residualsCEXCOR) provide the TEM architecture and motivation. The [CEOS B-COR poster](https://www.ceos-gmbh.de/user/pages/02.products/Poster-internet.pdf) discusses fifth-order spherical and sixfold terms in a more advanced TEM system. This model keeps the image-side transfer pairs, two unequal hexapole excitations and the independent adapter of the [first physical design](project_b4.md). It adds a separate twelve-pole trim and a return shield. The geometry, field model and currents here are our own design choices. They do not identify a CEOS winding layout or reproduce an instrument calibration.

A fresh 100,000-particle launch at seed 1249 gave 87,662 gun exits and 76,584 arrivals through the 100 µm C2 aperture at the specimen. The current was 770.246972 pA and the 95th percentile semiangle was 29.5582 mrad. The four incident column waists lie at 599.035, 1034.020, 1212.033 and 1502.003 mm. The source, C1/C2, probe corrector and main OL excitation of −11.961822103 A are unchanged. The post-specimen OL trim retains the previous assumption of ideal upstream isolation. The upstream illumination has no feedback from the leakage calculation.

| Winding | Centre from tip (mm) | Imaging (A) | Diffraction camera (A) | Diffraction screen (A) |
|---|---:|---:|---:|---:|
| TL11 | 1830 | 3.005968 | 3.261931 | 3.261931 |
| TL12 | 2000 | −2.770040 | −0.584792 | −0.584792 |
| HP1 | 2090 | 3.827510 | 0 | 0 |
| TL21 | 2130 | 6.104772 | 5.749519 | 5.749519 |
| TL22 | 2210 | −4.690070 | −5.749519 | −5.749519 |
| HP2 | 2250 | 0.987069 | 0 | 0 |
| ADL | 2290 | 2.169987 | 6.454858 | 6.186817 |
| DP | 2332 | 7.613458 | 0 | 0 |

The second hexapole is clocked by 0.12678343 rad relative to the first. DP uses two winding functions at a combined angle of 0.24541028 rad. Its air-core winding has 80 equivalent turns between 4 and 7 mm radius, with axial returns tapering from 9 to 12 mm on each side. TL11 has a 31–36 mm radial shield, 39 mm overall length and two 3 mm endcaps with 4 mm inner radii. The relative permeability is 8000. The original DL, IL, P1 and P2 hardware follows this 600 mm insertion. The standalone CAD assembly has not been revised.

## Joint field and backward leakage

The [3D field solve](data/project_b5/joint/verification.json) includes both hexapoles at their actual rotation, all five transfer stages, the trim and passive objective iron on a common mesh. Nine winding loads share the same permeability operator. Their linear combination gives the simultaneous solution. The forward integrator uses the local axisymmetric and complex order-three and order-six bore terms with fringe fields. It has no equivalent Cs impulse. The backward check uses the unwindowed potential across a 1 mm interval at the specimen. The numbers are incremental contributions from the insert. The existing objective excitation and downstream lens fields are computed separately. The study omits saturation, heating, remanence, individual leads and fabrication errors.

| Signed axial field at specimen | First insert | New drives, shield removed | New drives and shield | Same drives, finer mesh |
|---|---:|---:|---:|---:|
| Imaging, nT | +69.516 | +70.420 | −1.410 | −1.411 |
| Diffraction camera, nT | +82.283 | +81.576 | +4.358 | +4.324 |
| Diffraction screen, nT | +82.224 | +81.477 | +4.251 | +4.218 |

The isolated TL11 response falls from +24.076 to +0.328 nT/A. At the new imaging excitation TL11 contributes +0.985 nT, while the remaining four transfer coils sum to about −2.395 nT. The sign reversal is a cancellation between windings.

![FEM field profiles and specimen-side leakage](data/project_b5/joint/joint.png)

## Geometric aberrations and mesh checks

The [paired ray test](data/project_b5/correction.json) recomputes the first physical pair and the joint insert from the same illumination. Signed object displacement is expressed in a co-rotating polar frame after subtracting the ideal image. For the coefficients we use 24 azimuths at each of 30 values of normalized transverse momentum u from 0.001 to 0.030. We fit odd powers through order nine to the real mean, and powers five through nine to the complex −6 term. The separate ring test uses 144 azimuths and u = sin(0.030). Its sixfold RMS is the quadrature sum of the ±6 harmonics across all radial orders.

| 300 keV axial result | First pair | New relay, DP off | New relay, DP on |
|---|---:|---:|---:|
| C30 (mm) | +0.002746 | −0.000282 | −0.000282 |
| C50 (mm) | −3.471131 | −0.000687 | −0.000687 |
| Magnitude of C56 (mm) | 1.811645 | 0.189315 | 0.009838 |
| Sixfold RMS at 30 mrad (pm) | 41.776 | 4.415 | 0.0221 |
| Total RMS at 30 mrad (pm) | 45.105 | 4.467 | 0.581 |
| Peak at 30 mrad (pm) | 58.870 | 5.266 | 0.633 |

The relay and hexapole settings account for most of the C50 change. DP primarily cancels the sixfold component. With all three multipoles off the new relay gives 31.50 nm RMS. The largest remaining on-axis harmonic at 30 mrad is +3 at 0.579 pm. The RMS reaches 2.44 pm inside the sampled cone. At a 1.536 nm object offset, the additional field-dependent RMS rises from 30.37 to 50.04 pm. At 10 nm it rises from 197.7 to 325.8 pm. A small on-axis number does not guarantee wide-field correction.

The near-zero fitted value of C50 depends on the polynomial order. Seventh, ninth and eleventh order fits give −0.01770, −0.000687 and −0.000818 mm. Halving the axial sampling interval gives 0.582 pm ring RMS. The finer FEM mesh changes the integrated DP field by 14.6%, much more than the solver residual. The [independent remesh and trim fit](data/project_b5/mesh-fit.json) holds the physical layout fixed. At unchanged currents its reduced rotating-frame matrix has A = −97,925.72 and B = +152.25 mm. Matching field integrals and restoring conjugacy alone leaves 142.95 pm RMS. Two bounded 20-evaluation refinements recover 100,000.0008×, four intermediate real images, 0.577 pm RMS and 0.636 pm peak with DP at 6.514 A. Both passes reached their evaluation budgets. This demonstrates local retunability. The current settings and sub-picometre prediction are mesh dependent.

![Axial and angular sweeps with the trim switched off and on](data/project_b5/correction.png)

## Projection modes and crossovers

The independent lab-frame Jacobian gives **100,000.0008×** in imaging, **49.99999883 mm** in camera diffraction and **49.99999936 mm** on the screen. The screen is retracted for camera runs. Diffraction uses the same physical insert with HP1, HP2 and DP off. Circularly symmetric rays at the design energy match the prescribed 30 mrad detector radius to numerical precision. Across the 1–30 mrad sweep the largest deviations are 3.776 µm on the camera and 0.860 µm on the screen.

For the [waist measurements](data/project_b5/crossovers.json), we track the same positive-current receiver arrivals across every observation plane of each open-beam run. A crossover is an interior minimum of the centred current-weighted RMS radius, with contraction in both transverse directions and shoulders at least 25% higher and 1 mm away on each side. Positions use a three-point quadratic fit to RMS squared. The [CSV](data/project_b5/crossovers.csv) also records the inversion of the input-angle correlation, angular conjugates (A = 0) and real specimen images (B = 0). The sample and final receiver are excluded. All axial coordinates in the table are in mm from the emitting tip at z = 0. The specimen is at 1599.200 mm.

| Mode | Measured RMS waists | Intermediate images | Angular conjugates |
|---|---|---|---|
| [Imaging camera](data/project_b5/imaging-projection.json) | 1709.982, 2154.516, 2694.330, 2992.203 | 1711.986, 2154.751, 2694.213, 2960.827 | 1601.898, 2094.832, 2270.791, 2719.401, 2993.784 |
| [Diffraction camera](data/project_b5/diffraction-projection.json) | 1709.982, 2169.781, 2321.803, 2882.455, 3102.442 | 1711.986, 2170.000, 2321.949, 2882.520, 3102.407 | 1601.898, 2090.000, 2250.000, 2449.161, 2917.966 |
| [Diffraction screen](data/project_b5/screen-projection.json) | 1709.982, 2169.781, 2324.515, 2904.883, 3035.777 | 1711.986, 2170.000, 2324.686, 2904.937, 3035.813 | 1601.898, 2090.000, 2250.000, 2527.896, 2941.315 |

Each joint branch has two waists from the start of the DL field at 2356.109 mm to the receiver. Including the post-objective and insert regions gives four in imaging and five in either diffraction setting. Raising the required shoulder ratio from 1.25 to 2 leaves all three counts unchanged. The even and odd observation subsets give vertex shifts below 0.00008 mm at these settings. An additional correlation sign change about 1 nm past the specimen falls inside the first observation interval and has no resolved two-sided waist. The fourth imaging waist is 31.376 mm downstream of the fourth specimen image. A finite beam carries a distribution of positions, directions and energies. The presence of a waist does not determine the image magnification, which follows from the transfer matrix at B = 0.

[HAADF diffraction](data/project_b5/haadf.json) remains a separate straight column with a 50.000000025 mm calibration. The intermediate images are at 1711.986, 2117.775 and 2421.207 mm. All 76,584 unscattered rays cross the detector plane at 2594.15 mm inside its 2 mm central hole. The active annulus records zero hits. Including central-hole rays solely to inspect the incident beam at that plane gives three waists at 1709.952, 2117.739 and 2421.137 mm. This is an envelope diagnostic and excludes Si scattering.

![Current-weighted waists and paraxial conjugates](data/project_b5/crossovers.png)

## Si [110] detector counts

The TEM runs start with the same convergent Normal B illumination. The [paired audit](data/project_b5/tem/comparison.json) uses a 0.770 nm Si [110] specimen, three current-weighted energy groups and eight source translations per group. The camera integrates the propagated wave on 2048 × 2048 pixels at 28 µm pitch. Each 1 ms exposure uses a simulated counting draw at the measured current with seed 4721. Only events landing on the sensor enter the TIFF. The 76,584 weighted open-beam rays determine the incident population and current. They are distinct from the dose drawn for each exposure.

| Mode | Objective aperture | Incident | Unresolved | Blocked | Missed | Recorded |
|---|---:|---:|---:|---:|---:|---:|
| [Imaging](data/project_b5/tem/imaging/camera.tif) | 100 µm | 4,807,221 | 217 | 8,556 | 0 | 4,798,448 |
| [Diffraction](data/project_b5/tem/diffraction/camera.tif) | 280 µm | 4,807,221 | 217 | 547 | 0 | 4,806,457 |

[Imaging events](data/project_b5/tem/imaging/camera.npz) · [Diffraction events](data/project_b5/tem/diffraction/camera.npz) · [Imaging GUI](data/project_b5/tem/camera-ui-imaging.png) · [Diffraction GUI](data/project_b5/tem/camera-ui-diffraction.png)

![Counted Si real-space exposure and convergent diffraction](data/project_b5/tem/tem_camera_modes.png)

Each run saves pixel IDs with integer multiplicities. Recounting reproduces the TIFF values and repeating the dose draw checks the landing distribution. The first insert gave 4,798,448 imaging and 4,806,461 diffraction hits. The four central imaging pixels fell from 4,040,875 to 3,974,814. Counts beyond 1 nm increased from 24,083 to 24,459. The [lateral support check](data/project_b5/tem/patch-check.json) on one source state changes the outer probability by about 0.001 when the patch doubles. This exceeds the change between exposures. The data do not establish an improvement in the Si halo.

The [three-energy angular test](data/project_b5/tem/angular-comparison.png) gives 135.17 → 127.53 pm object RMS in imaging and 0.08629 → 0.02159 µm detector RMS in diffraction at 30 mrad. The [2D wavefront reconstruction](data/project_b5/tem/pupil.png) has a worst held-out residual of 0.393 pm. The 0.022 pm sixfold ray harmonic is smaller than this uncertainty. The local pupil approximation also has up to 0.234 pixel field error. Camera sampling is 280 pm per pixel in object space. The single stationary convergent probe cannot validate the 136 pm Si doublet with that sampling. The diffraction frame shows overlapping convergent disks.

The [independent vacuum control](data/project_b5/vacuum/comparison.json) uses the same propagation and a separate draw at seed 4722. Of 4,808,099 incident electrons, 4,807,798 reach the imaging sensor and 4,808,066 the diffraction sensor. Outside the nominal 35 mrad radius, Si gives 9,427 events and vacuum gives 384.

## Full GUI ray diagrams

Each upper panel follows 64 representative open-beam paths with identical source IDs on both sides of the specimen. The census and envelope use all 76,584 hits. Cyan diamonds indicate measured post-specimen waists. Amber lines identify real intermediate images. The lower panel enlarges the illumination. The upstream geometric screening label remains independent of projector calibration and of the Si exposure.

![Imaging at the camera from emitting tip to detector](data/project_b5/Ray-Diagram-Imaging.png)

![Diffraction at the camera from emitting tip to detector](data/project_b5/Ray-Diagram-Diffraction.png)

![Diffraction from emitting tip to inserted screen](data/project_b5/Ray-Diagram.png)

[Image corrector view](data/project_b5/Image-Corrector.png) · [Imaging paths](data/project_b5/imaging-paths.npz) · [Diffraction paths](data/project_b5/diffraction-paths.npz) · [Screen paths](data/project_b5/screen-paths.npz)

## Reproduction

Select **Hard-Edge Lens FEM → Default · B · Dual-gap · Normal** with **Installed · linear, no saturation**. Retrace the default 100,000 particles. Choose the projector mode, or use **Si [110] TEM… → Current Normal B probe** for the exposures. The CLI uses the same current settings. The first physical insert remains available via `--original-insert`.

Run sequentially in the project environment with a new output path. Keep enough CPU and memory free for FEM worker admission. All fields and trajectories are rebuilt. The records linked above are outputs. Across platforms, compare calibrated scales, optical metrics and count ledgers. Exact file hashes can vary with numerical libraries and plotting backends.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$r = 'tmp/normal-b-image-joint'
$beam = "$r/gui"
& $py "$t/replay.py" $beam
& $py "$t/image_joint.py" "$r/fields" "$r/joint" configs/physics/normal_projector_joint.json
& $py "$t/image_joint_audit.py" $beam "$r/audit"
& $py "$t/image_joint_fit.py" $beam "$r/fields/nominal.npz" "$r/fields/refined.npz" "$r/mesh-fit.json"
& $py "$t/projector_trace.py" "$r/imaging" --incident $beam --mode imaging --detector camera --target 100000
& $py "$t/projector_trace.py" "$r/diffraction" --incident $beam --mode diffraction --detector camera --target 50
& $py "$t/projector_trace.py" "$r/screen" --incident $beam --mode diffraction --detector flu_screen --target 50
& $py "$t/projector_crossovers.py" $r "$r/imaging" "$r/diffraction" "$r/screen"
& $py "$t/haadf_waists.py" $beam "$r/haadf.json"
& $py "$t/whole_ray_diagram.py" $beam "$r/imaging" "$r/Ray-Diagram-Imaging.png" --imaging --image-corrector "$r/Image-Corrector.png"
& $py "$t/whole_ray_diagram.py" $beam "$r/diffraction" "$r/Ray-Diagram-Diffraction.png" --diffraction-camera
& $py "$t/whole_ray_diagram.py" $beam "$r/screen" "$r/Ray-Diagram.png"
& $py "$t/tem_camera.py" "$r/before" --illumination $beam --original-insert
& $py "$t/tem_camera.py" "$r/tem" --illumination $beam
& $py "$t/normal_camera_audit.py" "$r/comparison.json" --illumination $beam --before "$r/before" --after "$r/tem" --angular-figure "$r/angular-comparison.png"
& $py "$t/normal_camera_patch_check.py" $beam "$r/tem/imaging" "$r/patch-check.json"
& $py "$t/tem_angular_check.py" "$r/tem/imaging" "$r/pupil.png"
& $py "$t/projector_cs_vacuum.py" $beam "$r/tem" "$r/vacuum"
```
