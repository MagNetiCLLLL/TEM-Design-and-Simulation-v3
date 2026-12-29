# Normal B projection at the specimen energy distribution

[Current chromatic setting and 25-position reconstruction](project_b8.md) · [Historical drives](../../configs/physics/normal_projector_band.json) · [Previous joint design](project_b5.md) · [Three-way comparison](data/project_b6/correction.json) · [128-group field check](data/project_b6/sites.json) · [Si and vacuum](data/project_b6/tem/doublet.json) · [Reproduction](#reproduction)

At **30 mrad**, the new image relay reduces the current-weighted axial RMS displacement from **133.43 to 71.78 pm**. Changing the focus of the earlier insert alone gives **69.68 pm**. The new multipoles help most off axis. At a field radius of 1.536 nm the additional RMS error falls from **50.04 to 36.64 pm**. At 25 pm per pixel the two Si [110] sites span 5.44 pixels. The recorded TEM image still has one central peak.

## Illumination and calibration

The incident settings, objective current (−11.961822 A), 100 µm C2 aperture and high tension (300 kV) are unchanged. A fresh Normal B launch with initial seed 1249 gave 100,000 emissions, 87,662 gun exits, 76,584 specimen arrivals, 770.247 pA and a 95th percentile semiangle of 29.558 mrad. The four incident waists lie at 599.035, 1034.020, 1212.033 and 1502.003 mm from the tip.

The current-weighted specimen distribution has mean 300,000.551080 eV and standard deviation 0.336700 eV. The fixed imaging calibration accounts for the source excess kinetic energy. Every energy travels through the same drives. The calculation retains the whole incident current, without filtering or per-energy refocusing. Diffraction keeps the earlier 300 keV design reference.

The independent Cartesian check gives |A| = 100,000.00087 and |B| = 0.000120 mm for imaging. Its four intermediate specimen images are roots of B. For diffraction the measured |B| is 49.99999883 mm at the camera and 49.99999936 mm at the fluorescent screen. The [waist measurements](data/project_b6/crossovers.csv) use interior minima of centred current-weighted RMS radius for rays reaching the receiver. The specimen is at 1599.200 mm. All positions below are in mm from the tip.

| Receiver | RMS waists | Intermediate images |
| --- | --- | --- |
| [Imaging camera](data/project_b6/imaging-projection.json) | 1709.982, 2157.688, 2695.705, 2993.366 | 1711.996, 2157.885, 2695.684, 2960.827 |
| [Diffraction camera](data/project_b6/diffraction-projection.json) | 1709.982, 2169.781, 2321.803, 2882.455, 3102.442 | 1711.986, 2170.000, 2321.949, 2882.520, 3102.407 |
| [Diffraction screen](data/project_b6/screen-projection.json) | 1709.982, 2169.781, 2324.515, 2904.883, 3035.777 | 1711.986, 2170.000, 2324.686, 2904.937, 3035.813 |

[Waists and conjugate planes](data/project_b6/crossovers.png) · [Crossover audit](data/project_b6/crossovers.json)

## Joint 3D FEM and the image relay

Two independent air-core hexapole trims sit at 1900 and 2045 mm inside the 600 mm relay. HX1 and HX2 use normal and skew current distributions with an 80-turn peak equivalent, radial bounds 4 to 7 mm, a uniform central 18 mm and a 3 mm end taper on each side. They operate at different conjugates upstream of the main pair. HP1 and HP2 retain their pole shoes and asymmetric clocking. The shield around TL11 and the downstream dodecapole DP are retained. All multipole drives vanish in diffraction. The unpowered air-core trim packs are magnetically equivalent to air there.

![FEM relay cross sections and drives](data/project_b6/Image-Corrector.png)

The [common 3D magnetic solve](data/project_b6/joint.json) applies 13 current loads to one linear permeability model. Periodic and antiperiodic sectors include the transfer iron, passive objective iron and both clocked hexapoles. The simultaneous solution follows by linear combination. The reported specimen leakage uses the unwindowed potential difference over a 1 mm axial interval. The signed nominal increment is **−0.806 nT** in total and **+0.991 nT** from TL11. The refined mesh gives **−0.811 nT** at fixed currents. This leakage diagnostic does not modify the incident simulation.

![Simultaneous FEM bore fields](data/project_b6/joint.png)

The [bore profiles](data/project_b6/joint.npz) include the driven fields at 0.1 mm spacing. For ray transport the code evaluates local m = 0, 3 and 6 terms with axial fringes and finite hard-edge windows. The powered objective field, ideally isolated downstream objective trim and DL, IL, P1 and P2 fields are computed separately. This is a linear insert model. It omits heating, magnetic saturation, hysteresis, lead routing and manufacturing errors. In particular DP rises from 7.61 to 46.18 A. No winding temperature or hardware feasibility is inferred.

The nominal and refined meshes contain 935,450 and 2,650,749 unknowns. The largest linear residual is below 2.3 × 10⁻¹¹. [Changing the mesh](data/project_b6/mesh-fit.json) with all currents frozen gives reduced A = −97,735.77 and B = 192.91 mm. Matching field integrals and restoring conjugacy leaves 168.51 pm axial RMS at the reference energy. Retuning on that mesh gives 100,000.00086×, four real images, 1.500 pm axial RMS and 36.591 pm additional RMS at 1.536 nm with DP at 40.10 A. The calibrated performance can be recovered on a second mesh. The fixed currents have substantial discretisation sensitivity.

## Separating focus from correction

The search adjusts the transfer stages, main hexapoles and the normal and skew quadratures of DP, HX1 and HX2. ADL and IL restore the image conjugate at each step. A damped least-squares fit uses 15, 23, 30 and 35 mrad, two translated sites at 1.536 nm and a 0.2 eV energy perturbation. A final trim at the measured mean reduces the signed mean and selected threefold and sixfold harmonics on the 30 mrad ring. An [independent repeat of the local search](data/project_b6/search.json) from the previous settings found a nearby solution at 1.343 and 36.666 pm. All image and camera results use the installed settings.

For the focus control, only the earlier downstream round-lens calibration is updated to the same mean energy. Errors are signed detector displacements from the ideal image, divided by magnification with rotation removed. Additional field error subtracts the corresponding axial error before taking the RMS. The 128 groups retain the current of every energy-sorted specimen arrival. The on-axis ring has 24 azimuths. The independent four-site field check uses 12 azimuths at each radius.

| Object-referred RMS at 30 mrad | Previous | Focus only | New |
| --- | ---: | ---: | ---: |
| Axis, 128 groups | 133.430 pm | 69.684 pm | 71.783 pm |
| Total at 0.068 nm, 128 groups | 133.448 pm | 69.720 pm | 71.801 pm |
| Total at 1.536 nm, 128 groups | 142.503 pm | 85.791 pm | 80.591 pm |
| Additional at 1.536 nm, 128 groups | 50.043 pm | 50.041 pm | 36.635 pm |
| Axis at each setting's reference energy | 0.581 pm | 5.496 pm | 1.336 pm |
| Axis at exactly 300 keV | 0.581 pm | 113.089 pm | 117.710 pm |
| Local energy slope | 206.73 pm/eV | 206.73 pm/eV | 213.58 pm/eV |

The improvement in the axial distribution comes from centring focus. The new setting gives up some on-axis performance to reduce field error. It increases the local energy slope. In a ninth-order fit at each reference energy C50 changes from −0.000687 to −0.369 mm and the positive sixth harmonic on the 30 mrad ring grows from 0.022 to 0.052 pm. Halving the axial field sampling interval gives 1.337 pm on axis and 36.634 pm additional error at 1.536 nm. The angle sweep and the coarser field check in the plot use 12 groups, which underweight variation inside each energy group.

![Energy and field tests with separate focus control](data/project_b6/correction.png)

## Camera and Si [110]

The 2048² ideal imaging chip at 3586.65 mm now uses a 2.5 µm pitch. At 100,000× the object sampling improves from 280 to **25 pm per pixel**, with a field of view reduced from 573.44 to **51.2 nm**. Diffraction retains 28 µm pixels for angular coverage. These are simulated sensor options. The model omits charge sharing, read noise, pixel saturation and detector MTF. The open-beam ray diagram keeps the full receiver housing at the same plane.

The [three-way sensor comparison](data/project_b6/tem/sensor-comparison.png) includes the old projector on both chips and the new projector on the fine chip. The fine model traces the local magnification matrix against pupil position. It propagates the coherent angular spectrum with the corresponding change of coordinates and integrates intensity over square pixels before drawing events. The maximum error on independent field samples is 0.0302 pm. This measures the transfer approximation locally, without removing physical aberrations. The pitch comparison also changes the treatment of field dependence.

The specimen is 0.770 nm of Si [110]. The [paired exposure audit](data/project_b6/tem/comparison.json) checks a stationary convergent probe, three current-weighted energy groups and eight source translations per group. Independent 1 ms shots use the measured current and seeds 4721 for Si and 4722 for vacuum. The weighted specimen rays determine the dose and incident distribution. They are separate from the simulated electron events sampled from the propagated wave. Only sensor hits contribute to the native integer TIFFs. Recounting the [imaging](data/project_b6/tem/imaging/camera.npz) and [diffraction](data/project_b6/tem/diffraction/camera.npz) pixel IDs with their multiplicities reproduces both frames.

| Si exposure | Objective aperture | Incident | Unresolved | Blocked | Missed | Sensor hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Imaging TIFF](data/project_b6/tem/imaging/camera.tif) | 100 µm | 4,807,221 | 217 | 8,556 | 0 | 4,798,448 |
| [Diffraction TIFF](data/project_b6/tem/diffraction/camera.tif) | 280 µm | 4,807,221 | 217 | 547 | 0 | 4,806,457 |

![Native camera counts for Si in imaging and diffraction](data/project_b6/tem/tem_camera_modes.png)

The [registered doublet test](data/project_b6/tem/doublet.json) uses five 50 pm squares along [001] without fitting positions to peaks. Each column must be an extremum against the midpoint and its outer flank in the raw Si frame and the matched Si/vacuum ratio, with common polarity and 5σ significance for all contrasts. The 136.09 pm separation covers 5.44 pixels. **This exposure does not resolve both columns.**

| Signal | Left flank | Left column | Midpoint | Right column | Right flank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous optics, fine chip | 13,996 | 88,242 | 621,844 | 123,324 | 44,802 |
| New optics, fine chip | 51,754 | 194,229 | 425,768 | 134,403 | 59,767 |
| [Vacuum control](data/project_b6/vacuum/comparison.json) | 46,263 | 179,463 | 430,314 | 124,314 | 53,281 |
| Si / vacuum | 1.119 | 1.082 | 0.989 | 1.081 | 1.122 |

The intense midpoint also appears in vacuum. Each column sits below the centre and above its outer flank in Si. Normalising to vacuum gives higher ratios on the outer flanks than at the columns. At the doublet radius the additional field error is only 1.62 pm against 71.80 pm total RMS. An axial ray statistic alone cannot predict two resolved peaks under this strongly peaked illumination. This test concerns one probe position and does not measure scanning HAADF resolution.

![Real-space doublet and convergent diffraction control](data/project_b6/tem/doublet.png)

Diffraction reproduces the earlier TIFF at the same seed. In the 35–45 mrad annulus Si gives 6,153 counts and vacuum 256. The transmitted and low-order diffracted disks overlap. The excess establishes scattering, while the individual disk intensities cannot be isolated from this view.

The [three-energy test](data/project_b6/tem/angular-comparison.png) yields 59.24 pm axial RMS for the new relay, below the 128-group value because it resolves less of the energy spread. Eight translation nodes underestimate the incident central 50 pm square by about 9.6% relative to integrating all registered source residuals. Increasing to 32 nodes brings the **incident** fractions closer. The camera exposures use eight nodes. The [single-state support check](data/project_b6/tem/patch-check.json) changes the probability outside 1 nm from 0.00483 to 0.00576 on doubling the specimen patch. Small changes in the outer halo remain uncertain.

[Imaging GUI](data/project_b6/tem/camera-ui-imaging.png) · [Diffraction GUI](data/project_b6/tem/camera-ui-diffraction.png) · [Angular transfer check](data/project_b6/tem/pupil.png)

## Full GUI ray diagrams

Each upper panel follows 64 representative open-beam paths with identical source IDs on both sides of the specimen. The census and envelope use all 76,584 hits. Cyan diamonds indicate measured post-specimen waists. Amber lines identify real intermediate images. The lower panel enlarges the illumination. The upstream geometric screening label remains independent of projector calibration and of the Si exposure.

![Imaging at the camera from emitting tip to detector](data/project_b6/Ray-Diagram-Imaging.png)

![Diffraction at the camera from emitting tip to detector](data/project_b6/Ray-Diagram-Diffraction.png)

![Diffraction from emitting tip to inserted screen](data/project_b6/Ray-Diagram.png)

[Image corrector view](data/project_b6/Image-Corrector.png) · [Imaging paths](data/project_b6/imaging-paths.npz) · [Diffraction paths](data/project_b6/diffraction-paths.npz) · [Screen paths](data/project_b6/screen-paths.npz)

## Reproduction

For this historical run use commit `32e0f5c`. The current projector CLI selects these older settings with `--prior-band`.

Select **Hard-Edge Lens FEM → Default · B · Dual-gap · Normal** with **Installed · linear, no saturation**. Retrace the default 100,000 particles. Choose the projector mode, or use **Si [110] TEM… → Current Normal B probe** for the exposures. The CLI uses the same current settings. Use `--prior-joint` for the previous joint relay or `--original-insert` for the first physical pair. The optional search command tests local retuning independently. It never replaces the installed settings.

Run sequentially in the project environment with a new output path. Keep enough CPU and memory free for FEM worker admission. All fields and trajectories are rebuilt. The records linked above are outputs. Across platforms, compare calibrated scales, optical metrics and count ledgers. Exact file hashes can vary with numerical libraries and plotting backends.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$r = 'tmp/normal-b-image-band'
$beam = "$r/gui"
& $py "$t/replay.py" $beam
& $py "$t/image_band_fields.py" "$r/hx"
& $py "$t/image_band_fit.py" $beam "$r/hx" "$r/search.json" --from-prior
& $py "$t/image_band_fit.py" $beam "$r/hx" "$r/mesh-fit.json"
& $py "$t/image_band_audit.py" $beam "$r/correction.json"
& $py "$t/image_band_audit.py" $beam "$r/sites.json" --field-only
& $py "$t/image_band_report.py" "$r/hx" $r
& $py "$t/projector_trace.py" "$r/imaging" --incident $beam --mode imaging --detector camera --target 100000
& $py "$t/projector_trace.py" "$r/diffraction" --incident $beam --mode diffraction --detector camera --target 50
& $py "$t/projector_trace.py" "$r/screen" --incident $beam --mode diffraction --detector flu_screen --target 50
& $py "$t/projector_crossovers.py" $r "$r/imaging" "$r/diffraction" "$r/screen"
& $py "$t/whole_ray_diagram.py" $beam "$r/imaging" "$r/Ray-Diagram-Imaging.png" --imaging --image-corrector "$r/Image-Corrector.png"
& $py "$t/whole_ray_diagram.py" $beam "$r/diffraction" "$r/Ray-Diagram-Diffraction.png" --diffraction-camera
& $py "$t/whole_ray_diagram.py" $beam "$r/screen" "$r/Ray-Diagram.png"
& $py "$t/tem_camera.py" "$r/tem" --illumination $beam
& $py "$t/tem_camera.py" "$r/tem/before" --illumination $beam --prior-joint --pitch-um 28
& $py "$t/tem_camera.py" "$r/tem/fine-control" --illumination $beam --mode imaging --prior-joint --pitch-um 2.5
& $py "$t/normal_camera_audit.py" "$r/tem/comparison.json" --illumination $beam --before "$r/tem/before" --after "$r/tem" --control "$r/tem/fine-control" --angular-figure "$r/tem/angular-comparison.png" --sensor-figure "$r/tem/sensor-comparison.png"
& $py "$t/normal_camera_patch_check.py" $beam "$r/tem/imaging" "$r/tem/patch-check.json"
& $py "$t/tem_angular_check.py" "$r/tem/imaging" "$r/tem/pupil.png"
& $py "$t/projector_cs_vacuum.py" $beam "$r/tem" "$r/vacuum" --paired-transfer
& $py "$t/tem_doublet_check.py" "$r/tem" "$r/vacuum" "$r/tem/doublet" --prior "$r/tem/fine-control" --illumination $beam
```
