# Normal B · finite image-side hexapoles at 300 kV

[Current joint FEM design](project_b8.md) · [Historical drives](../../configs/physics/normal_projector_3d.json) · [Magnetic cross sections](data/project_b4/hex/README.md) · [Pencil tests](data/project_b4/correction.json) · [Si camera recount](data/project_b4/tem/comparison.json) · [Reproduction](#reproduction)

The two powered hexapoles reduce the 30 mrad design-energy RMS object error from **29.2502 nm to 45.1 pm** in this relay. The same comparison over 64 energy groups gives **29.1383 nm to 140.5 pm**. The [earlier equivalent map](project_b3.md) still gives a smaller 122.2 pm energy-weighted error. These are ray displacements at a specified input angle. Resolution also depends on the illumination, specimen, projection transfer and detector sampling.

## Image-side architecture

The [CEOS CETCOR](https://www.ceos-gmbh.de/en/produkte/temcorrectors/cetcor) provides the TEM hexapole design reference. The ordering follows the image-side diagram in [Linck's CEOS workshop, slides 18–24](https://www.ceos-gmbh.de/de/grundlagen/Workshop-Beitraege/01_How-do-aberration-correctors-work-pdf.pdf#page=24). The objective feeds a first transfer pair, HP1, a second transfer pair, HP2 and an adapter before the selected-area plane. [CEOS discusses the residuals](https://www.ceos-gmbh.de/de/produkte/residualsCEXCOR) of this family, including the interaction between transfer settings, higher orders and off-axis performance.

All dimensions, materials, currents and field windows here are independent simulation choices. No proprietary mechanical drawings or factory settings were available. The insert adds 600 mm after the original objective housing and moves the selected-area aperture, DL, IL, P1, P2 and receivers downstream together. The 2.88 mm inner-radius liner continues through the insert. The four original projector lenses keep their pole and winding geometry. This option is specific to the Hard-Edge FEM Normal B linear settings below. Other targets, HAADF, legacy references, compact and nonlinear studies retain their separate columns. The standalone mechanical CAD assembly has not been rebuilt around this insert.

![Magnetic modules with physical cross sections](data/project_b4/hex/assembly.png)

| Image-side stage | From tip (mm) | Imaging (A) | Camera diffraction (A) | Screen diffraction (A) |
| --- | ---: | ---: | ---: | ---: |
| TL11 | 1830 | 3.000854 | 3.291230 | 3.291230 |
| TL12 | 2000 | −2.914777 | −0.585794 | −0.585794 |
| HP1 | 2090 | 4.565836 | 0 | 0 |
| TL21 | 2130 | 6.133274 | 5.779618 | 5.779618 |
| TL22 | 2210 | −4.978690 | −5.779618 | −5.779618 |
| HP2 | 2250 | 1.468675 | 0 | 0 |
| ADL | 2290 | 1.192199 | 6.440210 | 6.279454 |

The image-side names refer only to these seven windings. The upstream probe controls are separate. HP2 is clocked by 0.103073986 rad (5.906°) relative to HP1. Both modules have 6 × 80 turns, an 8 mm aperture, radial poles, an outer return and two endcaps. Each round lens has a 300-turn pack, 4 mm working gap, 8 mm bore and 57 mm return diameter. The simulation assumes linear iron and excludes saturation and heating.

The search started with the objective angular plane at HP1 and a unit inverted relay to HP2. Current searches on the five downstream degrees of freedom retained the requested conjugate and sign changes of B. Further nonlinear optimization varied TL11, TL12, TL21 and TL22 independently with both hexapoles and their relative angle. The resulting [HP1 to HP2 paraxial matrix](data/project_b4/aberrations.json) in the rotating frame is approximately [[−1.436, 2.709 mm], [−0.00480/mm, −0.6875]]. The two beams have different heights and the relay is deliberately asymmetric. The final winding refinement fits both coordinates at 15, 21, 26 and 30 mrad. The stored currents are one local solution. The reproduction tools start at its round-lens branch, restore conjugacy and independently recover the hexapole settings.

## Source and camera calibration

A fresh 100,000-particle launch using the default seed 1249 gave 87,662 gun exits, 76,584 C2 transmissions and 76,584 specimen arrivals. The weighted specimen current was 770.246971905 pA with 29.5582 mrad at the 95th percentile, four incident crossovers and a 100 µm C2 aperture. The source sampler, upstream fields and −11.961822103 A main objective stayed fixed. The retained post-specimen OL trim still assumes isolated downstream support. It has no separately validated compensating winding.

| Receiver | Independent lab scale | Other block | Intermediate real images in mm from tip |
| --- | ---: | ---: | --- |
| [Imaging camera](data/project_b4/imaging-projection.json) | 100000.000658× | ‖B‖ = 0.00011948 mm | 1711.986, 2152.685, 2690.342, 2960.827 |
| [Diffraction camera](data/project_b4/diffraction-projection.json) | 49.99999886 mm | ‖A‖ = 3.05 × 10⁻⁶ | 1711.986, 2170.061, 2322.479, 2874.875, 3108.168 |
| [Diffraction screen](data/project_b4/screen-projection.json) | 49.99999926 mm | ‖A‖ = 2.54 × 10⁻⁶ | 1711.986, 2170.061, 2324.107, 2902.499, 3034.314 |

Real specimen images are interior B = 0 roots in the canonical first-order position block Ar + Bu. The final imaging detector is excluded. Each scale was checked again with symmetric lab-frame rays on both axes. At 30 mrad, position errors in diffraction at design energy are 0.1040 µm on the camera and 0.00447 µm on the screen. Peak errors on the 1–30 mrad sweep are 3.76 and 1.07 µm. Camera error reaches 407.5 µm at 100 mrad. A correct paraxial camera length does not guarantee a linear far-field scale.

## 3D field and ray checks

The [3D Q1 solve](data/project_b4/hex/verification.json) resolves the closed winding source, six poles and return paths using a symmetry sector. The trajectory integrator uses the order-three bore field extracted from that numerical solution, with the leading radial correction and longitudinal fringe. Each field is tapered over the last 2 mm of a ±20 mm window. Inside a hexapole the Lorentz integrator uses mechanical direction cosines. At each boundary the round-lens flux has vanished, allowing a continuous handoff to the canonical round-lens transport. No equivalent Cs impulse is present. The five transfer-lens profiles use a shared axisymmetric FEM solve. For the separate leakage test the round stages are solved in three dimensions.

![Bore field and leakage on the original unwindowed domain](data/project_b4/hex/field.png)

The [signed radial fit](data/project_b4/aberrations.json) uses the azimuthal average of co-rotating displacement at 24 angles per radius, including linear defocus and orders through nine. C30 decreases from +1.08144 mm to +0.002746 mm. C50 changes from +2.1951 mm to −3.4711 mm. Their contributions partially cancel at 30 mrad. At this angle the dominant residual is the −6 component of the complex polar error (41.77 pm), followed by +3 (16.83 pm). The maximum radii in HP1 and HP2 are 0.0531 and 0.0710 mm.

![Angle sweeps and all-azimuth test](data/project_b4/correction.png)

| 30 mrad test on axis at 300 keV | RMS (pm) | Peak (pm) |
| --- | ---: | ---: |
| 144 azimuths, nominal | 45.11 | 58.87 |
| Axial step reduced from 0.050 to 0.025 mm | 45.10 | 58.90 |
| 3D hexapoles refined from 18,216 to 64,610 unknowns, fixed drives | 57.13 | 94.66 |
| Refined hexapoles after refit | 45.12 | 59.01 |
| [Round transfer mesh](data/project_b4/round-mesh.json) at 0.35 mm, equalized ∫B² dz, restored conjugacy | 387.61 | 594.89 |
| Same round mesh after hexapole refit | 46.03 | 68.98 |

A +0.1 mrad mechanical rotation of HP2 raises RMS to 134.0 pm. At a 1.536 nm field radius the maximum change relative to the axial result is 37.8 pm. At 10 nm it grows to 246 pm. The 64-bin test retains all current and holds all fields fixed over the measured energy distribution. The 3D FEM checks support calibration on an explicit mesh. They do not establish picometre accuracy on a manufactured apparatus.

## Backward leakage

With the long-domain 3D solve and no transport taper, [the separate HP maxima](data/project_b4/hex/driven.json) at the specimen add to approximately 1.07 × 10⁻¹⁵ T at radius 2.5 mm. Ideal symmetry enforces a zero on axis. [Coupling to passive iron](data/project_b4/hex/passive.json) changes the HP integrals by about 0.71 and 1.43 ppm in an auxiliary aligned-pole solve. That sensitivity test has a common pole meridian. Its much smaller far-field values depend strongly on mesh.

The larger contribution comes from the five round windings. The [3D tetrahedral calculation](data/project_b4/round-leakage.json) averages signed Bz over 1 mm centred on the specimen axis. It includes passive objective iron, hexapole returns and endcaps. It excludes non-axisymmetric legs, assembly errors, leads, remanence and the OL trim. The incremental field is checked separately and is not fed back into the frozen illumination. This is a superposition study with a separate passive-iron sensitivity test. A fully coupled three-dimensional solution of the entire instrument with both powered systems remains unverified.

![Signed round-lens contributions and mesh dependence](data/project_b4/round-leakage.png)

The 0.92 mm calculation gives +70.089 nT in imaging, +82.774 nT for camera diffraction and +82.716 nT for the screen. At 0.62 mm and the same outer boundary the results are +69.929, +82.575 and +82.517 nT. All three sums are dominated by TL11. The on-axis leakage from the round stages persists with HP1 and HP2 off.

## Si [110] and the independent dose ledger

The 76,584 specimen arrivals represent unequal source weights. The camera receives **simulated integer detections** after coherent propagation, pixel integration and a Poisson dose draw. An incident trajectory does not represent a single detector count. Each 1 ms exposure uses the measured 770.247 pA, three current-weighted energies and eight source translations per energy. The specimen is 0.76986 nm thick, static and elastic. The exit wave and source are common to the two projections. The physical square camera has 2048 × 2048 pixels at 28 µm. No detector blur, phonons or read noise are included.

| Exposure | Objective aperture diameter | Incident | Unresolved | Blocked | Missed | Detected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Real space](data/project_b4/tem/imaging/camera.tif) | 100 µm | 4,807,221 | 217 | 8,556 | 0 | 4,798,448 |
| [Diffraction](data/project_b4/tem/diffraction/camera.tif) | 280 µm | 4,807,221 | 217 | 543 | 0 | 4,806,461 |

[Imaging events](data/project_b4/tem/imaging/camera.npz) · [Diffraction events](data/project_b4/tem/diffraction/camera.npz) · [Imaging GUI](data/project_b4/tem/camera-ui-imaging.png) · [Diffraction GUI](data/project_b4/tem/camera-ui-diffraction.png)

![Simulated Si camera counts](data/project_b4/tem/tem_camera_modes.png)

The [recount](data/project_b4/tem/comparison.json) checks pixel IDs and multiplicities against TIFF values and repeats each dose draw for both the physical insert and a newly computed equivalent-map reference. The latter gave 4,798,448 imaging hits and 4,806,457 diffraction hits. The same imaging total hides a different distribution. The central four pixels gained 14,157 hits. The [larger lateral patch](data/project_b4/tem/patch-check.json) changes the outer fraction more than the observed difference between systems. No reduction in the Si halo can be established from these two exposures.

The [2D pupil check](data/project_b4/tem/pupil.png) samples 36 azimuths and 33 radii at each energy. It fits a scalar wavefront to the two-component displacement and checks 324 held-out directions per energy. Worst held-out RMS is 0.523 pm and the largest residual is 2.20 pm. The maximum loop mismatch of 0.954 rad and field dependence of 0.157 pixel quantify the limits of this local isoplanatic approximation. The camera's three energy groups give 135.2 pm RMS at 30 mrad. The 64-bin ray audit resolves more of the energy distribution. Diffraction uses a rotational pupil because the two HP currents are zero.

The [matched vacuum control](data/project_b4/vacuum/comparison.json) keeps the propagation distance and optical settings fixed with zero specimen potential and an independent Poisson seed (4722). Of 4,808,099 incident electrons, 4,807,798 reach the imaging camera and 4,808,069 the diffraction camera. Beyond the nominal 35 mrad radius the vacuum gives 383 counts and Si gives 9,436. This provides an independent scattering check. The image centre alone is less informative, with 84.20% of the vacuum dose and 84.06% of the Si dose in the central four pixels.

At 100,000× the image pitch corresponds to 280 pm and the Nyquist period to 560 pm. The convergent illumination gives overlapping diffraction disks. The real-space exposure shows a concentrated spot and cannot resolve the 136 pm Si doublet. The separate upstream geometric screening warning remains visible in the GUI. The projection calibration tests a different condition.

## Full GUI paths

The upper plots are captures from the FEM page for the fresh open beam. Each displayed path uses the same particle ID on both sides of the specimen. All 76,584 specimen arrivals are scored, with 64 representative paths displayed. The screen at 3314.15 mm is retracted when the camera at 3586.65 mm is used. These open-beam traces exclude specimen scattering.

![Imaging camera from emitting tip through all four intermediate images](data/project_b4/Ray-Diagram-Imaging.png)

![Diffraction camera with screen retracted](data/project_b4/Ray-Diagram-Diffraction.png)

![Fluorescent screen at the 50 mm setting](data/project_b4/Ray-Diagram.png)

[Post-objective GUI](data/project_b4/Post-Objective.png) · [Corrector GUI](data/project_b4/Image-Corrector.png) · [Imaging paths](data/project_b4/imaging-paths.npz) · [Diffraction paths](data/project_b4/diffraction-paths.npz) · [Screen paths](data/project_b4/screen-paths.npz)

## Reproduction

Use commit `ac87e9a` for the commands in this section. In the current tree pass `--original-insert` to `projector_trace.py` and `tem_camera.py` to select the unshielded pair.

In **Hard-Edge Lens FEM** select **Default · B · Dual-gap · Normal** and **Installed · linear, no saturation**. Retrace 100,000 particles. Choose a projector receiver, then open **Lens fields** for the insert. For the two specimen exposures use **Si [110] TEM… → Current Normal B probe**.

Use the project's Python environment and an unused output directory. The same illumination is passed to every step. The leakage check uses gmsh. Run the commands sequentially with sufficient CPU and memory available. See also the [hexapole solver instructions](data/project_b4/hex/README.md#reproduction). Field data in this report are outputs and are never required as runtime inputs. Compare the calibrated scales, point tests and count ledgers on another machine. Numerical libraries, sampling near a boundary and system fonts can affect low-order digits and file hashes.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$r = 'tmp/normal-b-image-3d'
$beam = "$r/gui"
& $py "$t/replay.py" $beam
& $py "$t/image_corrector_fit.py" $beam
& $py "$t/image_corrector_audit.py" $beam $r
& $py "$t/image_transfer_mesh.py" $beam "$r/round-mesh.json"
& $py "$t/image_aberrations.py" $beam "$r/aberrations.json"
& $py "$t/projector_trace.py" "$r/imaging" --incident $beam --mode imaging --detector camera --target 100000
& $py "$t/projector_trace.py" "$r/diffraction" --incident $beam --mode diffraction --detector camera --target 50
& $py "$t/projector_trace.py" "$r/screen" --incident $beam --mode diffraction --detector flu_screen --target 50
& $py "$t/image_round_leakage.py" "$r/round-leakage.json" "$r/imaging/projection.json" "$r/diffraction/projection.json" "$r/screen/projection.json" --refine --chart "$r/round-leakage.png"
& $py "$t/whole_ray_diagram.py" $beam "$r/imaging" "$r/Ray-Diagram-Imaging.png" --imaging --image-corrector "$r/Image-Corrector.png"
& $py "$t/whole_ray_diagram.py" $beam "$r/diffraction" "$r/Ray-Diagram-Diffraction.png" --diffraction-camera
& $py "$t/whole_ray_diagram.py" $beam "$r/screen" "$r/Ray-Diagram.png"
& $py "$t/tem_camera.py" "$r/before" --illumination $beam --equivalent
& $py "$t/tem_camera.py" "$r/tem" --illumination $beam
& $py "$t/normal_camera_audit.py" "$r/comparison.json" --illumination $beam --before "$r/before" --after "$r/tem"
& $py "$t/normal_camera_patch_check.py" $beam "$r/tem/imaging" "$r/patch-check.json"
& $py "$t/tem_angular_check.py" "$r/tem/imaging" "$r/pupil.png"
& $py "$t/projector_cs_vacuum.py" $beam "$r/tem" "$r/vacuum"
```
