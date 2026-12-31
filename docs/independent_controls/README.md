# Independent column controls

Use **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Nanoprobe Normal**. Select **Diffraction**, **Focus at screen** and **Readout → Flu screen**. Set **Sample → Amorphous carbon** once. The resulting convergent-beam pattern is a Ronchigram. Keep the film inserted and switch only **Projector → Imaging**. Then select the receiver and, if desired, open **AC scan**.

| Control | Changes | Preserves |
| --- | --- | --- |
| Sample | Material, insertion, thickness, film seed | Gun, optics, scan and receiver |
| Projector | Conjugacy and downstream lens excitation | Illumination, main objective, specimen, scan settings, aperture insertion and readout |
| Focus at | Reference plane for the lens calibration | Receiver selection |
| Readout | One physical collection surface and its acceptance | Lens excitation, conjugate plane and scan |
| AC scan | Probe position, raster and dwell time | Sample realization, projection and receiver |
| Contrast, fit or phosphor response | Presentation | Arrival counts |

[JEOL's ray diagram](https://www.jeol.com/words/emterms/20121023.052558.php) shows the two conjugacies. In transverse first-order transport, the output is A times object position plus B times input direction. Imaging suppresses B. Diffraction suppresses A by relaying the objective back focal plane through the intermediate optics. A change of receiver alone leaves both lens currents and the chosen conjugate plane fixed. A surface at another Z may see a defocused pattern at a different scale.

## Condensers and projection

Microprobe and Nanoprobe each retain their own C1, C2, C3 and Mini adjustments on the B column. The active projector belongs to the column. It keeps its signed currents, corrector, physical outlet, SA aperture, focus plane, target and camera return setting across illumination edits. Changing projection uses the same incident population, main objective and specimen. A fresh FEM session without an active relay starts with **Standard relay** for Nanoprobe or **Wide-field relay** for Microprobe. To change that selection explicitly, choose the relay and click **Calibrate**.

A new incident population invalidates old receiver data. **Lens currents held** indicates a fresh trace with the previous projection currents. An incompatible energy, main objective or geometry invalidates that result. A pending projection edit waits for the user. **Auto match** applies to a deliberate camera projection switch only. For backend runs, pass `projection_family` on the first solve and `held_projection=freeze_projection(receipt)` on the next solve at the same mode and plane. The command-line worker accepts `--projection-family` and the JSON setting in `--held-projection`.

In Thin Lens and Ideal Coil, use **Apply illumination only** and **Apply projection only** separately. The thin relay has a common main objective and separate downstream presets. Ideal Coil retains manual currents where no calibrated preset exists.

### Cross-check with two incident populations

[Beam changes at fixed projection](held-projector.json) · [Microprobe current changes in Qt](microprobe-trim.json)

The first test launched 4,096 weighted trajectories per illumination with seed 1249 and the installed meshes. Each unscattered specimen arrival continued at its own energy and current weight. The wide-field runs started with Microprobe and the standard run started with Nanoprobe. In each pair the second solve disallowed calibration. It reproduced the full transfer coefficients, mechanical stops, field, windings, first image and signed rotation. Counts in this table are numerical trajectories, independent of exposure time.

| Fixed relay and focus plane | Measured scale | Rotation | Microprobe hits / arrivals | Nanoprobe hits / arrivals |
| --- | ---: | ---: | ---: | ---: |
| Wide-field imaging, camera | 10,000.000247× | −105.337365° | 3,584 / 3,584 | 3,118 / 3,118 |
| Wide-field diffraction, screen | 49.99999977 mm | −105.337362° | 3,584 / 3,584 | 3,118 / 3,118 |
| Standard imaging, screen | 49,999.999137× | −105.337364° | 1,755 / 3,584 | 3,118 / 3,118 |

In the last row the Microprobe input was 1,865.738 pA. The grounded liner intercepted 756 trajectories carrying 1,367.110 pA and the DPA intercepted 1,073 carrying 303.515 pA. The screen received 195.113 pA, or 10.46% of the current. The unequal weights explain why the transmitted fraction of trajectories is higher. Both imaging settings formed four intermediate real images.

[Full Qt ray diagram before adjustment](column-base.png) · [Full Qt ray diagram with held lens currents](column-trimmed.png)

The second test used the actual Qt projection control and two worker processes. The screenshots show the FEM page with a 64-ray overlay from the emitter to the fluorescent screen at 3,314.15 mm. The counts include every traced specimen arrival. Two 1,024-launch Microprobe runs had 896 arrivals each. C1, C2, C3 and Mini changed together. The wide-field relay held 50,000.000137× and −105.337362° on the fluorescent screen. Hits changed from 822 to 824 and screen current from 1,040.882 to 1,063.736 pA. The maximum semiangles were 0.54691 and 0.54112 mrad. The 0.5 mrad value now serves as a reference only. Archived screenshots and files retain the previous angular labels. These runs test independent controls and geometric acceptance only. The coherent film and AC scan examples below use Nanoprobe. Manual Microprobe trims keep the current beam and disable the separate automatic Si [110] reference exposure.

## Normal B switch check

[Diffraction](diffraction.png) · [Imaging](imaging.png) · [Camera at the same imaging currents](camera.png) · [Return to diffraction with camera selected](return.png) · [DF readout](detector.png) · [GUI comparison](comparison.json)

The Qt check loaded the two freshly solved projections for the same incident beam into the session, revalidated the files and exercised the actual selectors and exposure workers. It checked that the scan centre and pitch persisted. The full ray overlays are the geometric open-beam reference to the selected calibration plane. The adjacent receiver tab shows the exposure with the film inserted. Raw counts use independent numerical landing bins on a continuous screen. A screen bin does not certify phosphor resolution.

Both screen calibrations used the same linear FEM geometry, field basis, objective, post-field cartridge, multipole and transfer windings, and incident trajectory identities. The gun emitted 100,000 weighted launches. The 76,584 specimen arrivals represent 770.246972 pA. All 76,584 geometric continuations reached the screen in each open-beam reference. Each relay has four intermediate images. The first at 1715.120466 mm differs from the fixed SA aperture plane by 0.000120 mm.

| Screen focus | Diffraction | Imaging |
| --- | ---: | ---: |
| Absolute A | 0.0000006534 | 49,999.999137 |
| Absolute B (mm) | 50.000000016 | 0.001874 |
| Rotation (°) | −105.337360 | −105.337364 |
| OL (A) | −11.961822 | −11.961822 |
| DL (A) | −6.755152 | +0.621934 |
| IL (A) | +0.612604 | +8.222040 |
| P1 (A) | −2.554156 | +1.035761 |
| P2 (A) | +4.913919 | +7.233674 |

With the 50,000× focus at Z = 3314.15 mm, the camera at Z = 3586.65 mm has local scale 92,634.37×. This off-plane scale is measured from four displaced test points. Selecting **Focus at camera** instead has a separate 100,000× and 50 mm pair. Its [independent 36-azimuth check](camera-check.json) gave 50.000000306 mm and −105.337360°. That check used test pencils. The 100,000-launch validation above used screen focus.

## AC scan and counts

[Ten individual readouts](scan.json) used the same 4 nm carbon film, film seed 731, position (+0.05, 0) nm, 100 µs dwell and shot seed 6079. Each exposure had 480,626 simulated incident electrons. The film coordinates, five exit angular spectra and four scan currents matched across all ten. Each count image was summed independently. These are alternate acquisitions with one receiver inserted at a time. Never add the rows to get a total dose.

| Readout | Z (mm) | Diffraction electrons | Imaging electrons |
| --- | ---: | ---: | ---: |
| HAADF | 3194.15 | 0 | 0 |
| Fluorescent screen | 3314.15 | 480,513 | 480,448 |
| DF | 3404.15 | 355,411 | 0 |
| BF | 3474.15 | 49,572 | 480,448 |
| Camera | 3586.65 | 480,513 | 480,448 |

Each diffraction exposure had 113 unresolved electrons and each imaging exposure had 178. No resolved current was blocked by the column in this check. Imaging places the central signal inside the DF hole. HAADF received no resolved counts at this camera length. Zero in this finite model gives no bound on an unsampled high-angle tail. The screenshots show stationary 1 s exposures, so their doses differ from the scan.

## Model limits

- The static receiver uses the beam at the current specimen. The AC tab acquires a separate exposure at each scan point. Its two saddle pairs use vacuum coil fields and first-order transport through the active axial FEM field. The 1 nm scan radius and 8 × 8 grid limit keep this a small-field model. Magnetic AC response and scan-dependent aberration changes remain unmodeled.
- Counts are seeded Poisson draws from the weighted incident current, propagated waves, physical apertures and receiver acceptance. Imaging sums waves coherently for each source mode before averaging intensities. Its local 2D phase fit covers 48 mrad here. The measured departure from a local linear field at 1 nm was about 0.05 nm.
- Diffraction uses an angular intensity map for the on-axis source. The frozen multipoles require a 2D map. For this case 48 azimuths and 65 radial knots at each of three energies cover 64 mrad. The largest midpoint error across the five surfaces was 0.000084 mm. The calibration is paraxial. There is still finite-angle distortion. Folded and unsupported bands are excluded from the signal.
- The four-drive constraint is verified for these two Normal B pairs. Other zoom bands have their own calibrations. Thin Lens Normal has a [separate fixed-objective calibration](../thin_projector/common-objective-reference.json). Ideal Coil maintains independent current settings and has no equivalent automatic calibration. The live carbon and AC workflow described here covers FEM Nanoprobe.

## Reproduction

Use new output directories. The second call reuses the first call's incident beam. The camera exposure reads the imaging projection with its focus still at the screen.

```powershell
$py = ".venv/Scripts/python.exe"
& $py -m tools.nanoprobe_total_field.projector_trace tmp/diff --mode diffraction --detector flu_screen --target 50 --record-receiver
& $py -m tools.nanoprobe_total_field.projector_trace tmp/image --incident tmp/diff-illumination --mode imaging --detector flu_screen --target 50000 --record-receiver
& $py -m tools.nanoprobe_total_field.column_receiver tmp/screen --illumination tmp/diff-illumination --projection tmp/diff --specimen amorphous_carbon --receiver flu_screen
& $py -m tools.nanoprobe_total_field.column_receiver tmp/camera --illumination tmp/diff-illumination --projection tmp/image --specimen amorphous_carbon --receiver camera
```

For the scan, set **AC scan** to one row and one column with the position and dwell above, choose each **Readout** and press **Scan**. **Frame** opens the selected exposure. The current session can reuse a previously verified projection. **Calibrate** forces a new solve.
