# Si [110] with nonlinear projector fields

The 300 kV camera and HAADF studies below use the full coupled B–H response of **DL, IL, P1 and P2**. Both projector designs keep the incoming objective field fixed at the specimen. A separate [Mini and objective study](data/mini_nonlinear/README.md) tests that boundary assumption. Its different field has not been inserted into these exposures.

## Open the examples

Go to **Ray Diagram → Column Rays → Hard-Edge Lens FEM** and choose a **Projector**. The Si [110] TEM and HAADF dialogs inherit this choice and also have their own selector.

- **Installed · linear, no saturation** retains the earlier reference and remains the default.
- **Compact poles · linear, no saturation** uses the same fixed material coefficients in the compact geometry. See the [shape comparison and separate linear count images](projector_shape.md).
- **Installed · nonlinear B–H** uses the downstream geometry in the FEM recipe. The 10,000× imaging check, 500 mm camera diffraction and 50 mm HAADF calibration passed. The tested imaging branch did not reach 400,000×. No maximum achievable magnification has been established.
- **Compact poles · nonlinear B–H design trial** uses four redesigned magnetic circuits. At the default settings the two TEM modes and the full-bandwidth HAADF scan load their own count records. Changes to the dose, lens model or target clear incompatible examples. **Run exposure** and **Run scan** perform a fresh calculation.

![Si [110] compact projector count images](data/projector_bh/compact/tem_camera_modes.png)

Each TEM exposure uses the same coherent Si exit wave and simulated dose of 1,830,160 incident electrons. The 30 µm objective aperture passes 10.833 mrad in imaging. In diffraction the aperture is retracted and the liner limits acceptance to 19.982 mrad. The simulated camera uses ideal pixels. Its integer events were recounted against the TIFFs and the seeded dose was repeated. The three indexed reflections in the compact diffraction image are within 0.05 camera pixel of their projected positions.

| Design and setting | Count record | Calibration |
|---|---|---|
| Compact, TEM imaging, 400,000× | [1,595,570 hits, TIFF](data/projector_bh/compact/tem_imaging/camera.tif) | [Field, transfer and dose](data/projector_bh/compact/tem_imaging/camera.json) |
| Compact, TEM diffraction, 500 mm | [1,805,179 hits, TIFF](data/projector_bh/compact/tem_diffraction/camera.tif) | [Field and reflections](data/projector_bh/compact/tem_diffraction/camera.json) |
| Installed, TEM diffraction, 500 mm | [1,805,182 hits, TIFF](data/projector_bh/nonlinear/tem_diffraction/camera.tif) | [Field and reflections](data/projector_bh/nonlinear/tem_diffraction/camera.json) |
| Compact, HAADF, 50 mm | [39,733 hits, 40.01–124.32 mrad](data/projector_bh/compact/si110_hits_relay/si110.png) | [Recount](data/projector_bh/compact/si110_hits_relay/audit.json) |
| Installed, HAADF, 50 mm | [39,941 hits, 39.98–122.67 mrad](data/projector_bh/nonlinear/si110_hits_relay/si110.png) | [Recount](data/projector_bh/nonlinear/si110_hits_relay/audit.json) |

The two scans use the same input population, 60 µm C2 aperture, three energy bands and 17 × 17 raster. Equal seeds hold the exit-channel draws fixed. Each received count is selected from a projected channel by physical interception, sensor-plane radius and annulus geometry. The files include integer counts for all loss categories. See the [compact scattered paths](data/projector_bh/compact/si110_hits_relay/haadf_paths.png) and the [installed scattered paths](data/projector_bh/nonlinear/si110_hits_relay/haadf_paths.png).

Both scans used 80,666,217 incident electrons. Both resolved the two nominal Si columns as local maxima. The midpoint intensity falls 73.86% below the weaker column in the compact scan and 74.04% in the installed scan. Repeating the compact scan with the same seed produced identical channel records in all three bands.

## Why the magnet redesign matters

![Nonlinear hard-edge fields and projector sections](data/projector_bh/projector_bh.png)

At the old 400,000× linear currents, moving to the installed nonlinear projector model reduces the P2 axial peak from 1.457 T to 0.331 T. The off-diagonal transfer block B reaches 8,725 mm. This setting no longer forms a focused image. The solid curves show field values inside the hard-edge transport windows. The lower panels show the full local magnetic circuit before windowing. White contours follow magnetic flux and are normalized separately for each panel. See the [mesh, windings, field peaks and transport results](data/projector_bh/study.json) and [arrays](data/projector_bh/field_maps.npz).

The compact design preserves each gap centre and the 85 mm outer radius. It uses a 10.75 mm bore around the 10 mm liner, a 6 mm gap, a tapered pole with a 35 mm shank radius, two 15 mm thick returns, and a 480-turn pack between radii 39 and 66 mm over 64 mm in z. The four returns fit without touching one another. The largest mean pack current density in the 400,000× solution is 4.14 A/mm². Wire fill, cooling, insulation, supply ratings, hysteresis and manufacturing tolerances remain unverified. No physical manifest is overwritten.

| Configuration | DL (A) | IL (A) | P1 (A) | P2 (A) |
|---|---:|---:|---:|---:|
| Installed nonlinear imaging at 10,000× | 6.492 | 12.257 | 28.023 | 13.902 |
| Installed nonlinear diffraction at 500 mm | 7.164 | 14.658 | 3.455 | 29.428 |
| Installed nonlinear HAADF at 50 mm | 7.356 | 9.631 | 13.168 | 0.340 |
| Compact imaging at 400,000× | 2.883 | 14.683 | 13.893 | 14.893 |
| Compact diffraction at 500 mm | 3.473 | 5.638 | 8.546 | 10.557 |
| Compact HAADF at 50 mm | 2.421 | 3.080 | 8.154 | 9.194 |

## Numerical checks

The nonlinear axisymmetric solve uses the original P1 triangular curl and three integration points per element. It solves all winding drives together. Each current change requires a new magnetic equilibrium. The tangent matrix supplies a local sensitivity for the optical correction. The final tracer accepts only the solved currents. The archived 3-D objective is isolated from the projector circuit. The downstream windows use the union of the four supports, retaining mutual coupling inside it. On the installed assembly, extra integration nodes resolve the strong changes at each hard edge.

Materials are selected by the actual recipe, with their stored curve identities checked. The DL through P2 and Mini/OL sections use ARMCO pure iron. The solver also tests PERMENORM in a separate two-material numerical check. Trial Newton steps can exceed the interpolation range, but a final out-of-range solution is rejected. The nonlinear projection solver is confined to the FEM method. No settings from the ideal coil or thin-lens models enter the solve.

The [compact grid check](data/compact_convergence.json) resolves the fields and recalibrates at each mesh pitch. Both runs passed the conjugacy check and independent positive/negative ray pencils on both axes.

| 400,000× compact design | 0.500 mm | 0.375 mm |
|---|---:|---:|
| Peak material induction | 2.5283 T | 2.6280 T |
| C30, object space | +1.1078 mm | +1.1245 mm |
| C50, object space | +9.917 mm | +6.431 mm |
| Cc, positive underfocus | +1.97137 mm | +1.97136 mm |

C30 changed by 1.51% and C50 by 35.16%. C50 contributes under 0.009 rad at this pupil edge, but the coefficient is still sensitive to the grid. Both material peaks fall below the 2.77937 T tabulation limit. The fitted values describe the current simulation and do not establish convergence or hardware calibration.

## Incoming probe and symmetry

The separate [probe study](data/probe_aberrations.json) and [first through fifth order coefficients](data/probe_aberrations.csv) use fresh angular launches in the 3-D relay field. The 16,384-launch run yielded 2,258 sample arrivals, a 66.11 pm intensity FWHM and a 17.331 mrad 95% power semiangle. The higher-order fitted coefficients remain sampling sensitive. The saved HAADF comparison intentionally uses the original 4,096-launch population so the downstream optics can be compared at fixed illumination.

These effective STEM probe coefficients describe the most populated energy band of the 16,384-launch run (1,020 rays, mean 300,000.271 eV). The other bands contain 840 and 398 rays. Each term uses the wave-aberration factor αⁿ⁺¹/(n+1) with α in radians. Round terms carry a sign. The other entries give magnitudes, with azimuths in the CSV. The TEM object-space coefficients above describe a separate optical path.

| Order | Unit | Fitted coefficients in band 0 |
|---|---|---|
| 1 | nm | C10 +4.791, C12 2.394 |
| 2 | nm | C21 314.8, C23 265.1 |
| 3 | µm | C30 −13.09, C32 4.008, C34 0.327 |
| 4 | µm | C41 4.381, C43 485.1, C45 0.398 |
| 5 | mm | C50 +25.30, C52 7.788, C54 1.212, C56 11.48 |

The CSV reports sampling sensitivity by leaving out one source parent at a time. The resulting scale is 2.00 µm for C30 and 5.85 mm for C50 in this band. Several angular terms have a sensitivity larger than their fitted magnitude. These values cannot establish a correction setting on their own.

The single-electron check compares 96 opposite launches at two emission positions and two energies. Of these, 54 pairs reach the sample and 42 are intercepted at C2. No unmatched loss occurred. Hexapole fields can break inversion symmetry. Rotating the field together with the launch gave a maximum sampled path discrepancy of 0.455 pm.

The independent Mini/OL trial recovered one gun crossover and six in the column with 216 turns and 72 A, after retuning TL12. Its objective field at the sample was −0.739 T, far below the fixed −2.495 T used in the cameras. The Mini trial therefore needs its own post-specimen calibration before any whole-column nonlinear imaging claim. Its winding-average current density and small B–H margin require further design work.

## Reproduce

Run in the project environment with new output paths. The compact flag selects the geometry and the nonlinear flag activates B–H curves. Omitting both flags preserves the original linear pipeline.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
& $py "$t/projector_bh_study.py" tmp/bh-study
& $py "$t/plot_projector_bh.py" tmp/bh-study
& $py "$t/compact_convergence.py" tmp/compact-grid.json
& $py "$t/probe_aberrations.py" tmp/paired-probe.json
& $py "$t/tem_camera.py" tmp/bh-tem --mode both --nonlinear-projector --compact-projector
& $py "$t/tem_camera.py" tmp/bh-installed-dp --mode diffraction --nonlinear-projector
& $py "$t/si110_image.py" tmp/bh-scan --trace docs/nanoprobe/data/si110_hits_relay --variant neither --nonlinear-projector --compact-projector
& $py "$t/si110_image.py" tmp/bh-installed-scan --trace docs/nanoprobe/data/si110_hits_relay --variant neither --nonlinear-projector
```
