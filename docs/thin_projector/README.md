# Thin Lens Normal projection and Si [110] detection

The GUI preview lost 504 of 1,014 specimen arrivals to the wall with the previous projection. Replaying those same exits through the new relay reduced that loss to zero. At 300 kV the physical gun, 100 µm C2 aperture, incident objective sheet and all mechanical dimensions stayed fixed. The GUI and the command-line particle calculation used the same scan calibration.

## Selecting the projection plane

Use **Thin-lens approximation → Nanoprobe Normal → Projection plane…** on the default C3 + Probe Corrector column without an energy filter. The optical target fixes the four projection lens powers. It leaves the specimen, AC and descan commands, detector insertion, readout, camera and fluorescent screen untouched. Use the individual device controls to select which planes collect electrons. A physical stop upstream can intercept rays before they reach a downstream plane.

The current calibration holds the objective exit focal length at 1.474344355758267 mm. The first real image remains at Z = 1686.9 mm in both modes. Imaging projects this conjugate to the target, with four intermediate real images and 100,000× magnification. Diffraction projects the objective back focal plane at 50 mm camera length. Only the initial Thin Normal editor starts with the descan ramp disabled. Later optical changes retain the live descan command.

The [calibration check](common-objective-reference.json) reports first-order transfer matrices at all five target settings. A fresh [1,024-ray preview](common-objective-preview.json) without specimen scattering sent 1,014 rays to the specimen. The incident positions and slopes matched exactly across settings, with no downstream wall losses. The validation tool explicitly selects each detector layout in a separate exposure. A projection switch alone keeps the current layout.

## Earlier reference captures

The captures and exposure reports below document the earlier commissioning run with separate objective exit settings and explicit receiver layouts. For the current optics rerun the validation commands below.

The captures below come from the Qt Ray Diagram widget at full axial range. Each includes Position X-Y at the selected plane. The GUI draws a representative subset. The [first-hit report](optical.json) uses all particles.

| Receiver | 50 mm diffraction | 100,000× imaging |
| --- | --- | --- |
| STEM detector stack | [DF plane at 2804.15 mm](../thin-normal-gui.png) | — |
| Camera | [Camera diffraction](camera_diffraction.png) | [Camera image](camera_imaging.png) |
| Fluorescent screen | [Screen diffraction](screen_diffraction.png) | [Screen image](screen_imaging.png) |

![Tip to camera with four intermediate images](camera_imaging.png)

## Calibration

In the old model a ray at 30 mrad could drift almost 298 mm before DL, an uncorrected displacement of about 8.9 mm. The original bore intercepted trajectories between Z = 1676.64 and 1814.06 mm. The new exit sheet represents the objective post-field inside the original objective at Z = 1600.7 mm, 1.5 mm after the specimen centre. The existing entrance sheet at Z = 1597.6999975 mm is unchanged. The commissioning run used separate equivalent powers for DL, IL, P1 and P2 with the downstream descan ramp off. Mechanical surfaces, stops and the incident scan remain active.

All Z values are measured from the emitting tip. The [input table](../../configs/operating_modes/thin_projector.toml) stores the focal lengths and the [independent calculation](../../tools/calibrate_thin_projector.py) solves them from the geometry. These are ideal thin lenses at the reference energy. The particle solver applies magnetic energy scaling per ray. No higher-order image correction or finite-element field fit is implied.

| Receiver | Z (mm) | Intermediate real image positions in imaging mode (mm) |
| --- | ---: | --- |
| Camera | 2986.65 | 1686.900, 2049.543, 2228.522, 2428.725 |
| Screen | 2714.15 | 1686.900, 2052.890, 2232.066, 2432.712 |

Real images are zeros of the complete angular-to-position transfer block B between the specimen and the final receiver. The green image marks exclude both endpoints. The pink crossover marks follow the transported beam's local RMS minima. This input produces five downstream waists in imaging and three in diffraction. The four illumination waists are upstream. The two counts answer different questions.

In the rotation-free frame, imaging gives A = −100,000 and B ≈ 0 at the receiver. The diffraction relay gives A ≈ 0 and B = −50 mm at its reference plane. D ≈ 0 keeps the angular scale at 50 mm across the STEM stack. The retracted screen is the STEM reference. Other axial positions can have a nonzero A. In particular the DF plane can show a mixed transfer with the correct angular scale. The GUI labels use the captured first-order transfer. The [production tests](../../tests/optics/test_thin_projector.py) independently check the two transverse directions, energy offsets, detector ordering, DPA aperture, wall and uncollected trajectories.

## Optical reference

A fresh 1,024-particle preview sent 1,014 particles through C2 to the specimen, giving 14.853516 µA of the 15 µA source and a geometric α95 of 30.000 mrad. Across all five receiver settings the maximum sample position and slope differences were zero for matching ray IDs. Each incident ray in this preview represents 14.6484375 nA. The [matched replay](comparison.json) also restores the previous four fields and descan setting and removes the objective exit sheet to isolate the wall loss.

| First stop or free exit | Previous rays | Calibrated rays | Calibrated current (µA) |
| --- | ---: | ---: | ---: |
| Wall | 504 | 0 | 0 |
| HAADF | 88 | 0 | 0 |
| DF | 384 | 246 | 3.603516 |
| BF | 14 | 572 | 8.378906 |
| Free exit | 24 | 196 | 2.871094 |

In each separate screen and camera exposure the inserted receiver stopped all 1,014 rays in both projection modes. With STEM receivers inserted, the nominal angular ranges are 0–15 mrad for BF, 20–40 mrad for DF and about 40–120 mrad for HAADF. The 15–20 mrad gap passes through. Rays stopped by the upstream HAADF annulus cannot also count toward DF. The optical reference contains no material scattering.

## Si [110] count test

![DF image, vacuum control and raw transverse profile](../thin_df/Si110-DF.png)

The [scan report](../thin_df/report.json) and [raw integer arrays](../thin_df/raw-counts.npz) use the GUI incident population. The 5 nm static crystal moves relative to a fixed, vacuum-registered probe. The scan covers 25 × 25 positions at 11.34 pm spacing and 1 µs per dwell. Three energy groups feed a 384 × 384 wave grid and 26 slices. Independent Poisson sampling of the outgoing two-dimensional momentum channels precedes first-hit transport. The accumulated counts describe a simulated exposure. The gun was integrated for 1,024 representative trajectories. No physical measurement was made.

The crystal sites are fixed by the CIF. The two extrema must each lie within one pixel of their nominal site and differ from the central pixel by at least five Poisson standard deviations. The raw DF image has dark atomic columns because the collection annulus overlaps the convergent disk. Bright and dark pairs are tested separately. There is no filtering, sign reversal, peak fitting or adjustment to the observed Si positions. The [refined central row](../thin_df/check-line/report.json) uses a separate seed, a 448 × 448 grid and 52 slices with finite projection.

The raw line across the pair gave **14,157,557 / 30,522,068 / 14,146,714** counts at the left column, midpoint and right column. The dark minima are 136.09 pm apart. The weaker dip relative to the midpoint is 53.62%. The refined row gave 53.12% at the same separation. Vacuum failed both bright and dark tests. HAADF produced two bright peaks with 82.31% contrast.

| Configuration | Event | Simulated electrons in 625 µs | Mean current (µA) |
| --- | --- | ---: | ---: |
| STEM | Incident on Si | 57,943,026,648 | 14.853594 |
| STEM | HAADF | 116,340,036 | 0.029824 |
| STEM | DF | 19,408,008,057 | 4.975209 |
| STEM | BF | 26,699,661,247 | 6.844412 |
| STEM | Free exit | 11,700,558,107 | 2.999418 |
| STEM | DPA aperture | 251,919 | 0.000065 |
| STEM | Outside the numerical grid | 18,207,282 | 0.004667 |
| STEM | Column wall | 0 | 0 |
| Camera diffraction | Camera | 57,924,567,511 | 14.848862 |
| Screen diffraction | Fluorescent screen | 57,924,567,447 | 14.848862 |

Of 57,808,227,411 electrons that reached the DF plane, only those intercepted by the DF ring contribute to the DF image. The plane count overlaps the receiver counts. The camera and screen rows use separate receiver configurations replaying the same Si exit channels. Neither exposure adds to the STEM budget. Both have zero wall losses. All optical paths include the DPA aperture.

Results assume unit counting efficiency, static elastic scattering, a fitted fourth-order pupil phase and angular support inferred from the transmitted rays. The wave-pupil report flags this edge as unverified. Its reconstructed α95 is 32.40 mrad, compared with the directly traced geometric 30.00 mrad. The scan excludes thermal motion, inelastic losses, detector read noise and sample damage. Counts outside the numerical grid have their own budget. The result tests column separation in this model only.

## Reproduce

Use the project interpreter in a new run directory. The tools create new outputs without replacing an existing wave calculation.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
.\.venv\Scripts\python.exe -m tools.calibrate_thin_projector --check
.\.venv\Scripts\python.exe -m tools.validate_thin_projection --npz run/incident.npz
.\.venv\Scripts\python.exe -m tools.validate_thin_df scatter run/incident.npz run/channels
.\.venv\Scripts\python.exe -m tools.validate_thin_df count run/channels run/readout
.\.venv\Scripts\python.exe -m tools.validate_thin_df scatter run/incident.npz run/refined --refine-line --seed 4722 --pixels 448
.\.venv\Scripts\python.exe -m tools.validate_thin_df count run/refined run/readout/check-line
```

The first command checks the focal lengths. The second starts at the gun and applies the same AC calibration as the Preview controller. Full outgoing channels stay in the run directory. No documentation data are used as runtime inputs. The summary and raw per-pixel counts are small enough to publish. Floating-point and shot samples can differ across numerical libraries.
