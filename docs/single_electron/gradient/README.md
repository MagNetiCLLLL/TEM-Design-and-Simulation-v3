# Ideal Coil at 300 kV | Shaping the field with signed winding currents

The camera relay gives **1,600× near the axis with four intermediate real images** and a **50 mm near-axis diffraction camera length**. The [earlier calibration](../relay/README.md) measured 131.46×. The present setting trades a higher electrical drive and a micrometre-scale incident spot for a 12.17-fold increase in magnification and better acceptance. The calculation establishes a working point. It does not establish a global maximum, resolve an atomic structure or qualify a coil for construction.

[Machine-readable measurements](measurements.json) · [Section ratios](../../../configs/operating_modes/coil_sections.toml) · [Shared objective and projector drives](../../../configs/operating_modes/coil_projection.toml) · [Illumination drives](../../../configs/operating_modes/coil_illumination.toml)

## Detector census

The native GUI generated a fresh deterministic population of 100,000 electrons for **each** setting, with 15 µA emission and 0.05 mm high-accuracy integration. All four runs used the same source law. Each run tracked the full population in batches. The display shows a subset by source ID. The scan and descan were stationary, the specimen plane was in vacuum, and the pixelated camera at 2986.65 mm was the only inserted receiver. Neither a scattering sample nor a downstream artificial focus was used.

| GUI capture | At specimen | µA | α95 (mrad) | D50 (µm) | D95 (µm) | At camera | µA |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Nanoprobe imaging](nano-imaging.png) | 99,922 | 14.98830 | 29.86565 | 8.9068 | 15.0369 | 99,922 | 14.98830 |
| [Nanoprobe diffraction](nano-diffraction.png) | 99,922 | 14.98830 | 29.86404 | 8.9182 | 15.0650 | 99,922 | 14.98830 |
| [Microprobe imaging](micro-imaging.png) | 100,000 | 15.00000 | 0.04359 | 2.7291 | 6.1966 | 100,000 | 15.00000 |
| [Microprobe diffraction](micro-diffraction.png) | 100,000 | 15.00000 | 0.04359 | 2.7288 | 6.1962 | 100,000 | 15.00000 |

The semiangle includes 95% of the specimen current about its chief direction. D50 and D95 are geometric diameters about the weighted centroid. The checks below compare the terminal device of every unique source ID with its specimen arrival flag. The incident replay starts at the recorded gun exits. The post-specimen replay starts with each arrival's original position, velocity direction, flight time and kinetic energy. Both use the physical bore and aperture checks. Positive margins refer to saved trajectory nodes and can overestimate the continuous minimum clearance.

| Illumination and relay | C2 stops | Other pre-specimen stops | Post-specimen losses | Camera cohort α95 at specimen (mrad) | Camera r95 (mm) |
|---|---:|---:|---:|---:|---:|
| Nanoprobe imaging | 78 | 0 | 0 | 29.86565 | 8.636715 |
| Nanoprobe diffraction | 78 | 0 | 0 | 29.86404 | 1.491744 |
| Microprobe imaging | 0 | 0 | 0 | 0.04359 | 4.957697 |
| Microprobe diffraction | 0 | 0 | 0 | 0.04359 | 0.000030 |

| Illumination and relay | 2.88 mm bore clearance (mm) | 10 mm bore clearance (mm) | DPA clearance (mm) | Largest replay endpoint discrepancy (mm) |
|---|---:|---:|---:|---:|
| Nanoprobe imaging | 0.8137 | 1.3236 | 4.4953 | 0 |
| Nanoprobe diffraction | 0.8138 | 7.7590 | 5.6651 | 0 |
| Microprobe imaging | 2.8665 | 1.1714 | 4.4747 | 0 |
| Microprobe diffraction | 2.8665 | 9.7429 | 5.9559 | 0 |

The earlier uniform drive lost 5,224 and 5,226 Nanoprobe electrons after the specimen in imaging and diffraction, respectively. Those values refer to the earlier operating points. They include different incident distributions. The C2 diameter remains 100 µm.

## Magnetic field and excitation

![Objective and projector field and gradient from the Nanoprobe imaging request](gradients.png)

Each original pack keeps its radii, axial length, centre, turn density and total turns. The model assumes electrical access to separate groups of turns with reversible current supplies. A continuous two-terminal winding would require taps and additional drive electronics. Current limits, heat removal, lead routing and power-supply tolerances have not been qualified. The signed multipliers are fixed across the four settings. Positive and negative signs specify opposing ampere-turns. The magnitude of a master drive is the maximum section current.

| Coil | Axial groups per pack | Turns per group | Master in imaging (A) | Master in diffraction (A) |
|---|---:|---:|---:|---:|
| OL (each pack) | 10 | 58 | 249.992984975 | 249.992984975 |
| DL | 6 | 60 | -273.467700701 | -273.467705202 |
| IL | 9 | 72 | 76.354795599 | 76.354795599 |
| P1 | 6 | 72 | -97.906709452 | -70.041163772 |
| P2 | 9 | 72 | 233.999652370 | 142.079102525 |

The objective has two 580-turn packs. The ratios are ordered outward from the specimen, with mirrored axial order between the two packs. Their fields extend through the specimen and contribute to both illumination and projection. All upstream and downstream lens tails remain in the total field. The recorded objective contribution is mirror-symmetric, while the total field can be asymmetric. The lens drives retain independent user edits when switching either side of the instrument.

For a fixed winding geometry the signed sum of the individual group fields gives the on-axis field. Opposite currents suppress broad tails while retaining steeper transitions. In the co-rotating paraxial equation, `y″ = −k² y` with `k = e Bz / (2p)`, changing the current sign of an isolated lens does not reverse its focusing power. Overlapping, counter-driven sections change the **shape** of the net field before squaring. The table uses each group's own field. The measured transfer uses the whole column.

| Nanoprobe imaging field | Objective peak (T) | Objective peak gradient (T/m) | Projector peak (T) | Projector peak gradient (T/m) |
|---|---:|---:|---:|---:|
| Previous uniform | 0.06184 | 0.7015 | 0.15139 | 2.1930 |
| Uniform, matched absolute ampere-turns | 0.40004 | 4.5375 | 0.36557 | 5.6181 |
| Signed sections | 0.11588 | 3.6939 | 0.23722 | 6.6512 |

The matched uniform control distributes the same sum of absolute ampere-turns over each original coil and retains the sign of its net excitation. The objective gradient exceeds the previous operating point but is lower than the matched uniform peak. The shaped objective produces a narrower field near the specimen and weaker broad focusing across the pack. Its peak gradient per peak tesla rises from 11.34 to 31.88 inverse metres. The projector group also exceeds the matched uniform peak gradient. The matched uniform drive is a field comparison only. It is not a calibrated image relay. The original uniform-winding magnification bound cannot be applied to these signed profiles.

The uniform 15 A reference uses 17,400 absolute ampere-turns on the objective. The shaped setting uses 112,553 absolute ampere-turns and 26,143 net ampere-turns. Large opposing currents increase drive requirements. The comparison does not imply an efficiency gain at fixed electrical power.

To check for a return of the dense waist train, a separate diagnostic launches a unit radial displacement with zero meridional slope at 1320 mm. The historical 1591.529 A uniform objective produces 166 radial zeros through 1860 mm. The new operating point produces three in that interval, with all other drives fixed at Nanoprobe imaging values. The respective shortest local half-turn lengths are 2.01 and 47.43 mm. This test has its own entrance condition. Each of the four full gun populations has four intermediate incident RMS minima, listed below the captures.

## Projection and aberrations

| Illumination and relay | Measured near-axis transfer | Lab rotation | Intermediate imaging planes, z from tip (mm) |
|---|---:|---:|---|
| Nanoprobe imaging | 1599.999131× | -24.2729° | 1789.489, 1924.823, 2146.174, 2474.252 |
| Nanoprobe diffraction | 49.999999 mm | 120.9075° | — |
| Microprobe imaging | 1600.007529× | -24.2787° | 1789.487, 1924.824, 2146.174, 2474.252 |
| Microprobe diffraction | 49.999999 mm | 120.9017° | — |

Opposite ±X and ±Y position probes at 1 nm determine magnification. The diffraction length uses 0.001 mrad probes. A second tilt at 0.01 mrad removes the leading spherical term when locating simultaneous reversals of both components of the tilt response. Each measured image plane is a conjugate of the specimen. A plotted crossing along one direction, or a minimum of the incident RMS radius, measures something different. These checks use the original nonlinear transport at 300 keV, including contact checks.

| Illumination and relay | 30 mrad test rays at camera | RMS camera radius (mm) | Object equivalent in imaging (µm) or effective diffraction length (mm) |
|---|---:|---:|---:|
| Nanoprobe imaging | 4/4 | 5.06092 | 3.16308 |
| Nanoprobe diffraction | 4/4 | 1.49822 | 49.92562 |
| Microprobe imaging | 4/4 | 5.06048 | 3.16278 |
| Microprobe diffraction | 4/4 | 1.49822 | 49.92563 |

The high-angle response limits usable resolution. A near-axis 1,600× transfer is not a claim of undistorted imaging at 30 mrad. The 30 mrad probes in the Microprobe rows are independent stress tests. The Microprobe beam itself has a much smaller semiangle.

### Calibration procedure

1. Evaluate annular winding contributions on axis. Use a common current vector for the two objective packs. Search over signed section currents with a multi-interval shooting calculation for the radial transfer. Limit the unwrapped phase advance and the peak angular response to avoid trains of waists and excessive radii in the narrow bore.
2. Match the incident radial slope, C2 acceptance and fourth crossover. Include the original energy and angular distributions of the gun. Refit the four projector drives with the resulting magnetic tails. Solve the near-axis diffraction constraint with P1 and P2. Re-match the Microprobe incident drives while preserving the projection matrices.
3. Reject candidates that only pass the near-axis transfer test. A 2,000× candidate predicted about 16.3 mm camera radius at the edge of the accepted Nanoprobe distribution in a reduced nonlinear screening calculation. The wide bore has a 10 mm radius. Only the selected 1,600× operating point received the four full GUI runs.
4. Refine the imaging DL drive with symmetric tilt probes through the native camera transport. The initial paraxial fit placed the native terminal conjugate about 0.387 mm before the sensor. The final drive changes by about 4.50 µA. The residual near-axis angular response is below 0.00001 mm at the camera. The recorded small-angle transfer and the separate paraxial estimate are both available in the measurements.

## Computation and reproduction

| GUI run | Gun (s) | Column (s) | GUI (s) | Peak sampled RSS (GiB) | Paths plotted |
|---|---:|---:|---:|---:|---:|
| Nanoprobe imaging | 704.7 | 166.8 | 877.1 | 11.02 | 96 |
| Nanoprobe diffraction | 712.9 | 163.1 | 881.0 | 10.99 | 96 |
| Microprobe imaging | 752.9 | 87.6 | 844.6 | 10.90 | 96 |
| Microprobe diffraction | 725.2 | 122.2 | 850.8 | 10.86 | 96 |

Times include concurrent runs and background verification. The gun batches use process-local specializations of the same discrete-gradient integrator. Binding the thin and copper field functions at the entry points keeps transient dispatcher identities out of persistent cache keys. Some Numba installations will compile these entry points in each worker and issue a warning about dynamic globals. The integrator and crossing checks retain the original arithmetic. The full GUI run separately verifies the fixed column, projector and EELS mesh identities. Ideal Coil uses annular windings and does not remesh the FEM models.

Run the following from the repository root with the test environment installed. Choose a new output directory for each attempt. CUDA was required for the reported column runs. The two historical TOML files supply only the uniform control currents for the field comparison. They are never read by the live instrument.

```powershell
$env:PYTHONPATH = "src;.;tools/nanoprobe_total_field"
$env:TEMSIM_COIL_BATCH_CUDA = "required"
$py = ".venv/Scripts/python.exe"
New-Item -ItemType Directory -Path tmp -Force | Out-Null
git archive -o tmp/coil-uniform.zip a1f82e735cc3631fcf203cf35e70fc5fb4a3d1f8:configs/operating_modes coil_projection.toml coil_illumination.toml
Expand-Archive -LiteralPath tmp/coil-uniform.zip -DestinationPath tmp/coil-uniform
foreach ($probe in "nano_probe","micro_probe") {
    foreach ($mode in "imaging","diffraction") {
        $run = "tmp/coil-audit-$probe-$mode"
        & $py -m tools.nanoprobe_total_field.check_editor_batch_gui --method coil --probe $probe --projection $mode --stationary --camera --count 100000 --keep-gun --output $run
        if ($LASTEXITCODE) { throw "GUI batch failed" }
        & $py -m tools.nanoprobe_total_field.check_coil_condenser "$run/incident.json" --run $run --replay
        & $py -m tools.nanoprobe_total_field.diagnose_coil_waists "$run/field" --probe $probe --data "$run/data"
        & $py -m tools.nanoprobe_total_field.calibrate_coil_projection "$run/projection.json" --request "$run/job.json" --check
        & $py -m tools.nanoprobe_total_field.coil_gradient_audit "$run/gradient.json" --run $run --baseline tmp/coil-uniform --replay-all --plot "$run/gradients.png"
    }
}
```

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from emitting tip to camera](nano-imaging.png)

[Axial field and displayed envelope](nano-imaging-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 527.586, 1114.061, 1277.268, 1368.532.

### Nanoprobe diffraction

![Nanoprobe diffraction from emitting tip to camera](nano-diffraction.png)

[Axial field and displayed envelope](nano-diffraction-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 527.585, 1114.061, 1277.269, 1368.532.

### Microprobe imaging

![Microprobe imaging from emitting tip to camera](micro-imaging.png)

[Axial field and displayed envelope](micro-imaging-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 545.599, 1195.120, 1355.801, 1515.548.

### Microprobe diffraction

![Microprobe diffraction from emitting tip to camera](micro-diffraction.png)

[Axial field and displayed envelope](micro-diffraction-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 545.598, 1195.123, 1355.804, 1515.674.
