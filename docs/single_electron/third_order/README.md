# Ideal Coil imaging at 4,700×

At 300 kV the measured magnification increases **4.44%** from the [4,500× calibration](../fifth_order/README.md). The Nanoprobe point error at 30 mrad falls **22.19 nm** in object space. The camera footprint grows and the outermost trajectories approach the bore. In four stationary vacuum runs, every electron at the specimen reached the camera.

The same hardware serves both illumination settings and both projections. The objective has ten mirrored pairs of current groups, with 580 turns on each side. The signed currents change together across the specimen. The calibration changes the electrical distribution inside the existing coil sections and retunes the condensers separately for each illumination. All winding dimensions, turns, mechanical positions, the 100 µm C2 aperture, and the column and EELS FEM meshes and partitions stay fixed. The calculations here use Ideal Coil.

## Projection calibration

| Mode | Near-axis transfer | Lab rotation | Intermediate specimen images from tip (mm) |
|---|---|---|---|
| Nanoprobe imaging | 4699.99999× | -19.4320° | 2028.488, 2094.775, 2235.635, 2485.295 |
| Nanoprobe diffraction | 49.999999 mm | 160.5225° | 2028.487, 2094.782, 2248.290, 2528.137 |
| Microprobe imaging | 4699.99999× | -19.4302° | 2028.488, 2094.775, 2235.635, 2485.295 |
| Microprobe diffraction | 49.999999 mm | 160.5242° | 2028.487, 2094.782, 2248.290, 2528.137 |

The camera is 2,986.65 mm from the emitting tip. Opposite X and Y object points 1 nm from the axis measure imaging gain. The angular transfer uses paired X and Y tilts at 0.001 and 0.01 mrad extrapolated in squared slope. A real image requires a simultaneous sign reversal of both angular responses. The four internal conjugates exclude the specimen and camera. The rotation column uses the position matrix for imaging and the 0.001 mrad angular matrix for diffraction. Nanoprobe imaging rotation changed from −10.443° to −19.432°. Rotation was free in this search.

The diffraction camera length is 50 mm near the axis. At 30 mrad the native displacement divided by tan(0.030) is 49.98950 mm. The near-axis diffraction position gain is about 0.625 at the specimen in the laboratory frame. For a specimen in a magnetic field, a zero position coefficient in the rotating frame can coexist with a nonzero response at fixed mechanical launch angle.

## Third-order error and independent checks

| Imaging case | C3 integral (mm) | C3 ray fit (mm) | Radial C5 fit (mm) | Camera RMS at 30 mrad (mm) | Object RMS at 30 mrad (µm) |
|---|---|---|---|---|---|
| Nanoprobe previous | 49.6432 | 49.6383 | 10.87 | 6.032675 | 1.340594 |
| Nanoprobe current | 48.8286 | 48.8230 | 9.24 | 6.196516 | 1.318408 |
| Microprobe previous | 49.6420 | 49.6371 | 10.86 | 6.032530 | 1.340562 |
| Microprobe current | 48.8272 | 48.8216 | 9.23 | 6.196335 | 1.318369 |

| Nanoprobe tilt (mrad) | Previous object RMS (nm) | Current object RMS (nm) | Current tangential displacement (nm) |
|---|---|---|---|
| 1.0 | 0.0494 | 0.0485 | 0.00000 |
| 5.0 | 6.2039 | 6.1018 | 0.00005 |
| 10.0 | 49.6400 | 48.8247 | 0.00164 |
| 20.0 | 397.1408 | 390.6134 | 0.05296 |
| 30.0 | 1340.5944 | 1318.4077 | 0.39974 |

The camera receives pairs of 300 keV rays from one axial point at the specimen. We remove common translations and refer the displacements to the object using the measured gain. The fit fixes the first-order term and uses odd powers through fifth order at 0.1, 0.5, 1, 5, 10 and 20 mrad. The 30 mrad check uses separate camera traces excluded from the fit. Its RMS displacement increases at the camera even as it decreases at the specimen, because the magnification also increases. The same point test checks the Microprobe projection independently of its actual illumination cone.

The [Nanoprobe axial integral](nano-spherical-field.png) locates the change. From the specimen at 1,599.2 mm to 1,900 mm the cumulative C3 goes from 48.5485 to 46.6034 mm. The portion beyond 1,900 mm grows from 1.0948 to 2.2252 mm, leaving a net reduction of 0.8146 mm. The specimen field of the linked objective alone falls from 58.027 to 52.137 mT. The peak absolute front-to-back mismatch of the mirrored field is below 10⁻¹⁴ T. The [Nanoprobe fit](nano-spherical.png), [Microprobe fit](micro-spherical.png) and [Microprobe integral](micro-spherical-field.png) show the separate comparisons.

### Fifth order

| Imaging case | Fitted radial | Fitted tangential | Differential radial | Differential tangential | Differential magnitude |
|---|---|---|---|---|---|
| Nanoprobe 4,500× | 10.866 | 21.246 | -4.457 | 21.176 | 21.640 |
| Nanoprobe 4,700× | 9.236 | 16.589 | -4.695 | 16.357 | 17.017 |
| Microprobe 4,500× | 10.865 | 21.245 | -4.458 | 21.175 | 21.639 |
| Microprobe 4,700× | 9.235 | 16.588 | -4.696 | 16.356 | 17.017 |

All coefficients are in mm. The differential calculation expands the magnetic ray about zero launch angle through fifth order, including the angle dependence of the Larmor rotation. It uses 0.05 mm axial field sampling, quintic spline derivatives and midpoint quadrature. For Nanoprobe the tangential component falls by 22.76% while the absolute radial component grows by 5.34%. Their quadrature magnitude falls by **21.36%**. Direct derivatives of the installed annuli give 17.01715 mm at 0.05 mm and 17.01728 mm at 0.025 mm. The finite-angle radial fit includes the effect of higher terms and electric fields. Its value differs from the differential radial coefficient and the two are tracked separately.

### Focus and the near-axis electric field

| Case | Magnetic B (mm) | Electric shift (mm) | Combined B (mm) | Magnetic only (pm) | Combined (pm) |
|---|---|---|---|---|---|
| Nanoprobe Previous | 0.001493155 | -0.001494032 | -8.775139e-07 | 9.9574 | 0.0059 |
| Nanoprobe Current | 0.001889412 | -0.001890127 | -7.149504e-07 | 12.0637 | 0.0046 |
| Microprobe Previous | 0.001493155 | -0.001494022 | -8.672407e-07 | 9.9574 | 0.0058 |
| Microprobe Current | 0.001889412 | -0.001890112 | -6.994314e-07 | 12.0637 | 0.0045 |

The older magnetic-only 10 pm criterion at 30 mrad is exceeded. The magnetic calculation alone gives 12.06 pm. To isolate the difference from the native transfer, the audit computes the radial derivative from the first two rows of the captured scalar potential using the transport code's interpolation in radius squared. It integrates the first-order perturbation against the signed forward and reverse unit-slope rays. This retains the small radial gradient in the nominal vacuum table. It assumes constant kinetic energy and omits longitudinal perturbations. No force term was added to the tracer.

The regression records the separate magnetic limit of 0.002 mm in B and a combined limit of 0.1 pm in object space at 30 mrad. The native paired-ray limit remains 0.00001 mm in B. Nanoprobe gives 0.00000200 mm, equivalent to 0.013 pm for the linear term alone. This cancellation is specific to the captured field table. The picometre figures describe a linear residual extrapolated to 30 mrad. The full aberrated error at that angle is **1.3184 µm**.

### Step refinement and final focus

The native point test was repeated with the same electric and magnetic inputs at two finer integration steps. Separate calls pass the exit position, slopes, time and energy to the next interval. The 0.05 mm control uses one interval, the other two use two and four intervals respectively. The 100,000-electron runs remain at 0.05 mm. The FEM meshes do not change.

| Case | Step (mm) | Gain | Angular B magnitude (mm) | C3 fit (mm) | 30 mrad object RMS (µm) | Final zero before camera (µm) |
|---|---|---|---|---|---|---|
| Nanoprobe | 0.05 | 4699.999994 | 2.001e-06 | 48.8229913 | 1.318407729 | Outside recorded range |
| Nanoprobe | 0.025 | 4699.999993 | 7.379e-07 | 48.8229913 | 1.318407747 | 3.47 |
| Nanoprobe | 0.0125 | 4699.999992 | 9.15e-07 | 48.8229913 | 1.318407748 | 4.30 |
| Microprobe | 0.05 | 4699.999994 | 2.016e-06 | 48.8215647 | 1.318369175 | Outside recorded range |
| Microprobe | 0.025 | 4699.999993 | 7.212e-07 | 48.8215648 | 1.318369193 | 3.39 |
| Microprobe | 0.0125 | 4699.999992 | 9.005e-07 | 48.8215647 | 1.318369194 | 4.23 |

The four intermediate reversals remain within 0.001 mm of their original positions. At finer steps a further sign change appears within the last 0.01 mm at the camera, in both the previous and current designs. This is the final image plane. In the current Nanoprobe run the interpolated final focus is 4.30 µm upstream of the sensor at 0.0125 mm. The 0.05 mm path ends before this sign change and cannot locate it beyond the sensor. The sensor and the mechanical stack were left in place. Refinement changes the total object RMS by less than 0.001 nm. The four internal conjugates and the measured diffraction camera length are stable. The [measurements](measurements.json) include every detected reversal in `step_refinement`.

## Drive and upstream fields

| Mode | Lens | Previous peak (A) | Current peak (A) | Peak reduction | RMS reduction | Absolute ampere-turn reduction |
|---|---|---|---|---|---|---|
| Imaging | OL | 1,548.87 | 1,126.28 | 27.28% | 30.39% | 32.13% |
| Imaging | DL | 29.34 | 28.65 | 2.35% | 3.03% | 5.90% |
| Imaging | IL | 2,001.08 | 1,725.49 | 13.77% | 7.65% | 4.75% |
| Imaging | P1 | 1,999.96 | 1,730.26 | 13.49% | 12.14% | 7.51% |
| Imaging | P2 | 1,999.94 | 1,595.01 | 20.25% | 29.14% | 32.35% |
| Diffraction | OL | 1,548.87 | 1,126.28 | 27.28% | 30.39% | 32.13% |
| Diffraction | DL | 29.34 | 28.65 | 2.35% | 3.03% | 5.90% |
| Diffraction | IL | 2,001.08 | 1,725.49 | 13.77% | 7.65% | 4.75% |
| Diffraction | P1 | 734.66 | 629.74 | 14.28% | 12.94% | 8.36% |
| Diffraction | P2 | 1,414.86 | 1,408.03 | 0.48% | 11.57% | 15.59% |

The peak is the largest absolute physical group current. The two additional reductions use the square root of the turn-weighted mean square current and the sum of absolute ampere-turns. Reversing a winding cannot reduce these measures by cancellation. The diffraction P2 peak falls only 0.48%. Its RMS and absolute ampere-turns fall by 11.57% and 15.59%. These currents remain large. This ideal air-core model does not establish power, conductor or cooling feasibility.

![Winding excitation by mode](excitation.png)

| Projection | Channel | Previous peak (nT) | New peak (nT) | New peak z (mm) | Reduction |
|---|---|---|---|---|---|
| Imaging | P1 | 4.371 | 3.6098 | 1502.45 | 17.4107% |
| Imaging | P2 | 1.255 | 0.9777 | 1475.75 | 22.1080% |
| Imaging | P1 + P2 | 5.603 | 4.5670 | 1497.65 | 18.4886% |
| Imaging | All four | 176,106.311 | 152,996.0518 | 1599.20 | 13.1229% |
| Diffraction | P1 | 1.606 | 1.3138 | 1502.45 | 18.1708% |
| Diffraction | P2 | 0.888 | 0.8631 | 1475.75 | 2.8047% |
| Diffraction | P1 + P2 | 2.480 | 2.1627 | 1493.15 | 12.7874% |
| Diffraction | All four | 176,106.303 | 152,996.0472 | 1599.20 | 13.1229% |
| Switch | P1 | 2.765 | 2.2960 | 1502.45 | 16.9695% |
| Switch | P2 | 0.367 | 0.1146 | 1475.75 | 68.7884% |
| Switch | P1 + P2 | 3.125 | 2.4078 | 1501.40 | 22.9486% |
| Switch | All four | 3.122 | 2.4058 | 1501.35 | 22.9377% |

Peak values cover the axis from the tip to the specimen. The switch rows use the pointwise difference of the two fields before taking the peak. The static all-projector field includes the much larger common DL and IL contributions. The P1 and P2 numbers require accurate signed current ratios. With independent section errors of up to 100 ppm the worst-case specimen bounds in imaging are 171.94 nT for P1 and 66.29 nT for P2. These bounds exceed the nominal peaks. See the [field profiles](leakage.png), [leakage data](leakage.json) and [signed section currents](excitation.json).

## Full high-accuracy GUI runs

The Windows Qt batch dialog runs 100,000 fresh emissions at 15 µA in each case, using the 0.05 mm step. The specimen plane is vacuum, the beam is stationary and the camera is the only inserted receiver. The diagrams show a selection of trajectories. The following statistics use all source IDs and their weights. Each ID has one terminal component.

| Mode | α95 (mrad) | Specimen D50 (µm) | Specimen D95 (µm) | Specimen | Camera | Camera current (µA) |
|---|---|---|---|---|---|---|
| [Nanoprobe imaging](nano-imaging.png) | 28.97678 | 3.5008 | 5.6797 | 99,902 | 99,902 | 14.98530 |
| [Nanoprobe diffraction](nano-diffraction.png) | 28.97768 | 3.5011 | 5.6801 | 99,902 | 99,902 | 14.98530 |
| [Microprobe imaging](micro-imaging.png) | 0.01162 | 0.8187 | 1.8591 | 100,000 | 100,000 | 15.00000 |
| [Microprobe diffraction](micro-diffraction.png) | 0.01162 | 0.8187 | 1.8590 | 100,000 | 100,000 | 15.00000 |

| Mode | C2 stops | Post-specimen losses | 2.88 mm bore margin (mm) | 10 mm bore margin (mm) | DPA margin (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | 98 | 0 | 0.0715 | 0.1083 | 4.5440 |
| Nanoprobe diffraction | 98 | 0 | 0.0712 | 7.4688 | 5.6989 |
| Microprobe imaging | 0 | 0 | 2.8772 | 2.2208 | 4.8566 |
| Microprobe diffraction | 0 | 0 | 2.8772 | 9.9093 | 5.9868 |

At the Nanoprobe specimen in imaging, α95 moves from 29.1595 to 28.9768 mrad. D50 grows from 3.4572 to 3.5008 µm while D95 falls from 5.6837 to 5.6797 µm. The Microprobe imaging D95 falls from 1.9590 to 1.8591 µm. These changes include the incident rematch to the shared objective. The Nanoprobe beam therefore has a wider central distribution even though the projection aberration decreases.

The contact solver records wall losses. The clearance columns give the smallest sampled radial margin among camera survivors and can overestimate the clearance between nodes. Replaying the gun exits reproduces the specimen phase space. Replaying all specimen arrivals reproduces the recorded camera endpoints. Transmission here applies to an on-axis beam in vacuum. Scanning and scattering can use up the remaining margin.

### Crossovers and conjugates

| Mode | Interior RMS minima after specimen | Estimated positions from tip (mm) |
|---|---|---|
| Nanoprobe imaging | 4 | 2028.736, 2096.785, 2269.059, 2522.138 |
| Nanoprobe diffraction | 4 | 2028.734, 2096.794, 2387.284, 2534.719 |
| Microprobe imaging | 5 | 1699.306, 2034.607, 2103.578, 2271.517, 2522.236 |
| Microprobe diffraction | 5 | 1699.306, 2034.609, 2103.594, 2478.945, 2986.380 |

Each illumination has four upstream crossovers in both the signed paraxial response and the current-weighted two-dimensional envelope. The table counts interior RMS minima of the full camera cohort downstream of the specimen. They can differ from the four real intermediate images of one object point. The three-node interpolation uses at most 0.55 mm between nodes. It can miss minima close to the endpoints. A zero in one transverse view produced by Larmor rotation does not count as a waist. In Microprobe imaging the early waist of the extended beam moves from 1,690.5 to 1,699.3 mm. It is absent from the simultaneous angular reversals of an axial point.

### Beam size through the last two projectors

| Mode | Lens | z (mm) | D50 (mm) | D95 (mm) | D100 (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | P1 | 2246.9 | 0.0843 → 0.1134 | 0.1107 → 0.1497 | 0.1456 → 0.1775 |
| Nanoprobe imaging | P2 | 2449.4 | 0.7704 → 0.9182 | 1.0265 → 1.2252 | 1.0318 → 1.2318 |
| Nanoprobe diffraction | P1 | 2246.9 | 0.1408 → 0.1705 | 0.1878 → 0.2275 | 0.1888 → 0.2288 |
| Nanoprobe diffraction | P2 | 2449.4 | 0.0884 → 0.0599 | 0.2190 → 0.1683 | 0.3656 → 0.3214 |
| Microprobe imaging | P1 | 2246.9 | 0.0258 → 0.0315 | 0.0586 → 0.0714 | 0.1044 → 0.1272 |
| Microprobe imaging | P2 | 2449.4 | 0.2142 → 0.2387 | 0.4863 → 0.5419 | 0.8658 → 0.9649 |
| Microprobe diffraction | P1 | 2246.9 | 0.0389 → 0.0443 | 0.0883 → 0.1006 | 0.1572 → 0.1790 |
| Microprobe diffraction | P2 | 2449.4 | 0.0040 → 0.0065 | 0.0091 → 0.0148 | 0.0162 → 0.0263 |

| Mode | D50 (mm) | D95 (mm) | D99.9 (mm) | D100 (mm) | DPA envelope (mm) | Lost camera IDs | Gained camera IDs |
|---|---|---|---|---|---|---|---|
| Nanoprobe imaging | 13.8945 → 14.7592 | 18.5004 → 19.6772 | 18.5779 → 19.7628 | 18.5936 → 19.7833 | 2.6909 → 2.9120 | 0 | 6 |
| Nanoprobe diffraction | 1.2880 → 1.2795 | 2.9173 → 2.8986 | 4.1353 → 4.1230 | 4.3186 → 4.2983 | 0.4635 → 0.6022 | 0 | 6 |
| Microprobe imaging | 3.8824 → 3.8480 | 8.8162 → 8.7379 | 13.0186 → 12.9031 | 15.6985 → 15.5584 | 2.2683 → 2.2867 | 0 | 0 |
| Microprobe diffraction | 1.239e-06 → 1.41e-06 | 9.695e-06 → 1.788e-05 | 3.841e-05 → 6.577e-05 | 7.363e-05 → 0.0001209 | 0.0279 → 0.0264 | 0 | 0 |

Arrows compare the 4,500× and 4,700× settings and the corresponding 50 mm diffraction settings. The first table evaluates the whole transmitted population at the physical lens centres. The second uses the camera terminals and the largest sampled axis-centred envelope at the DPA. Camera diameters are twice the current-weighted radial quantile about each centroid. D100 includes all arrivals. Nanoprobe imaging camera D95 changes by +6.36%. The comparison checks source identities, weights, positions of components, aperture settings, winding dimensions, mesh identifiers and integration step. Each Nanoprobe mode gains six camera arrivals from the unchanged C2 aperture. In Nanoprobe imaging the 10 mm bore margin falls from 0.7032 to 0.1083 mm, and the tighter 2.88 mm bore has 0.0715 mm left. Microprobe diffraction camera D95 grows from 9.695 to 17.88 nm. These are geometric beam sizes before camera pixelation and point spread. See the [beam comparison](diameters.png) and [numeric values](diameters.json).

### Coupling through the source

| Illumination | Matched IDs | Imaging D50 (µm) | Fixed exit, diffraction column (µm) | Full diffraction (µm) | Full minus fixed exit (nm) |
|---|---|---|---|---|---|
| Nanoprobe | 99902 | 3.500786831 | 3.500921401 | 3.501056200 | +0.134799 |
| Microprobe | 100000 | 0.818725378 | 0.818725354 | 0.818674625 | -0.050730 |

The middle control propagates the imaging gun exits in the diffraction column using matched source IDs. The last column isolates the contribution from retracing the gun. The net Nanoprobe specimen D50 change from imaging to diffraction is +0.2694 nm.

## Run details

| Mode | Gun (s) | Column (s) | GUI (s) | Peak sampled RSS (GiB) |
|---|---|---|---|---|
| Nanoprobe imaging | 803.4 | 92.6 | 899.1 | 10.91 |
| Nanoprobe diffraction | 773.8 | 115.8 | 895.1 | 10.92 |
| Microprobe imaging | 721.5 | 94.5 | 819.1 | 10.93 |
| Microprobe diffraction | 717.6 | 112.6 | 833.6 | 10.94 |

The two projection jobs shared the workstation. Times include contention and are specific to this run. [Measurements](measurements.json) include job and particle digests, field samples, point-object tests, intermediate planes and the full-population replay summaries. The comparison uses the previous GUI terminals and re-evaluates the previous point and leakage controls. The installed settings load directly from the operating mode configuration.

The full suite ran 1,485 tests. The FEM rebuild test hit the CPU availability guard during the concurrent runs. All five package layout tests passed in isolation afterward. The opt-in GPU test skipped by default passed in the separate 89-test run with CUDA enabled.

## Reproduction

Use a clean output location on Windows with the CUDA extra available. The comparison needs the four reference jobs generated at [532f4fc](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/532f4fc69b7198eada410ab95adc9936d250f80f). Run the first block in a checkout of that revision with `$root = "tmp/previous"`. Copy that output folder to `tmp/previous` in the new checkout. Repeat the first block here with `$root = "tmp/current"`. Only the gradient audit uses the additional historical control with uniform pack currents.

```powershell
$env:PYTHONPATH = "src;.;tools/nanoprobe_total_field"
$env:OPENBLAS_NUM_THREADS = "1"
$env:TEMSIM_COIL_BATCH_CUDA = "required"
$py = ".venv/Scripts/python.exe"
$root = "tmp/current"
New-Item -ItemType Directory -Path $root -Force | Out-Null
git archive -o tmp/uniform.zip a1f82e735cc3631fcf203cf35e70fc5fb4a3d1f8:configs/operating_modes coil_projection.toml coil_illumination.toml
Expand-Archive -LiteralPath tmp/uniform.zip -DestinationPath tmp/uniform -Force
foreach ($probe in "nano_probe","micro_probe") {
    foreach ($mode in "imaging","diffraction") {
        $tag = "r" + $probe[0] + $mode[0]
        $run = "$root/$tag"
        & $py -m tools.nanoprobe_total_field.check_editor_batch_gui --method coil --probe $probe --projection $mode --stationary --camera --count 100000 --keep-gun --output $run
        if ($LASTEXITCODE) { throw "GUI run failed" }
        & $py -m tools.nanoprobe_total_field.check_coil_condenser "$run/incident.json" --run $run --replay
        & $py -m tools.nanoprobe_total_field.diagnose_coil_waists "$run/field" --probe $probe --data "$run/data"
        & $py -m tools.nanoprobe_total_field.calibrate_coil_projection "$run/projection.json" --request "$run/job.json" --check
        & $py -m tools.nanoprobe_total_field.coil_gradient_audit "$run/gradient.json" --run $run --baseline tmp/uniform --replay-all
        if ($LASTEXITCODE) { throw "Replay failed" }
    }
}
```

Run the comparisons in the 4,700× checkout. Re-evaluate the previous projection requests to include the electric term.

```powershell
foreach ($probe in "n","m") {
    $tag = "r" + $probe + "i"
    $run = "tmp/current/$tag"
    $diff = "tmp/current/r" + $probe + "d"
    $old = "tmp/previous/$tag"
    foreach ($case in $tag,("r" + $probe + "d")) {
        & $py -m tools.nanoprobe_total_field.calibrate_coil_projection "tmp/previous/$case/projection.json" --request "tmp/previous/$case/job.json" --check
    }
    & $py -m tools.nanoprobe_total_field.coil_spherical "$run/spherical.json" --projection "$run/projection.json" --baseline "$old/projection.json" --plot "$run/spherical.png"
    & $py -m tools.nanoprobe_total_field.coil_spherical_field "$run/integral.json" --request "$run/job.json" --baseline-request "$old/job.json" --plot "$run/spherical-field.png"
    & $py -m tools.nanoprobe_total_field.coil_fifth_order --request "$run/job.json" --baseline-request "$old/job.json" --output "$run/fifth.json"
    & $py -m tools.nanoprobe_total_field.coil_projector_fringe "$run/fringe.json" --imaging $run --diffraction $diff
}
& $py -m tools.nanoprobe_total_field.coil_leakage tmp/leakage.json --imaging tmp/current/rni/job.json --diffraction tmp/current/rnd/job.json --baseline-imaging tmp/previous/rni/job.json --baseline-diffraction tmp/previous/rnd/job.json --plot tmp/leakage.png
& $py -m tools.nanoprobe_total_field.coil_excitation_audit tmp/excitation.json --imaging tmp/current/rni/job.json --diffraction tmp/current/rnd/job.json --baseline-imaging tmp/previous/rni/job.json --baseline-diffraction tmp/previous/rnd/job.json --plot tmp/excitation.png
& $py -m tools.nanoprobe_total_field.coil_beam_diameter tmp/diameters.json --baseline tmp/previous --current tmp/current --plot tmp/diameters.png
```

The optional analytic derivative check uses the same imaging requests. The arrays are in mm. Each row prints the nominal interval, C3, radial C5, tangential C5 and magnitude.

```python
from pathlib import Path
import json
import numpy as np
from temsim import input_io
from temsim.editor_batch_gun import restore_job
from tools.nanoprobe_total_field.coil_fifth_order import angular_terms
from tools.nanoprobe_total_field.search_coil_spherical import basis

for root in ("previous", "current"):
    for tag in ("rni", "rmi"):
        request = Path("tmp") / root / tag / "job.json"
        state = restore_job(json.loads(request.read_bytes()))
        with input_io.input_scope(state, inherit=False):
            for step in (0.1, 0.05, 0.025):
                start, end = state.sample.z_mm, state.camera.z_mm
                n = round((end - start) / step)
                z = np.linspace(start, end, n + 1)
                fixed, coils, amps, _ = basis(state, (z[1:]+z[:-1]) / 2, include_fourth=True)
                terms = fixed + amps @ coils
                a, b, c = angular_terms(*terms, np.diff(z), np.array([0, n]), np.zeros(1), 1.)
                print(root, tag, step, a, b, c, np.hypot(b, c))
```

<details>
<summary>Reproduce the point-ray step refinement</summary>

```python
def trace(state, step):
    from temsim import input_io
    from temsim.calculation_manifest import solver_source_snapshot
    from temsim.editor_batch_job import _plan, _transport, _positions
    from temsim.physics.instrument_magnetic import active_column_events
    from tools.nanoprobe_total_field.calibrate_coil_projection import angular_crossings
    from tools.nanoprobe_total_field.coil_spherical import TILTS_MRAD
    import numpy as np
    phase=np.zeros((4+4*len(TILTS_MRAD),6))
    phase[:,4:]=9.475e-9,300000.
    phase[:4,[0,2]]=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])*1e-9
    for j,t in enumerate(TILTS_MRAD,1):
        phase[4*j:4*j+4,[1,3]]=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])*np.tan(t*.001)
    state.step_mm=step
    bounds=np.linspace(state.sample.z_mm,state.camera.z_mm,round(.05/step)+1)
    history=[]
    with input_io.input_scope(state,inherit=False),solver_source_snapshot():
        events=tuple(active_column_events(state))
        for a,b in zip(bounds[:-1],bounds[1:]):
            plan=_plan(state,a,b,events,100000)
            phase,alive,blocked,labels,z,x,y=_transport(state,plan,phase,False)
            section=slice(0 if not history else 1,None)
            history.append((z[section],x[section,4:12],y[section,4:12]))
            if b<bounds[-1] and not alive.all():
                raise ValueError(str(set(labels[~alive])))
        if not np.all(labels==state.camera.key):
            raise ValueError(str(set(labels)))
        xy=_positions(z,x,y,np.where(alive,z[-1],blocked))[:,:2]
    near=angular_crossings(*(np.concatenate(v) for v in zip(*history)), TILTS_MRAD[:2])
    trials=[]
    for j,t in enumerate([0.,*TILTS_MRAD]):
        block=xy[4*j:4*j+4]
        amp=np.tan(t*.001) if j else 1e-6
        matrix=(block[::2]-block[1::2]).T/(2.*amp)
        gain=np.linalg.norm(matrix)/np.sqrt(2.)
        row=dict(camera_hits=4,xy_transfer=matrix.tolist(),
                 max_center_shift_mm=float(np.linalg.norm((block[::2]+block[1::2])/2.,axis=1).max()))
        if j:
            row.update(tilt_mrad=float(t),angular_gain_mm=gain,rms_offset_mm=gain*amp)
        else:
            row.update(radius_nm=1.,position_gain=gain)
        trials.append(row)
    return dict(energy_ev=300000.,camera_z_mm=bounds[-1],pair_order=["+X","-X","+Y","-Y"],
                projection_trials=trials,angular_response=near)

from pathlib import Path
import json
from temsim.editor_batch_gun import restore_job
from tools.nanoprobe_total_field.coil_spherical import measure

for root in ("previous", "current"):
    for tag in ("rni", "rnd", "rmi", "rmd"):
        folder = Path("tmp") / root / tag
        mode = "imaging" if tag.endswith("i") else "diffraction"
        record = json.loads((folder / "projection.json").read_bytes())[mode]
        for step in (.05, .025, .0125):
            state = restore_job(json.loads((folder / "job.json").read_bytes()))
            pairs = trace(state, step)
            near = pairs["angular_response"]
            print(root, tag, step, near, pairs["projection_trials"][0]["position_gain"])
            if mode == "imaging":
                result = measure({"imaging": dict(record, finite_pairs=pairs)})
                print(result["rms_30_mrad_um"], result["fit_through_20_mrad"]["radial_mm"])
```

</details>

The optional search `python -m tools.nanoprobe_total_field.search_coil_spherical tmp/current/rni/job.json tmp/candidate.json --gain 4700 --pitch 0.8 --diffraction-ratios 0.364 0.883` starts from an installed state. It matches the normalized height and slope over five intervals and checks the reverse diffraction transfer with P1 and P2 scaled. It limits individual peak currents and the differential C5 magnitude, constrains P1 and P2 at three upstream positions and checks leakage over 257 design samples. The 0.8 mm quadrature is confined to the search. The physical partitions and tracking step stay fixed.

The operating point was selected after a scan from 4,540× to 4,850× and refinement of the incident and projection matches. The optional command launches a fresh local search. An additional trial from this point met the matching constraints but reached the objective iteration limit and was excluded. Each candidate still requires native refinement and full beam verification. The results establish a feasible operating point, without establishing global optimality.

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from gun to camera](nano-imaging.png)

Incident RMS waists at 527.797, 1091.163, 1184.105, 1273.549 mm from the tip. [Field and displayed paths](nano-imaging-field.png)

### Nanoprobe diffraction

![Nanoprobe diffraction from gun to camera](nano-diffraction.png)

Incident RMS waists at 527.797, 1091.163, 1184.105, 1273.549 mm from the tip. [Field and displayed paths](nano-diffraction-field.png)

### Microprobe imaging

![Microprobe imaging from gun to camera](micro-imaging.png)

Incident RMS waists at 530.833, 1071.497, 1240.955, 1502.679 mm from the tip. [Field and displayed paths](micro-imaging-field.png)

### Microprobe diffraction

![Microprobe diffraction from gun to camera](micro-diffraction.png)

Incident RMS waists at 530.833, 1071.497, 1240.955, 1502.679 mm from the tip. [Field and displayed paths](micro-diffraction-field.png)
