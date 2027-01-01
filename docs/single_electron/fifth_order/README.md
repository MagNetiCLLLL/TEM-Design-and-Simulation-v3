# Ideal Coil imaging at 4,500×

At 300 kV the new calibration raises imaging magnification by **12.5%** over the [4,000× working point](../balanced/README.md). The two illumination modes share the same objective and the same four projector windings. Both form four intermediate real images. The near-axis diffraction camera length remains **50 mm**.

For Nanoprobe imaging, the differential fifth-order coefficient magnitude falls **84.8%**. The 30 mrad object-space error improves by **8.82 nm**. The third-order term still accounts for nearly all of that error. The camera D95 of the complete beam falls **4.60%**. Every electron reaching the specimen plane continues to the camera in all four new runs.

[GUI results and numerical checks](measurements.json) · [Beam diameters](diameters.json) · [Reverse fields](leakage.json) · [Illumination currents](../../../configs/operating_modes/coil_illumination.toml) · [Objective and projector currents](../../../configs/operating_modes/coil_projection.toml) · [Winding ratios](../../../configs/operating_modes/coil_sections.toml)

## Projection and specimen conjugates

| Mode | Near-axis transfer | Lab rotation | Intermediate specimen images from tip (mm) |
|---|---|---|---|
| Nanoprobe imaging | 4500.00000× | -10.4434° | 2029.031, 2097.965, 2237.050, 2489.015 |
| Nanoprobe diffraction | 49.999999 mm | 169.4789° | 2029.030, 2097.968, 2249.630, 2543.334 |
| Microprobe imaging | 4500.00000× | -10.4420° | 2029.031, 2097.965, 2237.050, 2489.015 |
| Microprobe diffraction | 49.999999 mm | 169.4803° | 2029.030, 2097.968, 2249.630, 2543.334 |

The camera is at 2,986.65 mm from the tip. The position matrix uses opposite X and Y object points at a radius of 1 nm. The angular response uses opposite tilts at 0.001 and 0.01 mrad, extrapolated in squared slope. Both transverse angular responses must reverse together at each real image. The imaging transfer from angle to camera position has a residual of about 0.0000014 mm. An independent paraxial integration gives 0.001493 mm, equivalent to 9.96 pm in object space at 30 mrad and 4,500×. Both tests are enforced separately.

The diffraction position term in the rotating frame is below 10⁻¹⁰. In the laboratory frame the immersed specimen adds a position term. At 30 mrad, the Nanoprobe diffraction test gives 49.9903 mm from the measured displacement divided by tan(0.030). The fitted rotation in imaging changes from −22.53° to −10.44° for Nanoprobe. This search left orientation free. The object-space calculation inverts the measured matrix, including its rotation.

## Spherical aberration from specimen to camera

![Object-space displacements from pairs of camera arrivals](nano-spherical.png)

| Imaging case | C3 integral (mm) | C3 ray fit (mm) | Radial C5 fit (mm) | Camera RMS at 30 mrad (mm) | Object RMS at 30 mrad (µm) |
|---|---|---|---|---|---|
| Nanoprobe previous | 49.8504 | 49.8459 | 146.87 | 5.397668 | 1.349417 |
| Nanoprobe current | 49.6432 | 49.6383 | 10.87 | 6.032675 | 1.340594 |
| Microprobe previous | 49.8549 | 49.8504 | 146.89 | 5.398150 | 1.349537 |
| Microprobe current | 49.6420 | 49.6371 | 10.86 | 6.032530 | 1.340562 |

| Nanoprobe tilt (mrad) | Previous object RMS (nm) | Current object RMS (nm) | Current tangential displacement (nm) |
|---|---|---|---|
| 1.0 | 0.0496 | 0.0494 | 0.00000 |
| 5.0 | 6.2303 | 6.2039 | 0.00007 |
| 10.0 | 49.8612 | 49.6400 | 0.00213 |
| 20.0 | 399.2375 | 397.1408 | 0.06803 |
| 30.0 | 1349.4170 | 1340.5944 | 0.47941 |

These are 300 keV geometric tests from a point on the specimen axis. Opposite launch angles remove common translations. The measured linear term is held fixed. The radial and tangential fits use odd powers through fifth order at 0.1, 0.5, 1, 5, 10 and 20 mrad. The 30 mrad values come from additional native camera traces excluded from the fit. Microprobe uses the same synthetic tilt tests as a control on the relay.

| Imaging case | Fitted radial | Fitted tangential | Differential radial | Differential tangential | Differential magnitude |
|---|---|---|---|---|---|
| Nanoprobe 4,000× | 146.871 | 39.974 | 135.998 | 41.099 | 142.072 |
| Nanoprobe 4,500× | 10.866 | 21.246 | -4.457 | 21.176 | 21.640 |
| Microprobe 4,000× | 146.889 | 39.978 | 136.015 | 41.103 | 142.090 |
| Microprobe 4,500× | 10.865 | 21.245 | -4.458 | 21.175 | 21.639 |

All entries above are C5 coefficients in mm. The independent calculation expands an axial ray about zero launch angle using the signed total round field. It integrates the third- and fifth-order terms and the angle-dependent Larmor rotation. The axial field samples are 0.05 mm apart. A quintic spline supplies the second and fourth derivatives. The magnitude combines radial and tangential terms in quadrature.

A derivative check evaluates the winding law directly at integration cell centres. For Nanoprobe imaging, dividing the specimen-to-camera interval into equal steps of approximately 0.100, 0.050 and 0.025 mm gives C5 magnitudes of 21.63873, 21.63954 and 21.63974 mm. The middle calculation agrees with the spline estimate to 0.00002 mm. This check changes only the integration of the analytic round field. The GUI step and all FEM inputs stay fixed.

The radial C5 from the finite angular range falls by 92.6% in Nanoprobe. The differential radial estimate crosses zero. These estimates use different angular ranges and field integration methods. The finite fit depends on linear focus and omitted higher orders. The fifth-order term is too small to identify a reliable common sign here. Both calculations show substantial suppression with a remaining tangential component. The C3 integral and the native fit agree within 0.01 mm. At 30 mrad, 49.64 mm times 0.030³ is already 1.340 µm. This explains the modest **0.65%** improvement in total displacement.

The higher magnification increases the camera displacement of the 30 mrad test point from 5.398 to 6.033 mm. The illumination was re-matched to reduce the footprint of the full electron population. Its position and angle at the specimen are correlated. The two quantities answer different questions.

## Final beam diameters

![Camera and final aperture diameters in each mode](diameters.png)

| Mode | D50 (mm) | D95 (mm) | D99.9 (mm) | D100 (mm) | DPA envelope (mm) | Lost camera IDs | Gained camera IDs |
|---|---|---|---|---|---|---|---|
| Nanoprobe imaging | 14.5614 → 13.8945 | 19.3923 → 18.5004 | 19.4696 → 18.5779 | 19.4820 → 18.5936 | 3.0179 → 2.6909 | 0 | 0 |
| Nanoprobe diffraction | 1.2877 → 1.2880 | 2.9146 → 2.9173 | 4.1297 → 4.1353 | 4.3126 → 4.3186 | 0.5226 → 0.4635 | 0 | 0 |
| Microprobe imaging | 4.2978 → 3.8824 | 9.7590 → 8.8162 | 14.4118 → 13.0186 | 17.3777 → 15.6985 | 2.6878 → 2.2683 | 0 | 0 |
| Microprobe diffraction | 7.769e-06 → 1.239e-06 | 1.315e-05 → 9.695e-06 | 1.892e-05 → 3.841e-05 | 3.772e-05 → 7.363e-05 | 0.0347 → 0.0279 | 0 | 0 |

Arrows run from 4,000× to 4,500× and between the corresponding diffraction settings. Camera diameters are twice the current-weighted radial quantile about each measured centroid. D100 encloses every recorded arrival. The DPA envelope is twice the largest sampled distance from the aperture axis along the full replay of the camera cohort. The comparison checks source IDs, weights, geometry, aperture settings, winding dimensions, mesh identifiers and integration step across all eight captures. The lost and gained columns count changes in the set of camera arrivals.

Both imaging populations shrink through D100 with unchanged camera IDs. Diffraction gives a different result. The Nanoprobe camera D95 grows by 0.09% at fixed near-axis camera length. The Microprobe diffraction D95 falls from 13.15 to 9.69 nm while D100 increases from 37.72 to 73.63 nm. These are vacuum ray coordinates at the receiver, before detector pixelation, scattering or a point-spread function. They do not establish detector resolution.

### At the projector centres

| Mode | Lens | z (mm) | D50 (mm) | D95 (mm) | D100 (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | P1 | 2246.9 | 0.1354 → 0.0843 | 0.1802 → 0.1107 | 0.1810 → 0.1456 |
| Nanoprobe imaging | P2 | 2449.4 | 0.9087 → 0.7704 | 1.2107 → 1.0265 | 1.2164 → 1.0318 |
| Nanoprobe diffraction | P1 | 2246.9 | 0.1437 → 0.1408 | 0.1928 → 0.1878 | 0.1938 → 0.1888 |
| Nanoprobe diffraction | P2 | 2449.4 | 0.0940 → 0.0884 | 0.2303 → 0.2190 | 0.3794 → 0.3656 |
| Microprobe imaging | P1 | 2246.9 | 0.0401 → 0.0258 | 0.0911 → 0.0586 | 0.1622 → 0.1044 |
| Microprobe imaging | P2 | 2449.4 | 0.2672 → 0.2142 | 0.6066 → 0.4863 | 1.0801 → 0.8658 |
| Microprobe diffraction | P1 | 2246.9 | 0.0406 → 0.0389 | 0.0921 → 0.0883 | 0.1640 → 0.1572 |
| Microprobe diffraction | P2 | 2449.4 | 0.0040 → 0.0040 | 0.0090 → 0.0091 | 0.0160 → 0.0162 |

The camera cohort is tracked back by source identity to both projector centres in the post-specimen replay. The same centroid and radial quantile rules apply. The calculation uses the two surrounding saved rows if a centre falls between nodes. The current and previous positions use identical axial landmarks. In imaging the P2 D95 falls 15.2% for Nanoprobe and 19.8% for Microprobe.

## Four 100,000-electron GUI runs

The Windows Qt high-accuracy batch dialog emitted a fresh 15 µA population for each run. The specimen plane held vacuum. Scan and descan were parked. The camera was the only inserted receiver. The C2 aperture stayed at 100 µm. The high-accuracy step stayed at 0.05 mm. Every recorded source ID and weight enters the transmission audit. Each capture displays 96 camera paths for readability. The Nanoprobe captures also show one intercepted path. The counts below come from the complete records.

| Mode | α95 (mrad) | Specimen D50 (µm) | Specimen D95 (µm) | Specimen | Camera | Camera current (µA) |
|---|---|---|---|---|---|---|
| [Nanoprobe imaging](nano-imaging.png) | 29.15952 | 3.4572 | 5.6837 | 99,896 | 99,896 | 14.98440 |
| [Nanoprobe diffraction](nano-diffraction.png) | 29.15914 | 3.4573 | 5.6840 | 99,896 | 99,896 | 14.98440 |
| [Microprobe imaging](micro-imaging.png) | 0.01358 | 0.8627 | 1.9590 | 100,000 | 100,000 | 15.00000 |
| [Microprobe diffraction](micro-diffraction.png) | 0.01358 | 0.8628 | 1.9589 | 100,000 | 100,000 | 15.00000 |

| Mode | C2 stops | Post-specimen losses | 2.88 mm bore margin (mm) | 10 mm bore margin (mm) | DPA margin (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | 104 | 0 | 0.3796 | 0.7032 | 4.6545 |
| Nanoprobe diffraction | 104 | 0 | 0.3795 | 7.8407 | 5.7683 |
| Microprobe imaging | 0 | 0 | 2.8765 | 2.1507 | 4.8658 |
| Microprobe diffraction | 0 | 0 | 2.8765 | 9.9200 | 5.9861 |

Each recorded source has a single terminal component. The contact solver determines wall stops. The replayed gun exits reproduce the specimen phase space, and all replayed specimen arrivals reproduce the saved camera endpoints. The sampled clearances can overestimate the minimum between recording nodes. Transmission applies to this stationary vacuum beam. An off-axis scan or specimen scattering could change it.

### Beam waists

| Mode | Interior RMS minima after specimen | Estimated positions from tip (mm) |
|---|---|---|
| Nanoprobe imaging | 4 | 2029.375, 2098.881, 2267.283, 2524.235 |
| Nanoprobe diffraction | 4 | 2029.375, 2098.886, 2362.136, 2549.717 |
| Microprobe imaging | 5 | 1690.518, 2034.636, 2102.128, 2270.965, 2524.332 |
| Microprobe diffraction | 5 | 1690.518, 2034.638, 2102.139, 2469.807, 2986.532 |

Each incident beam has four distinct crossovers in the two-dimensional envelope. The downstream RMS minima use the current-weighted variance of both coordinates for the full camera cohort. A three-node fit estimates each minimum with maximum node spacing 0.55 mm. Features closer than that spacing to an endpoint can go unresolved. The full-beam waists depend on illumination. The four intermediate real images above are defined by point-object conjugacy. Single-projection crossings caused by rotation do not enter either count.

As at 4,000×, Microprobe imaging has five separated RMS minima after the specimen. The first at 1,690.52 mm precedes the first conjugate by about 339 mm. It is a waist of the incident population propagated through the objective. The independent angular response shows four real intermediate images. Neither imaging case introduces a train of closely spaced waists.

### Illumination change on switching projection

| Illumination | Matched IDs | Imaging D50 (µm) | Fixed exit, diffraction column (µm) | Full diffraction (µm) | Full minus fixed exit (nm) |
|---|---|---|---|---|---|
| Nanoprobe | 99896 | 3.457246306 | 3.457413964 | 3.457338146 | -0.075818 |
| Microprobe | 100000 | 0.862740868 | 0.862740833 | 0.862769136 | +0.028303 |

The change in Nanoprobe specimen D50 from imaging to diffraction is +0.0918 nm. The middle control sends the measured imaging gun exits through the diffraction column. Matching by source ID holds the initial population fixed. The last column isolates the additional effect of retracing the gun.

## Objective field and reverse leakage

![Shared objective packs and signed total field](nano-spherical-field.png)

The objective keeps two 580-turn packs, each with ten groups of 58 turns. Both sides follow the same mirrored drive. Its peak contribution falls from 92.38 to 89.53 mT. At the specimen it falls from 61.17 to 58.03 mT. The calculation includes the incident and projector fringe fields on both sides. The correction uses the existing round windings. The incident drive settings for each probe were re-matched to the common objective. The Nanoprobe TL12 drive changes polarity and the Mini drive decreases to 9.32 A. The projector settings are shared across both probes.

![Reverse leakage of individual projectors and change on switching](leakage.png)

| Projection | Channel | Previous peak (nT) | New peak (nT) | New peak z (mm) | Reduction |
|---|---|---|---|---|---|
| Imaging | P1 | 9.743 | 4.3708 | 1501.55 | 55.1401% |
| Imaging | P2 | 2.050 | 1.2552 | 1476.40 | 38.7829% |
| Imaging | P1 + P2 | 11.763 | 5.6030 | 1496.75 | 52.3680% |
| Imaging | All four | 196,475.676 | 176,106.3107 | 1599.20 | 10.3674% |
| Diffraction | P1 | 4.057 | 1.6056 | 1501.55 | 60.4267% |
| Diffraction | P2 | 1.527 | 0.8880 | 1476.40 | 41.8571% |
| Diffraction | P1 + P2 | 2.570 | 2.4798 | 1493.65 | 3.5203% |
| Diffraction | All four | 196,475.682 | 176,106.3035 | 1599.20 | 10.3674% |
| Switch | P1 | 13.800 | 2.7653 | 1501.55 | 79.9625% |
| Switch | P2 | 0.523 | 0.3672 | 1476.40 | 29.8081% |
| Switch | P1 + P2 | 14.315 | 3.1249 | 1499.10 | 78.1698% |
| Switch | All four | 14.312 | 3.1219 | 1499.00 | 78.1873% |

The peak is the maximum absolute signed sum over the axis from the tip to the specimen in 0.05 mm steps. The switch row subtracts imaging from diffraction before finding the peak. P1 and P2 each suppress their own upstream field. The imaging field of all four projectors at the specimen still reaches −176.11 µT, mostly from DL and IL. Its change on switching is small because those drives barely change.

**Electrical limits.** The peak objective drive decreases from 1,884.08 to 1,548.87 A. The projector search limit rises from 800 to 2,010 A per group. Imaging uses master currents of +29.34 A for DL, −2,001.08 A for IL, −1,999.96 A for P1 and +1,999.94 A for P2. These are ideal signed currents in independently driven groups. They have no hardware qualification for heating, forces or supply precision.

The nominal suppression relies on the winding ratios. If all independent 100 ppm group current errors add constructively, the specimen field error bounds in imaging are 185.38 nT for P1 and 98.74 nT for P2. A common error on a master scales with the much smaller signed sum. These sensitivity bounds are separate from the nominal runs and do not cover alignment errors, off-axis leakage or switching transients.

## Verification conditions

The column, projector and EELS FEM identifiers agree with the previous calibration. Mesh counts, partitions, lens dimensions, winding positions, turn counts and mechanical apertures are unchanged. Ideal Coil propagation uses the existing annular field law. Only the three Ideal Coil electrical defaults changed in the instrument.

| Mode | Gun (s) | Column (s) | GUI (s) | Peak sampled RSS (GiB) |
|---|---|---|---|---|
| Nanoprobe imaging | 728.7 | 93.8 | 825.6 | 10.94 |
| Nanoprobe diffraction | 733.6 | 149.9 | 887.1 | 10.92 |
| Microprobe imaging | 710.8 | 102.8 | 816.9 | 10.93 |
| Microprobe diffraction | 678.3 | 87.9 | 769.2 | 10.93 |

Times are elapsed wall times on shared hardware. The GUI jobs ran in two staggered queues. The test suite ran concurrently. One package test hit the CPU and memory headroom guard and passed in a subsequent run of all five package layout tests. The optional CUDA transport check skipped in the default suite passed in a separate 79-test run with the GPU enabled. The comparison uses the earlier 4,000× GUI terminal records with matching source IDs and weights. The older point-object and leakage controls were evaluated again from matching requests. No earlier results are loaded by the installed calibration.

## Reproduction

Use a clean output location on Windows with the CUDA extra available. The comparison needs the four reference jobs generated at [ca23c96](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/ca23c96c07659225ab5ff923ae43c6afd554dc72). Run the first block in a checkout of that revision with `$root = "tmp/previous"`. Copy that output folder to `tmp/previous` in the new checkout. Repeat the first block here with `$root = "tmp/current"`. Only the gradient audit uses the additional historical control with uniform pack currents.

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

Run the comparisons in the 4,500× checkout. Repeat the previous calibration's projection replay with the new reporting code to collect the beam sizes at the projector centres.

```powershell
foreach ($probe in "n","m") {
    $tag = "r" + $probe + "i"
    $run = "tmp/current/$tag"
    $diff = "tmp/current/r" + $probe + "d"
    $old = "tmp/previous/$tag"
    foreach ($case in $tag,("r" + $probe + "d")) {
        & $py -m tools.nanoprobe_total_field.coil_gradient_audit "tmp/previous/$case/centres.json" --run "tmp/previous/$case" --baseline tmp/uniform --replay-all
    }
    & $py -m tools.nanoprobe_total_field.coil_spherical "$run/spherical.json" --projection "$run/projection.json" --baseline "$old/projection.json" --plot "$run/spherical.png"
    & $py -m tools.nanoprobe_total_field.coil_spherical_field "$run/integral.json" --request "$run/job.json" --baseline-request "$old/job.json" --plot "$run/spherical-field.png"
    & $py -m tools.nanoprobe_total_field.coil_fifth_order --request "$run/job.json" --baseline-request "$old/job.json" --output "$run/fifth.json"
    & $py -m tools.nanoprobe_total_field.coil_projector_fringe "$run/fringe.json" --imaging $run --diffraction $diff
}
& $py -m tools.nanoprobe_total_field.coil_leakage tmp/leakage.json --imaging tmp/current/rni/job.json --diffraction tmp/current/rnd/job.json --baseline-imaging tmp/previous/rni/job.json --baseline-diffraction tmp/previous/rnd/job.json --plot tmp/leakage.png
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

The optional search `python -m tools.nanoprobe_total_field.search_coil_spherical tmp/current/rni/job.json tmp/candidate.json --gain 4500 --ol-limit 2000 --relay-limit 2010 --c5-weight .08` starts a new local optimization. It uses five axial intervals to match the normalized ray height and slope, and penalizes both fifth-order components. It independently constrains P1 and P2 at three upstream stations and limits the peaks on 257 design samples. The default 0.8 mm quadrature applies only to the search. Candidates require a new incident and diffraction match followed by native verification. An additional trial starting at the installed point met the matching constraints but reached the iteration limit on the objective. It was excluded. The measurements describe the selected calibration without assuming global optimality.

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from gun to camera](nano-imaging.png)

Incident RMS waists at 527.540, 1091.715, 1180.472, 1273.439 mm from the tip. [Field and displayed paths](nano-imaging-field.png)

### Nanoprobe diffraction

![Nanoprobe diffraction from gun to camera](nano-diffraction.png)

Incident RMS waists at 527.540, 1091.715, 1180.472, 1273.439 mm from the tip. [Field and displayed paths](nano-diffraction-field.png)

### Microprobe imaging

![Microprobe imaging from gun to camera](micro-imaging.png)

Incident RMS waists at 530.521, 1066.870, 1239.234, 1509.096 mm from the tip. [Field and displayed paths](micro-imaging-field.png)

### Microprobe diffraction

![Microprobe diffraction from gun to camera](micro-diffraction.png)

Incident RMS waists at 530.521, 1066.870, 1239.234, 1509.096 mm from the tip. [Field and displayed paths](micro-diffraction-field.png)
