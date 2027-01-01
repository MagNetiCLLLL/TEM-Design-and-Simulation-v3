# Ideal Coil at 4,000× with reduced projector leakage

The [previous working point](../spherical/README.md) reached 3,200×. The new coupled objective and projector settings raise magnification by **25%** and reduce the 30 mrad object-space geometric error by **5.11%**. Both illumination modes use the same projector settings. Switching between imaging and diffraction changes the upstream axial field by at most **14.32 nT** over the sampled column, down from 10.814 µT.

[Measured results](measurements.json) · [Leakage audit](leakage.json) · [Incident drives](../../../configs/operating_modes/coil_illumination.toml) · [Objective and projector drives](../../../configs/operating_modes/coil_projection.toml) · [Winding ratios](../../../configs/operating_modes/coil_sections.toml)

## Reverse leakage from P1 and P2

![Upstream leakage of P1 and P2, old and new settings](leakage.png)

P1 and P2 have six and nine groups of existing turns, respectively. Each lens must cancel its **own** axial field at the tip, at 799.6 mm and at the specimen (1,599.2 mm). The design uses independent linear constraints for each set of turns. The resulting cancellation survives a change of master current or polarity. The audit samples 31,985 locations on the axis, including the three design stations, at a pitch of 0.05 mm.

| Case | Winding | Old peak (nT) | New peak (nT) | New peak z (mm) | Reduction |
|---|---|---|---|---|---|
| Imaging | P1 | 1,552.189 | 9.7432 | 1499.75 | 99.3723% |
| Imaging | P2 | 21,190.227 | 2.0503 | 1477.70 | 99.9903% |
| Imaging | P1 + P2 | 20,481.896 | 11.7630 | 1496.45 | 99.9426% |
| Imaging | All four | 334,803.208 | 196,475.6757 | 1599.20 | 41.3161% |
| Diffraction | P1 | 707.626 | 4.0572 | 1499.75 | 99.4267% |
| Diffraction | P2 | 9,990.412 | 1.5272 | 1477.70 | 99.9847% |
| Diffraction | P1 + P2 | 9,667.492 | 2.5703 | 1509.55 | 99.9734% |
| Diffraction | All four | 323,988.813 | 196,475.6815 | 1599.20 | 39.3573% |
| Switch | P1 | 844.563 | 13.8004 | 1499.75 | 98.3660% |
| Switch | P2 | 11,199.815 | 0.5231 | 1477.70 | 99.9953% |
| Switch | P1 + P2 | 10,814.405 | 14.3146 | 1499.10 | 99.8676% |
| Switch | All four | 10,814.395 | 14.3122 | 1499.05 | 99.8677% |

Peaks are maxima of the absolute axial field. The switch is diffraction minus imaging at each station, evaluated before taking the maximum. The field at the gun exit changes by +0.1373 nT and at the specimen by about +0.0058 nT, including the DL trim. The absolute leakage of DL and IL remains significant. At the specimen, the combined four-projector field in imaging is about 196.5 µT. Only its change during switching is close to zero.

The analysis assumes centered annular air coils with exact signed current ratios. To check sensitivity, an illustrative 100 ppm relative current error on every section gives a specimen error bound of 79.6 nT for P1 and 53.8 nT for P2 in imaging if all errors reinforce. For a common master error, the bound instead scales with the small signed total. The [audit](leakage.json) records individual contributions and both bounds. This example is separate from the nominal particle runs. The calculation does not cover off-axis leakage, construction tolerances or switching transients.

## Projection and objective

| Mode | Near-axis transfer | Lab rotation | Intermediate specimen images from tip (mm) |
|---|---|---|---|
| Nanoprobe imaging | 4000.00000× | -22.5312° | 2026.634, 2143.339, 2246.197, 2481.852 |
| Nanoprobe diffraction | 50.000339 mm | 157.1616° | 2026.595, 2141.146, 2255.637, 2537.695 |
| Microprobe imaging | 4000.00000× | -22.5347° | 2026.633, 2143.339, 2246.197, 2481.852 |
| Microprobe diffraction | 49.999659 mm | 157.1581° | 2026.595, 2141.146, 2255.637, 2537.695 |

The 300 kV camera is at 2,986.65 mm. Magnification comes from opposite ±X and ±Y object points at a 1 nm radius. The tilt response uses 0.001 and 0.01 mrad pairs extrapolated in squared slope. Each intermediate conjugate requires both transverse angular responses to reverse together. The angular response is close to zero at the imaging camera. The diffraction setting has a near-zero position term in the rotating frame. The remaining laboratory position term follows from the immersed specimen. The two incident settings are balanced around a 50 mm near-axis camera length. A 30 mrad diffraction ray in Nanoprobe gives 49.9611 mm.

Nanoprobe imaging rotates from +121.73° to −22.53° in the laboratory frame. Orientation was free in this search. Any comparison of object-space displacements uses the inverse measured position matrix of the respective setting, including rotation.

**Focus checks.** The independent continuous-field paraxial calculation gives an angular residual of 0.001285 mm at the imaging camera. This exceeds the earlier fixed 0.001 mm test threshold. At 4,000×, the linear contribution at 30 mrad corresponds to 9.64 pm in object space. The updated test requires less than 10 pm for this term and checks the actual high-accuracy camera transfer separately. The latter must have an extrapolated residual below 0.000010 mm and four interior reversals. The measured native Nanoprobe residual is 0.0000020 mm. A small DL adjustment in imaging aligns this focus without splitting the objective field.

![Objective field, total field, angular response and spherical integral](nano-spherical-field.png)

The two 580-turn objective packs keep their ten 58-turn groups per side. Both packs follow the same mirrored current ratios. The peak objective contribution falls from 94.47 to 92.38 mT. Its value at the specimen rises from 60.81 to 61.17 mT. The accumulated spherical integral to 1,814.4 mm falls from 51.73 to 49.64 mm. All incident and projector fringe fields are included on both sides of the specimen. The last four lenses keep their original annular dimensions and positions. Spherical correction comes from reshaping the round fields. There is no separate image multipole corrector in this assembly.

**Electrical cost.** The largest objective group rises from 1,320 to 1,884.08 A. The sum of absolute objective ampere-turns increases from 633,021 to 1,155,722. The P1 master changes sign between projections. Independently driven reversible winding groups are assumed. Thermal load, conductor forces and achievable supply precision have not been qualified.

## Geometric aberration at the camera

![Point displacement measured from camera arrivals](nano-spherical.png)

| Imaging case | C3 integral (mm) | C3 ray fit (mm) | C5 ray fit (mm) | Camera RMS at 30 mrad (mm) | Object RMS at 30 mrad (µm) |
|---|---|---|---|---|---|
| Nanoprobe previous | 52.5742 | 52.5705 | 112.06 | 4.550608 | 1.422065 |
| Nanoprobe current | 49.8504 | 49.8459 | 146.87 | 5.397668 | 1.349417 |
| Microprobe previous | 52.5796 | 52.5759 | 112.08 | 4.551090 | 1.422212 |
| Microprobe current | 49.8549 | 49.8504 | 146.89 | 5.398150 | 1.349537 |

| Nanoprobe angle (mrad) | Previous object RMS (nm) | Current object RMS (nm) | Current tangential component (nm) |
|---|---|---|---|
| 1.0 | 0.0524 | 0.0496 | 0.00000 |
| 5.0 | 6.5709 | 6.2303 | 0.00013 |
| 10.0 | 52.5822 | 49.8612 | 0.00410 |
| 20.0 | 420.9223 | 399.2375 | 0.12872 |
| 30.0 | 1422.0649 | 1349.4170 | 0.89307 |

[Microprobe field comparison](micro-spherical-field.png) · [Microprobe angular check](micro-spherical.png)

The independent point-source measurements use monoenergetic 300 keV electrons launched with ±X and ±Y tilts. The radial ray fit uses angles through 20 mrad with the measured linear term fixed. The 30 mrad result is held out. The reduction in C3 outweighs the increase in C5 at this angle. The camera displacement increases because the extra magnification exceeds the reduction in object-space error. This point-object test probes the projection system well beyond the actual Microprobe cone.

For an independent C3 calculation, define k = e Bz / (2p) and propagate u″ = −k²u from zero height and unit slope. Integrate [(u′² + k²u²)² − k k″ u⁴] / 2 from specimen to camera. The two estimates agree within 0.01 mm. These are transverse geometric coefficients. No claim of atomic resolution follows from them.

## Four 100,000-electron GUI runs

The high-accuracy Windows Qt batch dialog fired a fresh 15 µA population in each case. The specimen plane held vacuum. Scan and descan were parked. The pixelated camera was the only inserted receiver. The 100 µm C2 aperture was active throughout. Integration used the original 0.05 mm step. Each screenshot shows 96 selected camera arrivals. The Nanoprobe plots also show one of the C2 stops. The counts and weighted currents use all 100,000 source identities. The geometric D50 and D95 below describe the beam at the fixed specimen plane.

| Mode | α95 (mrad) | D50 (µm) | D95 (µm) | Specimen | Camera | Camera current (µA) |
|---|---|---|---|---|---|---|
| [Nanoprobe imaging](nano-imaging.png) | 29.15671 | 4.0326 | 6.2940 | 99,896 | 99,896 | 14.98440 |
| [Nanoprobe diffraction](nano-diffraction.png) | 29.15763 | 4.0330 | 6.2949 | 99,896 | 99,896 | 14.98440 |
| [Microprobe imaging](micro-imaging.png) | 0.01778 | 1.0744 | 2.4396 | 100,000 | 100,000 | 15.00000 |
| [Microprobe diffraction](micro-diffraction.png) | 0.01778 | 1.0745 | 2.4396 | 100,000 | 100,000 | 15.00000 |

| Mode | C2 losses | Post-specimen losses | 2.88 mm bore margin (mm) | 10 mm bore margin (mm) | DPA margin (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | 104 | 0 | 0.4247 | 0.2590 | 4.4911 |
| Nanoprobe diffraction | 104 | 0 | 0.4245 | 7.8437 | 5.7387 |
| Microprobe imaging | 0 | 0 | 2.8755 | 1.3111 | 4.6561 |
| Microprobe diffraction | 0 | 0 | 2.8755 | 9.9149 | 5.9827 |

Nanoprobe transmits 99,896 electrons per case. The previous 3,200× calibration transmitted 99,922 with the same C2 aperture. Re-matching the incident drives costs 26 more C2 stops (3.9 nA) in each Nanoprobe run. The contact solver determines losses. The nearest sampled wall and aperture distances can overestimate continuous clearance between saved nodes. Replaying the measured gun exits reproduces the specimen phase space. Replaying the specimen arrivals reproduces every camera endpoint. These margins apply to the stationary on-axis beam. Scanning or specimen scattering can change transmission.

### Incident beam when switching projection

| Illumination | Matched IDs | Imaging D50 (µm) | Fixed exit, diffraction column (µm) | Full diffraction (µm) | Full minus fixed exit (nm) |
|---|---|---|---|---|---|
| Nanoprobe | 99896 | 4.032565478 | 4.033030479 | 4.033016243 | -0.014236 |
| Microprobe | 100000 | 1.074443677 | 1.074442676 | 1.074463490 | +0.020814 |

Switching from imaging to diffraction changes the Nanoprobe specimen D50 by 0.451 nm, down from about 316 nm at 3,200×. The middle control sends measured imaging gun exits through the diffraction column, with matching source IDs and weights. The last column isolates the additional effect of retracing the gun. The control is separate from the two fresh runs.

### Beam waists beyond the specimen

| Mode | Interior RMS minima | Estimated positions from tip (mm) |
|---|---|---|
| Nanoprobe imaging | 4 | 2027.885, 2158.752, 2281.099, 2520.836 |
| Nanoprobe diffraction | 4 | 2027.847, 2158.840, 2362.981, 2545.187 |
| Microprobe imaging | 5 | 1687.565, 2048.086, 2168.152, 2283.871, 2520.933 |
| Microprobe diffraction | 4 | 1687.566, 2048.062, 2170.121, 2465.690 |

The current-weighted transverse variance includes X and Y for the full camera cohort. It excludes apparent crossings caused by rotation in one projection. Each minimum is estimated from three recording nodes, with maximum node spacing 0.55 mm. Near-endpoint features below this spacing can go unresolved. These finite-beam waists depend on illumination. Intermediate images are defined separately by the angular transfer of a point object. As at 3,200×, the Microprobe imaging beam has five distinct post-specimen minima. The first is near 1,688 mm, well before the first specimen conjugate near 2,027 mm. The four intermediate conjugates are unchanged in number. None of the four settings adds a train of closely spaced waists.

## Numerical checks

The design uses signed field bases for the existing objective and four projector windings. The design search allows objective sections up to 2,000 A and projector sections up to 800 A, increased from 1,320 A and 520 A respectively. These are numerical search bounds only. Five axial intervals are matched using normalized ray heights and slopes. A joint screening step includes incident focusing and its spherical contribution. The incident settings are then matched separately for each probe, with a single shared objective. DL, IL, P1 and P2 relay the four images. P1 and P2 set the diffraction response with the shared section ratios. The last focus and length corrections use the high-accuracy transport and both illumination settings.

The column, projector and EELS FEM identifiers match across all four runs. No mesh, element partition, interpolation rule, physical aperture, lens dimension or mechanical position changed. Ideal Coil transport uses the existing annular winding law.

| Mode | Gun (s) | Column (s) | GUI (s) | Peak sampled RSS (GiB) |
|---|---|---|---|---|
| Nanoprobe imaging | 718.2 | 140.5 | 867.2 | 10.90 |
| Nanoprobe diffraction | 723.5 | 146.5 | 876.2 | 10.93 |
| Microprobe imaging | 530.1 | 86.2 | 619.7 | 10.91 |
| Microprobe diffraction | 750.6 | 94.0 | 853.0 | 10.92 |

Timing is elapsed wall time on shared hardware for the four completed runs. The first simultaneous Microprobe imaging attempt stopped after 24,576 electrons in the column. Windows logged an NVIDIA driver error during the run. The worker did not report a specific cause. The imaging job was restarted from the gun with an identical request and no concurrent diffraction GUI job. The failed attempt contributes no counts or timings. Run the four jobs sequentially for reproduction.

## Reproduction

Use a fresh output directory with the Windows CUDA extra available. For the comparison, run the three corresponding camera jobs at [a073fcf](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/a073fcff4784b3b385780ca7d49db661bbb9258b). Keep the two imaging inputs at `tmp/previous-nano_probe/job.json` and `tmp/previous-micro_probe/job.json`, and the Nanoprobe diffraction input at `tmp/previous-diffraction/job.json`. The installed calibration has no dependency on these inputs. The gradient audit also uses a separate historical control with uniform current in each pack.

```powershell
$env:PYTHONPATH = "src;.;tools/nanoprobe_total_field"
$env:OPENBLAS_NUM_THREADS = "1"
$env:TEMSIM_COIL_BATCH_CUDA = "required"
$py = ".venv/Scripts/python.exe"
New-Item -ItemType Directory -Path tmp -Force | Out-Null
git archive -o tmp/uniform.zip a1f82e735cc3631fcf203cf35e70fc5fb4a3d1f8:configs/operating_modes coil_projection.toml coil_illumination.toml
Expand-Archive -LiteralPath tmp/uniform.zip -DestinationPath tmp/uniform
foreach ($probe in "nano_probe","micro_probe") {
    foreach ($mode in "imaging","diffraction") {
        $run = "tmp/sphere-$probe-$mode"
        & $py -m tools.nanoprobe_total_field.check_editor_batch_gui --method coil --probe $probe --projection $mode --stationary --camera --count 100000 --keep-gun --output $run
        if ($LASTEXITCODE) { throw "GUI run failed" }
        & $py -m tools.nanoprobe_total_field.check_coil_condenser "$run/incident.json" --run $run --replay
        & $py -m tools.nanoprobe_total_field.diagnose_coil_waists "$run/field" --probe $probe --data "$run/data"
        & $py -m tools.nanoprobe_total_field.calibrate_coil_projection "$run/projection.json" --request "$run/job.json" --check
        & $py -m tools.nanoprobe_total_field.coil_gradient_audit "$run/gradient.json" --run $run --baseline tmp/uniform --replay-all
        $old = "tmp/previous-$probe/job.json"
        if ($mode -eq "imaging" -and (Test-Path $old)) {
            & $py -m tools.nanoprobe_total_field.calibrate_coil_projection "$run/previous.json" --request $old --check
            & $py -m tools.nanoprobe_total_field.coil_spherical "$run/spherical.json" --projection "$run/projection.json" --baseline "$run/previous.json" --plot "$run/spherical.png"
            & $py -m tools.nanoprobe_total_field.coil_spherical_field "$run/integral.json" --request "$run/job.json" --baseline-request $old --plot "$run/spherical-field.png"
        }
    }
    & $py -m tools.nanoprobe_total_field.coil_projector_fringe "tmp/sphere-$probe-imaging/fringe.json" --imaging "tmp/sphere-$probe-imaging" --diffraction "tmp/sphere-$probe-diffraction"
}
& $py -m tools.nanoprobe_total_field.coil_leakage tmp/leakage.json --imaging tmp/sphere-nano_probe-imaging/job.json --diffraction tmp/sphere-nano_probe-diffraction/job.json --baseline-imaging tmp/previous-nano_probe/job.json --baseline-diffraction tmp/previous-diffraction/job.json --plot tmp/leakage.png
```

The optional design tool `python -m tools.nanoprobe_total_field.search_coil_spherical tmp/sphere-nano_probe-imaging/job.json tmp/candidate.json --gain 4000` starts a new local search from the supplied electrical grouping. It reports convergence and constraint residuals separately. The 0.8 mm quadrature is a design approximation only. The candidate needs a new incident and diffraction match followed by full native verification. The tool never updates the installed working point. A further local search from these settings met its matching constraints but reached the iteration limit on the spherical objective. That additional candidate was not adopted. The results above describe the installed and tested calibration, with no claim of global optimality.

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from gun to camera](nano-imaging.png)

Incident RMS waists at 527.331, 1099.573, 1253.003, 1378.585 mm from the tip. [Field and displayed paths](nano-imaging-field.png)

### Nanoprobe diffraction

![Nanoprobe diffraction from gun to camera](nano-diffraction.png)

Incident RMS waists at 527.331, 1099.573, 1253.003, 1378.585 mm from the tip. [Field and displayed paths](nano-diffraction-field.png)

### Microprobe imaging

![Microprobe imaging from gun to camera](micro-imaging.png)

Incident RMS waists at 529.182, 1241.921, 1352.186, 1515.047 mm from the tip. [Field and displayed paths](micro-imaging-field.png)

### Microprobe diffraction

![Microprobe diffraction from gun to camera](micro-diffraction.png)

Incident RMS waists at 529.182, 1241.921, 1352.186, 1515.048 mm from the tip. [Field and displayed paths](micro-diffraction-field.png)
