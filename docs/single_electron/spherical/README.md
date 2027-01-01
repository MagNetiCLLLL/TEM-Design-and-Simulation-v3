# Ideal Coil | 3,200× imaging with reduced spherical aberration

The 300 kV column now doubles the [previous imaging gain](../gradient/README.md). A point at the specimen viewed along four 30 mrad directions gives a geometric RMS displacement of **1.422 µm** referred to the object, down from **3.163 µm**. The relay forms four intermediate real images and switches to **50 mm** near-axis diffraction. Every electron crossing the vacuum specimen plane reached the camera in four fresh runs.

[Measurements and field identities](measurements.json) · [Incident drives](../../../configs/operating_modes/coil_illumination.toml) · [Objective and projector drives](../../../configs/operating_modes/coil_projection.toml) · [Winding groups](../../../configs/operating_modes/coil_sections.toml)

## Objective field

![Signed fields, angular response and spherical integral](nano-spherical-field.png)

A common drive energizes two mirrored packs of 580 turns. Each pack has ten 58-turn groups in the previous physical positions. The DL, IL, P1 and P2 drives use the same six, nine, six and nine axial groups as before. The same group ratios apply in both projections and for both illumination systems. The column has no downstream hexapole image corrector in this assembly. The compensation uses signed currents within its round coils. No extra lenses, virtual refraction, phase plates, pole pieces or enlarged apertures were introduced.

The objective contribution at the specimen changes little, from 61.21 to 60.81 mT. Its peak falls from 115.88 to 94.47 mT. Opposing groups suppress the two strong outer lobes and move the inner peaks closer to the specimen. In the Nanoprobe imaging field integral, the accumulated contribution at 1814.4 mm falls from 116.16 to 51.73 mm. The projection lenses then relay the intermediate images to the camera. The calculation includes all incident and projection tails on both sides. Only the objective contribution is mirror-symmetric.

**Electrical cost.** The maximum objective group current rises from 249.99 to 1,320 A. The sum of absolute objective ampere-turns rises from 112,553 to 633,021. A smaller net field can therefore require much larger opposing currents. This operating point assumes independent, reversible group supplies. No conductor temperature, power, mechanical force or supply-stability qualification is implied.

## Measured projection

| Mode | Near-axis transfer | Lab rotation | Intermediate image positions from tip (mm) |
|---|---|---|---|
| Nanoprobe imaging | 3200.00000× | 121.7316° | 1933.149, 2112.365, 2227.296, 2475.813 |
| Nanoprobe diffraction | 49.999999 mm | -133.8138° | 1933.502, 2116.945, 2225.644, 2553.804 |
| Microprobe imaging | 3200.00805× | 121.7266° | 1933.149, 2112.365, 2227.296, 2475.813 |
| Microprobe diffraction | 49.999999 mm | -133.8187° | 1933.501, 2116.945, 2225.645, 2553.804 |

The magnification is the norm of the two-dimensional native transfer of opposite 1 nm position pairs. The tilt test uses ±X and ±Y rays at 0.001 and 0.01 mrad. Extrapolating the response in squared slope removes the leading spherical term. A simultaneous reversal of the angular response identifies each imaging conjugate. The four measured conjugates also agree with the separate paraxial calculation to 0.01 mm. The diffraction result is the near-axis angular gain. A 30 mrad test in Nanoprobe diffraction gives 49.9593 mm. Both diffraction relays have four interior specimen conjugates before the angular detector plane. The Larmor-frame position term at the camera is below 2 × 10⁻¹². The specimen lies inside the objective field, so translating a source point by 1 µm at fixed laboratory slope still moves the spot by about 0.72 µm. This is the position term from converting between laboratory and rotating-frame slopes.

The new Nanoprobe image has a lab rotation of about +121.73°, compared with −24.27° for the preceding 1,600× setting. Image orientation was free during this calibration. Both the scale and rotation are removed by the measured inverse position matrix when computing object-space errors.

## Spherical aberration

![Nanoprobe displacement versus launch angle](nano-spherical.png)

| Imaging case | C3 integral (mm) | C3 ray fit (mm) | C5 ray fit (mm) | Camera RMS at 30 mrad (mm) | Object RMS at 30 mrad (µm) |
|---|---|---|---|---|---|
| Nanoprobe previous | 116.9829 | 116.9801 | 178.90 | 5.060917 | 3.163075 |
| Nanoprobe current | 52.5742 | 52.5705 | 112.06 | 4.550608 | 1.422065 |
| Microprobe previous | 116.9721 | 116.9694 | 178.87 | 5.060478 | 3.162784 |
| Microprobe current | 52.5796 | 52.5759 | 112.08 | 4.551090 | 1.422212 |

| Nanoprobe angle (mrad) | Previous object RMS (nm) | Current object RMS (nm) | Current tangential component (nm) |
|---|---|---|---|
| 1.0 | 0.1169 | 0.0524 | 0.00000 |
| 5.0 | 14.6226 | 6.5709 | 0.00015 |
| 10.0 | 116.9983 | 52.5822 | 0.00482 |
| 20.0 | 936.4137 | 420.9223 | 0.15828 |
| 30.0 | 3163.0751 | 1422.0649 | 1.33649 |

[Microprobe field comparison](micro-spherical-field.png) · [Microprobe angular check](micro-spherical.png)

The 30 mrad result comes from a direct point-source test, independent of the gun distribution. The radial fit uses true ray angles in radians through 20 mrad with the measured linear term held fixed. The 30 mrad sample is held out. A separate fit through seventh order includes 30 mrad to test sensitivity. These are transverse geometric coefficients. The 30 mrad Microprobe test probes the relay far outside the actual Microprobe illumination cone.

For the independent calculation, let `k = e Bz / (2p)` and propagate the radial response `u″ = −k² u` from unit slope at zero height. The round-lens third-order estimate integrates `[(u′² + k²u²)² − k k″ u⁴] / 2` between the specimen and camera. The field is the signed sum of all round coils. Fields, shapes and numerical transfer are recomputed from the captured instrument. The full integral agrees with the ray fit to within 0.01 mm in every imaging comparison.

## Four high-accuracy GUI runs

Each run emitted 100,000 electrons at 15 µA from the cold field emission gun, with no reuse of the gun trace. The specimen plane held vacuum, the scan and descan were parked and the pixelated camera was the only inserted receiver. The unchanged 100 µm C2 aperture remained active. The integration step was 0.05 mm. The native plots retain 96 paths selected by ID. Counts, current and incident beam statistics include every eligible electron, including dose weights. The diameters below describe the geometric incident beam at the specimen. They do not establish atomic resolution.

| Mode | α95 (mrad) | D50 (µm) | D95 (µm) | Specimen | Camera | Camera current (µA) |
|---|---|---|---|---|---|---|
| [Nanoprobe imaging](nano-imaging.png) | 29.86529 | 4.7121 | 7.4756 | 99,922 | 99,922 | 14.98830 |
| [Nanoprobe diffraction](nano-diffraction.png) | 29.85754 | 5.0284 | 8.1623 | 99,922 | 99,922 | 14.98830 |
| [Microprobe imaging](micro-imaging.png) | 0.02091 | 1.2764 | 2.8984 | 100,000 | 100,000 | 15.00000 |
| [Microprobe diffraction](micro-diffraction.png) | 0.02090 | 1.2752 | 2.8956 | 100,000 | 100,000 | 15.00000 |

| Mode | C2 losses | Post-specimen losses | 2.88 mm bore margin (mm) | 10 mm bore margin (mm) | DPA margin (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | 78 | 0 | 0.5010 | 0.7521 | 4.3084 |
| Nanoprobe diffraction | 78 | 0 | 0.5009 | 7.7549 | 5.8095 |
| Microprobe imaging | 0 | 0 | 2.8745 | 1.7442 | 4.4924 |
| Microprobe diffraction | 0 | 0 | 2.8746 | 9.9317 | 5.9794 |

Every specimen arrival was replayed from the recorded gun exit, then from its six-coordinate specimen state through the projection system. Every camera endpoint matched the GUI result on this host. The margins use saved axial nodes and can overestimate continuous clearance. The physical contact solver determines all stops. Counts apply to this stationary on-axis population. A scattering sample, an off-axis scan or an inserted detector changes the acceptance.

### Measured beam waists after the specimen

| Mode | Interior RMS minima | Estimated positions from tip (mm) |
|---|---|---|
| Nanoprobe imaging | 4 | 1934.087, 2119.579, 2267.527, 2501.110 |
| Nanoprobe diffraction | 4 | 1934.526, 2124.078, 2304.630, 2563.302 |
| Microprobe imaging | 5 | 1686.307, 1964.137, 2147.490, 2275.412, 2501.230 |
| Microprobe diffraction | 4 | 1687.524, 1964.210, 2146.330, 2428.290 |

The envelope uses the current-weighted variance in both transverse axes for all camera arrivals. The diagnostic brackets each isolated minimum on three successive recording nodes, with at most 0.55 mm between nodes. Camera and specimen endpoints are excluded. A waist closer to an endpoint than the recording interval can go unresolved. A beam waist depends on the incoming phase space, while a real image requires the angular response of a point object to vanish. The two sets of axial positions need not coincide. For example, the Microprobe imaging beam narrows roughly 87 mm after the specimen, well ahead of the first real image. The four images correspond to five distinct beam waists in this case.

The wide fan after P2 in imaging covers a finite illuminated area. Both imaging beams are centered on the camera. The measured 95% radii there are 9.199 mm in Nanoprobe and 4.637 mm in Microprobe. A diameter ratio for the full Nanoprobe beam would mix position gain with the correlated angular error. The point-pair measurement separates these effects.

## Projector fringe fields at the specimen

Changing the relay leaves all incident drive settings and both objective packs unchanged. The long-range P1 and P2 fields still extend upstream. In the switch from imaging to diffraction the change in total axial field is −0.770 µT at the gun exit and −10.814 µT at the specimen. P2 alone contributes −11.200 µT at the specimen. These values come from summing signed fields before calculating focusing.

For a control, send the same measured imaging gun exits through the diffraction column. Match each electron by ID and weight, and compare this control with both full jobs. The last column includes the effect of re-tracing the gun in the new field. All three D50 values refer to the fixed specimen plane.

| Illumination | Paired arrivals | Imaging (µm) | Fixed exit, diffraction column (µm) | Full diffraction (µm) | Full minus fixed exit (nm) |
|---|---|---|---|---|---|
| Nanoprobe | 99922 | 4.712069 | 5.028286 | 5.028415 | +0.129 |
| Microprobe | 100000 | 1.276417 | 1.275210 | 1.275218 | +0.009 |

The Nanoprobe D50 change occurs primarily between the gun exit and specimen. The local tangent estimate of the RMS waist is 148.3 µm beyond the specimen in imaging and 160.2 µm beyond it in diffraction. Those offsets extrapolate the measured slopes in a drift. Subsequent magnetic focusing is included in the actual camera calculation. A relay switch therefore preserves the control settings but can shift the incident waist.

## Calibration method

The search starts from the coupled objective and four projector windings. A multiple-shooting solve matches the two-dimensional paraxial response at five successive axial intervals. The solver penalizes the spherical integral and large currents, and limits the peak angular response and phase advance. It matches four intermediate zeros and the terminal angular zero with negative image parity. The design search uses a midpoint approximation to screen candidates. The full-accuracy simulation, independent native ray probes and recorded contact checks determine acceptance.

After shaping the field, the Nanoprobe illumination was re-matched at the full C2 opening. P1 and P2 establish the diffraction length. Microprobe uses its own incident currents and the same shared objective and projectors. A final DL trim of about −10.3 µA in imaging aligns the native terminal focus with the camera. The search is local and does not establish a global optimum. A further 360-iteration screening pass reached the matching tolerances without converging on the aberration objective. The installed settings retain the separately verified solution. Continuous power limits could reduce the usable gain.

The column and EELS finite-element node sets, element partitions and interpolation rules remain fixed. The Ideal Coil transport uses the original annular winding law. No finite-element discretization is used as a tuning variable.

| Mode | Gun (s) | Column (s) | GUI (s) | Peak sampled RSS (GiB) |
|---|---|---|---|---|
| Nanoprobe imaging | 653.8 | 157.2 | 823.4 | 10.93 |
| Nanoprobe diffraction | 676.7 | 157.6 | 844.2 | 10.93 |
| Microprobe imaging | 867.3 | 91.7 | 962.4 | 10.93 |
| Microprobe diffraction | 821.5 | 148.9 | 978.2 | 10.92 |

The paired Windows runs shared hardware with other verification tasks. Timing is wall time under that load.

## Reproduction

Start with fresh settings in a new output directory. For historical comparisons use the previous version [376e036](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/376e0363e4b6e49123084c0b0f0650299dbfd4e3). Run the GUI command for each imaging illumination in that version and keep its matching job.json as `tmp/previous-nano_probe/job.json` or `tmp/previous-micro_probe/job.json`. This step provides reference inputs only. The current 3,200× jobs do not read earlier calculations. The optional uniform winding control in the gradient audit uses two much older, unpartitioned TOML files. It is separate from the previous 1,600× spherical comparison.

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
```

The optional design tool `python -m tools.nanoprobe_total_field.search_coil_spherical tmp/sphere-nano_probe-imaging/job.json tmp/candidate.json --gain 3200` starts a new local search from the supplied electrical grouping. It reports convergence and constraint residuals separately. The 0.8 mm quadrature is a design approximation only. The candidate needs a new incident and diffraction match followed by full native verification. The tool never updates the installed working point.

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from gun to camera](nano-imaging.png)

Incident RMS waists at 527.642, 1116.226, 1284.894, 1381.659 mm from the tip. [Field and displayed paths](nano-imaging-field.png)

### Nanoprobe diffraction

![Nanoprobe diffraction from gun to camera](nano-diffraction.png)

Incident RMS waists at 527.641, 1116.228, 1284.897, 1381.659 mm from the tip. [Field and displayed paths](nano-diffraction-field.png)

### Microprobe imaging

![Microprobe imaging from gun to camera](micro-imaging.png)

Incident RMS waists at 531.328, 1204.498, 1352.523, 1514.654 mm from the tip. [Field and displayed paths](micro-imaging-field.png)

### Microprobe diffraction

![Microprobe diffraction from gun to camera](micro-diffraction.png)

Incident RMS waists at 531.327, 1204.511, 1352.567, 1515.656 mm from the tip. [Field and displayed paths](micro-diffraction-field.png)
