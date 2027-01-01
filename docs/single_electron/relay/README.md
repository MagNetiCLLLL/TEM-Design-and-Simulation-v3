# Ideal Coil | Coupled objective and camera calibration

The 300 kV C3 + Probe Corrector column gives **four intermediate specimen images at about 131.46×** and **50 mm diffraction camera length near the axis**. It misses the 100,000× target. Both Nanoprobe runs give about 30 mrad at the specimen and four intermediate illumination waists. The probe remains micrometre scale in this model. These vacuum ray measurements do not establish atomic resolution.

[Machine-readable results](measurements.json) · [Alternative signed-current solutions](branches.json) · [Incident currents](../../../configs/operating_modes/coil_illumination.toml) · [Objective and projector currents](../../../configs/operating_modes/coil_projection.toml)

## Four independent Windows GUI runs

Each native Qt batch started with 100,000 newly emitted electrons at 15 µA. All 100,000 exited the gun in each run. The 100 µm C2 aperture, winding dimensions and column geometry were unchanged. The scan and descan were parked, the specimen plane held vacuum, and the camera at 2986.65 mm was the only inserted receiver. These are explicit calibration conditions. Switching a relay leaves the scan and receiver controls alone.

| GUI capture | At specimen | µA | α95 (mrad) | D50 (µm) | D95 (µm) | At camera | µA |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Nanoprobe imaging](nano-imaging.png) | 99,024 | 14.85360 | 30.16738 | 3.6494 | 4.4338 | 93,800 | 14.07000 |
| [Nanoprobe diffraction](nano-diffraction.png) | 99,024 | 14.85360 | 30.17355 | 3.2495 | 5.1958 | 93,798 | 14.06970 |
| [Microprobe imaging](micro-imaging.png) | 99,996 | 14.99940 | 0.03966 | 8.8032 | 19.9901 | 99,996 | 14.99940 |
| [Microprobe diffraction](micro-diffraction.png) | 99,996 | 14.99940 | 0.03966 | 8.7983 | 19.9791 | 99,996 | 14.99940 |

α95 encloses 95% of the incident current about its chief direction. D50 and D95 are geometric diameters about the weighted centroid at 1599.2 mm. Source weights sum to one before any loss. Counts use unique source IDs, and currents sum their original weights times the emitted current. No rescaling at a surviving plane enters the current calculation.

| Setting | C2 losses | Other losses before specimen | Post-specimen losses | α95 at specimen for camera survivors (mrad) | Camera R95 (mm) |
|---|---:|---:|---:|---:|---:|
| Nanoprobe imaging | 14 | 962 | 5,224 | 26.41399 | 0.851625 |
| Nanoprobe diffraction | 14 | 962 | 5,226 | 26.41931 | 1.319194 |
| Microprobe imaging | 4 | 0 | 0 | 0.03966 | 1.313933 |
| Microprobe diffraction | 4 | 0 | 0 | 0.03966 | 0.000014 |

In Nanoprobe imaging, 962 IDs reached the 2.88 mm inner radius upstream of the specimen. Another 5,224 were stopped downstream between 1676.06 and 1726.37 mm. The peak angular transfer coefficient is about 96.17 mm. At 30 mrad that corresponds to a radius of 2.886 mm for an on-axis object point. Four independent test rays at ±30 mrad along X and Y hit the downstream wall near 1723 mm. The actual emission distribution includes finite positions, directions and energies. The smaller survivor angle in the table is a consequence of clipping.

## Why the dense focus train disappeared

One 15 A series drive excites both 580-turn packs at 1469.0 and 1729.4 mm. Each contributes 8700 A-turns. Fields from the two packs extend across the specimen. The combined objective alone gives 0.01729 T at the specimen, and the other signed windings also contribute there.

The control experiment changes only the objective current in the Nanoprobe imaging column. At the installed reference of 1591.529 A the objective peak is 6.562 T. At 15 A it is 0.06184 T. For the test equation y″ = −[e Bz/(2p)]² y, a unit displacement with zero radial slope at 1320 mm gives **166 versus 2** zeros through 1860 mm. The original short local half-turn distance was about 2.01 mm. This unclipped test isolates the excitation effect and has its own entrance condition.

The incident waist count below comes from a separate nonlinear replay of **all** specimen arrivals at their recorded gun-exit coordinates, slopes, energies and times. All six specimen coordinates matched the GUI batch exactly on this host. The replay measures the centered transverse second moment at 2304 recorded axial positions. Three-node fits estimate each minimum inside the saved bracket. Positions shown to three decimals are interpolated estimates. The integration step is 0.05 mm and the largest spacing between saved incident positions is 0.50 mm. Neither the gun nor the terminal specimen focus counts as an intermediate waist.

## Projection tests

| Setting | Measured scale | Laboratory rotation | Intermediate real images from tip (mm) |
|---|---:|---:|---|
| Nanoprobe imaging | 131.455775× | -17.5189° | 1870.155, 2209.842, 2388.916, 2478.627 |
| Nanoprobe diffraction | 49.999999 mm | 137.5507° | — |
| Microprobe imaging | 131.458200× | -17.4932° | 1870.153, 2209.842, 2388.916, 2478.627 |
| Microprobe diffraction | 49.999999 mm | 137.5764° | — |

Image scale and rotation use symmetric ±1 nm object offsets. Diffraction scale uses symmetric ±1 µrad tilts at the specimen. These independent tests have a defined input energy of 300 keV. The projection trial output also lists finite offsets and tilt dependence, including blocked trajectories. In the rotating frame imaging solves B = 0, and diffraction solves A = 0 with B = 50 mm. The field at the specimen adds a laboratory-frame term for off-axis object points. The small-angle calibration does not imply a constant scale at large angles.

An intermediate specimen image requires a zero of the angular transfer from the same object point. The X and Y responses reverse together. The calculation uses two opposite tilt pairs per axis to remove the leading spherical term. In both imaging checks the final reversal is at 2986.63843 mm, 11.57 µm before the camera within the final 0.05 mm step. The four earlier conjugates are listed separately. A crossing in one plotted direction alone cannot identify them. Signed image parity adds 180° to the Larmor rotation.

DL and IL retain −31.809372 A and +3.024477 A. P1 and P2 change together from −29.623728 A and +35.617268 A in imaging to −20.263932 A and +27.123182 A in diffraction. Both probes use these same currents. The incident drives persist across projection changes. The same source IDs reached the specimen under both relays for each probe. The RMS change in the two-dimensional specimen positions was 290.66 nm for Nanoprobe and 3.66 nm for Microprobe. The physical projector tails extend upstream. For example, in Nanoprobe the total field at the specimen changed from 16.5880 to 16.5969 mT, and D95 changed from 4.434 to 5.196 µm. Independent controls do not remove field overlap.

### Limit of the round winding model

The search sampled 1024 directions among all 16 polarity combinations of the four series drives, scaled each usable direction to put the fifth zero at the camera and refined candidates. The best verified scale on the tested Nanoprobe branch was about 131.46×. The search alone cannot establish a global maximum.

A separate numerical bound encloses every circular-loop coefficient on short axial intervals. It rejects current ranges that force too many image zeros by Sturm comparison, and bounds the remaining transfer growth with a logarithmic norm. At fixed incident drive settings the conservative upper estimate is below 8103× with the 15 A objective, and below 59874× even with variable common objective current. These loose ceilings are not predictions of achievable gain. This engineering exclusion applies to the centered 300 kV paraxial model with these round windings and at most four intermediate images. It uses floating-point guard margins and does not cover a different illumination design, additional lenses or iron focusing.

## Execution checks

| Setting | Gun (s) | Column (s) | GUI through capture (s) | Peak sampled process-tree RSS (GiB) | Drawn IDs |
|---|---:|---:|---:|---:|---:|
| Nanoprobe imaging | 710.5 | 139.8 | 854.6 | 10.90 | 98 |
| Nanoprobe diffraction | 685.1 | 84.0 | 772.3 | 10.87 | 98 |
| Microprobe imaging | 687.8 | 101.5 | 792.4 | 10.92 | 96 |
| Microprobe diffraction | 712.0 | 136.5 | 853.3 | 10.91 | 96 |

The GUI used 196 gun batches per run with a maximum of 512 electrons per batch. The measured times include concurrent work on a Xeon w3-2425 and RTX A4000. Peak RSS is sampled on the host and excludes device memory. The drawings show selected continuous histories from the tip to the physical stop or camera. Cyan paths reach the camera and amber paths stop earlier.

The column, projector and EELS mesh identifiers matched across all four requests. The production Ideal Coil calculation uses annular windings and the original field integrator. The FEM meshes, connectivity, winding envelopes and lens locations were left untouched. The camera result is an optical vacuum measurement without a specimen image or EELS spectrum.

The initial full discovery ran 1426 tests. One FEM input-preparation check could not start during concurrent CPU saturation. The complete five-test package-layout suite passed after load dropped. The opt-in CUDA comparison was skipped by default and passed in the separate 141-test optics run with CUDA required.

## Reproduction

Use a Windows checkout with the project environment. Run the commands from the repository root in PowerShell. Choose a new output directory for each attempt. The optional CUDA backend requires the project's CUDA dependencies and a working CUDA runtime. CPU runs can omit the CUDA setting. Do not supply a reused gun to reproduce independent emission.

```powershell
$env:PYTHONPATH = "src;.;tools/nanoprobe_total_field"
$env:TEMSIM_COIL_BATCH_CUDA = "required"
$py = ".venv/Scripts/python.exe"
foreach ($probe in "nano_probe","micro_probe") {
    foreach ($mode in "imaging","diffraction") {
        $run = "tmp/coil-audit-$probe-$mode"
        & $py -m tools.nanoprobe_total_field.check_editor_batch_gui --method coil --probe $probe --projection $mode --stationary --camera --count 100000 --keep-gun --output $run
        if ($LASTEXITCODE) { throw "GUI batch failed" }
        & $py -m tools.nanoprobe_total_field.check_coil_condenser "$run/incident.json" --run $run --replay
        & $py -m tools.nanoprobe_total_field.diagnose_coil_waists "$run/field" --probe $probe --data "$run/data"
        & $py -m tools.nanoprobe_total_field.calibrate_coil_projection "$run/projection.json" --request "$run/job.json" --check --bound --vary-objective
    }
}
& $py -m tools.nanoprobe_total_field.search_coil_branches tmp/coil-audit-nano_probe-imaging/job.json tmp/coil-audit-branches.json
```

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from emitting tip to camera](nano-imaging.png)

[Axial field and displayed envelope](nano-imaging-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 541.350, 1102.026, 1264.322, 1383.516.

### Nanoprobe diffraction

![Nanoprobe diffraction from emitting tip to camera](nano-diffraction.png)

[Axial field and displayed envelope](nano-diffraction-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 541.350, 1102.026, 1264.322, 1383.516.

### Microprobe imaging

![Microprobe imaging from emitting tip to camera](micro-imaging.png)

[Axial field and displayed envelope](micro-imaging-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 543.070, 1022.728, 1109.540, 1246.165, 1355.246, 1469.689.

### Microprobe diffraction

![Microprobe diffraction from emitting tip to camera](micro-diffraction.png)

[Axial field and displayed envelope](micro-diffraction-field.png) · Intermediate incident RMS minima in mm from the emitting tip are 543.070, 1022.730, 1109.541, 1246.165, 1355.241, 1469.627.
