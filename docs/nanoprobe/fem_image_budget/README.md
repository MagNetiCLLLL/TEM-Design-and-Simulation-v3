# Fixed-mesh FEM projection check

**Keep the installed calibration.** Trial B reduced the monochromatic 30 mrad object-space RMS by 13.4%. Across the full measured Nanoprobe distribution the reduction was 0.0113%, and camera D95 increased slightly. The two vectors remain manual measurements. Neither has replaced the active calibration.

## What was held fixed

- Scheme B dual-gap illumination, 100 µm C2 aperture, objective and wound rear-field cartridge, round projector excitations, mechanical bores and SA mount. Both projector branches use the installed physical image relay. The Microprobe branch uses the wide exit.
- The same column, projector and EELS mesh locks before and after the runs. [Results and mesh identities](results.json) include the illumination mesh ID and all three hashes. This is a fixed-discretization comparison. It does not establish mesh convergence. No particles were sent to EELS in this check.
- Two fresh emissions of 100,000 weighted rays, one per illumination at base seed 1249. Each branch reuses exactly the same specimen-plane IDs, energies, positions and weights for that illumination. The camera is at 3,586.65 mm from the tip. The sample is out. These are geometric vacuum traces, with no specimen scattering or detector point spread.
- Image calibration and the 50 mm diffraction setting refer to the signed first-order position and angle maps. Real intermediate images are specimen conjugates. RMS beam waists are separate observations of a finite beam.

## Full camera traces

| Illumination and view | Measured scale | Rotation | At specimen | On camera | Blocked | Outside active area | Current on camera |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Nanoprobe imaging](ni.png) | 99,999.998137x | -105.337363° | 76,584 | 76,584 | 0 | 0 | 770.247 pA |
| [Nanoprobe diffraction](nd.png) | 50.000000 mm | -105.337360° | 76,584 | 76,584 | 0 | 0 | 770.247 pA |
| [Microprobe imaging](mi.png) | 100,000.000097x | -105.337359° | 87,500 | 67,874 | 10,378 | 9,248 | 495.143 pA |
| [Microprobe diffraction](md.png) | 50.000000 mm | -105.337360° | 87,500 | 87,500 | 0 | 0 | 1,865.738 pA |

All four installed settings passed the first-order calibration checks. No electron reversed direction. Each run recorded 87,662 gun exits. The simulation uses angular quadrature, so current fractions can be very different from count fractions.

The **Nanoprobe** had α95 of 29.5582 mrad and 770.247 pA at the specimen. Its four illumination waists were at 599.035, 1,034.020, 1,212.033 and 1,502.003 mm. The four imaging conjugates were at 1,715.120346, 2,159.986930, 2,693.757233 and 2,961.120749 mm. The first image coincided with the fixed SA mount at 1,715.120346 mm within 0.001 mm. The aperture was retracted. The installed and both trial imaging results had four measured post-specimen RMS waists.

The **Microprobe** had α95 of 0.4173 mrad and 1,865.738 pA at the specimen. Its 100,000× branch formed four real intermediate images, with five post-specimen RMS waists. The camera spans 0.57344 µm on the object side. The incident illumination D50 was 0.88450 µm. The 28 µm pixels sample 0.28 nm per pixel at this scale. The geometric trace does not establish atomic resolution.

### Where the Microprobe imaging current went

[Stop-by-stop counts and currents](throughput.json) come from the first stop index of each tracked ray.

| Outcome at 100,000× | Rays | Current (pA) |
|---|---:|---:|
| Camera active area | 67,874 | 495.143 |
| Grounded liner between 1,601.9 and 2,414.4 mm | 7,266 | 803.696 |
| Camera adapter after 3,187 mm | 3,112 | 260.277 |
| Reached camera plane outside active area | 9,248 | 306.622 |
| DPA aperture | 0 | 0 |

The camera registered 77.57% of the specimen-plane rays and 26.54% of the current. We mapped each launch position through the measured signed 2D magnification matrix and compared it with the square sensor boundary at ±28.672 mm. All 67,810 nominally in-field rays hit the camera. A further 64 rays mapped inside the sensor in the nonlinear trace. All observed losses originated outside that nominal square. This statement is specific to this launch and these fields.

## Projection-side aberrations

![FEM point response, energy dependence and signed C3 contributions](fem-budget.png)

The installed objective rear field contributes +1.14842871 mm of fitted C3 from the specimen to the OL field edge. The next region through the image corrector to the DL entrance contributes −1.14887762 mm. These contributions nearly cancel. The DL window contributes +0.00000532 mm. The IL window contributes −0.00000041 mm. The P1 and P2 contributions together are below 0.00000001 mm for these boundaries. The objective and projection fields were evaluated together.

At each field boundary, the nonlinear prefix acts on the actual incoming state. The axial tangent map of the downstream relay transports the incremental displacement to the camera. This signed decomposition depends on the selected boundaries. The sum agrees with direct propagation to within 0.000001 pm in all three runs. The fits use 30 canonical direction cosines from 0.001 to 0.030 and 24 azimuths. The table uses the ninth-order fit. Seventh- and eleventh-order fits are included in each linked data file to show sensitivity to fit order.

| Measure | [Installed](ni-budget.json) | [Trial A](ti-budget.json) | [Trial B](ui-budget.json) |
|---|---:|---:|---:|
| Cumulative C3 at IL entrance (µm) | −0.443512 | −0.443068 | −0.442999 |
| Final C3 (µm) | −0.443924 | −0.443480 | −0.443411 |
| Final C5 (µm) | −5.06499 | −5.01412 | −5.04276 |
| Absolute C56 (µm) | 18.00975 | 17.97374 | 17.91797 |
| 30 mrad monochromatic RMS (pm) | 0.651464 | 0.525751 | 0.564368 |
| 30 mrad monochromatic peak (pm) | 1.117977 | 0.745969 | 0.892570 |
| 30 mrad RMS with 128 energy groups (pm) | 54.247765 | 54.246412 | 54.246801 |
| Matched full-beam RMS (pm) | 37.485343 | 37.490482 | 37.481121 |
| Camera D95 (µm) | 77.8054 | 77.8186 | 77.8282 |

The [installed](ni-angle.json), [A](ti-angle.json) and [B](ui-angle.json) angular scans all show their largest sampled monochromatic RMS near 25 mrad. The 30 mrad point test uses sin(0.030) and 144 azimuths at 300,000.55108 eV. The 128-group test uses each group's actual current fraction and mean energy at 24 azimuths. The specimen-plane energy standard deviation is 0.33670 eV. The installed fixed-angle response has 54.244 pm RMS variation between energies. The mean vector at each azimuth has 0.652 pm RMS. Those terms add in quadrature.

The [paired analysis](paired.json) uses every camera hit and its actual energy. The measured magnification and rotation map each camera hit back to the object plane for comparison with the same electron's recorded position. Rays at least 0.6 eV from the weighted mean carry only 6.56% of the current but account for 51.95% of the installed mean-square error. This makes the projection response away from the reference energy a useful target for further study.

### Trial details

Both trials adjust eight multipole channels, leaving OL, DL, IL, P1 and P2 at their calibrated values. Neither changes illumination or filters energies. The hand-set branches have status MEASURED. The 100,000× scale, rotation, image planes and SA were checked separately.

- [Trial A excitations](edits.json) favor the monochromatic 30 mrad ring. The [imaging](ti.png) trial improves the ring but slightly worsens the full-beam result. Using those same drives in [diffraction](td.png) changes the reference-energy 30 mrad detector-plane RMS error from [17.75868](normald.json) to [17.77386](triald.json) µm.
- [Trial B excitations](weighted-edits.json) also account for 2,400 specimen arrivals sampled in proportion to current. The constrained search did not report convergence. The [imaging](ui.png) replay used the complete beam. The 74,184 rays outside the fit gave 35.7970 to 35.7927 pm RMS. For the 10,410 rays whose parent source IDs were absent from the fit, the change was 33.6336 to 33.6260 pm. These subsets come from the same emission. Trial B keeps the installed diffraction branch.
- The [objective cartridge](ol.png) and [image corrector](corrector.png) views show the hardware and fields used by the installed Nanoprobe calibration.

## Reproduce the comparison

Use the project interpreter on Windows from the repository root. Choose an unused output directory. The following runs start with fresh emission and leave the optical defaults untouched.

```powershell
$py = ".venv/Scripts/python.exe"
$env:PYTHONPATH = "src;.;tools/nanoprobe_total_field"
$root = "tmp/fem-review"
$env:FEM_REVIEW = $root
@'
from pathlib import Path
from os import environ
from temsim.fem.profiles import default_fem_profile
from tools.nanoprobe_total_field.illumination import run_dual_gap, run_micro_b

root = Path(environ["FEM_REVIEW"])
root.mkdir(parents=True, exist_ok=False)
for key, run in [("n", run_dual_gap), ("m", run_micro_b)]:
    run(root/key, default_fem_profile(), count=100000, seed=1249)
'@ | & $py -
& $py -m tools.nanoprobe_total_field.projector_trace "$root/ni" --incident "$root/n" --projection-family standard --mode imaging --detector camera --target 100000 --record-receiver
& $py -m tools.nanoprobe_total_field.projector_trace "$root/nd" --incident "$root/n" --projection-family standard --mode diffraction --detector camera --target 50 --record-receiver
& $py -m tools.nanoprobe_total_field.projector_trace "$root/mi" --incident "$root/m" --projection-family wide --mode imaging --detector camera --target 100000
& $py -m tools.nanoprobe_total_field.projector_trace "$root/md" --incident "$root/m" --projection-family wide --mode diffraction --detector camera --target 50
```

Reapply the two trial excitation vectors to the newly calibrated relay. The labels `ti` and `td` denote the first trial. The second trial `ui` applies to imaging only. Select `nd` for its unchanged diffraction branch.

```powershell
@'
from pathlib import Path
from os import environ
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projection_state import edit_drives, freeze_projection
from temsim.fem.projector import project_bundle, save_projection

root = Path(environ["FEM_REVIEW"])
params = Path("docs/nanoprobe/fem_image_budget")
profile = load_profile(default_fem_profile())
for name in ("ti", "td", "ui"):
    baseline = load_profile(root/("n"+name[1])/"projection.json")
    edits = "weighted-edits.json" if name == "ui" else "edits.json"
    trial = edit_drives(freeze_projection(baseline), load_profile(params/edits))
    result = project_bundle(profile, root/"n", trial["mode"], "camera",
                            target=trial["target"], projection_family="standard",
                            held_projection=trial, record_receiver=True)
    save_projection(root/name, *result)
'@ | & $py -
foreach ($name in "ni","ti","ui") {
    & $py -m tools.nanoprobe_total_field.fem_image_budget "$root/n" "$root/$name" "$root/$name-budget.json"
}
foreach ($name in "ni","nd","mi","md","ti","td","ui") {
    $probe = if ($name.StartsWith("m")) {"m"} else {"n"}
    $mode = if ($name.EndsWith("i")) {"--imaging"} else {"--diffraction-camera"}
    & $py -m tools.nanoprobe_total_field.whole_ray_diagram "$root/$probe" "$root/$name" "$root/$name.png" $mode
}
```

The launch and projection archives store the full endpoint populations used for scoring. The Qt views plot 64 matched rays to keep the column legible. The Position X-Y panel displays a subset of the recorded endpoints. The hit count and current use the full archive.
