# Fixed SA aperture and magnification-dependent image correction

The Microprobe measurements below predate the [wider TEM imaging outlet and high-magnification settings](tem_exit.md). The Nanoprobe settings are unchanged.

For conventional TEM in **Ray Diagram → Column Rays → Hard-Edge Lens FEM**, choose **B · Dual-gap · Microprobe · Parallel TEM**. With the installed linear model, choose **Imaging · camera** and a calibrated magnification. The initial TEM setting is 10,000×. The separate default **B · Dual-gap · Normal** is a convergent Nanoprobe. The Si [110] TEM dialog offers a new Microprobe launch when needed. The convergent diagnostic remains available explicitly.

## Two illuminations

Each branch launched 100,000 weighted electrons from the emitting tip with the same source, six angular quadrature batches and base seed 1249. Each continued all its specimen arrivals through each setting with the original identity, energy and absolute current. The two independent illuminations share the dual-gap iron, 100 µm C2 aperture and −11.961822103 A main objective. Their condenser and upstream corrector settings differ. Clicking a magnification changes only the downstream solution. The open-beam runs exclude specimen scattering. Each full GUI capture draws 64 matched ray IDs and retains the receiver distribution and count for the entire run.

| Source and winding records | Gun exit | C2 exit | Specimen | Specimen pA | D95 (nm) | α95 (mrad) |
|---|---:|---:|---:|---:|---:|---:|
| [Parallel TEM](data/sa_multipoles/tem/run.json) | 87,662 | 87,500 | 87,500 | 1865.737699 | 1374.4636 | 0.417321 |
| [Nanoprobe Normal](data/sa_multipoles/nano/run.json) | 87,662 | 76,584 | 76,584 | 770.246972 | 0.6389 | 29.558227 |

A second continuation from the same gun exits used three CPU cores instead of two and reproduced every Microprobe landing, ray and parent ID, weight and energy exactly.

The Microprobe solve locks the B objective before collimating with Mini. Its zero-slope paraxial pencil is a design condition. The measured α95 uses the current-weighted 95th percentile of the angular distance from the mean incident slope. The illuminated diameter and the optical field describe different limits. In the higher bands the broad TEM beam extends outside the accepted field. A raw fraction of ray IDs does not give the current fraction because the launch weights differ.

## Ten full GUI ray diagrams per illumination

Each link shows the physical column from the emitting tip to the camera at 3,586.65 mm. The SA strip is retracted for these field measurements. The image orientation includes magnetic rotation and image inversions in laboratory coordinates. No display rotation was applied to align images. The last two columns report the number of simulated camera hits and their current in pA.

| TEM view | Nanoprobe view | TEM measured × | TEM rotation (°) | First image (mm) | TEM chief Ø (µm) | TEM clear Ø (µm) | TEM hits / pA | Nano hits / pA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [LM 100×](images/sa_multipoles/tem/LM-100x.png) | [100×](images/sa_multipoles/nano/LM-100x.png) | 100.000001 | -105.3373613 | 1715.120346000 | 25.513176 | 25.513176 | 87,500 / 1865.738 | 76,584 / 770.247 |
| [LM 200×](images/sa_multipoles/tem/LM-200x.png) | [200×](images/sa_multipoles/nano/LM-200x.png) | 200.000000 | -105.3373613 | 1715.120346000 | 25.982036 | 25.982036 | 87,500 / 1865.738 | 76,584 / 770.247 |
| [LM 500×](images/sa_multipoles/tem/LM-500x.png) | [500×](images/sa_multipoles/nano/LM-500x.png) | 500.000002 | -105.3373620 | 1715.120346000 | 26.049581 | 26.049581 | 87,500 / 1865.738 | 76,584 / 770.247 |
| [Mi 1,000×](images/sa_multipoles/tem/Mi-1000x.png) | [1,000×](images/sa_multipoles/nano/Mi-1000x.png) | 1000.000002 | -105.3373616 | 1715.120345789 | 13.756603 | 13.756603 | 87,500 / 1865.738 | 76,584 / 770.247 |
| [Mi 2,000×](images/sa_multipoles/tem/Mi-2000x.png) | [2,000×](images/sa_multipoles/nano/Mi-2000x.png) | 2000.000006 | -105.3373619 | 1715.120345789 | 11.809168 | 11.809168 | 87,500 / 1865.738 | 76,584 / 770.247 |
| [Mi 5,000×](images/sa_multipoles/tem/Mi-5000x.png) | [5,000×](images/sa_multipoles/nano/Mi-5000x.png) | 5000.000095 | -105.3373649 | 1715.120345789 | 4.832657 | 4.832657 | 87,500 / 1865.738 | 76,584 / 770.247 |
| [SA 10,000×](images/sa_multipoles/tem/SA-10000x.png) | [10,000×](images/sa_multipoles/nano/SA-10000x.png) | 10000.000247 | -105.3373651 | 1715.120345789 | 2.441838 | 2.441838 | 87,500 / 1865.738 | 76,584 / 770.247 |
| [SA 20,000×](images/sa_multipoles/tem/SA-20000x.png) | [20,000×](images/sa_multipoles/nano/SA-20000x.png) | 20000.000438 | -105.3373657 | 1715.120345789 | 1.222938 | 1.222938 | 85,212 / 1610.120 | 76,584 / 770.247 |
| [SA 50,000×](images/sa_multipoles/tem/SA-50000x.png) | [50,000×](images/sa_multipoles/nano/SA-50000x.png) | 50000.000380 | -105.3373629 | 1715.120345789 | 0.494771 | 0.494771 | 55,341 / 289.681 | 76,584 / 770.247 |
| [Mh 100,000×](images/sa_multipoles/tem/Mh-100000x.png) | [100,000×](images/sa_multipoles/nano/Mh-100000x.png) | 99999.998137 | -105.3373634 | 1715.120345789 | 0.125322 | 0.125322 | 19,644 / 69.651 | 76,584 / 770.247 |

The largest relative error of either central singular value was 2.47e-08. The full rotation span was 4.41e-06°. Each setting formed four intermediate real images before the final image. The [TEM](data/sa_multipoles/tem/series.csv) and [Nanoprobe](data/sa_multipoles/nano/series.csv) records give the four axial positions, five successive gain ratios, measured rotation and actual currents. Envelope minima of the electrons that hit the detector are recorded separately. Their number need not equal the number of specimen images.

[Microprobe arrival accounting](data/sa_multipoles/tem/arrivals.csv) and [Nanoprobe arrival accounting](data/sa_multipoles/nano/arrivals.csv) include lost currents and the physical stops. The weighted RMS values below compare each received position to its specimen position after undoing the nominal magnification and common rotation. There is no recentering, refocusing or best-fit alignment. This statistic includes the actual energy spread and field distortion of the transmitted population. Changes in acceptance can change that population.

## SA correction and field limits

The [drive table](../../configs/physics/normal_projector_zoom.json) supplies nine round-lens currents and five independently specified HX1, HX2, HP1, HP2 and DP currents for each Nanoprobe SA setting. The search used the signed joint 3D FEM response of the installed image corrector, an axial transfer solve for round lenses, and finite-angle trajectory checks. At 10,000× and 20,000× the previous multipoles were off. The new large-angle settings turn them on. Applying that fit to the small TEM cone increased the common-radius peak at 10,000× from 0.00499 to 0.0382 nm. The independent Microprobe solutions at 10,000× and 20,000× keep the five multipole currents at zero and retune the nine round lenses. At 50,000× their old currents came from the 100,000× setting. The new 50,000× solution prioritizes small-angle distortion and field over the lowest possible large-angle error. The field model is linear, with no saturation or thermal calculation. The upstream illumination is held fixed. The post-field model reports reverse leakage separately and does not iterate that leakage back into the illumination.

A usable chief-ray ring has all 16 directions on the camera with at most 1% radial error and 0.1° polar error. The clear field also tests nonzero slopes at five radii, with bisection at the first failure. SA uses 32 directions and three inclinations at one third, two thirds and the full test angle. Other ranges use four directions at the full angle. LM and SA use eight bisections, other ranges four. These are sampled bounds at 300,000.55108 eV. See the [TEM rings](data/sa_multipoles/tem/rings.csv) and [Nanoprobe rings](data/sa_multipoles/nano/rings.csv).

The following comparisons retrace the previous 7de2240 and new settings on the same field basis. Each peak is the largest object-referred displacement from the corresponding chief ray. The common diameter is the old Nanoprobe clear diameter in specimen coordinates, used only to fix the comparison radius for both beams. The two illuminations use their own angles. The axis has 16 unique slope directions. Off axis the comparison uses 16 object directions by 16 slope directions. All offsets and RMS values are in nm.

### Microprobe at measured α95 = 0.417321 mrad

| Target | Common Ø (µm) | Axis peak before → after | Common rim peak before → after | New clear Ø (µm) | Peak at new clear rim | Hit-weighted RMS |
|---|---:|---:|---:|---:|---:|---:|
| 10,000× | 2.372684 | 8.3536e-05 → 8.3491e-05 | 0.0049871 → 0.001626 | 2.441838 | 0.0027807 | 0.49584 |
| 20,000× | 1.160836 | 7.5779e-05 → 8.4766e-05 | 0.0080563 → 0.00057231 | 1.222938 | 0.00064731 | 0.27952 |
| 50,000× | 0.413964 | 0.00035613 → 0.00026591 | 0.034128 → 0.029783 | 0.494771 | 0.036238 | 0.24636 |

[All pupil comparisons](data/sa_multipoles/tem/pupil.csv) include RMS, the offset from the ideal image and surviving pairs. The [staggered sweep](data/sa_multipoles/tem/grid.csv) checks transmission at intermediate radii and angles.

The lower TEM rim offsets involve trade-offs. At 20,000× the on-axis peak rose from 0.0000758 to 0.0000848 nm. Relative to applying the large-angle settings to the TEM beam, reoptimizing the small-angle lenses reduced the 20,000× hit-weighted RMS from 1.038 to 0.280 nm and reduced the camera count from 85,400 to 85,212. At 10,000× all 87,500 rays still arrive, but the RMS relative to the ideal image rose from 0.419 to 0.496 nm. The pupil offset compares rays from one object point, so it does not include that point’s chief-ray displacement.

### Nanoprobe at 30 mrad

| Target | Common Ø (µm) | Axis peak before → after | Common rim peak before → after | New clear Ø (µm) | Peak at new clear rim | Hit-weighted RMS |
|---|---:|---:|---:|---:|---:|---:|
| 10,000× | 2.372684 | 31.165 → 2.0053 | 34.24 → 3.5719 | 2.470601 | 3.5982 | 0.86695 |
| 20,000× | 1.160836 | 30.326 → 0.82549 | 32.082 → 1.7442 | 1.235696 | 1.7913 | 0.34547 |
| 50,000× | 0.413964 | 1.6656 → 0.40711 | 6.7887 → 6.0739 | 0.492839 | 7.2563 | 0.30458 |

[All pupil comparisons](data/sa_multipoles/nano/pupil.csv) include RMS, the offset from the ideal image and surviving pairs. The [staggered sweep](data/sa_multipoles/nano/grid.csv) checks transmission at intermediate radii and angles.

At 50,000×, 21,468 Microprobe rays hit the grounded liner and another 10,691 hit the DPA aperture. The 50,000× chief-ray field grew from 0.413964 to 0.494771 µm (+19.52%). At 30 mrad, checking the outermost pupil alone initially suggested 0.493322 µm. Three staggered 20 mrad rays failed at that rim. Requiring all three inclination rings reduced the reported diameter to 0.492839 µm. The larger Nanoprobe field includes points with more blur than the old field edge. Compare the two solutions at the common radius before comparing their outermost usable pixels.

## Fixed SA aperture

The axial centre stays at 1,715.120346 mm. The LM post-objective winding currents and relay set a first gain of 28.292681×. Mi, SA and Mh share 70.552933×. This changes the object diameter selected by a given foil. The LM cartridge adds −6.99 nT on axis at the specimen with a calculated upstream peak magnitude of 52.93 µT. An independent canonical particle pencil checks the transfer at the physical centre within the 1 µm numerical tolerance. The largest imaging pencil error is about 1.18 nm in the simulation. This does not establish machining accuracy. The 100,000× reference retains the original projector-current fit and is independently checked on the refined axial grid.

In the [Microprobe](data/sa_multipoles/station_micro.csv) and [Nanoprobe](data/sa_multipoles/station.csv) Ø20 µm insertion tests, each setting passes all 16 inner rays at 90% of the selected radius through the foil. The foil intercepts all 16 outer rays at 110%. At 100,000× the downstream field is narrower than the selected object so the inner ring misses the camera despite clearing the foil. The same test includes both 50 mm diffraction receivers. The proposed holder, vacuum feedthrough and mechanical tolerances remain unverified.

## Reproduction

From a checkout with the FEM dependencies and active basis installed, run the following in PowerShell with native Qt. Choose new output directories. The reference commands use CPU transport. The recorded run accelerated large batches locally with double-precision CUDA and compared the first 16 paths of each accelerated batch against the CPU integrator, including positions and stops. The local accelerator is outside the repository. Compare counts, currents and optical measurements across machines. File hashes and GUI rendering can vary.

~~~powershell
$env:PYTHONPATH = 'src;.'
python -m tools.nanoprobe_total_field.zoom_ray_diagrams tmp/tem-b --tem-b --count 100000
python -m tools.nanoprobe_total_field.zoom_ray_diagrams tmp/nano-b --count 100000
python -m tools.nanoprobe_total_field.sa_station_check tmp/tem-b/illumination tmp/station_micro.csv
python -m tools.nanoprobe_total_field.sa_station_check tmp/nano-b/illumination tmp/station.csv
foreach ($mode in 'tem-b','nano-b') {
    python -m tools.nanoprobe_total_field.zoom_pupil "tmp/$mode/illumination" "tmp/$mode/pupil.csv" 2.372684178876105 1.1608360051577202 0.41396428837320615 --targets 10000 20000 50000 --sweep "tmp/$mode/grid.csv"
}
~~~

## Separate Si [110] check

The [parallel TEM exposure](images/sa_multipoles/parallel_tem.png) uses the measured current in the central 100 nm radius (45.2192 pA) for a local estimate of 0.00143937 pA/nm². A 21.7337 nm² model region and 10 s exposure give a Poisson draw of 1,952,340 electrons per mode. These draws use the monochromatic parallel exit wave and detector probabilities. They are separate from the 100,000 weighted launch trajectories. The objective apertures are 30 µm for imaging and 100 µm for diffraction. They constrain the scattered pupil downstream of the specimen.

| Raw camera counts | Detected | Blocked | Unresolved | Missed |
|---|---:|---:|---:|---:|
| [10,000× image](data/sa_multipoles/imaging.tif) | 1,756,780 | 193,391 | 2,169 | 0 |
| [50 mm diffraction](data/sa_multipoles/diffraction.tif) | 1,917,546 | 32,625 | 2,169 | 0 |

The TIFFs retain all 2,048 × 2,048 integer pixels. At 10,000× a 28 µm camera pixel spans 2.8 nm at the specimen. The Si dumbbell cannot be resolved with that sampling.

~~~powershell
python -m tools.nanoprobe_total_field.tem_camera tmp/micro-si --illumination tmp/tem-b/illumination --mode both
~~~
