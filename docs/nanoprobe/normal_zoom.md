# Previous Normal B imaging and selected-area diffraction study

The measurements below use the former projector currents and convergent Nanoprobe illumination. For current controls, parallel TEM, all ten conjugacy checks and the latest GUI captures see [the updated B calibration](sa_multipoles.md).

In **Hard-Edge Lens FEM** use **Default | B · Dual-gap · Normal** and **Installed · linear, no saturation**. Choose **Imaging · camera** to select one of ten magnifications. At SA magnifications or in 50 mm camera or screen diffraction, choose **SA aperture** to retract the strip or insert a 20, 50, 100, 200 or 400 µm hole. The readout gives the nominal selected diameter at the specimen. The tooltip includes the physical plane, first-image gain and independent focus check. The LM first image lies outside the holder, so LM uses the retracted aperture.

## One physical aperture and one selected area

The [post-objective currents](../../configs/physics/normal_projector_cartridge.json) are identical in SA imaging and both 50 mm diffraction settings. The relay currents downstream are specific to the receiver and optical mode. This keeps the first real image and its gain fixed while the final detector switches from a specimen image to an angular distribution. The common reference energy is 300,000.55108 eV. Each specimen arrival still retains its own energy.

The thin foil centre is fixed at **1,715.120346 mm from the tip**, 115.92035 mm after the specimen entrance. Only the strip moves transversely. The ray tracer enforces the actual 0.2 mm foil thickness and bore. The previous 2,424.400 mm station becomes an empty spacer. The original 80 mm diameter holder would collide with the lower OL assembly. The proposed grounded nonmagnetic slide has a 36 mm outer diameter, 6 mm length and a 5.76 mm through bore matching the liner. It sits in the 59.2 mm ID sleeve between the deflector end at 1,706.9 mm and the stigmator start at 1,731.9 mm. This is an envelope and transport model for the Normal B FEM presets. The strip drive, liner slot, feedthrough, vacuum seal, positioning tolerances and CAD fit remain unverified. Other methods and the base assembly manifests retain their original layout.

The solver finds internal zeros of the angular transfer B(z). The first one must coincide with the fixed mechanical plane within 1 µm. It repeats the integration at twice the density after refining the initial 40 mm. An independent eight-ray canonical pencil interpolates the transfer across the foil centre. These are numerical residuals in the model. They do not establish nanometre mechanical accuracy.

| GUI with Ø200 µm inserted | First image from tip (mm) | First gain × | Pencil Δz (nm) | Ø20 µm hole at specimen (nm) | Camera length (mm) |
|---|---:|---:|---:|---:|---:|
| [SA 10,000×](images/normal_zoom/SA-10000x-SA200.png) | 1715.120345789 | 70.552933 | +1.176 | 283.4751 | — |
| [SA 20,000×](images/normal_zoom/SA-20000x-SA200.png) | 1715.120345789 | 70.552933 | +1.176 | 283.4751 | — |
| [SA 50,000×](images/normal_zoom/SA-50000x-SA200.png) | 1715.120345789 | 70.552933 | +1.176 | 283.4751 | — |
| [Diffraction · screen](images/normal_zoom/Diff-flu_screen-SA200.png) | 1715.120466238 | 70.553014 | +121.624 | 283.4748 | 49.99999950 |
| [Diffraction · camera](images/normal_zoom/Diff-camera-SA200.png) | 1715.120345789 | 70.552933 | +1.176 | 283.4751 | 49.99999907 |

The [20 µm foil test](data/normal_zoom/sa_station.csv) traces two rings at 90% and 110% of the predicted specimen radius. In each of the five cases, all 16 inner chief rays reached the receiver and all 16 outer rays stopped on the SA foil. The nominal selected diameter is the opening divided by the magnitude of the first image gain. The usable field can be smaller. See the [200 µm insertion measurements](data/normal_zoom/sa_inserted.csv) and [clear-rim test](data/normal_zoom/sa_control.csv).

## Full-column verification

One fresh 100,000-particle launch at seed 1249 produced 87,662 gun exits and 76,584 arrivals at both the 100 µm C2 aperture exit and the specimen. The main OL stayed at −11.961822103 A. Normal B illumination retained four crossovers, α95 = 29.5582 mrad and 770.246972 pA. All 76,584 weighted rays reached the selected receiver in each of the ten retracted and five inserted runs, without stops, misses or turns. The [run record](data/normal_zoom/run.json) lists the field and file hashes. Each GUI capture shows 64 matched trajectories. The Si [110] geometric warning in the GUI concerns the incident probe. Open-beam transport does not test Si scattering or resolution.

Both singular values of the central two-dimensional image map were measured using near-axis rays. The maximum relative magnification error is 2.3e-08. The central signed angle spans 4.286e-06° around the target −105.3373595°, including inversions, without digital rotation.

| GUI with SA out | Measured × | Angle (°) | Chief Ø (µm) | 30 mrad clear Ø (µm) | Peak offset at clear rim (nm) | 30 mrad hits at chief rim |
|---|---:|---:|---:|---:|---:|---:|
| [LM 100×](images/normal_zoom/LM-100x.png) | 99.999999 | -105.3373613 | 20.03195 | 20.03195 | 665.41 | 64/64 |
| [LM 200×](images/normal_zoom/LM-200x.png) | 199.999998 | -105.3373614 | 21.62225 | 21.62225 | 654.25 | 64/64 |
| [LM 500×](images/normal_zoom/LM-500x.png) | 499.999995 | -105.3373619 | 20.47473 | 20.47473 | 616.55 | 64/64 |
| [Mi 1,000×](images/normal_zoom/Mi-1000x.png) | 999.999977 | -105.3373616 | 13.75660 | 13.75660 | 123.54 | 64/64 |
| [Mi 2,000×](images/normal_zoom/Mi-2000x.png) | 1,999.999956 | -105.3373619 | 11.80917 | 11.80917 | 92.18 | 64/64 |
| [Mi 5,000×](images/normal_zoom/Mi-5000x.png) | 4,999.999971 | -105.3373649 | 4.83266 | 4.75715 | 40.95 | 44/64 |
| [SA 10,000×](images/normal_zoom/SA-10000x.png) | 10,000.000224 | -105.3373649 | 2.44184 | 2.37268 | 34.24 | 28/64 |
| [SA 20,000×](images/normal_zoom/SA-20000x.png) | 20,000.000416 | -105.3373656 | 1.22294 | 1.16084 | 32.08 | 36/64 |
| [SA 50,000×](images/normal_zoom/SA-50000x.png) | 50,000.000382 | -105.3373628 | 0.41396 | 0.41396 | 6.79 | 64/64 |
| [Mh 100,000×](images/normal_zoom/Mh-100000x.png) | 99,999.998137 | -105.3373634 | 0.12532 | 0.12532 | 2.00 | 64/64 |

Field diameters are measured at the specimen. The [chief-ray survey](data/normal_zoom/rings.csv) uses 16 azimuths per ring at reference energy. A ring fails on a lost chief ray, radial error over 1% or angular error over 0.1°. The clear diameter also requires four pupil directions at 30 mrad per azimuth, sampled at the centre, quarter, half, three-quarter and full radii. The survey bisects the first failing interval eight times in SA and four times elsewhere. It is a sampled bound. The last column can show clipping outside the clear field. The camera retains the earlier 112 mm long, 28 mm bore stepped adapter downstream of BF. The upstream liner and DPA still limit the field.

The [dense pupil check](data/normal_zoom/pupil.csv) traces 16 field azimuths × 16 pupil directions per ring. Offsets are distances to the corresponding chief ray divided by target magnification. All 256 rays reached the camera at each reported clear rim. The [sweep](data/normal_zoom/sweep.csv) changes the pupil azimuths by 11.25° and uses four field radii with 10, 20 and 30 mrad tilts. All 39,936 probes passed in ten open and three inserted imaging runs.

## SA comparison with the previous fixed station

The [comparison](data/normal_zoom/comparison.csv) uses the [previous revision](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/5d6ce6c3b7ce44e4e48d6fc14536d6023763dc38) as a historical control. The same old field radius is tested in both cases. The increase in radial sampling density affects the resolution of the reported diameter.

| × | Previous → current clear Ø (µm) | Peak at previous clear rim before → after (nm) | Current hits at previous rim |
|---:|---:|---:|---:|
| 10,000 | 2.365530 → 2.372684 | 39.392 → 34.225 | 256/256 |
| 20,000 | 1.159597 → 1.160836 | 32.731 → 32.079 | 256/256 |
| 50,000 | 0.424243 → 0.413964 | 31.924 → 6.950 | 256/256 |

At 50,000× the full HX, HP and DP excitation is restored. At the old 0.42424 µm diameter the polar error is 0.10401°, just outside the retained 0.1° limit. All 256 rays pass. The new diameter is limited by distortion. At 0.30 µm diameter the peak is 4.949 nm. LM, Mi and Mh retain their imaging drives. The [zoom table](../../configs/physics/normal_projector_zoom.json) supplies the relay currents and initial DL, IL, P1 and P2 drives. The [series](data/normal_zoom/series.csv) gives the calibrated currents and four real images. Consecutive absolute gain ratios multiply to the final magnification. Cyan RMS waists and amber image planes describe distinct measurements.

| × | I1, I2, I3, I4 from tip (mm) | Successive gains through the camera | Post-specimen RMS waists |
|---:|---|---|---:|
| 100 | 1689.043, 2218.629, 2793.976, 2889.227 | 21.116 × 0.80099 × 1.2575 × 0.67736 × 6.9412 | 5 |
| 200 | 1689.043, 2225.335, 2775.523, 2897.992 | 21.116 × 0.91247 × 2.1705 × 0.62076 × 7.7038 | 5 |
| 500 | 1689.043, 2217.689, 2730.484, 2937.709 | 21.116 × 0.73333 × 2.9724 × 0.70582 × 15.39 | 5 |
| 1,000 | 1715.120, 2122.552, 2651.742, 2925.173 | 70.553 × 1.1261 × 1.3257 × 0.8107 × 11.711 | 5 |
| 2,000 | 1715.120, 2227.753, 2418.235, 2949.137 | 70.553 × 0.65591 × 2.058 × 0.97659 × 21.504 | 5 |
| 5,000 | 1715.120, 2222.824, 2327.713, 2972.581 | 70.553 × 0.47979 × 0.56196 × 3.2828 × 80.068 | 5 |
| 10,000 | 1715.120, 2197.258, 2604.689, 2971.739 | 70.553 × 0.98134 × 0.8793 × 2.1919 × 74.939 | 5 |
| 20,000 | 1715.120, 2260.769, 2687.699, 2972.622 | 70.553 × 0.29613 × 1.1242 × 10.6 × 80.331 | 5 |
| 50,000 | 1715.120, 2160.045, 2700.355, 2938.336 | 70.553 × 0.29611 × 6.3302 × 24.181 × 15.635 | 5 |
| 100,000 | 1715.120, 2159.987, 2693.756, 2960.827 | 70.553 × 0.32511 × 6.9973 × 17.497 × 35.61 | 4 |

## Reproduction

Use the project environment and native Qt. The [band names](https://www.dartmouth.edu/emlab/docs/fei_tecnai_f20_modes_doc.pdf#page=4) are based on Tecnai nomenclature. The settings and field limits here apply to this simulation. The [rotation compensation principle](https://www.jeol.com/words/emterms/20121023.102457.php) is realised by coordinated physical lens excitation. The model uses linear FEM with the joint 3D OL and relay basis, ignoring saturation and heating.

~~~powershell
$env:PYTHONPATH = 'src;.'
$py = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$out = 'tmp/normal-sa-check'
& $py -Bu "$tools/zoom_ray_diagrams.py" $out --count 100000
& $py -Bu "$tools/zoom_ray_diagrams.py" "$out/foil" --incident "$out/illumination" --targets 10000 20000 50000 --sa-aperture-um 200
& $py -Bu "$tools/sa_station_check.py" "$out/illumination" "$out/sa_station.csv"
foreach ($receiver in @('camera','flu_screen')) {
    & $py -Bu "$tools/projector_trace.py" "$out/$receiver" --incident "$out/illumination" --mode diffraction --target 50 --detector $receiver --selected-area-um 200
}
& $py -Bu "$tools/whole_ray_diagram.py" "$out/illumination" "$out/camera" "$out/camera.png" --diffraction-camera
& $py -Bu "$tools/whole_ray_diagram.py" "$out/illumination" "$out/flu_screen" "$out/screen.png"
& $py -Bu "$tools/zoom_pupil.py" "$out/illumination" "$out/pupil.csv" 18.779092663304734 20 20.474731608291233 11.990315823806451 8.24995120324715 3.4005598845392253 1.9938656467843594 0.9687710161150648 0.19498873112013473 0.1253224950022882 --sweep "$out/sweep.csv"
& $py -Bu "$tools/zoom_pupil.py" "$out/illumination" "$out/foil/pupil.csv" 2.3655303572312527 1.1595971068281241 0.42424272572365046 --targets 10000 20000 50000 --sa-aperture-um 200 --sweep "$out/foil/sweep.csv"
& $py -Bu "$tools/zoom_pupil.py" "$out/illumination" "$out/previous.csv" 2.3655303572312527 1.1595971068281241 0.42424272572365046 --targets 10000 20000 50000
& $py -Bu "$tools/zoom_pupil.py" "$out/illumination" "$out/300nm.csv" 0.30 --targets 50000
~~~

The diameter arguments are fixed specimen-space comparison points in µm. The archived pupil table includes the last two controls under previous and test_300nm. The sweep combines both aperture states. The reference commands use the repository CPU transport. The recorded run used a local double-precision CUDA implementation of the same steps for large batches. The first 16 paths of each of 75 transport batches were cross-checked against CPU transport. The edge probes used CPU integration. The local accelerator is outside the repository. Compare physical values, individual weights and counts when reproducing this run. Timings, GUI rendering and file hashes may vary across machines.
