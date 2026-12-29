# Normal B camera imaging from 100× to 100,000×

In **Hard-Edge Lens FEM**, select **Default | B · Dual-gap · Normal**, **Projector → Imaging · camera** and **Installed · linear, no saturation**. Choose a magnification in the adjacent selector. Hover over the result for stage gains, the camera tube, field limits and the SA image check. Custom targets, diffraction and the Si [110] exposure panel have separate controls.

## Full-column validation

The links below open the native FEM widget from the emitting tip to the camera at 3,586.65 mm. All ten settings use one new Normal B launch at seed 1249. Of **100,000 weighted particles**, 87,662 exited the gun and 76,584 passed the 100 µm C2 aperture and reached the specimen. Illumination had four crossovers, α95 = 29.5582 mrad and 770.246972 pA. The main OL stayed at −11.961822103 A. Every setting transported all 76,584 specimen arrivals with their individual energies and currents. All arrived at the camera, with zero stops, misses or reversals. The plots show 64 matched paths each.

The 13 runs including the three inserted-aperture controls were checked by sorting the source IDs and comparing every weight at the specimen and camera. The [run record](data/normal_zoom/run.json) contains file and field hashes. The results describe open-beam transport. There is no specimen scattering in this check. The Si [110] geometric warning visible in the GUI concerns the incident probe. These data do not establish Si resolution.

The central magnifications below are measured from the larger singular value of the lab-frame position map. The maximum relative error across both singular values is 2.30 × 10⁻⁸. The angular span is 0.00000679° around a target of −105.3373595°. The eight near-axis rays for this check are independent of the finite beam. The displayed digits indicate numerical agreement within the model, without mechanical tolerance or field uncertainty estimates.

| GUI ray diagram | Measured × | Angle (°) | Usable chief Ø (µm) | Previous → new 30 mrad clear Ø (µm) | Peak at new clear rim (nm) | 30 mrad hits at chief rim |
|---|---:|---:|---:|---:|---:|---:|
| [LM 100×](images/normal_zoom/LM-100x.png) | 99.999999 | -105.3373613 | 20.03195 | 18.77909 → 20.03195 | 665.41 | 64/64 |
| [LM 200×](images/normal_zoom/LM-200x.png) | 199.999998 | -105.3373614 | 21.62225 | 20.00000 → 21.62225 | 654.25 | 64/64 |
| [LM 500×](images/normal_zoom/LM-500x.png) | 499.999995 | -105.3373619 | 20.47473 | 20.47473 → 20.47473 | 616.55 | 64/64 |
| [Mi 1,000×](images/normal_zoom/Mi-1000x.png) | 999.999977 | -105.3373616 | 13.75660 | 11.99032 → 13.75660 | 123.54 | 64/64 |
| [Mi 2,000×](images/normal_zoom/Mi-2000x.png) | 1,999.999956 | -105.3373619 | 11.80917 | 8.24995 → 11.80917 | 92.18 | 64/64 |
| [Mi 5,000×](images/normal_zoom/Mi-5000x.png) | 4,999.999971 | -105.3373649 | 4.83266 | 3.40056 → 4.75715 | 40.95 | 44/64 |
| [SA 10,000×](images/normal_zoom/SA-10000x.png) | 9,999.999966 | -105.3373581 | 2.44184 | 1.90040 → 2.36553 | 39.39 | 44/64 |
| [SA 20,000×](images/normal_zoom/SA-20000x.png) | 19,999.999944 | -105.3373581 | 1.23690 | 0.92336 → 1.15960 | 32.73 | 36/64 |
| [SA 50,000×](images/normal_zoom/SA-50000x.png) | 50,000.000084 | -105.3373583 | 0.49366 | 0.19499 → 0.42424 | 31.92 | 28/64 |
| [Mh 100,000×](images/normal_zoom/Mh-100000x.png) | 99,999.998137 | -105.3373634 | 0.12532 | 0.12532 → 0.12532 | 2.00 | 64/64 |

All fields are centred specimen diameters. The [chief-ray survey](data/normal_zoom/rings.csv) launches 16 azimuths per ring at zero mechanical slope and 300,000.55108 eV. It stops accepting rings at the first loss, radial error above 1% or angular error above 0.1°. **30 mrad clear** also requires four pupil directions at 16 field azimuths at the centre, quarter, half, three-quarter and full radius, with four bisections on the first failing interval. The last column tests the larger chief-ray rim, where clipping can still occur.

The [independent pupil check](data/normal_zoom/pupil.csv) uses 16 field azimuths × 16 directions at exactly 30 mrad. All ten clear rims passed 256/256. The [interior sweep](data/normal_zoom/sweep.csv) rotates the pupil sampling by another 11.25° and tests 10, 20 and 30 mrad at 25%, 50%, 75% and 100% of each clear radius. All 39,936 probes passed across ten open settings and three SA insertions. These are sampled bounds at reference energy. They do not cover every ray in a continuous pupil or imply uniform illumination, resolution or use of the whole 2,048 × 2,048 sensor with 28 µm pixels.

## LM and Mi residuals at fixed object positions

The control recomputes the excitation table from [9c6afa6](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/9c6afa6b4eb468ea108f6d30a404631078da262b) with the original straight liner. Both cases use the same newly solved basis. The [comparison](data/normal_zoom/comparison.csv) includes the axis, half the previous chief radius and the previous chief rim. Peak and RMS are distances from the corresponding chief hit divided by target magnification. The pupil CSV also gives distances to the ideal rotated image. Offsets are geometric distances in the object plane.

| × | Fixed radius (µm) | Peak before → after (nm) | RMS before → after (nm) | Max radial error over each usable field (%) | Fixed-rim angular error (°) |
|---:|---:|---:|---:|---:|---:|
| 100 | 9.38955 | 1169.35 → 606.99 | 726.71 → 445.24 | 0.5922 → 0.4687 | 0.08838 → 0.07140 |
| 200 | 10.00000 | 758.55 → 590.80 | 555.13 → 451.70 | 0.2415 → 0.1832 | 0.08400 → 0.06044 |
| 500 | 10.23737 | 639.43 → 616.55 | 489.63 → 469.78 | 0.3457 → 0.0995 | 0.08928 → 0.07872 |
| 1,000 | 5.99516 | 153.41 → 106.79 | 114.22 → 79.19 | 0.6436 → 0.4449 | 0.00908 → 0.00688 |
| 2,000 | 4.12498 | 96.35 → 64.74 | 76.96 → 49.83 | 0.7145 → 0.2491 | 0.09299 → 0.00240 |
| 5,000 | 1.70028 | 48.99 → 31.68 | 42.44 → 29.45 | 0.9767 → 0.5392 | 0.04198 → 0.00046 |

All six field-wide radial maxima decreased. At the old rim alone, radial error increased from 0.4269% to 0.4446% at 100× and from 0.0510% to 0.0827% at 200×. At 500× the sampled diameter did not grow. The optimisation reduced the peak and RMS at that radius.

## SA aperture and clipping controls

The previous first image at about 1,715 mm was upstream of TL11. Re-energising the 42 existing post-objective windings allows the first internal zero of B(z) to reach the aperture at **2,424.400 mm** in the SA band. The other bands retain their own first conjugates. The SA solve refines the first 40 mm of the downstream field fourfold and verifies it again at twice that density. A separate symmetric canonical pencil measures near-axis angle independence by interpolation across the physical aperture station. The axial acceptance limit is 1 µm. This checks first-order conjugacy and does not remove the finite-angle blur.

The proposed grounded adapter expands only the 112 mm drift between the downstream face of the retracted BF station at 3,474.65 mm and the camera. The bore steps from 20 to 28 mm, with a 0.75 mm wall and 29.5 mm outer diameter. The existing upstream liner, 12 mm DPA bore and detector are unchanged. Transport checks the field and spline support for a zero-field drift before permitting the larger radius. The adapter is a modelled design change for these ten camera presets. Housing fit and mechanical approval remain open.

| GUI with Ø200 µm SA aperture | First image z (mm) | First gain × | Pencil Δz (nm) | Hits at old rim with retuned optics, straight → stepped | 30 mrad clear Ø with retuned optics, straight → stepped (µm) |
|---|---:|---:|---:|---:|---:|
| [10,000×](images/normal_zoom/SA-10000x-SA200.png) | 2424.400000 | 77.95849 | +1.714 | 144 → 256 / 256 | 1.93156 → 2.36553 |
| [20,000×](images/normal_zoom/SA-20000x-SA200.png) | 2424.400000 | 113.59921 | +3.633 | 176 → 256 / 256 | 0.92336 → 1.15960 |
| [50,000×](images/normal_zoom/SA-50000x-SA200.png) | 2424.400000 | 84.34466 | +2.005 | 256 → 256 / 256 | 0.33292 → 0.42424 |

The [tube controls](data/normal_zoom/sa_control.csv) isolate the effect of the adapter. Inserting the 0.2 mm thick [200 µm aperture](data/normal_zoom/sa_inserted.csv) in a second run retained all 76,584 weighted camera hits and all 256 edge probes at each SA setting. The ordinary zoom presets leave the objective and SA foils retracted. At the outer chief-only radius the remaining SA losses occur in the 10 mm radius liner between 3,422 and 3,474 mm, upstream of the adapter. Those radii are excluded from the clear field.

At 50,000× the 30 mrad peak offset at the previous chief rim increased from **3.13 to 31.40 nm** as the multipoles were switched off for the new conjugate relay. The larger clear field comes with a loss in finite-angle image quality. At 10,000× and 20,000× the old rim lost rays, so the old peaks are conditional on transmission and cannot represent a full pupil.

## Excitation and real images

The band names follow [Tecnai imaging modes, p. 4](https://www.dartmouth.edu/emlab/docs/fei_tecnai_f20_modes_doc.pdf#page=4). The boundaries and drives are model-specific. [JEOL describes coordinated excitation for rotation-free imaging](https://www.jeol.com/words/emterms/20121023.102457.php). The model keeps the signed magnetic rotation including each image inversion, with no digital rotation.

The [current table](../../configs/physics/normal_projector_zoom.json) sets TL11, TL12, TL21, TL22, image ADL and starting values for DL, IL, P1 and P2. The last four are refined on the calibrated mesh. LM and SA use separate post-objective currents constrained by the upstream field and signed field integral. The SA incremental leakage relative to the bare OL is −6.99 nT at the sample and 52.93 µT peak upstream. The original Normal B illumination is held fixed at the specimen handoff. HX1, HX2, HP1, HP2 and DP remain installed and are energised only at 100,000×. A common linear 3D FEM basis for the OL cartridge and image relay is combined with the downstream projector fields. Saturation and heating are excluded.

Each row has **four internal real specimen images** at successive zeros of B. The five gains are absolute ratios of cumulative A, starting at unity and ending at the camera. Their product is the requested magnification. The cyan RMS beam waists are measured separately from the amber images. The [series CSV](data/normal_zoom/series.csv) includes the winding currents, image locations, gains and both singular values.

| × | I1, I2, I3, I4 from tip (mm) | Successive gains through the camera | Post-specimen RMS waists |
|---:|---|---|---:|
| 100 | 1689.043, 2218.629, 2793.976, 2889.227 | 21.116 × 0.80099 × 1.2575 × 0.67736 × 6.9412 | 5 |
| 200 | 1689.043, 2225.335, 2775.523, 2897.992 | 21.116 × 0.91247 × 2.1705 × 0.62076 × 7.7038 | 5 |
| 500 | 1689.043, 2217.689, 2730.484, 2937.709 | 21.116 × 0.73333 × 2.9724 × 0.70582 × 15.39 | 5 |
| 1,000 | 1715.120, 2122.552, 2651.742, 2925.173 | 70.553 × 1.1261 × 1.3257 × 0.8107 × 11.711 | 5 |
| 2,000 | 1715.120, 2227.753, 2418.235, 2949.137 | 70.553 × 0.65591 × 2.058 × 0.97659 × 21.504 | 5 |
| 5,000 | 1715.120, 2222.824, 2327.713, 2972.581 | 70.553 × 0.47979 × 0.56196 × 3.2828 × 80.068 | 5 |
| 10,000 | 2424.400, 2589.355, 2805.477, 2952.180 | 77.958 × 3.1416 × 0.83787 × 2.0288 × 24.019 | 5 |
| 20,000 | 2424.400, 2597.890, 2810.215, 2952.984 | 113.6 × 3.3522 × 0.94656 × 2.239 × 24.782 | 5 |
| 50,000 | 2424.400, 2682.496, 2779.225, 2955.192 | 84.345 × 5.4438 × 2.8884 × 1.3893 × 27.138 | 5 |
| 100,000 | 1715.120, 2159.987, 2693.756, 2960.827 | 70.553 × 0.32511 × 6.9973 × 17.497 × 35.61 | 4 |

## Reproduction

Use a fresh output directory in a Windows checkout with native Qt and the project environment. The first command launches the source once. Subsequent commands use those same landings. The ten diameter arguments are fixed object-space control points in µm.

~~~powershell
$env:PYTHONPATH = 'src;.'
$py = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$out = 'tmp/normal-zoom-check'
& $py -Bu "$tools/zoom_ray_diagrams.py" $out --count 100000
& $py -Bu "$tools/zoom_ray_diagrams.py" "$out/foil" --incident "$out/illumination" --targets 10000 20000 50000 --sa-aperture-um 200
& $py -Bu "$tools/zoom_pupil.py" "$out/illumination" "$out/pupil.csv" 18.779092663304734 20 20.474731608291233 11.990315823806451 8.24995120324715 3.4005598845392253 1.9938656467843594 0.9687710161150648 0.19498873112013473 0.1253224950022882 --sweep "$out/sweep.csv"
& $py -Bu "$tools/zoom_pupil.py" "$out/illumination" "$out/foil/pupil.csv" 1.9938656467843594 0.9687710161150648 0.19498873112013473 --targets 10000 20000 50000 --sa-aperture-um 200 --sweep "$out/foil/sweep.csv"
~~~

The archived sweep combines both sweep files and adds the SA diameter column. The reference commands use the repository transport. This run used a local double-precision CUDA implementation of the same integration steps for the large projection batches. The first 16 paths of each of 65 batches were checked against CPU transport, including stops and endpoints. The 16 × 16 edge tests use CPU transport. The local accelerator is outside the repository. Compare the measured values and transport counts when reproducing the results, since execution time, image rendering and binary hashes can vary by machine.
