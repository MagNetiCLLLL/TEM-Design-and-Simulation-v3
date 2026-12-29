# Normal B imaging from 100× to 100,000×

In **Hard-Edge Lens FEM**, select **Default | B · Dual-gap · Normal**, **Projector → Imaging · camera** and **Installed · linear, no saturation**. The next selector lists LM, Mi, SA and Mh. A preset changes the downstream currents and sends the current specimen arrivals through the projector again. Hover over the result for the gains, currents and edge checks. **Custom…** allows other targets without the common orientation constraint. Si [110] exposures keep separate controls.

## Camera and field measurements

The links open captures of the actual FEM page, from the tip to the camera at z = 3,586.65 mm. Measured magnification is the larger singular value of the central position map. The [series data](data/normal_zoom/series.csv) also give the smaller one, the signed currents and image positions. All diameters refer to the specimen. The diagram uses a 2,048 × 2,048 camera with 28 µm pixels.

| GUI view | Measured × | Rotation (°) | Transmitted Ø (µm) | Usable chief Ø (µm) | 30 mrad clear Ø (µm) | 30 mrad hits at chief rim | Max rim offset (nm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [LM 100×](images/normal_zoom/LM-100x.png) | 100.000000 | -105.33736191 | 79.125 | 18.779 | 18.779 | 64/64 | 1169.3 |
| [LM 200×](images/normal_zoom/LM-200x.png) | 199.999999 | -105.33736200 | 80.372 | 20 | 20 | 64/64 | 758.55 |
| [LM 500×](images/normal_zoom/LM-500x.png) | 499.999995 | -105.33736197 | 41.462 | 20.475 | 20.475 | 64/64 | 639.43 |
| [Mi 1,000×](images/normal_zoom/Mi-1000x.png) | 999.999979 | -105.33736215 | 17.289 | 11.99 | 11.99 | 64/64 | 153.41 |
| [Mi 2,000×](images/normal_zoom/Mi-2000x.png) | 1,999.999981 | -105.33736335 | 10.03 | 8.25 | 8.25 | 64/64 | 96.346 |
| [Mi 5,000×](images/normal_zoom/Mi-5000x.png) | 4,999.999959 | -105.33736366 | 3.9376 | 3.4006 | 3.4006 | 64/64 | 48.986 |
| [SA 10,000×](images/normal_zoom/SA-10000x.png) | 9,999.999862 | -105.33736444 | 1.9939 | 1.9939 | 1.9004 | 36/64 | 32.245 |
| [SA 20,000×](images/normal_zoom/SA-20000x.png) | 19,999.999770 | -105.33736474 | 0.96877 | 0.96877 | 0.92336 | 44/64 | 32.581 |
| [SA 50,000×](images/normal_zoom/SA-50000x.png) | 49,999.998934 | -105.33736285 | 0.3874 | 0.19499 | 0.19499 | 64/64 | 3.0701 |
| [Mh 100,000×](images/normal_zoom/Mh-100000x.png) | 99,999.998137 | -105.33736336 | 0.19094 | 0.12532 | 0.12532 | 64/64 | 1.9619 |

- **Transmitted** requires every chief ray to reach the camera. **Usable chief** also requires ≤1% radial scale error and ≤0.1° polar error against the requested image. Both stop at the first failing ring. Each ring uses 16 azimuths, zero initial mechanical slope and the reference energy of 300,000.55108 eV. There were 4,240 chief rays across ten settings. The [ring data](data/normal_zoom/rings.csv) include failed samples. Radial errors are fractions. Magnification and azimuth errors are calculated only for hits.
- **30 mrad clear** further requires four 30 mrad launch directions at every tested azimuth to pass. The check samples the centre, quarter, half, three-quarter and full usable radius, then bisects the first loss interval four times. The last two columns evaluate the original chief rim. Offsets are the largest distances from the corresponding chief rays among camera hits, divided by the nominal magnification. The CSV also includes a 1 mrad test.
- At 10,000× and 20,000× the last 10 mm radius liner intercepted 28 and 20 of the 64 marginal rays, respectively. At 100× all passed but the largest marginal offset was 1.17 µm at the specimen. These finite geometric checks do not certify resolution, uniform illumination, the unsampled pupil, or a rectangular image spanning the entire sensor.

## How the settings were chosen

The band names follow [Tecnai imaging modes, p. 4](https://www.dartmouth.edu/emlab/docs/fei_tecnai_f20_modes_doc.pdf#page=4). The boundaries and excitations here belong to this model. SA denotes an imaging range only. Both the objective and selected-area apertures are out for this open-beam survey. An image conjugate at the selected-area aperture would need its own calibration before selected-area diffraction.

[JEOL describes coordinated lens excitation for rotation-free imaging](https://www.jeol.com/words/emterms/20121023.102457.php). Its [JEM-1400Flash optical system](https://www.jeol.com/solutions/applications/details/EM2020-11E.php) illustrates reducing the initial image with an objective mini lens while keeping the objective powered. Here the existing post-specimen cartridge provides the LM adjustment. The main OL stays at −11.961822103 A, with the Normal B illumination, 100 µm C2 aperture, camera and column bores fixed.

The [current table](../../configs/physics/normal_projector_zoom.json) supplies initial drives. LM changes the 42 downstream cartridge currents in directions constrained by the upstream axial field samples and the signed field integral. Peak incremental upstream field remains 52.93 µT relative to the bare OL. The sample increment is about −7 nT. TL11, TL12, TL21, TL22, image ADL, DL, IL, P1 and P2 distribute the power. HX1, HX2, HP1, HP2 and DP are off through 20,000× to reduce off-axis errors and powered at the two highest settings. All poles remain installed.

For each setting a linear joint 3D FEM basis for the objective insert and image relay (91 × 19 × 1,230 grid, 3,935,740 unknowns across the two sectors) is combined with the installed downstream projector fields. The model uses fixed permeability and excludes saturation and heating. The four downstream drives are refined on the actual axial mesh for imaging conjugacy, signed magnification and total rotation. An inverted real image adds 180° to the signed Larmor phase. The target angle is −105.3373595° in the camera frame, inherited from the 100,000× setting. Verification uses a doubled axial integration density and eight symmetric near-axis rays in both lab axes. The observed span is 0.00000284° in this discretization. No display rotation is applied.

The four intermediate real images are successive internal zeros of B(z). Each gain is the absolute ratio of consecutive cumulative A values, starting at unity. They multiply to the requested camera magnification. A gain below unity is a reducing relay. A single winding need not form a separate image. The cyan beam waists and the amber image planes have different definitions.

| Target | Specimen → I1 | I1 → I2 | I2 → I3 | I3 → I4 | I4 → camera |
|---|---:|---:|---:|---:|---:|
| 100× | 21.1163 | 0.5174 | 0.6251 | 0.9539 | 15.3519 |
| 200× | 21.1163 | 0.4834 | 1.3522 | 0.8694 | 16.6662 |
| 500× | 21.1163 | 0.4386 | 5.0675 | 0.6859 | 15.5307 |
| 1,000× | 70.5528 | 0.6704 | 1.0976 | 0.7719 | 24.9535 |
| 2,000× | 70.5528 | 0.5242 | 1.6118 | 0.6523 | 51.4412 |
| 5,000× | 70.5528 | 0.6027 | 1.1535 | 1.7476 | 58.3334 |
| 10,000× | 70.5528 | 0.4240 | 1.4782 | 3.3564 | 67.3734 |
| 20,000× | 70.5528 | 0.5097 | 1.0355 | 7.6402 | 70.2945 |
| 50,000× | 70.5528 | 0.3251 | 6.9147 | 11.8836 | 26.5284 |
| 100,000× | 70.5528 | 0.3251 | 6.9973 | 17.4968 | 35.6101 |

## LM control experiment

A separate fit kept the entire 100,000× insert fixed and adjusted only DL, IL, P1 and P2 for the same scale and orientation. At 100× the usable diameter rose from 0.355 to 18.779 µm after retuning the upstream portion of the projector. At a nominal 2 mm image radius (20 µm object radius), the fixed-insert control lost all 16 rays to the liner. LM passed 16/16 with up to 14.42% radial error and 1.63° angular error. That ring is outside the usable field. At 200× and 500× the same 2 mm test gave maximum radial errors of 0.051% and 0.071% respectively.

| Target | Control DL / IL / P1 / P2 (A) | Control usable Ø (µm) | Control transmitted Ø (µm) |
|---|---|---:|---:|
| 100× | −3.06848 / 1.90061 / 19.90181 / 2.83443 | 0.355 | 17.526 |
| 200× | −0.56368 / 2.58291 / 16.64628 / 2.95589 | 0.384 | 21.622 |
| 500× | −0.08561 / 4.95180 / 12.29882 / 3.26209 | 0.370 | 12.346 |

## Reproduction

From a Windows checkout with the project environment installed, use native Qt and a new output directory.

~~~powershell
$env:PYTHONPATH = 'src;.'
.\.venv\Scripts\python.exe -Bu tools/nanoprobe_total_field/zoom_ray_diagrams.py tmp/normal-zoom-check --count 2048
~~~

The figures share one fresh 2,048-launch run at seed 1249. Of 1,796 gun exits, 1,562 reached the specimen and all 1,562 reached the camera in each open-beam setting with 771.025 pA of weighted current. Each figure displays 64 matched paths. The field survey uses separate test particles. The Si geometric screen shown in the GUI concerns incident probe quality. No specimen scattering or Si resolution test enters this calibration.

Omit the count option for 100,000 launches, or use `--incident` to continue a matching Normal B specimen run. A separate 100,000-launch illumination check reached 87,662 gun exits, 76,584 specimen arrivals, 770.247 pA and 29.558 mrad α95 with four illumination crossovers. This larger run stopped at the specimen. The GUI and CLI both solve from the installed fields and excitation settings. None of these screenshots or CSV files is loaded to calibrate the optics.
