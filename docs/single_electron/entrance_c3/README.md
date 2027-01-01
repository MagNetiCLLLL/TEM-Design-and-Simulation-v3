# Ideal Coil imaging at 4,900×

The [4,800× reference](../regional_c3/README.md) and the new setting use the same mechanical column and segmented windings. The new setting increases imaging gain by **2.08%** and keeps the near-axis diffraction length at 50 mm. Nanoprobe C3 accumulated up to the IL entrance falls by **0.28116 mm**. Part of that gain is lost downstream. The full 30 mrad object-space RMS error decreases by **1.919 nm**.

The IL, P1 and P2 peak group currents, turn-weighted RMS currents and absolute ampere-turns decrease in both projection settings. The linked objective uses slightly higher current. The imaging beam occupies more of the final bore, with less remaining nominal clearance. All four complete [GUI traces](#full-gui-captures) pass the sample-to-camera transport check. The 30 mrad error remains above 1 µm in object space. This vacuum transport test does not demonstrate atomic resolution.

## The back of the objective and the relay entrance

![Signed C3 from the specimen through the DL winding to the entrance of IL](nano-entrance.png)

All distances start at the emitting tip. The table follows a paraxial ray launched at the on-axis specimen point with unit initial slope through the total signed magnetic field of the round lenses. The bounds come from the winding positions. At the objective we use the actual rear winding pack inside the yoke. Each cumulative value includes all overlapping fringe fields.

| Cumulative to | z (mm) | Previous C3 (mm) | Current C3 (mm) | Change (mm) | Reduction |
|---|---|---|---|---|---|
| OL rear pack exit | 1801.90 | 46.477119 | 46.184545 | -0.292574 | 0.630% |
| DL entrance | 1851.90 | 45.933535 | 45.492395 | -0.441141 | 0.960% |
| DL centre | 1896.90 | 46.672357 | 46.181869 | -0.490489 | 1.051% |
| 1,900 mm reference | 1900.00 | 46.721720 | 46.252545 | -0.469175 | 1.004% |
| DL exit | 1941.90 | 46.935830 | 46.656942 | -0.278888 | 0.594% |
| IL entrance | 1985.90 | 47.095679 | 46.814518 | -0.281162 | 0.597% |
| IL centre | 2066.90 | 48.767982 | 48.691852 | -0.076130 | 0.156% |
| Camera | 2986.65 | 48.796480 | 48.729919 | -0.066561 | 0.136% |

### Contributions of successive intervals

| Physical interval | z (mm) | Previous (mm) | Current (mm) | Change (mm) |
|---|---|---|---|---|
| Specimen to OL winding | 1599.2–1656.9 | 52.516878 | 52.550997 | 0.034119 |
| OL rear winding | 1656.9–1801.9 | -6.039758 | -6.366452 | -0.326693 |
| OL to DL gap | 1801.9–1851.9 | -0.543584 | -0.692151 | -0.148567 |
| DL first half | 1851.9–1896.9 | 0.738822 | 0.689474 | -0.049348 |
| DL second half | 1896.9–1941.9 | 0.263473 | 0.475073 | 0.211600 |
| DL to IL gap | 1941.9–1985.9 | 0.159849 | 0.157576 | -0.002274 |
| IL first half | 1985.9–2066.9 | 1.672303 | 1.877334 | 0.205032 |
| IL centre to camera | 2066.9–2986.65 | 0.028498 | 0.038067 | 0.009570 |

The first two rows sum to the contribution at the rear OL winding exit. Negative intervals decrease the running integral. They depend on the ray entering the interval and on the fields of other lenses. The full integral at a conjugate gives the object-referred magnetic C3. The finite-angle test below also includes the electric field and higher orders.

Starting at the **exit** of the rear OL winding instead of the specimen changes the comparison. From that exit to the DL centre the signed contribution changes from +0.195238 to −0.002677 mm. Extending this window to the IL entrance gives +0.618560 to +0.629972 mm, a slight increase. The second half of DL adds 0.211600 mm more than before. The improvement at the IL entrance therefore depends on the reduction through the rear objective.

The contribution after the IL entrance grows by **+0.214601 mm**, offsetting **76.3%** of the entrance reduction. The net change is **-0.066561 mm**. In particular, the previous IL-centre to P1-centre contribution grows from 0.028481 to 0.038054 mm. The IL-to-P1 test bound rises from 0.030 to 0.039 mm. The winding-edge, midpoint and 1,900 mm to camera bounds rise from 1.81, 1.82 and 2.21 to 1.93, 1.95 and 2.49 mm respectively. The total bound tightens from 48.81 to 48.74 mm, with new checks at the OL, DL and IL winding boundaries.

[Microprobe entrance profile](micro-entrance.png) · [Nanoprobe full integral](nano-spherical-field.png) · [Microprobe full integral](micro-spherical-field.png)

<details>
<summary>IL and P1 cross-check with the previous window definitions</summary>

The first six rows partition the path. The last four windows overlap.

| Nanoprobe region | z (mm) | Previous C3 (mm) | Current C3 (mm) | Signed change (mm) | Reduction in magnitude |
|---|---|---|---|---|---|
| Specimen to 1,900 | 1599.2–1900 | 46.72172 | 46.252545 | -0.4691746 | 1.004% |
| 1,900 to DL/IL midpoint | 1900–1981.9 | 0.35839487 | 0.54029334 | 0.18189847 | -50.754% |
| DL/IL midpoint to IL | 1981.9–2066.9 | 1.6878678 | 1.8990135 | 0.21114568 | -12.510% |
| IL centre to P1 centre | 2066.9–2246.9 | 0.028481465 | 0.038053794 | 0.0095723282 | -33.609% |
| P1 to P1/P2 midpoint | 2246.9–2348.15 | 1.6144157e-05 | 1.3625996e-05 | -2.5181615e-06 | 15.598% |
| P1/P2 midpoint to camera | 2348.15–2986.65 | 1.4873272e-08 | 1.4371587e-08 | -5.016858e-10 | 3.373% |
| IL entrance to P1 exit | 1985.9–2300.9 | 1.7008006 | 1.9154019 | 0.21460132 | -12.618% |
| DL/IL to P1/P2 midpoints | 1981.9–2348.15 | 1.7163654 | 1.9370809 | 0.22071549 | -12.859% |
| 1,900 to camera | 1900–2986.65 | 2.0747603 | 2.4773743 | 0.40261396 | -19.405% |
| Entire projection | 1599.2–2986.65 | 48.79648 | 48.729919 | -0.066560637 | 0.136% |

[Nanoprobe IL and P1](nano-regions.png) · [Microprobe IL and P1](micro-regions.png)

</details>

## Projection calibration

| Mode | Near-axis transfer | Lab rotation | Intermediate specimen images from tip (mm) |
|---|---|---|---|
| Nanoprobe imaging | 4900.00000× | -3.9667° | 2026.499, 2089.686, 2239.245, 2488.102 |
| Nanoprobe diffraction | 49.999999 mm | 175.9835° | 2026.497, 2089.686, 2250.297, 2532.723 |
| Microprobe imaging | 4900.00000× | -3.9654° | 2026.499, 2089.686, 2239.245, 2488.102 |
| Microprobe diffraction | 49.999999 mm | 175.9848° | 2026.497, 2089.686, 2250.297, 2532.723 |

The camera is 2,986.65 mm from the emitting tip. Opposing X and Y displacements of 1 nm at the specimen measure magnification. Paired tilts at 0.001 and 0.01 mrad give the angular response extrapolated in squared slope. A point image requires a simultaneous reversal of both angular responses. The four intermediate images exclude the specimen and camera. Lab rotation comes from the imaging position matrix and the 0.001 mrad diffraction angular matrix. Nanoprobe imaging rotation changes from +5.468° to -3.967°. This adjustment did not constrain rotation.

The 50 mm camera length is a near-axis measurement. At 30 mrad, the diffraction displacement divided by tan(0.030) gives 49.990746 mm. At fixed mechanical slope the specimen field can produce a nonzero position response in the laboratory even when the rotating-frame position coefficient vanishes.

### Why select 4,900×?

For the two higher gains we fixed all 99,902 phase-space samples at the specimen from the 4,900× Nanoprobe run. We replayed them through the full field of each candidate at 0.05 mm. The field includes the tails of the candidate's illumination windings. All three settings produce four intermediate images and a paired-ray angular residual below 0.000003 mm. These two replays test the projection on identical input. Only the selected gain had a full gun-to-camera GUI run.

| Gain | 30 mrad error (µm) | Magnetic B (mm) | Camera hits | Projection wall stops | Minimum gap at 10 mm bore (mm) |
|---|---|---|---|---|---|
| 4,900× | 1.315660 | 0.001995 | 99,902 | 0 | 0.17796 |
| 4,950× | 1.315869 | 0.002026 | 99,902 | 0 | 0.07804 |
| 5,000× | 1.316788 | 0.002023 | 99,190 | 712 | Contact |

Of these settings, 4,900× gave the smallest 30 mrad error and the most clearance in the final bore. Only this setting met the additional magnetic-only B limit of 0.002 mm used in the regression tests. At 5,000× the recording chamber stopped 712 electrons before they reached the camera. Different excitation distributions could give different results. [Higher-gain settings and results](higher-gains.json)

### Point error at 30 mrad

| Imaging case | C3 integral (mm) | C3 ray fit (mm) | Radial C5 fit (mm) | Camera RMS at 30 mrad (mm) | Object RMS at 30 mrad (µm) |
|---|---|---|---|---|---|
| Nanoprobe previous | 48.7965 | 48.7908 | 8.82 | 6.324379 | 1.317579 |
| Nanoprobe current | 48.7299 | 48.7243 | 7.65 | 6.446735 | 1.315660 |
| Microprobe previous | 48.7969 | 48.7912 | 8.82 | 6.324437 | 1.317591 |
| Microprobe current | 48.7288 | 48.7232 | 7.65 | 6.446590 | 1.315631 |

| Nanoprobe tilt (mrad) | Previous object RMS (nm) | Current object RMS (nm) | Current tangential displacement (nm) |
|---|---|---|---|
| 1.0 | 0.0485 | 0.0484 | 0.00000 |
| 5.0 | 6.0978 | 6.0894 | 0.00005 |
| 10.0 | 48.7924 | 48.7258 | 0.00157 |
| 20.0 | 390.3541 | 389.8185 | 0.05121 |
| 30.0 | 1317.5789 | 1315.6601 | 0.40255 |

The point tests launch opposite 300 keV rays from the same axial specimen point. They cancel common shifts and divide camera displacement by the measured gain. The fit fixes the linear term and uses odd powers through fifth order at 0.1, 0.5, 1, 5, 10 and 20 mrad. Independent 30 mrad rays test the error beyond the fitting range. The higher gain increases the displacement at the camera despite the small reduction in object-space error. Neither value is the diameter of the current-weighted full beam. Microprobe uses the same diagnostic launch angles independently of its illumination cone. [Nanoprobe fit](nano-spherical.png) · [Microprobe fit](micro-spherical.png).

### Fifth order

| Imaging case | Fitted radial | Fitted tangential | Differential radial | Differential tangential | Differential magnitude |
|---|---|---|---|---|---|
| Nanoprobe 4,800× | 8.815 | 16.088 | -6.141 | 15.831 | 16.981 |
| Nanoprobe 4,900× | 7.648 | 16.102 | -6.063 | 15.590 | 16.728 |
| Microprobe 4,800× | 8.816 | 16.088 | -6.140 | 15.832 | 16.981 |
| Microprobe 4,900× | 7.647 | 16.102 | -6.064 | 15.590 | 16.728 |

All C5 values are in mm. The differential calculation expands the magnetic ray at zero launch angle, including Larmor rotation. It uses 0.05 mm axial sampling, quintic spline derivatives and midpoint quadrature. Both differential components decrease in magnitude in Nanoprobe. Their quadrature magnitude falls by **1.490%**. Direct derivatives of the installed annuli give 16.72763 mm at 0.05 mm and 16.72786 mm at 0.025 mm. The finite-angle fit includes higher-order terms and the electric field. The fitted radial component falls. The fitted tangential component rises slightly.

### Linear focus

| Case | Magnetic B (mm) | Electric shift (mm) | Combined B (mm) | Magnetic only (pm) | Combined (pm) |
|---|---|---|---|---|---|
| Nanoprobe Previous | 0.00193081 | -0.001932119 | -1.308239e-06 | 12.0712 | 0.0082 |
| Nanoprobe Current | 0.001994634 | -0.00199597 | -1.335623e-06 | 12.2157 | 0.0082 |
| Microprobe Previous | 0.001930807 | -0.001932124 | -1.31705e-06 | 12.0712 | 0.0082 |
| Microprobe Current | 0.001994635 | -0.001995957 | -1.32155e-06 | 12.2157 | 0.0081 |

B is the first-order transfer from slope to position. The last two columns extrapolate the linear residual alone to 30 mrad in object space. The magnetic-only value at the new setting exceeds 10 pm. The electric estimate uses the first two radial rows of the captured scalar potential and the tracer's interpolation in radius squared. A first-order perturbation integral uses forward and reverse unit-slope rays at constant kinetic energy and omits longitudinal perturbations. The cancellation depends on this potential table. The tracer is unchanged. We bound magnetic B separately at 0.002 mm, the combined object-space term at 0.1 pm and the native paired-ray B at 0.00001 mm.

### Step refinement and final focus

| Case | Step (mm) | Gain | Angular B magnitude (mm) | C3 fit (mm) | 30 mrad object RMS (µm) | Final zero before camera (µm) |
|---|---|---|---|---|---|---|
| Nanoprobe | 0.05 | 4899.999998 | 2e-06 | 48.7242618 | 1.315660113 | Outside recorded range |
| Nanoprobe | 0.025 | 4899.999996 | 1.372e-06 | 48.7242619 | 1.315660134 | 6.72 |
| Nanoprobe | 0.0125 | 4899.999996 | 1.588e-06 | 48.7242619 | 1.315660135 | 7.78 |
| Microprobe | 0.05 | 4899.999998 | 2.014e-06 | 48.7231717 | 1.315630653 | Outside recorded range |
| Microprobe | 0.025 | 4899.999996 | 1.357e-06 | 48.7231717 | 1.315630674 | 6.65 |
| Microprobe | 0.0125 | 4899.999996 | 1.576e-06 | 48.7231717 | 1.315630675 | 7.72 |

A second point test repeats the native propagation at two finer steps. Two and four successive calls pass on position, slopes, time and energy. The four intermediate planes move by less than 0.001 mm. A reversal within 0.01 mm of the camera at finer steps locates the final image. A trace ending before that reversal does not extrapolate it. The 100,000-electron runs all retain the original 0.05 mm integration step.

## Full high-accuracy GUI runs

| Mode | α95 (mrad) | Specimen D50 (µm) | Specimen D95 (µm) | Specimen | Camera | Camera current (µA) |
|---|---|---|---|---|---|---|
| [Nanoprobe imaging](nano-imaging.png) | 28.63171 | 3.3361 | 5.4331 | 99,902 | 99,902 | 14.98530 |
| [Nanoprobe diffraction](nano-diffraction.png) | 28.63178 | 3.3363 | 5.4335 | 99,902 | 99,902 | 14.98530 |
| [Microprobe imaging](micro-imaging.png) | 0.01048 | 0.7395 | 1.6790 | 100,000 | 100,000 | 15.00000 |
| [Microprobe diffraction](micro-diffraction.png) | 0.01048 | 0.7395 | 1.6790 | 100,000 | 100,000 | 15.00000 |

The Windows Qt batch dialog uses the 300 kV, 15 µA source in vacuum with only the camera inserted. The captures come from the rendered Qt dialog run off screen. No saved gun exits were used. The figures show selected trajectories. Counts and weighted currents use all 100,000 source IDs per case. Each ID has one terminal component. Replaying all specimen arrivals through the projection column preserves their terminal coordinates and labels.

| Mode | C2 stops | Post-specimen losses | 2.88 mm bore margin (mm) | 10 mm bore margin (mm) | DPA margin (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | 98 | 0 | 0.0824 | 0.1780 | 4.5319 |
| Nanoprobe diffraction | 98 | 0 | 0.0825 | 7.4556 | 5.7249 |
| Microprobe imaging | 0 | 0 | 2.8775 | 2.6760 | 4.9069 |
| Microprobe diffraction | 0 | 0 | 2.8775 | 9.9209 | 5.9881 |

| Mode | Narrow bore (mm) | Projection bore (mm) | DPA (mm) |
|---|---|---|---|
| Nanoprobe imaging | 0.1001 → 0.0824 | 0.3025 → 0.1780 | 4.6065 → 4.5319 |
| Nanoprobe diffraction | 0.1001 → 0.0825 | 7.5002 → 7.4556 | 5.7404 → 5.7249 |
| Microprobe imaging | 2.8775 → 2.8775 | 2.8247 → 2.6760 | 4.9705 → 4.9069 |
| Microprobe diffraction | 2.8775 → 2.8775 | 9.9244 → 9.9209 | 5.9881 → 5.9881 |

The second margin table compares the previous and current clearances in mm, measured radially from each limiting surface to its outermost sampled electron. The 2.88 mm and 10 mm figures are bore radii. The DPA is a separate aperture of radius 6 mm. C2 interception is upstream of the specimen and is reported separately.

### Edge-ray step check

| Mode | Source IDs | Step (mm) | Largest clearance change (nm) | Largest camera shift (nm) |
|---|---|---|---|---|
| Nanoprobe imaging | 20112, 64858 | 0.05 | 0 | 0 |
| Nanoprobe imaging | 20112, 64858 | 0.025 | 2.116 | 0.1406 |
| Nanoprobe imaging | 20112, 64858 | 0.0125 | 2.1228 | 0.14935 |
| Nanoprobe diffraction | 61452, 63712 | 0.05 | 0 | 0 |
| Nanoprobe diffraction | 61452, 63712 | 0.025 | 2.111 | 0.0011609 |
| Nanoprobe diffraction | 61452, 63712 | 0.0125 | 2.1181 | 0.0012332 |
| Microprobe imaging | 25962 | 0.05 | 0 | 0 |
| Microprobe imaging | 25962 | 0.025 | 0.0028444 | 0.0042387 |
| Microprobe imaging | 25962 | 0.0125 | 0.003023 | 0.0045035 |
| Microprobe diffraction | 25962 | 0.05 | 0 | 0 |
| Microprobe diffraction | 25962 | 0.025 | 1.0609 | 6.364e-05 |
| Microprobe diffraction | 25962 | 0.0125 | 1.0633 | 6.7781e-05 |

The full projection replay identifies the closest source ID at each surface. We take the union of those IDs and retrace them from the specimen at three steps. The small groups use the native CPU path. The original run retains the GUI output spacing. Both finer runs retain every integration node, so clearance changes include denser output sampling as well as finer integration. The table reports maximum absolute changes from the full replay, with 1 mm = 1,000,000 nm. The finer steps check the selected IDs only. Sampled clearances exclude mechanical tolerances and cannot guarantee clearance for other source realizations.

### Crossovers and real images

| Mode | Interior RMS minima after specimen | Estimated positions from tip (mm) |
|---|---|---|
| Nanoprobe imaging | 4 | 2026.734, 2091.031, 2268.295, 2521.299 |
| Nanoprobe diffraction | 4 | 2026.732, 2091.034, 2380.991, 2539.134 |
| Microprobe imaging | 5 | 1699.615, 2032.702, 2096.240, 2270.678, 2521.393 |
| Microprobe diffraction | 5 | 1699.615, 2032.704, 2096.250, 2476.275, 2986.513 |

Each illumination has four upstream crossovers in both the signed paraxial response and the current-weighted two-dimensional envelope. The table counts interior RMS minima for the extended transmitted population after the specimen. Those minima can differ from the four intermediate images of one object point. The three-node interpolation uses up to 0.55 mm between saved nodes and can miss minima close to the endpoints. A single projected line can cross the axis through Larmor rotation alone. Microprobe imaging has five envelope minima as before. Its first minimum at 1699.615 mm lies well upstream of the first point image at 2,026.50 mm. There is no new chain of closely spaced waists.

### Beam diameters through P1, P2 and the camera

| Mode | Lens | z (mm) | D50 (mm) | D95 (mm) | D100 (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | P1 | 2246.9 | 0.1003 → 0.1044 | 0.1326 → 0.1382 | 0.1537 → 0.1568 |
| Nanoprobe imaging | P2 | 2449.4 | 0.8471 → 0.8685 | 1.1304 → 1.1590 | 1.1366 → 1.1655 |
| Nanoprobe diffraction | P1 | 2246.9 | 0.1497 → 0.1570 | 0.1996 → 0.2098 | 0.2007 → 0.2110 |
| Nanoprobe diffraction | P2 | 2449.4 | 0.0727 → 0.0656 | 0.1885 → 0.1757 | 0.3318 → 0.3202 |
| Microprobe imaging | P1 | 2246.9 | 0.0260 → 0.0271 | 0.0591 → 0.0616 | 0.1052 → 0.1096 |
| Microprobe imaging | P2 | 2449.4 | 0.2071 → 0.2140 | 0.4703 → 0.4859 | 0.8373 → 0.8651 |
| Microprobe diffraction | P1 | 2246.9 | 0.0368 → 0.0384 | 0.0835 → 0.0872 | 0.1487 → 0.1552 |
| Microprobe diffraction | P2 | 2449.4 | 0.0045 → 0.0051 | 0.0101 → 0.0117 | 0.0181 → 0.0208 |

| Mode | D50 (mm) | D95 (mm) | D99.9 (mm) | D100 (mm) | DPA envelope (mm) | Lost camera IDs | Gained camera IDs |
|---|---|---|---|---|---|---|---|
| Nanoprobe imaging | 14.4673 → 14.6528 | 19.2893 → 19.5355 | 19.3742 → 19.6220 | 19.3950 → 19.6441 | 2.7870 → 2.9362 | 0 | 0 |
| Nanoprobe diffraction | 1.2629 → 1.2643 | 2.8607 → 2.8641 | 4.0692 → 4.0741 | 4.2417 → 4.2464 | 0.5192 → 0.5502 | 0 | 0 |
| Microprobe imaging | 3.5492 → 3.6235 | 8.0596 → 8.2272 | 11.9020 → 12.1487 | 14.3506 → 14.6480 | 2.0590 → 2.1863 | 0 | 0 |
| Microprobe diffraction | 1.274e-06 → 1.448e-06 | 1.174e-05 → 1.015e-05 | 3.969e-05 → 4.251e-05 | 7.108e-05 → 8.084e-05 | 0.0239 → 0.0239 | 0 | 0 |

Arrows compare the 4,800× and 4,900× settings and their paired 50 mm diffraction settings. The first table uses every transmitted ID at the physical lens centres. The second uses camera terminals and the largest sampled axis-centred envelope at the DPA. Diameters are twice the current-weighted radial quantile about each centroid. D100 includes all arrivals. The comparison checks source identities and weights, component positions, aperture settings, winding dimensions, mesh identifiers and integration step. Nanoprobe imaging camera D95 changes by +1.28%. These geometric sizes precede camera pixelation and point spread. [Beam comparison](diameters.png) · [Numeric values](diameters.json).

### Separating illumination and projection

| Current incident distribution | Prior relay hits | Current relay hits | P2 D95, prior → current (mm) | Camera D95, prior → current (mm) |
|---|---|---|---|---|
| Nanoprobe | 99902 | 99902 | 1.1214 → 1.1590 | 19.1350 → 19.5355 |
| Microprobe | 100000 | 100000 | 0.4703 → 0.4859 | 8.0596 → 8.2272 |

This control fixes every current specimen arrival, including its energy, direction and weight. We propagate this distribution through the previous post-specimen fields and compare it with the new projection on the same input. The control is a numerical split at the specimen. The actual GUI runs keep the objective packs coupled. The two-step comparison first changes illumination at the previous projection setting, then changes projection at the new illumination setting. The result depends on that order. Diameters use the camera arrivals of each control.

The Nanoprobe imaging D95 at the camera changes from 19.2893 mm to 19.1350 mm when only the specimen distribution changes. It reaches 19.5355 mm after the projection update. The 30 mrad point error and the full-beam diameter describe different properties of the column.

Nanoprobe imaging α95 moves from 28.5983 to 28.6317 mrad. The C2 aperture remains 100 µm in diameter. Both camera and C2 counts come from recorded terminal IDs.

### Coupling through the electron gun

| Illumination | Matched IDs | Imaging D50 (µm) | Fixed exit, diffraction column (µm) | Full diffraction (µm) | Full minus fixed exit (nm) |
|---|---|---|---|---|---|
| Nanoprobe | 99902 | 3.336102123 | 3.336236857 | 3.336286655 | +0.049798 |
| Microprobe | 100000 | 0.739480678 | 0.739480673 | 0.739465236 | -0.015437 |

The fixed-exit control propagates the imaging gun exits in the diffraction column using matched source IDs. The last column isolates the effect of retracing the gun. The net Nanoprobe specimen D50 change from imaging to diffraction is +0.1845 nm.

## Coil currents and upstream fields

The objective retains ten mirrored pairs of current groups with 580 turns on each side. Signed currents change together across the specimen. The peak front-to-back field mismatch of the objective alone is below 10⁻¹⁴ T. The objective alone gives 52.0708 mT at the specimen. The relay reuses the existing 6 DL, 9 IL, 6 P1 and 9 P2 groups. Nanoprobe and Microprobe have separate incident settings. Each retains its currents when switching projections. All turn counts, winding dimensions and positions, mechanical components, the 100 µm C2 aperture, and the column and EELS FEM meshes and partitions stay fixed. These runs use the Ideal Coil model.

| Mode | Lens | Previous peak (A) | Current peak (A) | Peak change | RMS change | Absolute ampere-turn change |
|---|---|---|---|---|---|---|
| Imaging | OL | 1,128.63 | 1,138.43 | +0.87% | +0.59% | +0.30% |
| Imaging | DL | 34.38 | 31.75 | -7.66% | -15.95% | -13.46% |
| Imaging | IL | 2,310.60 | 2,309.38 | -0.05% | -0.37% | -1.43% |
| Imaging | P1 | 2,240.00 | 2,232.03 | -0.36% | -0.37% | -0.83% |
| Imaging | P2 | 1,959.97 | 1,939.42 | -1.05% | -0.81% | -1.78% |
| Diffraction | OL | 1,128.63 | 1,138.43 | +0.87% | +0.59% | +0.30% |
| Diffraction | DL | 34.38 | 31.75 | -7.66% | -15.95% | -13.46% |
| Diffraction | IL | 2,310.60 | 2,309.38 | -0.05% | -0.37% | -1.43% |
| Diffraction | P1 | 782.36 | 781.78 | -0.07% | -0.09% | -0.55% |
| Diffraction | P2 | 1,548.33 | 1,544.25 | -0.26% | -0.02% | -1.00% |

Positive changes mean increased excitation relative to the 4,800× reference. Peak is the largest absolute group current in the winding. RMS weights each current by its turn count. The absolute ampere-turn measure sums absolute current times turns across all groups. This model assumes independently excited sections. It does not establish that the windings, power supplies or cooling can deliver these currents. [Current audit](excitation.png) · [Per-section numbers](excitation.json).

| Projection | Channel | Previous peak (nT) | New peak (nT) | New peak z (mm) | Reduction |
|---|---|---|---|---|---|
| Imaging | P1 | 3.333 | 3.2743 | 1502.35 | 1.7565% |
| Imaging | P2 | 0.948 | 0.9226 | 1475.45 | 2.7025% |
| Imaging | P1 + P2 | 4.262 | 4.1775 | 1497.40 | 1.9780% |
| Imaging | All four | 153,586.468 | 143,195.6798 | 1599.20 | 6.7654% |
| Diffraction | P1 | 1.164 | 1.1468 | 1502.35 | 1.4787% |
| Diffraction | P2 | 0.749 | 0.7346 | 1475.45 | 1.9305% |
| Diffraction | P1 + P2 | 1.901 | 1.8691 | 1493.15 | 1.6759% |
| Diffraction | All four | 153,586.463 | 143,195.6755 | 1599.20 | 6.7654% |
| Switch | P1 | 2.169 | 2.1275 | 1502.35 | 1.9055% |
| Switch | P2 | 0.199 | 0.1880 | 1475.45 | 5.6061% |
| Switch | P1 + P2 | 2.363 | 2.3109 | 1500.60 | 2.2167% |
| Switch | All four | 2.361 | 2.3091 | 1500.50 | 2.2109% |

The audit samples the original axis every 0.05 mm from the tip to the specimen. The maxima of P1 alone, P2 alone and their signed sum decrease in both projections. The all-projector peak includes IL and DL. The switch rows subtract signed fields before taking magnitudes. The peak change from switching all four projectors decreases. These are nominal cancellation results. [Field comparison](leakage.png) · [Leakage and sensitivity data](leakage.json).

## Run details

| Mode | Gun (s) | Column (s) | GUI (s) | Peak sampled RSS (GiB) |
|---|---|---|---|---|
| Nanoprobe imaging | 833.0 | 92.3 | 928.1 | 10.93 |
| Nanoprobe diffraction | 812.3 | 186.5 | 1002.3 | 10.93 |
| Microprobe imaging | 735.1 | 93.3 | 831.3 | 10.94 |
| Microprobe diffraction | 721.7 | 107.7 | 832.8 | 10.84 |

Projection jobs shared this workstation, so timings include contention. [Measurements](measurements.json) include job and particle digests, field samples, point tests, intermediate planes and replay summaries. The comparison uses previous GUI terminals and recalculates previous point, aberration and leakage controls. All 1,508 tests passed across the runs. The main run passed 1,502 and skipped the opt-in CUDA transport check. That check passed in a 110-test targeted run with CUDA enabled. The remaining five package-layout tests passed separately after the GUI calculations. PyQtGraph emitted a signal-disconnect warning at shutdown.

The application loads the signed drives from the [incident settings](../../../configs/operating_modes/coil_illumination.toml), [projector masters](../../../configs/operating_modes/coil_projection.toml) and [section ratios](../../../configs/operating_modes/coil_sections.toml).


## Reproduction

Use a clean output location on Windows with the CUDA extra available. The comparison needs the four reference jobs generated at [2ee6d30](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/2ee6d30b71641629cc517e2616783eccd47a0ae6). Run the first block in a checkout of that revision with `$root = "tmp/previous"`. Copy that output folder to `tmp/previous` in the new checkout. Repeat the first block here with `$root = "tmp/current"`. Only the gradient audit uses the additional historical control with uniform pack currents.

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

Run the comparisons in the 4,900× checkout.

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
    & $py -m tools.nanoprobe_total_field.coil_regional_c3 "$run/regions.json" --request "$run/job.json" --baseline-request "$old/job.json" --plot "$run/regions.png"
    & $py -m tools.nanoprobe_total_field.coil_regional_c3 "$run/entrance.json" --request "$run/job.json" --baseline-request "$old/job.json" --plot "$run/entrance.png" --entrance
    & $py -m tools.nanoprobe_total_field.coil_fifth_order --request "$run/job.json" --baseline-request "$old/job.json" --output "$run/fifth.json"
    foreach ($capture in $run,$diff) {
        & $py -m tools.nanoprobe_total_field.coil_edge_check "$capture/edges.json" --run $capture
    }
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

<details>
<summary>Repeat the fixed-input projection comparison</summary>

```python
from pathlib import Path
import json
import numpy as np
from temsim import input_io
from temsim.calculation_manifest import solver_source_snapshot
from temsim.editor_batch_gun import restore_job
from temsim.editor_batch_job import _plan, _positions, _transport
from temsim.physics.instrument_magnetic import active_column_events
from temsim.physics.particle_sections import section_limits
from tools.nanoprobe_total_field.coil_gradient_audit import diameters, verified_mesh

def fixed_input(current, previous):
    assert verified_mesh(previous) == verified_mesh(current)
    old, new = [json.loads((p/"measurement.json").read_bytes()) for p in (previous, current)]
    for k in ("method", "illumination", "mode", "step_mm", "count", "landmarks", "stationary"):
        assert old[k] == new[k]
    assert old["method"] == "coil" and old["mode"] == "imaging" and old["stationary"]
    state = restore_job(json.loads((previous/"job.json").read_bytes()))
    assert state.camera.inserted and state.step_mm == .05
    with np.load(current/"data/electrons.npz", allow_pickle=False) as data:
        keep = np.isfinite(data["sample"][:, 0])
        assert np.array_equal(keep, data["component"] == "camera")
        incoming = data["sample"][keep]
        weights = data["weight"][keep]
    assert len(incoming) == new["specimen"]
    p2 = dict(old["landmarks"])["P2"]
    spots, ends, labels = [], [], []
    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        plan = _plan(state, state.sample.z_mm, section_limits(state)[1],
                     tuple(active_column_events(state)), old["count"])
        for start in range(0, len(incoming), 8192):
            rays = incoming[start:start+8192]
            _, alive, blocked, terminal, z, x, y = _transport(state, plan, rays, False)
            labels.extend(np.where(alive, "exit", terminal))
            ends.append(_positions(z, x, y, np.where(alive, z[-1], blocked))[:, :2])
            spots.append(_positions(z, x, y, np.full(len(rays), p2))[:, :2])
    hits = np.asarray(labels) == "camera"
    keys, counts = np.unique(labels, return_counts=True)
    assert hits.any()
    return dict(specimen_sha256=new["electrons_sha256"], projection_sha256=old["request_sha256"],
                incident=len(incoming), terminals=dict(zip(keys.tolist(), counts.tolist())),
                P2=diameters(np.concatenate(spots)[hits], weights[hits]),
                camera=diameters(np.concatenate(ends)[hits], weights[hits]))

for tag in ("rni", "rmi"):
    folder = Path("tmp/current")/tag
    result = fixed_input(folder, Path("tmp/previous")/tag)
    (folder/"fixed.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf8")
    print(tag, result["terminals"], result["P2"]["d95_mm"], result["camera"]["d95_mm"])
```

</details>

<details>
<summary>Repeat the two higher-gain projection checks</summary>

```python
from pathlib import Path
import json
import numpy as np
from temsim import input_io
from temsim.calculation_manifest import solver_source_snapshot
from temsim.editor_illumination import DRIVES
from temsim.coil_projector import _initialize_sections
from temsim.editable_optics import set_coil_current
from temsim.editor_batch_gun import restore_job, digest
from temsim.editor_batch_job import _plan, _positions, _transport
from temsim.physics.instrument_magnetic import active_column_events
from temsim.physics.particle_sections import section_limits
from temsim.physics.unified_particle_contacts import compile_contact_geometry
from tools.nanoprobe_total_field.coil_gradient_audit import diameters, update_margins
from tools.nanoprobe_total_field.calibrate_coil_projection import column, _report
from tools.nanoprobe_total_field.coil_spherical import measure

def screen(folder, settings):
    job = folder/"job.json"
    electrons = folder/"data/electrons.npz"
    state = restore_job(json.loads(job.read_bytes()))
    assert state.step_mm == .05 and state.camera.inserted
    for key in DRIVES:
        set_coil_current(state, key, settings[key])
    for key, amps in settings.items():
        if key in DRIVES:
            continue
        peak = amps[np.argmax(np.abs(amps))]
        set_coil_current(state, key, peak)
        _initialize_sections(state, key, (np.asarray(amps)/peak).tolist())
    with np.load(electrons, allow_pickle=False) as data:
        keep = np.isfinite(data["sample"][:, 0])
        incoming, ids, weights = (data[k][keep] for k in ("sample", "source_id", "weight"))
        count = len(keep)
    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        basis, drive, _ = column(state)
        trial = _report(state, "imaging", basis, drive, True)
        point = measure({"imaging":trial})
        residual = trial["finite_pairs"]["angular_response"]["angular_gain_at_camera_mm"]
        print("Gain", trial["finite_pairs"]["projection_trials"][0]["position_gain"], "B", residual, flush=True)
        assert residual < 1.e-5
        plan = _plan(state, state.sample.z_mm, section_limits(state)[1],
                     tuple(active_column_events(state)), count)
        geometry = compile_contact_geometry(plan.unified_runtime.geometry)
        margins, ends, labels = {}, [], []
        for start in range(0, len(incoming), 4096):
            sl = slice(start, start+4096)
            _, alive, blocked, terminal, z, x, y = _transport(state, plan, incoming[sl], False)
            hits = terminal == state.camera.key
            labels.extend(np.where(alive, "exit", terminal))
            update_margins(margins, geometry, z, x[:, hits], y[:, hits], ids[sl][hits], state.camera.z_mm)
            ends.append(_positions(z, x, y, np.where(alive, z[-1], blocked))[hits, :2])
    keys, counts = np.unique(labels, return_counts=True)
    hits = np.asarray(labels) == state.camera.key
    return dict(job_sha256=digest(job), electrons_sha256=digest(electrons), drives_a=settings,
                series_currents_a=trial["series_currents_a"], incident=len(ids),
                terminals=dict(zip(keys.tolist(), counts.tolist())),
                camera=diameters(np.concatenate(ends), weights[hits]),
                sampled_margins_mm=list(margins.values()), rms_30_mrad_um=point["rms_30_mrad_um"],
                gain=trial["finite_pairs"]["projection_trials"][0]["position_gain"],
                angular_response=trial["finite_pairs"]["angular_response"],
                magnetic_B_mm=trial["paraxial"]["image_residual_b_mm"])

path = Path("docs/single_electron/entrance_c3/higher-gains.json")
for gain, info in json.loads(path.read_bytes()).items():
    check = screen(Path("tmp/current/rni"), info["drives_a"])
    print(gain, check["terminals"], check["rms_30_mrad_um"], check["sampled_margins_mm"])
```

</details>

## Selecting the operating point

We optimized the round-lens currents jointly with both objective packs linked. Five matching intervals propagate the normalized ray amplitude and phase. A reverse match targets 50 mm in diffraction. The objective includes C3 at the rear OL exit, DL entrance and centre, IL entrance and the camera, as well as incident aberration, current and fifth-order terms. The design grid uses up to 0.60 mm spacing for this candidate. This grid only accelerates screening. The final transfer and field audits use the 0.05 mm calibration. Neither changes the FEM meshes.

Candidate checks covered gains up to 5,000×. Higher gains used more of the bore or increased some section currents. At 4,900× the selected match reduces both components of differential C5, limits each of IL, P1 and P2 to its previous peak, and reduces the 30 mrad object error. This search establishes a feasible gain. Its upper limit remains open.

The optional command below starts another local search from the previous imaging capture. Its two diffraction ratios describe the corresponding previous P1 and P2 drive ratios. The search constrains each peak against that reference and outputs a proposed electrical distribution. This screening step requires independent incident matching, native focus adjustment and full-population checks before use. It does not change the instrument.

```powershell
& $py -m tools.nanoprobe_total_field.search_coil_spherical tmp/previous/rni/job.json tmp/candidate.json --gain 4900 --pitch 0.68 --ol-limit 1600 --relay-limit 2320 --c5-limit 16.9 --c5-radial-max -6.15 --diffraction-ratios 0.3492681520950689 0.7899757106403218 --entrance
```

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from gun to camera](nano-imaging.png)

Incident RMS waists at 527.729, 1092.418, 1180.968, 1273.025 mm from the tip. [Field and displayed paths](nano-imaging-field.png)

### Nanoprobe diffraction

![Nanoprobe diffraction from gun to camera](nano-diffraction.png)

Incident RMS waists at 527.729, 1092.418, 1180.968, 1273.025 mm from the tip. [Field and displayed paths](nano-diffraction-field.png)

### Microprobe imaging

![Microprobe imaging from gun to camera](micro-imaging.png)

Incident RMS waists at 530.316, 1062.292, 1235.610, 1502.129 mm from the tip. [Field and displayed paths](micro-imaging-field.png)

### Microprobe diffraction

![Microprobe diffraction from gun to camera](micro-diffraction.png)

Incident RMS waists at 530.316, 1062.292, 1235.610, 1502.129 mm from the tip. [Field and displayed paths](micro-diffraction-field.png)
