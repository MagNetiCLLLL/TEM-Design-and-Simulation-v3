# Ideal Coil imaging at 4,800×

The measured imaging gain rises **2.13%** from the [4,700× calibration](../third_order/README.md). In Nanoprobe imaging, the magnetic C3 contribution between IL and P1 drops **7.37%**, and the 30 mrad point error referred to the specimen falls **0.829 nm**. The full-column improvement is small because C3 rises upstream of the relay. The P2 and camera footprints shrink in imaging. Higher section currents and a change in image rotation are the main costs.

The four [GUI captures](#full-gui-captures) use the stationary beam in vacuum. Each run starts with 100,000 fresh emissions and ends at the inserted camera. Every electron that reaches the specimen plane reaches the camera. These tests measure transport and geometric aberration. They do not measure sample contrast, wave resolution or manufacturing tolerances.

## Where the third-order error changes

![Accumulation of C3 across the intermediate and first projector windings](nano-regions.png)

| Nanoprobe region | z (mm) | Previous C3 (mm) | Current C3 (mm) | Signed change (mm) | Reduction in magnitude |
|---|---|---|---|---|---|
| Specimen to 1,900 | 1599.2–1900 | 46.603397 | 46.72172 | 0.11832264 | -0.254% |
| 1,900 to DL/IL midpoint | 1900–1981.9 | 0.38505525 | 0.35839487 | -0.026660377 | 6.924% |
| DL/IL midpoint to IL | 1981.9–2066.9 | 1.8094164 | 1.6878678 | -0.12154861 | 6.718% |
| IL centre to P1 centre | 2066.9–2246.9 | 0.030746835 | 0.028481465 | -0.0022653692 | 7.368% |
| P1 to P1/P2 midpoint | 2246.9–2348.15 | 1.221169e-05 | 1.6144157e-05 | 3.9324673e-06 | -32.202% |
| P1/P2 midpoint to camera | 2348.15–2986.65 | 1.4945059e-08 | 1.4873272e-08 | -7.1786133e-11 | 0.480% |
| IL entrance to P1 exit | 1985.9–2300.9 | 1.8257509 | 1.7008006 | -0.12495033 | 6.844% |
| DL/IL to P1/P2 midpoints | 1981.9–2348.15 | 1.8401755 | 1.7163654 | -0.12381005 | 6.728% |
| 1,900 to camera | 1900–2986.65 | 2.2252308 | 2.0747603 | -0.15047043 | 6.762% |
| Entire projection | 1599.2–2986.65 | 48.828628 | 48.79648 | -0.03214779 | 0.066% |

All distances start at the emitting tip. The calculation follows a unit-slope ray through the sum of the signed round magnetic fields. Each row subtracts the cumulative magnetic integral at its two boundaries. The first six rows partition the entire path. The remaining windows overlap. They test whether the result depends on choosing the lens centres as boundaries. Only the complete integral at the conjugate is an object-referred C3. A segment contains the fringe fields of all the coils.

From the specimen to 1,900 mm the contribution rises by **+0.118323 mm**. Downstream of 1,900 mm it changes by **-0.150470 mm**. The resulting change from specimen to camera is **-0.032148 mm**. [Nanoprobe integral](nano-spherical-field.png) · [Microprobe integral](micro-spherical-field.png) · [Microprobe IL and P1 detail](micro-regions.png).

## Projection calibration

| Mode | Near-axis transfer | Lab rotation | Intermediate specimen images from tip (mm) |
|---|---|---|---|
| Nanoprobe imaging | 4799.99999× | 5.4676° | 2026.650, 2089.013, 2238.807, 2486.777 |
| Nanoprobe diffraction | 49.999999 mm | -174.5842° | 2026.649, 2089.019, 2246.612, 2536.101 |
| Microprobe imaging | 4799.99999× | 5.4670° | 2026.650, 2089.013, 2238.807, 2486.777 |
| Microprobe diffraction | 49.999999 mm | -174.5847° | 2026.649, 2089.019, 2246.612, 2536.101 |

The camera is 2,986.65 mm from the emitting tip. Opposing X and Y displacements of 1 nm at the specimen measure magnification. Paired tilts at 0.001 and 0.01 mrad give the angular response extrapolated in squared slope. A point image requires a simultaneous reversal of both angular responses. The four intermediate images exclude the specimen and camera. Lab rotation comes from the imaging position matrix and the 0.001 mrad diffraction angular matrix. Nanoprobe imaging rotation changes from −19.432° to 5.468°. This adjustment did not constrain rotation.

The 50 mm camera length is a near-axis measurement. At 30 mrad, the diffraction displacement divided by tan(0.030) gives 49.990531 mm. At fixed mechanical slope the specimen field can produce a nonzero position response in the laboratory even when the rotating-frame position coefficient vanishes.

### Point error at 30 mrad

| Imaging case | C3 integral (mm) | C3 ray fit (mm) | Radial C5 fit (mm) | Camera RMS at 30 mrad (mm) | Object RMS at 30 mrad (µm) |
|---|---|---|---|---|---|
| Nanoprobe previous | 48.8286 | 48.8230 | 9.24 | 6.196516 | 1.318408 |
| Nanoprobe current | 48.7965 | 48.7908 | 8.82 | 6.324379 | 1.317579 |
| Microprobe previous | 48.8272 | 48.8216 | 9.23 | 6.196335 | 1.318369 |
| Microprobe current | 48.7969 | 48.7912 | 8.82 | 6.324437 | 1.317591 |

| Nanoprobe tilt (mrad) | Previous object RMS (nm) | Current object RMS (nm) | Current tangential displacement (nm) |
|---|---|---|---|
| 1.0 | 0.0485 | 0.0485 | 0.00000 |
| 5.0 | 6.1018 | 6.0978 | 0.00005 |
| 10.0 | 48.8247 | 48.7924 | 0.00159 |
| 20.0 | 390.6134 | 390.3541 | 0.05135 |
| 30.0 | 1318.4077 | 1317.5789 | 0.38412 |

The point tests launch opposite 300 keV rays from the same axial specimen point. They cancel common shifts and divide camera displacement by the measured gain. The fit fixes the linear term and uses odd powers through fifth order at 0.1, 0.5, 1, 5, 10 and 20 mrad. Independent 30 mrad rays test the error beyond the fitting range. The spot displacement for that test grows at the camera even though the object-space displacement decreases. Neither value is the diameter of the current-weighted full beam. Microprobe uses the same diagnostic launch angles independently of its illumination cone. [Nanoprobe fit](nano-spherical.png) · [Microprobe fit](micro-spherical.png).

### Fifth order

| Imaging case | Fitted radial | Fitted tangential | Differential radial | Differential tangential | Differential magnitude |
|---|---|---|---|---|---|
| Nanoprobe 4,700× | 9.236 | 16.589 | -4.695 | 16.357 | 17.017 |
| Nanoprobe 4,800× | 8.815 | 16.088 | -6.141 | 15.831 | 16.981 |
| Microprobe 4,700× | 9.235 | 16.588 | -4.696 | 16.356 | 17.017 |
| Microprobe 4,800× | 8.816 | 16.088 | -6.140 | 15.832 | 16.981 |

All C5 values are in mm. The differential calculation expands the magnetic ray at zero launch angle, including Larmor rotation. It uses 0.05 mm axial sampling, quintic spline derivatives and midpoint quadrature. For Nanoprobe the differential radial magnitude increases. The smaller tangential component reduces the quadrature magnitude by **0.215%**. Direct derivatives of the installed annuli give 16.98062 mm at 0.05 mm and 16.98086 mm at 0.025 mm. The finite-angle fit includes higher-order terms and the electric field. Both fitted magnitudes decrease.

### Linear focus

| Case | Magnetic B (mm) | Electric shift (mm) | Combined B (mm) | Magnetic only (pm) | Combined (pm) |
|---|---|---|---|---|---|
| Nanoprobe Previous | 0.001889412 | -0.001890127 | -7.149504e-07 | 12.0637 | 0.0046 |
| Nanoprobe Current | 0.00193081 | -0.001932119 | -1.308239e-06 | 12.0712 | 0.0082 |
| Microprobe Previous | 0.001889412 | -0.001890112 | -6.994314e-07 | 12.0637 | 0.0045 |
| Microprobe Current | 0.001930807 | -0.001932124 | -1.31705e-06 | 12.0712 | 0.0082 |

B is the first-order transfer from slope to position. The last two columns extrapolate the linear residual alone to 30 mrad in object space. The magnetic-only value exceeds 10 pm. The electric estimate uses the first two radial rows of the captured scalar potential and the tracer's interpolation in radius squared. A first-order perturbation integral uses forward and reverse unit-slope rays at constant kinetic energy and omits longitudinal perturbations. The cancellation depends on this potential table. The tracer is unchanged. We bound magnetic B separately at 0.002 mm, the combined object-space term at 0.1 pm and the native paired-ray B at 0.00001 mm.

### Step refinement and final focus

| Case | Step (mm) | Gain | Angular B magnitude (mm) | C3 fit (mm) | 30 mrad object RMS (µm) | Final zero before camera (µm) |
|---|---|---|---|---|---|---|
| Nanoprobe | 0.05 | 4799.999994 | 2.001e-06 | 48.7907508 | 1.317578868 | Outside recorded range |
| Nanoprobe | 0.025 | 4799.999992 | 1.34e-06 | 48.7907508 | 1.317578889 | 6.43 |
| Nanoprobe | 0.0125 | 4799.999992 | 1.557e-06 | 48.7907508 | 1.317578890 | 7.47 |
| Microprobe | 0.05 | 4799.999994 | 1.991e-06 | 48.7912010 | 1.317591038 | Outside recorded range |
| Microprobe | 0.025 | 4799.999992 | 1.349e-06 | 48.7912011 | 1.317591059 | 6.48 |
| Microprobe | 0.0125 | 4799.999992 | 1.565e-06 | 48.7912011 | 1.317591060 | 7.51 |

A second point test repeats the native propagation at two finer steps. Two and four successive calls pass on position, slopes, time and energy. The four intermediate planes move by less than 0.001 mm. A reversal within 0.01 mm of the camera at finer steps locates the final image. A trace ending before that reversal does not extrapolate it. The 100,000-electron runs all retain the original 0.05 mm integration step.

## Full high-accuracy GUI runs

| Mode | α95 (mrad) | Specimen D50 (µm) | Specimen D95 (µm) | Specimen | Camera | Camera current (µA) |
|---|---|---|---|---|---|---|
| [Nanoprobe imaging](nano-imaging.png) | 28.59827 | 3.3601 | 5.4545 | 99,902 | 99,902 | 14.98530 |
| [Nanoprobe diffraction](nano-diffraction.png) | 28.59768 | 3.3602 | 5.4547 | 99,902 | 99,902 | 14.98530 |
| [Microprobe imaging](micro-imaging.png) | 0.01047 | 0.7394 | 1.6790 | 100,000 | 100,000 | 15.00000 |
| [Microprobe diffraction](micro-diffraction.png) | 0.01047 | 0.7394 | 1.6791 | 100,000 | 100,000 | 15.00000 |

The Windows Qt batch dialog uses the 300 kV, 15 µA source with only the camera inserted. The figures show selected trajectories. Counts and weighted currents use all 100,000 source IDs per case. Each ID has one terminal component. Replaying all specimen arrivals through the projection column preserves their terminal coordinates and labels.

| Mode | C2 stops | Post-specimen losses | 2.88 mm bore margin (mm) | 10 mm bore margin (mm) | DPA margin (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | 98 | 0 | 0.1001 | 0.3025 | 4.6065 |
| Nanoprobe diffraction | 98 | 0 | 0.1001 | 7.5002 | 5.7404 |
| Microprobe imaging | 0 | 0 | 2.8775 | 2.8247 | 4.9705 |
| Microprobe diffraction | 0 | 0 | 2.8775 | 9.9244 | 5.9881 |

| Mode | Narrow bore (mm) | Projection bore (mm) | DPA (mm) |
|---|---|---|---|
| Nanoprobe imaging | 0.0715 → 0.1001 | 0.1083 → 0.3025 | 4.5440 → 4.6065 |
| Nanoprobe diffraction | 0.0712 → 0.1001 | 7.4688 → 7.5002 | 5.6989 → 5.7404 |
| Microprobe imaging | 2.8772 → 2.8775 | 2.2208 → 2.8247 | 4.8566 → 4.9705 |
| Microprobe diffraction | 2.8772 → 2.8775 | 9.9093 → 9.9244 | 5.9868 → 5.9881 |

The second margin table compares the previous and current clearances in mm, measured radially from each limiting surface to its outermost sampled electron. The 2.88 mm and 10 mm figures are bore radii. The DPA is a separate aperture of radius 6 mm. C2 interception is upstream of the specimen and is reported separately.

### Edge-ray step check

| Mode | Source IDs | Step (mm) | Largest clearance change (nm) | Largest camera shift (nm) |
|---|---|---|---|---|
| Nanoprobe imaging | 20112, 64858 | 0.05 | 0 | 0 |
| Nanoprobe imaging | 20112, 64858 | 0.025 | 3.3396 | 0.13924 |
| Nanoprobe imaging | 20112, 64858 | 0.0125 | 3.3421 | 0.14788 |
| Nanoprobe diffraction | 20112 | 0.05 | 0 | 0 |
| Nanoprobe diffraction | 20112 | 0.025 | 3.3445 | 0.0011741 |
| Nanoprobe diffraction | 20112 | 0.0125 | 3.3472 | 0.0012475 |
| Microprobe imaging | 25962 | 0.05 | 0 | 0 |
| Microprobe imaging | 25962 | 0.025 | 0.0028413 | 0.004221 |
| Microprobe imaging | 25962 | 0.0125 | 0.0030208 | 0.0044854 |
| Microprobe diffraction | 25962 | 0.05 | 0 | 0 |
| Microprobe diffraction | 25962 | 0.025 | 0.099914 | 6.8139e-05 |
| Microprobe diffraction | 25962 | 0.0125 | 0.099912 | 7.2476e-05 |

The full projection replay identifies the closest source ID at each surface. We take the union of those IDs and retrace them from the specimen at three steps. The small groups use the native CPU path. The original run retains the GUI output spacing. Both finer runs retain every integration node, so clearance changes include denser output sampling as well as finer integration. The table reports maximum absolute changes from the full replay, with 1 mm = 1,000,000 nm. The finer steps check the selected IDs only. Sampled clearances exclude mechanical tolerances and cannot guarantee clearance for other source realizations.

### Crossovers and real images

| Mode | Interior RMS minima after specimen | Estimated positions from tip (mm) |
|---|---|---|
| Nanoprobe imaging | 4 | 2026.891, 2090.568, 2268.213, 2523.749 |
| Nanoprobe diffraction | 4 | 2026.890, 2090.575, 2374.266, 2542.558 |
| Microprobe imaging | 5 | 1699.384, 2032.521, 2095.931, 2270.811, 2523.847 |
| Microprobe diffraction | 5 | 1699.385, 2032.522, 2095.941, 2473.752, 2986.437 |

Each illumination has four upstream crossovers in both the signed paraxial response and the current-weighted two-dimensional envelope. The table counts interior RMS minima for the extended transmitted population after the specimen. Those minima can differ from the four intermediate images of one object point. The three-node interpolation uses up to 0.55 mm between saved nodes and can miss minima close to the endpoints. A single projected line can cross the axis through Larmor rotation alone. Microprobe imaging has five envelope minima as before. Its first minimum at 1,699.38 mm lies well upstream of the first point image at 2,026.65 mm. There is no new chain of closely spaced waists.

### Beam diameters through P1, P2 and the camera

| Mode | Lens | z (mm) | D50 (mm) | D95 (mm) | D100 (mm) |
|---|---|---|---|---|---|
| Nanoprobe imaging | P1 | 2246.9 | 0.1134 → 0.1003 | 0.1497 → 0.1326 | 0.1775 → 0.1537 |
| Nanoprobe imaging | P2 | 2449.4 | 0.9182 → 0.8471 | 1.2252 → 1.1304 | 1.2318 → 1.1366 |
| Nanoprobe diffraction | P1 | 2246.9 | 0.1705 → 0.1497 | 0.2275 → 0.1996 | 0.2288 → 0.2007 |
| Nanoprobe diffraction | P2 | 2449.4 | 0.0599 → 0.0727 | 0.1683 → 0.1885 | 0.3214 → 0.3318 |
| Microprobe imaging | P1 | 2246.9 | 0.0315 → 0.0260 | 0.0714 → 0.0591 | 0.1272 → 0.1052 |
| Microprobe imaging | P2 | 2449.4 | 0.2387 → 0.2071 | 0.5419 → 0.4703 | 0.9649 → 0.8373 |
| Microprobe diffraction | P1 | 2246.9 | 0.0443 → 0.0368 | 0.1006 → 0.0835 | 0.1790 → 0.1487 |
| Microprobe diffraction | P2 | 2449.4 | 0.0065 → 0.0045 | 0.0148 → 0.0101 | 0.0263 → 0.0181 |

| Mode | D50 (mm) | D95 (mm) | D99.9 (mm) | D100 (mm) | DPA envelope (mm) | Lost camera IDs | Gained camera IDs |
|---|---|---|---|---|---|---|---|
| Nanoprobe imaging | 14.7592 → 14.4673 | 19.6772 → 19.2893 | 19.7628 → 19.3742 | 19.7833 → 19.3950 | 2.9120 → 2.7870 | 0 | 0 |
| Nanoprobe diffraction | 1.2795 → 1.2629 | 2.8986 → 2.8607 | 4.1230 → 4.0692 | 4.2983 → 4.2417 | 0.6022 → 0.5192 | 0 | 0 |
| Microprobe imaging | 3.8480 → 3.5492 | 8.7379 → 8.0596 | 12.9031 → 11.9020 | 15.5584 → 14.3506 | 2.2867 → 2.0590 | 0 | 0 |
| Microprobe diffraction | 1.41e-06 → 1.274e-06 | 1.788e-05 → 1.174e-05 | 6.577e-05 → 3.969e-05 | 0.0001209 → 7.108e-05 | 0.0264 → 0.0239 | 0 | 0 |

Arrows compare the 4,700× and 4,800× settings and their paired 50 mm diffraction settings. The first table uses every transmitted ID at the physical lens centres. The second uses camera terminals and the largest sampled axis-centred envelope at the DPA. Diameters are twice the current-weighted radial quantile about each centroid. D100 includes all arrivals. The comparison checks source identities and weights, component positions, aperture settings, winding dimensions, mesh identifiers and integration step. Nanoprobe imaging camera D95 changes by -1.97%. These geometric sizes precede camera pixelation and point spread. [Beam comparison](diameters.png) · [Numeric values](diameters.json).

### Separating illumination and projection

| Current incident distribution | Prior relay hits | Current relay hits | P2 D95, prior → current (mm) | Camera D95, prior → current (mm) |
|---|---|---|---|---|
| Nanoprobe | 99902 | 99902 | 1.1759 → 1.1304 | 18.8835 → 19.2893 |
| Microprobe | 100000 | 100000 | 0.4894 → 0.4703 | 7.8915 → 8.0596 |

This control fixes every current specimen arrival, including its energy, direction and weight. We propagate this distribution through the previous post-specimen fields and compare it with the new projection on the same input. The control is a numerical split at the specimen. The actual GUI runs keep the objective packs coupled. The two-step comparison first changes illumination at the previous projection setting, then changes projection at the new illumination setting. The result depends on that order. Diameters use the camera arrivals of each control.

For Nanoprobe the previous camera D95 was 19.6772 mm. Changing the incident distribution alone gives 18.8835 mm and adding the new projection gives 19.2893 mm. The illumination match accounts for the smaller camera footprint. At P2 both adjustments help, reducing D95 from 1.2252 mm to 1.1759 mm and then to 1.1304 mm. With a common incident distribution the new projector reduces D95 at P2 by **3.87%**.

At the specimen, Nanoprobe imaging α95 shifts from 28.977 to 28.598 mrad. The four signed incident crossovers remain at approximately 527.64, 1,092.25, 1,182.01 and 1,273.06 mm. The same 98 source IDs stop at C2 in each Nanoprobe projection as in the previous calibration. In Nanoprobe diffraction, P2 D95 rises from 0.1683 to 0.1885 mm, while the DPA envelope falls from 0.6022 to 0.5192 mm. The wider margin at the narrow bore tracks the change in illumination. It does not establish a larger acceptance at a fixed cone angle.

### Coupling through the electron gun

| Illumination | Matched IDs | Imaging D50 (µm) | Fixed exit, diffraction column (µm) | Full diffraction (µm) | Full minus fixed exit (nm) |
|---|---|---|---|---|---|
| Nanoprobe | 99902 | 3.360069599 | 3.360201247 | 3.360202448 | +0.001201 |
| Microprobe | 100000 | 0.739417268 | 0.739417253 | 0.739439545 | +0.022293 |

The fixed-exit control propagates the imaging gun exits in the diffraction column using matched source IDs. The last column isolates the effect of retracing the gun. The net Nanoprobe specimen D50 change from imaging to diffraction is +0.1328 nm.

## Coil currents and upstream fields

The objective retains ten mirrored pairs of current groups with 580 turns on each side. Signed currents change together across the specimen. The peak front-to-back field mismatch is below 10⁻¹⁴ T. The objective alone gives 52.0646 mT at the specimen. The relay reuses the existing 6 DL, 9 IL, 6 P1 and 9 P2 groups. Nanoprobe and Microprobe have separate incident settings. Each retains its currents when switching projections. All turn counts, winding dimensions and positions, mechanical components, the 100 µm C2 aperture, and the column and EELS FEM meshes and partitions stay fixed. These runs use the Ideal Coil model.

| Mode | Lens | Previous peak (A) | Current peak (A) | Peak change | RMS change | Absolute ampere-turn change |
|---|---|---|---|---|---|---|
| Imaging | OL | 1,126.28 | 1,128.63 | +0.21% | +0.22% | +0.22% |
| Imaging | DL | 28.65 | 34.38 | +19.99% | +14.17% | +16.89% |
| Imaging | IL | 1,725.49 | 2,310.60 | +33.91% | +21.22% | +14.33% |
| Imaging | P1 | 1,730.26 | 2,240.00 | +29.46% | +29.63% | +23.39% |
| Imaging | P2 | 1,595.01 | 1,959.97 | +22.88% | +35.67% | +36.00% |
| Diffraction | OL | 1,126.28 | 1,128.63 | +0.21% | +0.22% | +0.22% |
| Diffraction | DL | 28.65 | 34.38 | +19.99% | +14.17% | +16.89% |
| Diffraction | IL | 1,725.49 | 2,310.60 | +33.91% | +21.22% | +14.33% |
| Diffraction | P1 | 629.74 | 782.36 | +24.24% | +24.40% | +18.41% |
| Diffraction | P2 | 1,408.03 | 1,548.33 | +9.96% | +21.41% | +21.70% |

Positive changes mean increased excitation relative to the 4,700× reference. Peak is the largest absolute group current in the winding. RMS weights each current by its turn count. The absolute ampere-turn measure sums absolute current times turns across all groups. This model assumes independently excited sections. It does not establish that the windings, power supplies or cooling can deliver these currents. [Current audit](excitation.png) · [Per-section numbers](excitation.json).

| Projection | Channel | Previous peak (nT) | New peak (nT) | New peak z (mm) | Reduction |
|---|---|---|---|---|---|
| Imaging | P1 | 3.610 | 3.3329 | 1502.20 | 7.6722% |
| Imaging | P2 | 0.978 | 0.9482 | 1475.70 | 3.0102% |
| Imaging | P1 + P2 | 4.567 | 4.2618 | 1497.25 | 6.6836% |
| Imaging | All four | 152,996.052 | 153,586.4678 | 1599.20 | -0.3859% |
| Diffraction | P1 | 1.314 | 1.1641 | 1502.20 | 11.3982% |
| Diffraction | P2 | 0.863 | 0.7491 | 1475.70 | 13.2060% |
| Diffraction | P1 + P2 | 2.163 | 1.9010 | 1493.05 | 12.1021% |
| Diffraction | All four | 152,996.047 | 153,586.4631 | 1599.20 | -0.3859% |
| Switch | P1 | 2.296 | 2.1688 | 1502.20 | 5.5402% |
| Switch | P2 | 0.115 | 0.1992 | 1475.70 | -73.7704% |
| Switch | P1 + P2 | 2.408 | 2.3633 | 1500.35 | 1.8483% |
| Switch | All four | 2.406 | 2.3613 | 1500.30 | 1.8506% |

The audit samples the original axis every 0.05 mm from the tip to the specimen. The maxima of P1 alone, P2 alone and their signed sum decrease in both projections. The peak of all four projectors together rises slightly. The switch rows subtract signed fields before taking magnitudes. P2 alone has a larger switching difference, while the full difference decreases. These are nominal cancellation results. [Field comparison](leakage.png) · [Leakage and sensitivity data](leakage.json).

## Run details

| Mode | Gun (s) | Column (s) | GUI (s) | Peak sampled RSS (GiB) |
|---|---|---|---|---|
| Nanoprobe imaging | 844.1 | 93.9 | 940.8 | 10.94 |
| Nanoprobe diffraction | 820.6 | 133.5 | 957.4 | 10.90 |
| Microprobe imaging | 661.9 | 88.6 | 753.4 | 10.93 |
| Microprobe diffraction | 669.8 | 110.9 | 784.0 | 10.90 |

Projection jobs shared this workstation, so timings include contention. [Measurements](measurements.json) include job and particle digests, field samples, point tests, intermediate planes and replay summaries. The comparison uses previous GUI terminals and recalculates previous point, aberration and leakage controls. The 103 focused tests passed with the optional CUDA check enabled. During the broader run one FEM rebuild test hit the CPU headroom guard. Its five-test module passed on retry after the GUI jobs finished.

The application loads the signed drives from the [incident settings](../../../configs/operating_modes/coil_illumination.toml), [projector masters](../../../configs/operating_modes/coil_projection.toml) and [section ratios](../../../configs/operating_modes/coil_sections.toml).


## Reproduction

Use a clean output location on Windows with the CUDA extra available. The comparison needs the four reference jobs generated at [bc4210d](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/bc4210d49420a22a6ae176fb63dfa65518d7da59). Run the first block in a checkout of that revision with `$root = "tmp/previous"`. Copy that output folder to `tmp/previous` in the new checkout. Repeat the first block here with `$root = "tmp/current"`. Only the gradient audit uses the additional historical control with uniform pack currents.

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

Run the comparisons in the 4,800× checkout.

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

The selected currents come from a local constrained search. Five intervals pass the angular amplitude and phase to one another. A reverse match targets the 50 mm diffraction transfer. The objective penalizes cumulative and local C3, differential C5 and transverse expansion. The design search uses 0.68 mm quadrature, three upstream cancellation stations, and peak checks across 257 upstream samples. It also limits the height transfer at P1, P2 and the DPA relative to the camera. Native point traces refine the camera focus and the two incident matches. The full-population GUI runs determine acceptance and the actual beam sizes.

The optional command below starts another design search from the installed configuration. Its signed radial C5 limit helps protect the finite-angle fit. It writes a candidate file and leaves operating settings unchanged. The candidate still needs a new incident match, focus refinement, native finite-angle checks and a full beam run. The measured operating point is a feasible solution. We have no global optimum or maximum-gain bound.

```powershell
& $py -m tools.nanoprobe_total_field.search_coil_spherical tmp/current/rni/job.json tmp/candidate.json --gain 4800 --pitch 0.68 --ol-limit 1600 --relay-limit 2320 --c5-limit 16.94 --c5-radial-max -6 --diffraction-ratios .3493 .7900 --regional
```

## Full GUI captures

### Nanoprobe imaging

![Nanoprobe imaging from gun to camera](nano-imaging.png)

Incident RMS waists at 527.639, 1092.247, 1182.014, 1273.061 mm from the tip. [Field and displayed paths](nano-imaging-field.png)

### Nanoprobe diffraction

![Nanoprobe diffraction from gun to camera](nano-diffraction.png)

Incident RMS waists at 527.639, 1092.247, 1182.014, 1273.061 mm from the tip. [Field and displayed paths](nano-diffraction-field.png)

### Microprobe imaging

![Microprobe imaging from gun to camera](micro-imaging.png)

Incident RMS waists at 529.339, 1139.794, 1245.581, 1502.082 mm from the tip. [Field and displayed paths](micro-imaging-field.png)

### Microprobe diffraction

![Microprobe diffraction from gun to camera](micro-diffraction.png)

Incident RMS waists at 529.339, 1139.794, 1245.581, 1502.083 mm from the tip. [Field and displayed paths](micro-diffraction-field.png)
