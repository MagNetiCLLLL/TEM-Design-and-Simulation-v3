# Normal B at 300 kV with a 100 µm C2 aperture

[Current B and projector verification](dual_core.md) · [Settings used here](data/dual_core/start.json) · [Previous settings](data/dual_halo/start.json) · [Magnetic insert](dual_gap.md) · [Gun exit](normal_gun.md)

The two condenser windings have independent signed currents. This refinement retains the split-return B insert, the one-piece inner tube, both outer shells and the installed objective. The magnetic model is linear, without saturation or heating. Both settings use the same 15 µA source, 1,000 / 100 / 4,000 µm apertures and specimen entrance at z = 1599.1999975 mm. Both objective packs remain in series. The optimization held chromatic phase derivatives fixed and used the full accepted energy distribution in the transport and wave checks. There is no phase plate or energy selection.

## From the tip to the fluorescent screen

![The Normal B FEM page with the complete ray diagram and a magnified illumination view](data/dual_halo/Ray-Diagram.png)

The top panel follows the emitting tip, gun, condensers, corrector, objective, diffraction lens, intermediate lens and projectors to the inserted fluorescent screen at 2714.15 mm. The lower panel has an independent transverse scale. The gun and column meet at the 450 mm exit plane, and the projector continues the same source IDs at the specimen. The panel shows 64 representative trajectories.

The [screen projection](data/dual_halo/screen-projection.json) reached a calibrated length of 49.9999996 mm. All 76,578 specimen trajectories hit the 80 mm screen, carrying 769.757 pA in the open beam. There were no blocked, missed or reversed rays. The [source handoff check](data/dual_halo/gui-check.json) matched every survivor's parent ID and absolute weight to the gun census. The GUI and independent transport matched exactly for final coordinates, angles, energies, weights, IDs and the axial field. Their intermediate pupil records use different precision. The scattered-electron HAADF scan below has a separate detector and dose.

| Default launch, seed 1249 | Previous B | Retuned B |
| --- | ---: | ---: |
| C1 (A) | −7.274667023878649 | −7.27443176311454 |
| C2 (A) | −1.010 | −1.012 |
| Objective current per series pack (A) | −11.95907338 | −11.95843905 |
| Emitted / through gun | 100,000 / 87,662 | 100,000 / 87,662 |
| Through C2 / at specimen | 76,566 / 76,566 | 76,578 / 76,578 |
| Specimen current (pA) | 769.203 | 769.757 |
| Geometric α95 (mrad) | 29.222 | 29.432 |
| Geometric D50 / D95 (pm) | 145.83 / 649.35 | 147.98 / 644.21 |
| RMS radius (pm) | 152.60 | 152.12 |
| Column crossovers | 4 | 4 |

The retuned beam has four measured column waists near 599.03, 1031.02, 1212.03 and 1501.04 mm. The gun has one additional crossing upstream. The [gun census](data/normal_gun/gun.json) measures 196.242 nA emerging from the gun, or 1.30828% of tip current. Angular sampling overrepresents the narrow transmitted cone. Each surviving electron carries its original absolute weight.

## Choosing an operating point

A [paraxial scan](data/dual_halo/pencil.json) varied C2 and solved the C1 current on the same slope-to-height branch at the 765 mm foil. Its predicted current gain of 0.045% for the selected pair served only to shortlist the drives. The actual current comes from tracing through the physical aperture.

The relay fit used 3,072 antipodal gun-exit pairs to estimate derivatives of the final positions and angles. It projected these derivatives onto the full 100,000-launch training beam. The objective combined orthogonal geometric residuals through order nine, Fourier integrals around the D50 and D95 radii, the half-height contour and far-field intensity. The full-pupil search used 16 energy bins. The [shortlist](data/dual_halo/shortlist.json) preserves the drive vectors and a second check on a 512 × 512 grid with 12 pm pitch and 128 energy groups.

| Pilot on seed 1249 | α95 (mrad) | D50 (pm) | D95 (pm) | FWHM (pm) | Current beyond 1 nm (pA) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous B | 29.178 | 154.66 | 783.72 | 49.84 | 5.301 |
| Smaller core, select1 | 29.457 | 152.38 | 799.34 | 48.97 | 5.271 |
| Lower outer current, beam1 | 29.593 | 156.62 | 788.57 | 51.23 | 5.257 |
| Selected, mix2 | 29.373 | 156.71 | 779.47 | 51.49 | 5.280 |

Only the selected setting reduced both D95 and the 1 nm outer current in this shortlist. It also reduced the combined geometric orders 5–9. The smaller-core alternative increased D95 by 15.61 pm. These pilot numbers describe a local trade-off. The independent verification below uses different source seeds and finer spatial sampling.

## Wave verification

![Matched wave probes, radial current, geometric orders and Si detector profiles](data/dual_halo/comparison.png)

The new tune reduced the absolute current beyond 1 nm by 0.0353 pA (0.67%) and D95 by 4.20 pm (0.54%). The cost was a 2.00 pm larger D50 and a 1.48 pm wider FWHM. All 128 groups contributed and neither wave reported a sampling warning.

| 128-group wave verification | Previous B | Retuned B |
| --- | ---: | ---: |
| Current at the specimen, seed 29041 (pA) | 774.987 | 775.182 |
| Current at the specimen, seed 36960 (pA) | 771.567 | 771.957 |
| Current at the specimen, seed 44879 (pA) | 771.648 | 772.184 |
| Specimen trajectories | 4,820,768 | 4,821,056 |
| Specimen current (pA) | 772.734 | 773.108 |
| Wave α95 (mrad) | 29.181 | 29.381 |
| D50 (pm) | 155.27 | 157.27 |
| D95 (pm) | 780.74 | 776.53 |
| FWHM (pm) | 49.59 | 51.07 |
| Geometric orders 5–9 RMS (pm) | 46.699 | 42.507 |
| Peak density beyond 1 nm (pA/nm²) | 2.6314 | 2.5838 |
| Current beyond 1 nm (pA) | 5.2817 | 5.2464 |
| Fraction of current beyond 1 nm | 0.68351% | 0.67861% |
| Current beyond 0.5 nm (pA) | 21.5876 | 21.3797 |
| Current beyond 2 nm (pA) | 2.1288 | 2.1145 |
| Minimum effective trajectories per channel | 4,241.9 | 4,241.9 |

The combined orders 5–9 fell by 8.98%, driven primarily by the fifth order. All five orders fell on the primary grid. The sixfold geometric residual decreased, while the threefold term increased and the wave intensity showed stronger third and sixth harmonics.

| Geometric RMS and intensity harmonics | Previous B | Retuned B |
| --- | ---: | ---: |
| Order 5 (pm) | 46.65090 | 42.45599 |
| Order 6 (pm) | 0.35488 | 0.18191 |
| Order 7 (pm) | 1.73562 | 1.72572 |
| Order 8 (pm) | 0.01233 | 0.01118 |
| Order 9 (pm) | 1.17692 | 1.15755 |
| Threefold geometric residual (pm) | 12.220 | 17.265 |
| Sixfold geometric residual (pm) | 40.882 | 38.030 |
| Intensity third harmonic | 4.993% | 7.784% |
| Intensity sixth harmonic | 2.472% | 2.973% |

| Sensitivity at the original azimuths | Previous B | Retuned B |
| --- | ---: | ---: |
| Specimen trajectories | 301,298 | 301,316 |
| Specimen current (pA) | 772.734 | 773.108 |
| Wave α95 (mrad) | 29.188 | 29.375 |
| D50 (pm) | 154.88 | 157.03 |
| D95 (pm) | 780.54 | 776.57 |
| FWHM (pm) | 49.99 | 51.39 |
| Geometric orders 5–9 RMS (pm) | 46.761 | 42.559 |
| Peak density beyond 1 nm (pA/nm²) | 2.8877 | 2.9303 |
| Current beyond 1 nm (pA) | 5.3538 | 5.3261 |

Both calculations agree on the changes in D50, D95, FWHM, total high-order error and 1 nm outer current. The peak beyond 1 nm fell 1.81% on the primary grid but rose 1.48% in the sensitivity run. A consistent reduction of the highest remote peak has yet to be established.

On the original two scrambles alone the matched specimen currents are 773.277 and 773.570 pA. Adding a third scramble shifts both estimates. The sample current increased in each paired run. GPU double-precision transport was compared with 6,336 CPU traces per setting. The reported maximum differences at the path checkpoints and in the final states were zero. The geometric D50 changed from 147.08 to 148.97 pm and geometric D95 from 646.22 to 640.55 pm across the three pooled populations.

The [previous](data/dual_halo/unrotated_before.json) and [retuned](data/dual_halo/unrotated_after.json) sensitivity runs retain the original azimuth of each base launch with its full weight. They also change the grid to 1280 × 1280 at 6 pm pitch and the three fit orders to 10, 14 and 5. They share the same source draws and test numerical sensitivity.

Each setting used three independent scrambled Sobol populations, each with 131,072 weighted base launches and 16 correlated azimuth nodes per launch. The three populations each represent the full tip current. Their weights are averaged. The solver checks rotational symmetry through 860 mm against direct tip traces including aperture rejections. Every surviving rotation is then traced separately through the non-axisymmetric relay and objective. The 6,291,456 quadrature trajectories come from 393,216 base launches and share source parents. This increases the previous study's sampling by 50%. The comparison retraces both B settings with the same three populations.

The final probe comes from the incoherent sum of 128 current-weighted wave intensities on a 1536 × 1536 grid with 4 pm pitch. The spatial orders are 9, 12 and 3 for the ray map, phase and energy response. The reported α95 encloses 95% of current in angle. D50 and D95 are twice the radii of centroid disks enclosing 50% and 95% of current using continuous Fourier integration. The plot shows these disks as solid and dashed circles. FWHM is the median first half-height chord through the dominant peak over 48 orientations. The outer current integrates intensity outside a circle of **radius** 1 nm. The peak there is the largest sampled current density. Position residuals use orthogonal polynomial orders on the mean-energy entrance disk. Their RMS values have units of displacement and differ from individual polar aberration coefficients.

[Previous wave](data/dual_halo/wave_before/report.json) · [Retuned wave](data/dual_halo/wave_after/report.json) · [Matched comparison](data/dual_halo/comparison.json)

## Si [110] HAADF

![Integer detector counts on a common scale and central line scans](data/dual_halo/haadf/after/comparison.png)

| Detector measurement | Previous B | Retuned B |
| --- | ---: | ---: |
| Vacuum shift in x, y (pm) | +15.153, +11.423 | +19.039, +11.020 |
| Incident electrons | 1,387,478,537 | 1,388,489,413 |
| Detected electrons | 1,019,048 | 1,031,542 |
| Detected current (pA) | 0.56495 | 0.57187 |
| Left site / midpoint / right site | 10,035 / 4,568 / 9,580 | 9,978 / 4,775 / 9,375 |
| Dip relative to the weaker site | 52.32% | 49.07% |
| Peak spacing (pm) | 136.093 | 136.093 |
| Peak displacement on the raster (steps) | 0 | 0 |
| Positions passing independent recount | 289 / 289 | 289 / 289 |

Both nominal Si columns remain brighter than all eight neighbours in each image. The midpoint dip decreased by 3.25 percentage points in this fixed-seed comparison. The new scan used a 40.01–123.79 mrad annular acceptance and recorded 38,948 unresolved, 30,337 blocked and 1,387,388,586 missed electrons. These and the detected counts sum to the incident dose.

Each scan uses the default 100,000-launch specimen population and three current-weighted energy groups for the scattering calculation. A common vacuum-peak shift is applied before the specimen. The scan covers 17 × 17 dwells at 17.012 pm spacing and 1 ms each. Both settings use seed 4721, a 768 × 768 grid at 4 pm pitch, four elastic slices through 0.769856 nm of Si and 50 mm camera length. Double-precision multislice patterns were checked against CPU abTEM at three positions per group. Only electron counts that reach the annular detector contribute to the image. The Poisson dose per dwell comes from the absolute specimen current. No intensity normalization or image shift is used to fit the two sites.

The separate geometric screen fails at both settings. A 644.21 pm geometric D95 and 152.12 pm RMS radius still exceed the respective 136 pm and 68 pm limits. The concentrated central peak can give two local maxima in a thin-specimen scan even with a broad halo. A single simulated doublet at this thickness, dose and pixel spacing does not determine a general resolution limit. The calculation assumes unit detector efficiency and omits phonons and readout noise.

[Previous detector recount](data/dual_halo/haadf/before/resolution.json) · [Retuned detector recount](data/dual_halo/haadf/after/resolution.json)

## Reproduction

For this historical three-scramble comparison use revision `5ae3910` with the [pinned Windows environment](../hard_edge_lens_fem.md#reproduce-the-default-normal-beam) and run the [paired verification driver](../../tools/nanoprobe_total_field/verify_dual_halo.py) from the project root. It creates a new directory, runs workers in sequence and reuses only a verified gun cache from the same seed. It leaves the raw specimen archives and detector channels available for audit. The full study uses several GB of temporary storage and is computationally expensive. The shorter `tools/verify-normal.ps1` runs the default beam and a single HAADF scan.

```powershell
$py = ".\.venv\Scripts\python.exe"
$tools = "tools/nanoprobe_total_field"
$out = "tmp/dual-halo-" + [guid]::NewGuid().ToString("N")
& $py "$tools/verify_dual_halo.py" $out
```

Add `--dry-run` to print the commands. Add `--cuda` for a compatible CuPy installation with FP64 support. The published measurements use GPU acceleration for the relay and multislice, with CPU cross-checks. Both backends use the same absolute currents and source samples. The reference outputs include `Ray-Diagram.png`, `gui-check.json`, `afterwave/comparison.json`, `comparison.png` and `haadf/after/comparison.png`. The data committed here include wave arrays and detector channels. The driver regenerates full transport files locally.

To study an additional optimization step, reproduce the baseline first and then run the optional search.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
& $py "$tools/dual_halo_fit.py" "$out/search" --start docs/nanoprobe/data/dual_halo/start.json --gun-cache "$out/gun1249.npz" --pupil "$out/before/1249" --steps mix2 --bins 16 --c2 -1.012
```

Use the committed currents for reproducibility. The constrained relay fit is sensitive to very small differences in the finite-difference responses. Repeating the search from a cold process changed individual currents by up to 0.366% here. Rebuilding the physical field from the selected currents reproduced the same field digest. The optimizer writes proposals to its own directory and leaves the live GUI configuration unchanged.
