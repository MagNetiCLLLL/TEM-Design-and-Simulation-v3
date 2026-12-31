# Vacuum EELS with a rematched Normal B illumination system

**The beam now focuses at the empty object plane with the same 1.804852 nA.** A fresh full-column test used 1,310,720 launches from the 15 µA regulated Cold FEG, in ten independent blocks starting at seed 62671. The 100 µm C2 aperture, C1, C2, objective packs and downstream geometry are fixed. The measured current-weighted zero-loss width is **223.98 meV**. The monoenergetic system response at the detector centre is **11.54 meV**.

## Probe at the fixed object plane

| Quantity | Original relay, retraced | Matched relay |
| --- | ---: | ---: |
| Number of arrivals | 1,056,142 | 1,056,142 |
| Current (nA) | 1.804852 | 1.804852 |
| D50 (nm) | 52.50407 | 0.25051 |
| D95 (nm) | 71.92524 | 0.97807 |
| RMS radius (nm) | 26.20827 | 0.24557 |
| α95 (mrad) | 29.62539 | 30.33551 |
| Local RMS focus offset (nm) | +1220.475 | −0.390 |

![Paired weighted probe and current fractions](focus.png)

All four illumination waists are present at 604.015, 1034.020, 1212.033 and 1502.003 mm from the emitter. The nominal surface is unchanged. The D95 tangent minimum is 0.96803 nm at −1.124 nm. The [full illumination record](illumination.json) shows 171,430 effective current-weighted rays. The Si [110] geometric screen still fails the 0.136 nm D95 and 0.068 nm RMS radius limits, including on the separate 100,000-launch pilot. Its fixed emission-count check also rejects the larger validation population. No specimen was inserted.

## From gun to EELS detector

| Plane or selection | Trajectories | Current (nA) |
| --- | ---: | ---: |
| Tip | 1,310,720 | 15,000 |
| Gun exit | 1,149,136 | 206.774447 |
| C2 exit, empty object plane and projector exit | 1,056,142 | 1.804852 |
| Central detector exposure | 1,052,941 | 1.799718 |
| Three high-gain exposures, unique IDs | 1,056,142 | 1.804852 |

The central exposure loses 896 at the slit and 2,305 off the strip. Its single-exposure current transmission from the projector is 99.716%. The first tail exposure recovers all 3,201 missing IDs. The second one records 16 overlapping hits and adds no new IDs. The lower-dispersion check independently records all 1,056,142. The number of trajectories and physical current have different transmission fractions because the gun uses weighted sampling.

![Complete native GUI from emitting tip to detector](spread-expanded.png)

The expanded transverse scale resolves small waists. [Linear transverse scale](spread-linear.png) · [Mono ray diagram](mono-expanded.png) · [Native count spectrum and signed readout](spread-spectrum.png)

## Current-weighted spectra

| Detector setting | Detected rays | Weighted FWHM with PSF | Count readout FWHM |
| --- | ---: | ---: | ---: |
| Full energy spread, calibrated strip | 1,052,941 | 223.979 meV | 228.740 meV |
| Mono, centred strip | 1,056,142 | 11.544 meV | 4.800 meV |
| Mono, same selector currents as full spread | 1,056,142 | 16.618 meV | 5.811 meV |

The weighted PSF peaks form one connected interval at half height. The outer spans are 222.72, 9.50 and 15.40 meV in the same order. Leaving out one of the ten production blocks gives 217.37–225.75 meV for the full spread and 11.532–11.555 meV for centred mono. The [previous regulated-gun measurement](../mg/README.md) gave 905.74 and 923.93 meV on the original unmatched relay. These are simulated instrument responses under the stated illumination and detector model.

At identical selector currents, 1,052,941 launch IDs hit both the full-spread and mono strips. Their current-weighted RMS energy width grows from 7.05 meV to 187.07 meV. The incident spread alone is 186.97 meV RMS on those IDs. This comparison uses the measured channels before detector blur. The source distribution now dominates the full-spread peak.

The independent zero reference is +0.598149 eV on the hardware loss axis. The weighted current maximum is 2.639 meV below that reference. The asymmetry remains strong. The 10th and 90th current percentiles fall 109 and 302 meV either side of the median. Native weighted bins without detector spread have seven disjoint half-height intervals, so the 199.85 meV local raw width understates the envelope. The PSF-weighted full-spread width is identical within numerical precision on the central strip and the extended survey.

![Full-energy-spread GUI spectrum in pA per channel](spread-current.png)

![Monoenergetic GUI spectrum in pA per channel](mono-current.png)

The axial transport grid has 28,404 nodes. The EELS solve has 400,929 nodes, 714,880 elements and 31 winding modes with relative magnetic residual 3 × 10⁻¹⁴. The illumination, projector and selector mesh checks are active. The operating code verifies the mesh definitions and input hashes at runtime.

[Validation summary](validation.json) · [Central channels](spread-response.csv) · [Mono channels](mono-response.csv) · [Same-current mono channels](mono-fixed-response.csv) · [Replay archive](runs)

## Matching and checks

The emission controller, extraction voltage, acceleration, specimen position, magnetic geometry, aperture stops and FEM subdivisions are unchanged. This uses the [regulated cold field emitter](../mg/method.md) on a 15 µA supply. The gun feeds the Normal B fields through its measured four-dimensional exit states and individual kinetic energies. An independent gun law keeps its own operating currents. The new [windings](../../../configs/physics/mg_normal.json) apply to the Murphy–Good branch. Old runs remain readable and cannot serve as fresh matched inputs.

The 16,384-launch fit (seed 93671) places the effective gun conjugate at 198.220 mm from the tip. The original optical relay focuses these states too far downstream. A C3 trim first reduces the position–slope correlation. The search uses a current-weighted transverse loss at the actual specimen plane with pupil sensitivities and nonlinear trajectory updates. It varies C3, the adapter, transfer and mini lenses and the probe multipoles. Both objective packs stay at −11.961822103187144 A, preserving the post-object field. No energy cut or artificial phase term is used.

We checked three alternative C1/C2 pairs on the training population, each with its own field and re-optimized relay. Their final diameters (~0.252–0.257 nm D50 and ~0.923–0.934 nm D95) traded off against the existing pair. Keeping C1 and C2 at −7.274313999360218 and −1.013 A allowed an exact check on accepted source IDs. [Training scores](relay-search.csv) include the three alternatives. A [separate 65,536-launch run](selection.csv) with seed 94671 ranked the fixed-pair shortlist by the geometric mean of D50 and D95. Selection required no loss of specimen current, α95 within 0.5 mrad of 30, and an absolute RMS tangent focus offset within 0.6 nm. These are search tolerances. The selected setting was `balanced-5`. The 100,000 calibration launches and 1,310,720 validation launches did not set the windings.

The full verification propagates each surviving trajectory through the physical stops. Batched RK4 includes a bitwise comparison of the first 256 paths, stop indices and exit states with the scalar implementation on the active field. [Paired verification](paired.json) reintegrates the original relay on the same gun exits. It requires identical arrival IDs, parent IDs and absolute current weights. D50 and D95 enclose 50% and 95% of specimen current about the centroid. The tangent focus offset extrapolates the measured positions and slopes locally, with positive z downstream. The quoted diameters are measured on the physical plane. This is a geometric test in vacuum and does not establish diffraction-limited resolution or Si [110] imaging performance.

## Energy measurement

The independent 100,000-launch pilot (base seed 82671) calibrates the high-gain strip using the count readout. Its fitted mode is a reference for the horizontal axis only. The validation exposure uses the full emitter energy distribution and the fixed Normal B projector. Two additional magnetic settings shift the same detector by nominal +1.6 and +3.2 eV for the long tail. [Survey channels](survey.csv) use at most one measured arrival per launch ID across these three settings. Neither the two auxiliary exposures nor the pilot add counts to the central FWHM measurement.

The monoenergetic control keeps the object-plane positions, slopes, IDs and currents from the same gun and replaces only the kinetic energy at the empty object plane. The projector and selector then propagate these states anew. The on-axis mono width includes the incident phase space, projector, selector and detector. A second control uses the spread exposure's exact selector currents. The unshifted and lower-gain coverage checks use the matched relay throughout.

The central FWHM uses linear interpolation to the two half-height crossings bounding the maximum of the current after the finite-strip detector point spread function (PSF). Outer span uses the distance between the outermost native channel centres at or above half height. Multiple intervals are reported explicitly. Each current ordinate sums original weights at the measured detector coordinates. Integer hit histograms and the PSF plus signed electronic readout (0.437 electrons RMS) are distinct data products. Read noise remains in electron equivalents because there is no per-channel exposure-time conversion to pA. No deconvolution, second Poisson draw or fitted sharpening enters the quoted widths. Deleting one independent source block at a time checks sensitivity to sampling and is not a confidence interval.

## Reproduction

Run in the project Python environment from the repository root. All output directories must be new. To recount the archived detector hits and reproduce the measured tables without retracing the gun, run the following command.

```powershell
$env:PYTHONPATH = "src;."
$py = ".venv/Scripts/python.exe"
& $py -Bu -m tools.nanoprobe_total_field.eels_mg_audit docs/eels/matched/runs tmp/check-matched
```

To repeat the search independently, use these commands. The candidate files are separate from the installed relay.

```powershell
& $py -Bu -m tools.nanoprobe_total_field.mg_match tmp/match-train.npz tmp/match-fits
& $py -Bu -m tools.nanoprobe_total_field.mg_condenser tmp/match-train.npz tmp/match-fits/balanced-5.json tmp/match-pairs
& $py -Bu -m tools.nanoprobe_total_field.mg_selection tmp/match-holdout.npz tmp/match-fits tmp/match-selection.csv
```

To repeat the full production run from the installed configuration and render the GUI, use these commands. The paired check can regenerate the gun exits from the recorded seed if a cache is absent.

```powershell
& $py -Bu -m tools.nanoprobe_total_field.eels_mg all tmp/new-eels --emitted 1310720 --source-seed 62671
& $py -Bu -m tools.nanoprobe_total_field.eels_mg_audit tmp/new-eels tmp/new-report
& $py -Bu -m tools.nanoprobe_total_field.mg_paired tmp/new-exits.npz tmp/new-eels/spread-illumination tmp/new-report/paired.json --map-file tmp/new-report/probe.npz
& $py -Bu docs/eels/mg/figures.py --runs tmp/new-eels --dest tmp/new-report
& $py -Bu -c "from docs.eels.matched.focus import plot; from pathlib import Path; plot(Path('tmp/new-report'))"
```
