# Vacuum EELS with a finite-temperature Cold FEG

The wide survey measures **0.393 eV** FWHM from 463,290 detector impacts. The same vacuum beam with a monoenergetic object-plane boundary measures **4.295 meV** at high dispersion. These are simulated native count spectra with pixel integration, the finite two-Gaussian PSF (2.519 pixels FWHM) and 0.437 electrons RMS read noise. No deconvolution or artificial line broadening was applied.

![Matched mono and source-spread spectra](coverage.png)

## Instrument and measurements

1,048,576 launches gave 919,048 gun exits, 463,290 transmissions through C2, 463,290 arrivals at the empty object plane and 463,290 projector exits. All paths use the original IDs. The different exposures share this population and must not be summed. The [illumination receipt](illumination.json) reports 771.130 pA at the object plane, 29.48 mrad alpha95, four post-gun crossovers, one gun crossover and 28,404 column planes. The EELS solution uses 400,929 nodes and 714,880 elements. The illumination, projector and EELS mesh identities are checked before comparison.

| Boundary and dispersion in µm/eV | Impacts | Current in pA | Raw FWHM in meV | Readout FWHM in meV | Outer span in meV | Current PSF FWHM in meV |
|---|---:|---:|---:|---:|---:|---:|
| Mono, 13,280 | 463,290 | 771.130 | 2.343 | 4.295 | 3.165 | 4.614 |
| Young, 13,280 | 283,996 | 479.149 | 311.03 | 352.13 | 355.19 | 315.08 |
| Young, 4,800 | 462,362 | 769.642 | 368.42 | 388.70 | 384.84 | 373.08 |
| Young, 1,600 | 463,290 | 771.130 | 373.07 | 392.98 | 386.23 | 390.59 |

FWHM uses interpolated crossings nearest the maximum. The outer span runs between the outermost channel centres at or above half height. It includes separated regions but excludes subpixel interpolation. For the mono response with 1.054 meV channels the two measures differ by about a channel.

The last column applies the same subpixel PSF to the current weights of the actual hits. It represents the expected current profile before additive electronic noise. The display counts one per simulated impact. Sampling emphasizes likely transmission, so sensitivity to the phase-space weights matters when interpreting a physical beam. There are 231,645 distinct pair IDs at the object plane and 32,916 current-effective pairs. High-dispersion clipping and fluctuations make the Young high-dispersion current curve cross half height several times. Use the full-coverage result to characterize the source.

* The **mono** trace tests the matched projector, selector and sensor at the empty plane. The eight replicate widths give 4.2945 ± 0.0088 meV (mean and sample standard deviation). Resetting only the energy at the post-column input gives 4.517 meV for those entrance states. The detector-only point response is 2.968 meV. These distinct phase-space controls are not independent Gaussian terms.
* At **1,600 µm/eV**, the low and high sides extend 96.8 and 296.2 meV from the maximum. The quantile asymmetry is +0.452, consistent with +0.452 before the projector. All emitted-energy tails present at the projector exit reach this detector. The eight separate readouts give 392.3 ± 4.9 meV. Their separate noise seeds are recorded in [source.json](source.json). The pooled curve uses one detector readout.
* At **4,800 µm/eV**, six trajectories stop at the guard, 19 at the transfer bore and 903 outside the strip. The 0.389 eV width and +0.445 asymmetry independently check the result at a different sensor sampling pitch using the same incoming population.
* At **13,280 µm/eV**, the strip is centred at −0.15 eV. The guard intercepts 94,047 trajectories and 85,247 miss the active strip. The asymmetry drops to +0.126. The right half-height crossing at +0.889 eV lies near the end of coverage. The readout has two half-height regions. At this dispersion the local width is sensitive to small peaks, statistics and truncation. Do not interpret the narrower reading as a reduction in source spread.

The broad peak follows the beam energy distribution. The wide-coverage maximum is at +0.627 eV on the unchanged reference axis. The energy offsets are not specimen losses. The beam is in vacuum throughout. The absolute reference, changed gun phase space and fixed optics also produce a geometric waist shift of about −18.15 nm and an object-plane geometric D95 of 1.568 nm. The generic Si geometric size check fails on this illumination. There was no Si specimen or Si resolution measurement. No refocus was applied.

The maximum object-plane work residual after accounting for the known mass-constant difference is 9.13 × 10⁻⁸ eV or less. Its standard deviation is 1.69 × 10⁻⁹ eV. The common +0.408 meV bias cannot explain the width or the comb in the reused source.

## Full GUI views

Actual Windows Qt captures span the emitting tip to the EELS detector, 4,417.96 mm along the bent reference axis. The expanded view uses an asinh transverse scale and a subset of matched ray IDs. The tabs report the complete particle counts.

| Exposure | Linear ray diagram | Expanded ray diagram | Spectrum |
|---|---|---|---|
| Mono | [Linear](mono-linear.png) | [Expanded](mono-expanded.png) | [Native](mono-spectrum.png) |
| 13,280 | [Linear](spread-linear.png) | [Expanded](spread-expanded.png) | [Native](spread-spectrum.png) |
| 4,800 | [Linear](mid-linear.png) | [Expanded](mid-expanded.png) | [Native](mid-spectrum.png) |
| 1,600 | [Linear](wide-linear.png) | [Expanded](wide-expanded.png) | [Native](wide-spectrum.png) |

![Vacuum beam from tip to EELS](wide-expanded.png)

![Vacuum zero-loss spectrum](wide-spectrum.png)

## Boundary conditions

The new source is opt-in for **vacuum EELS**. Open the joint EELS dialog, choose vacuum or vacuum mono at the object plane and check **Cold FEG · Young**. For the saved experiment use 1,048,576 launches, seed 48919, 13,280 µm/eV and the matched 22 µm guard. The high-dispersion survey uses the guard without selecting a loss band. The gun, Normal B dual-gap drives, 100 µm C2 aperture, 200× projector relay, EELS excitations and installed mesh checks are common to both arms. The fixed meshes establish repeatability. Their continuum convergence has not been tested here.

The source model follows [Young's total-energy formulation](https://journals.aps.org/pr/abstract/10.1103/PhysRev.113.110), the [finite-temperature expression in §14.3](https://re.public.polimi.it/retrieve/b3006e78-b1ca-48cc-9b59-adcaa7b7b6e4/Khursheed%20book%20chap%2014.pdf#page=6) and a [normal-energy barrier with transverse integration](https://ntrs.nasa.gov/api/citations/19670018108/downloads/19670018108.pdf#page=42). See [Young and Müller](https://journals.aps.org/pr/abstract/10.1103/PhysRev.113.115) for experimental total-energy analysis and [Ogawa et al.](https://doi.org/10.1016/0039-6028(96)00184-7) for measured W(310) spectra.

At fixed surface field the linearized transmission times the electron supply gives the joint law

```text
epsilon = total energy relative to the Fermi level
p(epsilon, Et | F) proportional to exp(epsilon/d) / (1 + exp(epsilon/kT)) * exp(-Et/d)
y = sqrt(1.439965 F) / phi
t = 1 + 0.1107 y^1.33
d = 2 F / (3 * 6.83089 * sqrt(phi) * t)
```

Here F is in V/nm and energies are in eV. We take 300 K and 4.32 eV for a W(310) reference tip. The substitution U = logistic(epsilon/kT) gives a beta distribution with parameters kT/d and 1 − kT/d. The inverse CDF yields both signs without a cutoff. The two tangent momentum components have variance d/(mc²) in squared units of mc, so the nonrelativistic transverse energy Et has exponential mean d. The total energy already includes Et.

The normal field is sampled 0.1 nm into vacuum using the gun's own FEM interpolator. At the apex F = 8.6107 V/nm, giving d = 0.37287 eV and a theoretical point-source FWHM of 365.57 meV. The same formula at the literature example of 4.34 V/nm gives 231.80 meV. No field was changed to fit a tabulated width. The scaled apex field y² ≈ 0.664 is high compared with the usual 0.15–0.35 range quoted for 4.5 eV tungsten in [Forbes](https://pmc.ncbi.nlm.nih.gov/articles/PMC6936271/). The spectrum is conditional on this simulated field, a prescribed radial current profile and 15 µA. These inputs do not constitute an absolute field-emission current prediction. Surface band structure, changes in work function, space charge, Boersch broadening and high-voltage fluctuations are outside this model.

The classical state starts 2 nm along the surface normal outside the 100 nm cap. The tip marker gives the radial emission site where that boundary lies past z = 0. The short tunnelling region has no classical trajectory. We take 300 keV as the Fermi-referenced accelerating energy with zero additional contact offset. At the matching surface the mechanical energy is K = V + epsilon, using the local potential rise V. The outward momentum follows from u_n² = K(K+2mc²)/(mc²)² − u_t². Invalid turning points cause an error. Negative Fermi-relative energies are never folded, clipped or added to the transverse energy a second time.

The installed projector reference is 300000.5510803412 eV. All detector plots keep **reference minus kinetic energy**. A positive peak coordinate in vacuum is a reference offset, even when every interaction loss is zero. The installed discrete gradient and column conversion use electron masses from different constant sets. Their predicted work difference is audited separately at the empty plane and retained in every measured channel.

## Sampling controls

The original archive has 50,000 radial and momentum pairs. The normal launch kinetic energy is nearly constant at 0.200 eV, and the mean transverse component is 0.338 eV by current. Its one-sided positive kinetic tail maps toward negative apparent loss. The old angular quadrature redraws the orientation while retaining each parent's momentum magnitudes.

The following **source-only** control uses 262,144 pair draws from the innermost legacy angular band with identical radial IDs. A fresh legacy quadrature selects just 599 parents, with a current-effective count of 314. In the second control each installed site receives one Young energy. The third draws a new Young energy per pair at those same sites. Comparing them isolates reuse from the change in energy law. The horizontal coordinate is the negative source offset before acceleration. Empty fractions cover the 10th to 90th percentiles in 1 meV bins.

![Matched source controls](source.png)

| Source label | Distinct energies | Empty bins | Quantile asymmetry |
|---|---:|---:|---:|
| Legacy | 599 | 67.6% | −0.486 |
| Young, reused | 599 | 59.6% | +0.443 |
| Young, fresh | 262,144 | 0% | +0.453 |

Quantile asymmetry is (Q90 + Q10 − 2 Q50)/(Q90 − Q10). A positive value means a longer high-loss side. Reusing energies leaves gaps even with the new law. A continuous energy draw preserves the asymmetric tail while removing the comb of parent energies.

For the **transport run** we keep the installed radial current probabilities but draw fresh transverse momenta, positions in azimuth and energies. Eight independently scrambled 5D Sobol batches use seeds 48919 through 48926. A pair is related by a half turn. The 524,288 pair draws are correlated within each net and share 50,000 available radii. The number of independent replicates is eight.

The proposal includes one eighth of draws from the full current distribution. The other components concentrate transverse momentum around inward cancellation and bias the radial probability by exp(−b²/(2σ²)), with b the nominal inward momentum and σ² = d/(mc²). The mixture is evaluated at each draw, with current weight proportional to target density divided by mixture density. Only the emitted current is normalized. Counts are integer trajectory hits. Currents use absolute weights throughout, so the raw hit fraction is not physical current transmission.

## Reproduction

Run from the project root with the project environment active and `PYTHONPATH` set to `src;.` on Windows. Use fresh output directories. The first command solves the installed 3D EELS mesh and runs the gun and illumination once, followed by two complete downstream traces. The full-spread arm transports the emitted energy. The mono control retains the same object-plane IDs, weights, positions and slopes, resetting only kinetic energy at that plane. The separate selector-only control resets energy at the input to the post-column model.

```powershell
$env:PYTHONPATH="src;."
python -Bu -m tools.nanoprobe_total_field.eels_mono tmp/cold-pair --cold-feg --emitted 1048576 --source-seed 48919
python -Bu -m tools.nanoprobe_total_field.eels_joint tmp/cold-pair/mid --column tmp/cold-pair/spread-column --field tmp/cold-pair/field.npz --dispersion 4800
python -Bu -m tools.nanoprobe_total_field.eels_joint tmp/cold-pair/wide --column tmp/cold-pair/spread-column --field tmp/cold-pair/field.npz --dispersion 1600
python -Bu -m tools.nanoprobe_total_field.eels_line_response tmp/cold-pair tmp/cold-entry.npz tmp/cold-lines --field tmp/cold-pair/field.npz
python -Bu -m tools.nanoprobe_total_field.eels_cold tmp/cold-pair tmp/cold-source
python -Bu docs/eels/mono/figures.py tmp/cold-pair tmp/cold-lines tmp/cold-figures
python -Bu docs/eels/cold/source_plot.py tmp/cold-source tmp/cold-figures/source.png
```

To remeasure the bundled detector impacts and rebuild the source controls without another transport run, use the two commands below. The exposure directories under `runs` are also directly readable by the EELS dialog. Keep their sibling `chunks` directory intact.

```powershell
python -Bu -m tools.nanoprobe_total_field.eels_line_response docs/eels/cold/runs docs/eels/cold/entrance.npz tmp/recheck-lines
python -Bu -m tools.nanoprobe_total_field.eels_cold docs/eels/cold/runs tmp/recheck-source
```

[High-dispersion channels](channels.csv) · [Medium survey](mid.csv) · [Wide survey](wide.csv) · [PSF currents](current.csv) · [Line measurements](comparison.json) · [Source controls](source.csv) · [Batch diagnostics](source.json)
