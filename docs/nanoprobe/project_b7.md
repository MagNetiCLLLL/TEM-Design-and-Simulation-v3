# Normal B imaging with lower energy sensitivity

This historical study uses the prescribed post-specimen field at `d49c807`. See the [installed wound objective](project_b8.md) for the current joint solve, leakage and camera verification. Use the historical revision to run the commands below unchanged.

[Operating currents](../../configs/physics/normal_projector_chromatic.json) · [Previous setting](project_b6.md) · [Optical audit](data/project_b7/correction.json) · [Joint magnetic solve](data/project_b7/joint.json) · [Recorded events](data/project_b7/tem/events.npz) · [Reproduction](#reproduction)

At 30 mrad the current-weighted RMS object displacement falls from **71.82 to 58.67 pm** in the matched energy groups. It falls from **68.60 to 57.23 pm** for the actual ungrouped open-beam hits near 30 mrad. The **25-position Si [110] reconstruction resolves two maxima** after normalising by independent vacuum exposures. The stationary 1 ms frame, the unnormalised coaddition and the 1 ms matched-dose reconstruction all fail the full peak test. This is a result for the simulated specimen and exposure protocol. Source quadrature and the physical realisation of the downstream objective correction remain open.

## Fixed illumination and receivers

A fresh [100,000-particle launch](data/project_b7/gui/result.json) at 300 kV gave **87,662 gun exits and 76,584 specimen arrivals**, carrying **770.247 pA**. Independent single-thread and multithread repeats gave byte-identical launch records, trajectories, specimen arrivals and reports. The C2 diameter stays at 100 µm and the 95th percentile of the convergence semiangle is 29.558 mrad. The four illumination waists are 599.035, 1034.020, 1212.033 and 1502.003 mm from the emitting tip. The earlier upstream geometric screen still fails, with a 638.93 pm D95 and a 152.55 pm RMS radius. That screen measures geometric illumination before specimen scattering. The camera resolution tests below use the detected integers.

[Upstream paths](data/project_b7/gui/paths.npz) · [Specimen phase space](data/project_b7/gui/landings.npz) · [Receiver calibration and waist locations](data/project_b7/crossovers.csv)

The independent laboratory-frame transfer check gives |A| = **100,000.00077** and |B| = 0.001172 mm for imaging. Diffraction gives |B| = **49.99999883 mm** at the camera and **49.99999936 mm** at the inserted screen. All 76,584 open-beam rays reach each selected receiver. The open-beam viewer uses a wide 28 µm camera. The Si imaging series uses a 2.5 µm pitch at the same focal plane. The open-beam RMS over all measured angles is 40.641 pm.

The specimen plane is 1599.200 mm from the tip. The [survey](data/project_b7/crossovers.json) locates minima of the centred current-weighted RMS envelope independently of paraxial specimen images (zeros of B). Positions in both columns are in mm from the emitting tip, excluding the endpoints.

| Mode and receiver | Measured RMS waists | Intermediate specimen images |
| --- | --- | --- |
| [Imaging camera](data/project_b7/imaging-projection.json) | 1709.984, 2158.956, 2696.425, 2993.299 | 1711.996, 2158.973, 2696.405, 2960.827 |
| [Diffraction camera](data/project_b7/diffraction-projection.json) | 1709.982, 2169.781, 2321.803, 2882.455, 3102.442 | 1711.986, 2170.000, 2321.949, 2882.520, 3102.407 |
| [Diffraction screen](data/project_b7/screen-projection.json) | 1709.982, 2169.781, 2324.515, 2904.883, 3035.777 | 1711.986, 2170.000, 2324.686, 2904.937, 3035.813 |

![Independent measurement of the open-beam envelopes and conjugate planes](data/project_b7/crossovers.png)

## What changed in the field

The main objective stays at −11.961822 A. Only the **imaging** branch changes. The [constrained search](data/project_b7/search.json) changes 13 axial harmonics over the first 10.973 mm after the specimen. It holds the angular transfer column and a cubic Hamiltonian estimate fixed. It lowers the objective chromatic integral from 2.9012 to 2.2227 mm. The search bounds the sampled trim at 1.5 T on axis and 4.5 T on the bore wall. The search uses the same field at all electron energies. No energy filtering, energy-tagged feedback, phase plate or equivalent impulse is applied.

The relay fit uses six semiangles from 12 to 34 mrad, a +0.35 eV perturbation and two object displacements at 1.536 nm. ADL and IL restore conjugacy at each trial. Additional penalties act on the radial fifth-order coefficient and the negative sixth harmonic. The independent search from the previous setting reached 0.674 pm axial RMS at the reference energy. All reported exposures use the installed currents.

![Post-specimen objective and energy sensitivity](data/project_b7/objective.png)

The [joint 3D finite-element model](data/project_b7/joint.json) includes the transfer iron, passive objective steel, TL11 shield, two clocked iron hexapoles, two air-core trims and DP. It solves 13 winding loads on one linear permeability mesh. Linear superposition gives the simultaneously driven field. The measured bore terms with azimuthal indices 0, 3 and 6 enter finite-angle transport with their fringes. The model omits magnetic saturation, hysteresis and heating.

**Boundary of the verification.** The energised objective, four downstream projectors and the 3D insert have separate field models. The new downstream OL trim uses prescribed cosine–I₀ fields in a 2.88 mm radius bore with a 1.5 mm flux taper and ideal isolation at the specimen. A separate axisymmetric finite-element solution tests the bore modes before applying the taper. The insert leakage result covers only the insert. Physical trim windings, their return path, the taper and their upstream leakage remain unverified.

![Simultaneous magnetic solution and retuned second mesh](data/project_b7/joint.png)

The [nominal and refined field traces](data/project_b7/joint.npz) come from meshes with 935,450 and 2,650,749 unknowns. The unwindowed incremental sample field is −0.518 nT on the first mesh, including +0.995 nT from TL11. It is −0.525 nT on the second at fixed currents and −0.524 nT after retuning. The fitted OL correction reaches 1.469 T on axis and the 4.5 T wall constraint.

The [mesh change](data/project_b7/mesh-fit.json) with fixed drives gives reduced A = −97,876.60 and B = 206.07 mm. Normalising field integrals and restoring first-order conjugacy still leaves 183.95 pm monochromatic RMS. A separate fit on the refined mesh changes DP from 40.60 to 35.18 A and restores 100,000.00077× with four intermediate images. It gives 0.676 pm monochromatic RMS, 58.664 pm broadband RMS, C50 = −0.00141 mm and 34.590 pm additional RMS at 1.536 nm. The optical performance is reproducible after recalibration. Fixed-current predictions remain mesh-sensitive.

The [independent bore and energy checks](data/project_b7/convergence.json) give an absolute paraxial Cc of **2.1193 → 1.7262 mm** in the kinetic energy convention (1.7259 mm with the refined insert). The objective contribution scaled to 30 mrad falls from 177.95 to 136.33 pm/eV. The rest of the projector rises from 33.95 to 36.26 pm/eV. Inserting the independent 2,304 × 9,216 element OL mode solution into nominal transport and restoring the image gives 58.668 pm at 30 mrad. The maximum sampled field difference is 1.16 µT.

## Finite-angle image errors

The measured kinetic energy is 300,000.551080 eV on average with 0.336700 eV current-weighted standard deviation. All 128 current-quantile groups have arrivals. The same group energies and currents feed the [optical comparison](data/project_b7/correction.json) and the exposures. The reference energy is common to both designs. The control substitutes the new objective profile into the previous insert and restores the downstream imaging condition. The 30 mrad reference ring uses 144 azimuths. Broadband tests use 12 azimuths at each energy and four field directions per radius. The results remove the calibrated image rotation and signed magnification. The extra field error subtracts the matching on-axis vector before computing RMS.

| Quantity at 30 mrad unless noted | Prior setting | Change OL and recalibrate | Full retune |
| --- | ---: | ---: | ---: |
| RMS at reference energy, pm | 1.336 | 11.372 | 0.668 |
| RMS at measured energies, pm | 71.822 | 59.052 | 58.667 |
| RMS around each azimuth's energy mean, pm | 71.809 | 57.947 | 58.663 |
| Central energy slope, pm/eV | 213.58 | 172.35 | 174.48 |
| Additional RMS at 68 pm radius, pm | 1.622 | 1.602 | 1.537 |
| Additional RMS at 1.536 nm radius, pm | 36.635 | 36.191 | 34.707 |
| Total RMS at 1.536 nm radius, pm | 80.626 | 69.261 | 68.165 |
| Signed C30, µm | −0.154 | −0.154 | −0.532 |
| Signed C50, mm | −0.36899 | +0.10263 | −0.00148 |
| Magnitude of C56, mm | 0.02650 | 0.02650 | 0.01539 |

The objective change accounts for most of the 18.3% reduction in broadband RMS. The multipoles trade a small increase in energy sensitivity for lower geometric and field errors. The third-order coefficient increases in magnitude. The total broadband error is lower than the prior setting at each of the ten sampled angles from 10 to 35 mrad.

The coefficient fit uses 30 transverse momentum radii and 24 azimuths at the reference energy. The table uses order nine. Fitting through order eleven gives −0.00143 mm for C50. Truncating at order seven gives −0.02293 mm. These are finite-angle effective coefficients. The directly traced displacement is the more stable comparison. With the earlier equal-population energy grouping the change is 71.783 to 58.635 pm. With half the axial step the new current-quantile result is 58.669 pm, while the monochromatic result changes to 0.816 pm.

![Measured energy response and translated-site comparison](data/project_b7/correction.png)

The [paired open-beam replay](data/project_b7/paired-ring.json) keeps the original specimen coordinates, mechanical slopes and ungrouped energies of the 430 arrivals in [29.75, 30.25) mrad. All 430 reach the camera under both settings. Together they carry 23.080 pA from 187 parent IDs. Current weights give an effective sample size of 213.4. These rays retain the beam's actual correlations, so the RMS can differ from the uniform-angle pencils. The [per-ID vectors](data/project_b7/paired-ring.npz) also give a frozen-energy diagnostic. It changes kinetic energy only at the start of the projection.

| Object error for the same open-beam hits | Prior | New |
| --- | ---: | ---: |
| Measured-energy RMS, pm | 68.60 | 57.23 |
| Median radius, pm | 45.49 | 38.64 |
| 95th percentile radius, pm | 148.84 | 123.86 |
| Frozen-energy RMS, pm | 6.27 | 6.11 |
| RMS of actual minus frozen vectors, pm | 71.35 | 58.69 |

The [full open-beam survey](data/project_b7/open-ring.json) measures the same interval from the saved GUI trajectories. The intensity doublet tests below use scattered-wave counts. A ring displacement or pixel pitch alone cannot establish two-column resolution.

## Translated Si [110] exposures

The camera observes a static 0.770 nm crystal with four elastic multislice intervals. An unchanged convergent beam illuminates a 5 × 5 stage series, with 50 pm steps along the two calibrated image axes. Each displacement maps to an integer shift of two native pixels per step. Signed magnification and rotation set the specimen coordinates. The [exposure ledger](data/project_b7/tem/exposures.csv) records every displacement, shift, seed, exposure time and loss count. Each shot is 1 ms. The 25 Si shots use 25 ms of dose. There are 25 independent vacuum references and one centred diffraction shot per specimen condition.

The wave calculation uses a 640 × 640 grid at 5 pm spacing and eight residual source translations per energy group. Each energy has its own reconstructed pupil, scattering and propagation. Separate imaging and diffraction calibrations provide ray coordinates at three kinetic energies. Interpolation applies to ray coordinates before wave propagation. The calculations retain all measured energy groups and integrate across finite camera pixels. The imaging pitch is 2.5 µm (25 pm in object space) and the diffraction pitch is 28 µm. Both use a 2,048 × 2,048 sensor. The diffraction pattern is a convergent-beam exposure.

The 76,584 weighted trajectories describe the incident beam. The detector events are simulated Poisson draws from the propagated flux and the measured dose. The [raw record](data/project_b7/tem/scan.json) separates unresolved probability, aperture losses, sensor misses and detected events. Only the last category contributes to the images. Replaying all 6,656 energy and shot ledgers by pixel ID and multiplicity reproduces the [integer arrays](data/project_b7/tem/scan.npz) and the [native TIFFs](data/project_b7/tem/native.json) exactly.

| Native TIFF | Incident | Unresolved | Aperture loss | Missed | Recorded |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Si imaging, 25 frames](data/project_b7/tem/si.tif) | 120,190,875 | 3,421 | 89,231 | 0 | 120,098,223 |
| [Vacuum imaging, 25 frames](data/project_b7/tem/vacuum.tif) | 120,165,056 | 0 | 4,802 | 0 | 120,160,254 |
| [Si diffraction](data/project_b7/tem/diffraction.tif) | 4,805,432 | 145 | 230 | 0 | 4,805,057 |
| [Vacuum diffraction](data/project_b7/tem/blank_diffraction.tif) | 4,806,180 | 0 | 27 | 0 | 4,806,153 |

## Si peak test and diffraction

The primary [reconstruction](data/project_b7/tem/reconstruction.npz) reverses stage motion with integer translations, pads the borders and divides the registered Si sum by the registered vacuum sum. Neither the atom locations nor the simulated potential enters this reconstruction. The [test](data/project_b7/tem/reconstruction.json) then checks two fixed 50 pm squares at ±68.046 pm along [001]. Each must differ from the midpoint and its own outer flank with the same polarity at 5σ by two-sided Fisher tests. A native-width profile must also have a unique matching local extremum within 25 pm of each site. Repeat on each half of a Poisson split and reject a doublet in the split blank.

| Window | Left flank | Left column | Midpoint | Right column | Right flank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Si counts | 1,285,996 | 2,213,618 | 3,173,869 | 2,435,890 | 1,429,876 |
| Vacuum counts | 1,288,850 | 2,100,868 | 3,181,359 | 2,325,391 | 1,440,506 |
| Ratio | 0.99779 | 1.05367 | 0.99765 | 1.04752 | 0.99262 |

**The registered ratio passes.** The midpoint is 4.761% below the weaker column, with 4.648% and 4.874% in the two halves. The weakest log-ratio contrasts are 34.60, 24.90 and 24.03 counting standard deviations, respectively. The split vacuum shows no such pair. The 25 pm profile bins place the extrema at ±61.45 pm. Their 122.91 pm spacing falls 13.19 pm short of the nominal 136.09 pm (5.44 pixels). The labels are averages of pixel centres in the peak bins. This measurement does not establish a 122.91 pm resolution limit.

The stationary frame contains 4,804,262 Si hits. Its two off-centre maxima miss the registered column test. Raw coaddition also fails. A prespecified 1/25 count thinning of the translated series has 4.04% dip, but no unambiguous local pair. The full protocol uses higher dose and a matched blank. These controls cannot attribute the entire gain to changing the sample position.

![Registered intensity and fixed-site measurement](data/project_b7/tem/reconstruction.png)

A [secondary weak-phase inversion](data/project_b7/tem/phase.json) uses a [linear response](data/project_b7/tem/response.npz) built from the illumination, thickness and projected vacuum field. It fits differences in the central 12 × 12 pixels from all positions, 87,296,901 Si and 87,344,116 vacuum hits. The fit has no Si structure template. The [phase maps](data/project_b7/tem/phase.npz) retain the pair at 4%, 8% and 16% relative regularisation and in both halves. The half-dose prediction error normalised by shot noise drops from 7.62 for zero contrast to 1.35. The two interleaved stage holdouts give 1.77 and 1.95. This approximate inverse supports the peak locations. The absolute phase and shot-noise uncertainties exclude model errors.

![Secondary weak-phase diagnostic](data/project_b7/tem/phase.png)

At 50 mm camera length the **35–45 mrad annulus** contains 5,377 Si hits and 242 vacuum hits (22.22×). The [diffraction analysis](data/project_b7/tem/reconstruction.json) uses the radial map from group 65 for the angular labels and counts all energies. The central convergent disks overlap. The dashed ±004 positions are predicted centres in the calibrated pattern. The annular excess demonstrates sample scattering, without a claim of individually resolved spots.

![Recorded convergent diffraction and blank comparison](data/project_b7/tem/diffraction.png)

### Numerical limits

- Three [independent interpolation checks](data/project_b7/pupil-check.json) across the two endpoint groups and the central group in [scan.json](data/project_b7/tem/scan.json) give maximum errors of 6.83 × 10⁻⁷ image pixels and 2.84 × 10⁻⁷ diffraction pixels. The group centres retain 99.71% of the energy variance.
- For one source node at the central energy the independent CPU and abTEM checks differ from the accelerated propagation by 4.16 × 10⁻¹⁴ in image probability L1 and 1.01 × 10⁻¹⁴ in diffraction. Doubling the window leaves 1.29 × 10⁻⁶ probability beyond the original support.
- The 128 groups contain 218–892 rays each. The illumination reconstruction flags 95 groups for sparse or poorly conditioned angular sampling, 10 for unstable held-out phase fits and two for non-gradient residuals. The pupil edge is estimated from the ray distribution. In group 65, increasing the source nodes from 8 to 32 changes the Si probability map by 0.0482 in L1 and the vacuum map by 0.0486. The central 2 × 2 Si/vacuum ratio changes by 0.00098. A full source-sampling convergence claim would require more incident rays.
- The split tests check counting noise with a common physical model. There is no stage drift, detector charge sharing, read noise or thermal diffuse scattering.


## Full GUI ray diagrams

Each upper panel follows 64 representative open-beam paths with identical source IDs on both sides of the specimen. The census and envelope use all 76,584 hits. Cyan diamonds indicate measured post-specimen waists. Amber lines identify real intermediate images. The lower panel enlarges the illumination. The upstream geometric screening label remains independent of projector calibration and of the Si exposure.

![Imaging at the camera from emitting tip to detector](data/project_b7/Ray-Diagram-Imaging.png)

![Diffraction at the camera from emitting tip to detector](data/project_b7/Ray-Diagram-Diffraction.png)

![Diffraction from emitting tip to inserted screen](data/project_b7/Ray-Diagram.png)

[Post-objective field in the GUI](data/project_b7/OL-Post-Field.png) · [Image corrector view](data/project_b7/Image-Corrector.png) · [Imaging paths](data/project_b7/imaging-paths.npz) · [Diffraction paths](data/project_b7/diffraction-paths.npz) · [Screen paths](data/project_b7/screen-paths.npz)

## Reproduction

Select **Hard-Edge Lens FEM → Default · B · Dual-gap · Normal** with **Installed · linear, no saturation**. Retrace the default 100,000 particles. For the post-field plot select **Imaging · camera → Lens fields… → Show OL post-field**. Use **Si [110] TEM… → Current Normal B probe** for a three-group single exposure. The 128-group scan runs from the command line. Use `--prior-band` for the previous chromatic setting, `--prior-joint` for the first joint relay or `--original-insert` for the first physical pair. The optional search command tests local retuning independently. It never replaces the installed settings.

Run sequentially in the project environment with a new output path. Keep enough CPU and memory free for FEM worker admission. The insert matrices, ray trajectories and camera exposures are recomputed from the installed field inputs. The records linked above are outputs. Across platforms, compare calibrated scales, optical metrics and count ledgers. Exact file hashes can vary with numerical libraries and plotting backends.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$r = 'tmp/normal-b-chromatic'
$beam = "$r/gui"
& $py "$t/replay.py" $beam
& $py "$t/image_band_fields.py" "$r/hx"
& $py "$t/image_chromatic_fit.py" "$r/hx" "$r/search.json" --search
& $py "$t/image_chromatic_fit.py" "$r/hx" "$r/mesh-fit.json"
& $py "$t/image_chromatic_audit.py" $beam "$r/correction.json"
& $py "$t/image_chromatic_mesh.py" $beam "$r/hx" $r
& $py "$t/image_chromatic_report.py" $r
& $py "$t/projector_trace.py" "$r/imaging" --incident $beam --mode imaging --detector camera --target 100000
& $py "$t/projector_trace.py" "$r/diffraction" --incident $beam --mode diffraction --detector camera --target 50
& $py "$t/projector_trace.py" "$r/screen" --incident $beam --mode diffraction --detector flu_screen --target 50
& $py "$t/projector_crossovers.py" $r "$r/imaging" "$r/diffraction" "$r/screen"
& $py "$t/whole_ray_diagram.py" $beam "$r/imaging" "$r/Ray-Diagram-Imaging.png" --imaging --image-corrector "$r/Image-Corrector.png"
& $py "$t/whole_ray_diagram.py" $beam "$r/diffraction" "$r/Ray-Diagram-Diffraction.png" --diffraction-camera
& $py "$t/whole_ray_diagram.py" $beam "$r/screen" "$r/Ray-Diagram.png"
& $py "$t/projector_open_ring.py" $beam "$r/imaging" "$r/open-ring.json"
& $py "$t/projector_ring_pair.py" $beam "$r/paired-ring"
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" --calibrate imaging
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" --calibrate diffraction
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" "$r/pupil-check.json" --check-edges
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" "$r/tem" --gpu
& $py "$t/tem_scan_export.py" "$r/tem" "$r/correction.json"
& $py "$t/tem_scan_reconstruct.py" "$r/tem"
& $py "$t/tem_scan_phase.py" build $beam "$r/fields/camimg.npz" "$r/tem/response.npz"
& $py "$t/tem_scan_phase.py" fit "$r/tem" "$r/tem/response.npz"
```

The exposure used double precision on an RTX A4000 with CuPy 13.6.0 (`cupy-cuda12x`). Omit `--gpu` to run on CPU. No GPU dependency is needed for the FEM fit, the integer event recount or the registered reconstruction. The fitted optics, source and exposure seed are fixed. Floating-point differences can change individual Poisson draws when recomputing the wave. To verify the archived measurements directly, use `temsim.fem.tem_scan.verify_scan` on the [exposure folder](data/project_b7/tem) and run the reconstruction with `--output` pointing to a new folder.
