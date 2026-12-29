# Normal B projection with a wound objective insert

[Installed currents](../../configs/physics/normal_projector_cartridge.json) · [Earlier prescribed field](project_b7.md) · [Beam audit](data/project_b8/source-check.json) · [Joint field](data/project_b8/convergence.json) · [Optical comparison](data/project_b8/correction.json) · [Camera events](data/project_b8/tem/events.npz) · [Reproduction](#reproduction)

## Physical model

The incident column uses the unchanged [split-return B setting](../../configs/physics/dual_gap.json), a 100 µm C2 aperture and a fixed main objective current of −11.9618221032 A. Both 580-turn OL packs remain in series. Only the post-specimen hardware and projection drives change. The installed imaging and both 50 mm diffraction branches start from the reflected bare objective. They add the difference between the mounted and bare response to the powered OL and the fields of the 42 new windings. The transport rejects a simultaneous prescribed trim or lumped spherical correction. Diffraction uses a dedicated, weak bucking setting with the multipoles off. Only the three calibrated Normal B presets select the new insert.

![Section, winding currents, transmitted field and reverse field in imaging](data/project_b8/OL-Post-Field.png)

The [mechanical definition](../../src/temsim/fem/image_cartridge.py) uses millimetres with the specimen centre at 1599.2 mm from the tip. The specimen entrance lies 2.5 nm upstream of that centre. The insert spans +0.26 to +11.56 mm. Its maximum radius is 2.32 mm. A physical 0.35 mm clear radius is enforced in the trajectory and pupil checks. Each I, M or O bank starts at +0.26 mm and has a 0.54 mm pitch and a 0.42 mm axial pack width. P starts at +7.05 mm with a 0.76 mm pitch and a 0.50 mm width.

| Bank | Packs | Radius (mm) | Turns per pack |
| --- | ---: | --- | ---: |
| I | 12 | 0.42–0.82 | 100 |
| M | 12 | 0.91–1.45 | 130 |
| O | 12 | 1.59–2.29 | 170 |
| P | 6 | 0.95–1.90 | 60 |

Seven 0.16 mm thick annular poles extend from 0.80 to 2.00 mm in radius. A cylindrical return sleeve from 2.00 to 2.32 mm links their outer edges. The winding packs are distributed azimuthal currents. The new steel has constant relative permeability 3000. The largest installed imaging drive is 637.07 A or 108.3 kA-turn. This linear study omits heat, saturation, leads, insulation, mechanical loads and specimen-holder integration. The winding envelope and magnetic response describe a numerical design. Manufacturing feasibility remains open.

[Diffraction insert view](data/project_b8/OL-Diffraction.png) · [Asymmetric image relay](data/project_b8/Image-Corrector.png) · [Independent diffraction fit](data/project_b8/diffraction-fit.json)

## Joint magnetic solve

The [trilinear 3D solver](../../src/temsim/fem/image_joint.py) uses one cylindrical assembly for the OL, cartridge, five round transfer lenses, TL11 shield, HP1/HP2 poles, two auxiliary hexapoles and the dodecapole. A 60° sector with periodic and antiperiodic boundary conditions separates 51 even and six odd right-hand sides. The 57 unit loads are superposed at the operating currents with the same permeability distribution. A matched unloaded meridian provides the bare OL subtraction. The axial measurement uses the azimuthal mean of the potential at 0.375 mm in vacuum, the impressed winding potential and Fourier–Bessel continuation. Odd harmonics vanish on axis. The transport keeps the round component and the selected third and sixth harmonics in their respective lens intervals. It uses the installed hard edges, including the +37 mm OL boundary. This is a reduced field representation of the 3D calculation.

The axial mesh resolves the external objective fringes on both sides. Inside the insert the radial expansion through order six is cubic in radius squared. An external spline node enforces its on-axis derivative for the global flux integral. This protects the inner 0.35 mm bore from the continuation chosen outside the vacuum aperture. [Sensitivity check](data/project_b8/sensitivity.json) repeats the measurement with this constraint removed at identical currents, keeping the axis field fixed.

The optimization constrains the first-order transfer, specimen field, reverse-field norm and angular transfer over the upstream 12 mm. It then refits the transfer lenses and the multipoles with finite-angle, energy, field-position, fifth-order and angular residuals. It uses one setting across the full energy spectrum. [Independent local search](data/project_b8/search.json) is a separate optimum. [Mesh transfer](data/project_b8/mesh-fit.json) tests the installed setting, keeps the currents unchanged for a second measurement, then refits on the finer mesh.

![Joint field and reverse sensitivity](data/project_b8/objective.png)

The [full reverse profiles](data/project_b8/reverse.npz) include passive iron, the energized cartridge and the round and dodecapole projection responses before transport cuts. The GUI panel isolates the first two contributions. The [relay-only survey](data/project_b8/joint.json) measures the 13 downstream loads separately, including a 1 mm average at the specimen. These quantities use different spatial averages and excitation sets.

| Condition | Additional Bz at specimen | Peak upstream | Last 12 mm RMS | 30 mrad RMS, 128 groups |
| --- | ---: | ---: | ---: | ---: |
| Imaging, installed | −6.99 nT | 52.93 µT | 12.36 µT | 53.952 pm |
| Imaging, finer grid at unchanged current | +4.429 mT | 4.853 mT | 1.909 mT | Lost conjugacy |
| Imaging, finer grid after refit | −6.80 nT | 51.14 µT | 12.00 µT | 53.878 pm |
| Camera diffraction | +4.33 nT | 4.80 nT | 1.97 nT | — |
| Screen diffraction | +4.22 nT | 4.70 nT | 1.92 nT | — |

The 91 × 19 × 1230 grid gives 3,935,740 unknowns. The 132 × 23 × 1654 grid gives 9,451,092. The maximum relative interface residuals were 1.84 × 10⁻¹¹ and 2.23 × 10⁻¹¹. The small algebraic residuals describe the discrete solves. **Fixed-current field convergence has not been demonstrated.** With the nominal currents on the finer mesh, signed A becomes −97,622.38 and B reaches 18.44 mm. The largest absolute cartridge current adjustment on retuning is 233.96 A and peak current rises to 754.26 A. After retuning, the effective kinetic-energy Cc is 1.592 mm and the monochromatic 30 mrad RMS is 0.672 pm. Camera counts and GUI views use the installed nominal mesh only.

In imaging, the passive change in the powered OL contributes −251.598 µT at the specimen. The energized winding sum gives +251.591 µT and the relay adds −6.38 pT. The peak upstream value uses the full sampled interval from −140 mm to the centre. The residual at the downstream transport boundary is −0.77 nT. The measured field of the calibrated optics is strongly cancellation dependent. Independent 1 ppm RMS errors on the 42 feeds give an estimated 28.8 µT RMS at the specimen. A first-order paraxial calculation using a reflected OL over the upstream 12 mm gives a 318 pm RMS change for a 30 mrad incident ray under these errors. A common 1 ppm offset on the same windings gives only 0.0036 pm. This is a sensitivity estimate for one incoming ray, separate from the projection RMS. No current noise was added to the exposures.

The illumination currents and specimen rays are held fixed. The reverse field is evaluated independently. A full nonlinear gun-to-specimen replay through that field with measured supply tolerances would be needed to establish physical isolation. At the installed excitation the matched spline reproduces the bore expansion to 1.65 × 10⁻¹⁴ T. Removing the exterior-node constraint produces a 73.4 mT maximum discrepancy in the bore and changes the reference-energy ring RMS from 0.651 to 610.9 pm. The unconstrained variant is only an interpolation diagnostic.

## Matched imaging measurements

The 100,000× camera calibration gives |A| = 99,999.9981. The four intermediate B = 0 planes lie 1715.120, 2159.987, 2693.756 and 2960.827 mm from the emitting tip. The camera and screen diffraction calibrations give 49.9999988 and 49.9999993 mm respectively. [Crossover positions](data/project_b8/crossovers.csv) and the [conjugate-plane diagram](data/project_b8/crossovers.png) distinguish RMS waists, angular planes and true intermediate specimen images.

Both columns were retraced on the same 128 current-weighted groups at fixed excitation. The reference energy is 300000.551080 eV. The energy-dependent on-axis test uses 12 azimuths at precisely 30 mrad. The reference-energy ring uses 144 azimuths. Signed magnification and rotation are removed before computing the displacement relative to the known object location. The off-axis increment subtracts the corresponding on-axis displacement at the same energy and direction. It is a vector difference.

| Measurement | Prescribed field | Wound insert |
| --- | ---: | ---: |
| Paraxial kinetic-energy Cc (mm) | 1.7262 | 1.5944 |
| Finite-angle sensitivity at 30 mrad (pm/eV) | 174.48 | 161.34 |
| Reference-energy on-axis RMS (pm) | 0.668 | 0.651 |
| Actual spectrum, on-axis RMS (pm) | 58.347 | 53.952 |
| Actual spectrum, total RMS at 0.068 nm (pm) | 58.367 | 53.977 |
| Actual spectrum, total RMS at 1.536 nm (pm) | 67.889 | 65.456 |
| Additional RMS at 1.536 nm (pm) | 34.707 | 37.063 |
| C50, ninth-order radial fit (µm) | −1.476 | −5.065 |
| Magnitude of C56 (µm) | 15.385 | 18.010 |

At 30 mrad the energy-weighted RMS improves by 7.53%. The on-axis and total field RMS fall while the separate field increment, |C50| and |C56| rise. Halving the transport sampling interval from 0.05 to 0.025 mm gives 54.017 pm across the spectrum and 2.858 pm at the reference energy. This variation is larger than the gain in monochromatic RMS. The evidence for improvement concerns the full energy band.

![Energy, field and open-beam comparison](data/project_b8/correction.png)

A [paired open-beam test](data/project_b8/paired-ring.json) selects 17,385 specimen rays at 29.75–30.25 mrad with 19.956 pA from 393 parent IDs. Both transports use the same source IDs, coordinates, directions and **ungrouped** energies. All selected rays hit the camera. The current-weighted object RMS falls from 50.652 to 45.559 pm, and its 95th-percentile radius from 103.59 to 92.12 pm. The post-specimen energy-dependent shift falls from 51.58 to 47.29 pm. When energy is frozen only for this diagnostic, the residual on these rays increases from 5.56 to 5.94 pm. These rays have a smaller energy spread of 0.2951 eV and finite incident positions. They sample a different distribution from the fixed-angle pencil. [Per-ray displacements](data/project_b8/paired-ring.npz) and [the smaller GUI sample](data/project_b8/open-ring.json) are provided separately.

## Incident beam and exposures

The [high-statistics beam](data/project_b8/source-check.json) used two independent scrambled base nets of 131,072 launches each and 16 azimuthal nodes per launch. The 4,194,304 weighted emission nodes include 3,676,416 gun exits. There were 3,214,080 sample arrivals, 773.845766 pA and α95 of 29.5041 mrad. Each seed gives four incident waists. The current is the mean of the two weighted realizations. The default GUI uses a separate 100,000-launch realization of the same column and fields. The small difference in current is sampling variation.

There are 200,880 admitted base rays and 1,348 distinct source pairs. The effective source-pair count is approximately 754. The angular quadrature points are correlated. They describe the illumination for the wave propagation. The camera shot noise and the absolute integer arrival counts are generated separately. No electron is removed for energy selection. Mean energy is 300000.551996 eV with 0.334972 eV standard deviation. The 128 groups use current quantiles, retain 99.648% of the variance and contain 10,464 to 38,400 sample nodes each. Each group contributes its own coherence calculation and weighted dose.

The 5 × 5 stage covers ±100 pm in 50 pm steps. Each position has a 1 ms Si exposure and a separate 1 ms vacuum exposure. Two additional 1 ms diffraction frames use the central position. All raw images have 2048 × 2048 pixels. Imaging uses a 2.5 µm pitch, corresponding to 25 pm in the object plane. Diffraction uses 28 µm pixels. Traces at 300000, 300001.5 and 300004.25 eV determine the energy interpolation of real ray coordinates. Independent trajectories at the first, middle and last occupied energy groups test the interpolation. The camera count operates on each propagated probability map with finite pupil, detector acceptance and integer pixel IDs. The physical imaging aperture is 100 µm. The diffraction aperture is 280 µm.

The direct test uses integer translations of the camera frames. The Si-to-vacuum ratio must give four same-polarity two-sided Fisher contrasts at five sigma for the 50 pm column windows relative to the midpoint and respective outer windows. A native-pitch profile must locate a unique matching extremum within 25 pm of each site on the full dose and both random halves. The vacuum split is a negative control. Splitting disjoint stage positions and thinning the combined dose to one position test sensitivity to registration and dose. A second test infers phase with a linearized transfer model and independent checks on regularization, half dose, vacuum and held-out positions. It measures a different quantity from the transmitted intensity.

The [pupil verification](data/project_b8/pupil-check.json) gives a maximum coordinate interpolation error of 5.89 × 10⁻⁷ pixels and maximum aperture error of 2.67 × 10⁻⁷ mrad. The [imaging map](data/project_b8/fields/camimg.npz) has a 40.228 mrad edge and the [diffraction map](data/project_b8/fields/camdiff.npz) accepts approximately 101.4 mrad. Sampling the imaging map in 1,639 intervals keeps the interior ray count constant at all three calibration energies. The true aperture boundary is still found by bisection.

## Si [110] camera results

**The registered Si-to-vacuum ratio resolves the pair.** The central single exposure and the unnormalized sum both fail the direct-intensity test. The thick central illumination peak masks the two sites. The calibrated detector bins in the registered ratio give peaks at −66.887 and +66.887 pm along [001]. Their spacing of 133.773 pm compares with 136.093 pm from the static lattice. At 25 pm per pixel this is agreement within sampling, with no subpixel peak fit. The central depression is 5.693% relative to the weaker column window.

| Event ledger | Incident | Unresolved | Blocked | Missed | Detected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Si, 25 positions | 120,751,766 | 3,418 | 99,004 | 0 | 120,649,344 |
| Vacuum, 25 positions | 120,726,038 | 0 | 5,124 | 0 | 120,720,914 |
| Si diffraction | 4,827,915 | 150 | 227 | 0 | 4,827,538 |
| Vacuum diffraction | 4,828,649 | 0 | 25 | 0 | 4,828,624 |

Counts are simulated camera arrivals, sampled independently at each energy and position. The event ledger records pixel IDs and multiplicities. The [per-shot table](data/project_b8/tem/exposures.csv), [transfer and source metadata](data/project_b8/tem/scan.json), [raw stacks](data/project_b8/tem/native.json) and [count replay](data/project_b8/tem/events.npz) allow direct verification. The 52 raw frames are available as [Si](data/project_b8/tem/si.tif), [vacuum](data/project_b8/tem/vacuum.tif), [diffraction](data/project_b8/tem/diffraction.tif) and [blank diffraction](data/project_b8/tem/blank_diffraction.tif).

![Registered Si exposure with single exposure and dose checks](data/project_b8/tem/reconstruction.png)

The [intensity test](data/project_b8/tem/reconstruction.json) detects the pair in both half doses, the 13 even and 12 odd positions separately and the preselected single-exposure-dose thinning. The vacuum control fails the pair criterion as expected. The [phase fit](data/project_b8/tem/phase.json) uses 87,786,275 Si and 87,841,264 vacuum counts within the central detector windows. It locates the same two peak bins at all three tested regularization levels and on both halves. Predicting one set of positions from the other lowers the normalized mean-square error from 13.71 to 1.71 and from 11.96 to 1.65. Residuals exceed the shot-noise prediction, consistent with incomplete model accuracy.

![Weak-phase diagnostic from the camera data](data/project_b8/tem/phase.png)

Convergent diffraction at 50 mm gives 5,509 Si and 253 vacuum counts in the calibrated 35–45 mrad annulus, a ratio of 21.77. The approximately 30 mrad illumination produces overlapping disks. The excess confirms scattering outside the strong central beam. It does not establish isolated reflection peaks or a universal resolution limit.

![Convergent diffraction and blank control](data/project_b8/tem/diffraction.png)

The model uses four elastic slices through 0.769856 nm of static Si, ideal counting, finite support and eight effective transverse source positions per group. It omits phonons, read noise and charge sharing. The incident pupil support is inferred from sampled directions. The traced projector stop was checked separately. Comparing eight to 32 transverse source nodes on the first, middle and last groups over all 25 positions changes the registered central 200 pm square Si-to-vacuum ratio by at most 0.000147. The maximum single-frame Si probability L1 difference is 0.0752. Individual pixels remain sensitive to source discretization. The doublet result applies to these synthetic counts, specimen and reconstruction settings.

## Full GUI ray diagrams

Each upper panel follows 64 representative open-beam paths with identical source IDs on both sides of the specimen. The census and envelope use all 76,584 hits. Cyan diamonds indicate measured post-specimen waists. Amber lines identify real intermediate images. The lower panel enlarges the illumination. The upstream geometric screening label remains independent of projector calibration and of the Si exposure.

![Imaging at the camera from emitting tip to detector](data/project_b8/Ray-Diagram-Imaging.png)

![Diffraction at the camera from emitting tip to detector](data/project_b8/Ray-Diagram-Diffraction.png)

![Diffraction from emitting tip to inserted screen](data/project_b8/Ray-Diagram.png)

[Post-objective field in the GUI](data/project_b8/OL-Post-Field.png) · [Image corrector view](data/project_b8/Image-Corrector.png) · [Imaging paths](data/project_b8/imaging-paths.npz) · [Diffraction paths](data/project_b8/diffraction-paths.npz) · [Screen paths](data/project_b8/screen-paths.npz)

## Reproduction

Select **Hard-Edge Lens FEM → Default · B · Dual-gap · Normal** with **Installed · linear, no saturation**. Retrace the default 100,000 particles. For the post-field plot select **Imaging · camera → Lens fields… → Show OL post-field**. Use **Si [110] TEM… → Current Normal B probe** for a three-group single exposure. The 128-group scan runs from the command line. Use `--prior-chromatic` for the prescribed post-field, `--prior-band` for the earlier relay, `--prior-joint` for the first joint relay or `--original-insert` for the first physical pair. The optional search command repeats a local optimization independently. It leaves the installed settings intact.

Run sequentially in the project environment with a new output path. Keep enough CPU and memory free for FEM worker admission. The insert matrices, ray trajectories and camera exposures are recomputed from the installed field inputs. The records linked above are outputs. Across platforms, compare calibrated scales, optical metrics and count ledgers. Exact file hashes can vary with numerical libraries and plotting backends.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$r = 'tmp/normal-b-wound'
$gui = "$r/gui"
$beam = "$r/beam"
& $py "$t/replay.py" $gui
foreach ($seed in 29041,36960) {
    & $py "$t/normal_transport.py" configs/physics/dual_gap.json "$r/ensemble/$seed" --dual-gap --count 131072 --seed $seed --azimuths 16 --gun-cache "$r/gun$seed.npz" --cuda
}
& $py "$t/normal_camera_source.py" "$r/ensemble" $r $beam "$r/source-check.json"
& $py "$t/cartridge_fields.py" "$r/nominal.npz"
& $py "$t/cartridge_fields.py" "$r/fine.npz" --refined
& $py "$t/cartridge_fit.py" "$r/nominal.npz" "$r/search.json"
& $py "$t/cartridge_fit.py" "$r/nominal.npz" "$r/diffraction-fit.json" --diffraction
& $py "$t/cartridge_fit.py" "$r/nominal.npz" "$r/mesh-fit.json" --refined "$r/fine.npz"
& $py "$t/cartridge_check.py" $beam "$r/nominal.npz" "$r/fine.npz" $r
& $py "$t/cartridge_sensitivity.py" "$r/nominal.npz" "$r/sensitivity.json"
& $py "$t/image_chromatic_audit.py" $beam "$r/correction.json" --cartridge
& $py "$t/projector_trace.py" "$r/imaging" --incident $gui --mode imaging --detector camera --target 100000
& $py "$t/projector_trace.py" "$r/diffraction" --incident $gui --mode diffraction --detector camera --target 50
& $py "$t/projector_trace.py" "$r/screen" --incident $gui --mode diffraction --detector flu_screen --target 50
& $py "$t/projector_crossovers.py" $r "$r/imaging" "$r/diffraction" "$r/screen"
& $py "$t/whole_ray_diagram.py" $gui "$r/imaging" "$r/Ray-Diagram-Imaging.png" --imaging --ol-post-field "$r/OL-Post-Field.png" --image-corrector "$r/Image-Corrector.png"
& $py "$t/whole_ray_diagram.py" $gui "$r/diffraction" "$r/Ray-Diagram-Diffraction.png" --diffraction-camera --ol-post-field "$r/OL-Diffraction.png"
& $py "$t/whole_ray_diagram.py" $gui "$r/screen" "$r/Ray-Diagram.png"
& $py "$t/projector_open_ring.py" $gui "$r/imaging" "$r/open-ring.json"
& $py "$t/projector_ring_pair.py" $beam "$r/paired-ring" --cartridge
& $py "$t/cartridge_report.py" $r
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" --high-statistics --calibrate imaging
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" --high-statistics --calibrate diffraction
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" "$r/pupil-check.json" --high-statistics --check-edges
& $py "$t/tem_scan_exposure.py" $beam "$r/fields" "$r/tem" --high-statistics --gpu
& $py "$t/tem_scan_export.py" "$r/tem" "$r/correction.json"
& $py "$t/tem_scan_reconstruct.py" "$r/tem"
& $py "$t/tem_scan_phase.py" build $beam "$r/fields/camimg.npz" "$r/tem/response.npz"
& $py "$t/tem_scan_phase.py" fit "$r/tem" "$r/tem/response.npz"
```

The fresh gun trajectories, high-statistics specimen pool and large intermediate FEM arrays are regenerated locally. Use a new directory for every run. The exposure used double precision on an RTX A4000 with CuPy 13.6.0 (`cupy-cuda12x`). Omit `--cuda` and `--gpu` to run on CPU. No GPU dependency is needed for the FEM fit, the integer event recount or the registered reconstruction. The fitted optics, source and exposure seed are fixed. Floating-point differences can change individual Poisson draws when recomputing the wave. To verify the archived measurements directly, use `temsim.fem.tem_scan.verify_scan` on the [exposure folder](data/project_b8/tem) and run the reconstruction with `--output` pointing to a new folder.
