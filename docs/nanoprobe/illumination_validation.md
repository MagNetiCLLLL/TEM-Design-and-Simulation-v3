# Illumination, symmetric emission and Si [110]

For the original shared gap, see [coordinated C1/C2 control](installed_c12.md).
It uses the original winding responses, two signed currents and feedback from the weighted beam.
The split geometry below remains available as a separate comparison.

The [measured results](data/illumination_validation.json) cover two distinct designs. A split C1/C2 magnetic circuit gives the three illumination topologies in the table below. The Si scan uses the **original geometry** with a downstream relay trial and a concentric 60 µm C2 insert. These trials leave the saved instrument, excitation and source unchanged. All currents below describe numerical experiments only.

## Workbench

1. Open **Ray Diagram → Column Rays**. The method selector switches between thin lenses, ideal copper coils and Hard-Edge Lens FEM. Each keeps its own excitation. **Apply mode…** applies the corresponding editable preset or opens a separate FEM trial. The **FEM reference** box identifies the starting point throughout a trial.
2. Select **Beam & crossovers…** after tracing. Read the expected count and the measured axial positions for each interval. The editable models start at the gun exit. FEM can also measure the gun history. **Specimen arrivals only** changes the plot without altering the scored population. **Restore reference** discards the trial view.
3. For the three-mode comparison choose **Experimental split C1/C2 with return** in each mode. The defaults use the validated reference relay in both probe modes. For a spot/current sweep choose **Reference geometry with relay trial**, enable **Set C1 current** and adjust the C2 clear diameter. A stop smaller than the solved opening is an absorbing insert. Changing the actual electrode requires rebuilding its electrostatic field.
4. In **Single electron**, use **Check symmetric pairs** for the reference or **Check trial pairs** for the current FEM trial. [Manual emission](../single_electron/README.md) now uses the current column and continues through the selected projector to a physical endpoint. The pair dialog reports the two endpoints and the largest position error along each path.
5. In **Si [110] HAADF…**, select **Relay · 60 µm C2 · full bandwidth** for the saved example or **Run scan** to calculate it again. To use a specific trial, select **Current illumination trial**. The worker verifies the source, field, landing archive and current before reusing the actual rays. **Open results** gives access to the arrays. A broad beam can exceed the phase or translation sampling guard. The worker stops with an explanation in that case.

## Lens functions and reference diagrams

The [FEI Titan Condenser Manual, §§3.1–3.5](https://manualzilla.com/doc/5895005/titan-condenser-manual) describes the C1/C2 source demagnification and current control, C2/C3 zoom and C3 fine focus. A real C2–C3 image appears in Large. Normal has a virtual image there. Probe illumination focuses at the specimen. TEM illumination focuses near the upper objective front focal plane to give near-parallel illumination at the sample. In a corrected system the Mini can serve as TL11 and two scan coils can supply the virtual DP12 function, as in [Müller et al., Fig. 2 and accompanying text](https://www.ceos-gmbh.de/en/produkte/stemkorrektoren/dcor-ascor/Mueller2006a.pdf).

The [Nanoprobe interval rules](../../configs/operating_modes/topology_references.toml) and [Microprobe baseline](../../configs/operating_modes/illumination_targets.toml) are project-specific translations to this hardware. The manual supports the Normal/Large distinction. It does not specify totals of 4, 5 and 6 for this corrected assembly. We retained the existing intervals, the C2 foil proxy and the separate single gun crossing. The specimen is an endpoint. Waists use a two-dimensional covariance minimum with common surviving rays on neighbouring observation planes. A single projected ray crossing the axis cannot establish a beam waist.

![Representative trajectories and measured waist locations](illumination_modes.png)

| Split design, 4,096 launches | C2 diameter (µm) | Measured column waists from tip (mm) | Sample pA | α95 (mrad) | D95 (nm) |
|---|---:|---|---:|---:|---:|
| Normal | 100 | 589.02, 1009.00, 1208.01, 1450.05 | 992.54 | 25.440 | 1.888 |
| Large | 35 | 550.00, 785.03, 1009.00, 1208.01, 1451.01 | 1854.31 | 32.039 | 2.601 |
| Microprobe | 100 | 589.02, 708.05, 1179.03, 1339.05, 1522.64, 1596.44 | 1865.74 | 0.426 | 1431.54 |

Each has one median gun crossing at 145.23 mm. The paraxial exit rays back-project to 70.97 mm. The latter sets the input slope. The final Normal and Large source images are about 66 and 67 mm beyond virtual DP12. The topology test leaves pivot calibration, hexapole conjugacy and aberration correction open. Neither split probe passes the geometric Si screen.

## Magnetic model and controls

The verified 3D linear solution includes signed winding responses, return paths, poles and magnetic materials. Each retained interval follows the pole gap, bore, requested residual, shield planes and smoothing. The radial derivative term at the window edges is retained. The installed pair shares a 540–560 mm gap and its transfer-row Jacobian has condition number about 44,766. At the fitted source, 6,561 C1/C2 pairs per fringe setting (0.25 A spacing) gave zero Large or Microprobe early matches with 100%, 50% or 25% fringe length. This tests a bounded paraxial grid with fixed downstream currents.

The [split section](condenser_geometry_study.md) uses the recorded 300/540 turn packs, 48–78 mm radial extent, projected pole contours, middle flux return and linear iron relative permeability 18,303. Both windings share the iron in each of two unit-current axisymmetric solves. The combined window is 462.42–687.58 mm. The field peaks near 500 and 650 mm. Axial flux gives the radial field on the tracking grid. The original C1/C2 contributions are removed before combining the new fields with the downstream FEM basis. Reducing mesh pitch from 1 to 0.75 mm and re-solving the controls preserved all counts and changed α95 by at most 0.034 mrad. This checks the isolated model. Full 3D magnetic coupling, saturation, remanence, heating and manufacture of the design remain unverified.

Microprobe turns off the multipole supplies and uses the round component of its trial field. Its second Mini focus branch needs **829.78 A** in the linear model. The first of its two final waists lies only 0.143 mm inside the Mini interval. These are significant limitations for engineering use. No real supply setting or calibrated spot number follows from these experiments.

We adapted the [Hackathon3 Digital Twin](https://github.com/MagNetiCLLLL/Hackathon3/tree/f4a6650faefd2a64c285f25f6a5103326687657a) aperture-normalised pencil and two-sided perturbations (`c2_focus.py`), scaled robust joint fit (`c2_joint.py`) and symmetric directions (`calibration_optics.py`). A relativistic Larmor pencil searches ordered focus branches in the summed axial field. The C2/C3 fit uses centred differences and rejects changes to the real-image branch. Focus adjustment measures the signed response of C3, Mini or both objective packs on up to 128 current-stratified training rays. The reported results use a complete clipped Lorentz retrace of the weighted source. Neither a pencil prediction nor the tangent focus extrapolation replaces that trace.

| Original geometry, same relay and seed 1249 | First waist (mm) | Sample pA | RMS radius (nm) | Tangent focus offset (nm) | Normal count test |
|---|---:|---:|---:|---:|---|
| C1 −9.5 A | 603.05 | 177.06 | 11.861 | +573.07 | Pass |
| C1 −10 A | 598.01 | 143.63 | 0.178 | +0.44 | Pass |
| C1 −10.5 A | 593.04 | 107.24 | 9.715 | −463.01 | Fail |
| C1 −10.5 A, C3 refocused | 593.04 | 107.24 | 0.159 | −0.09 | Pass |
| C1 −10.5 A, Mini refocused | 593.04 | 107.24 | 0.352 | −0.81 | Pass |
| C1 −10.5 A, objective refocused | 593.04 | 107.24 | 0.336 | −0.52 | Pass |

At fixed split geometry, C1 image target 590 mm and 100 µm C2, changing the zoom request from 26 to 24 mrad changed measured α95 from 25.44 to 23.57 mrad while retaining all four Normal waists. The geometric edge target and a weighted angular percentile measure different quantities. All currents include losses. Opening or closing a stop never redistributes the removed weight.

## Symmetric single-electron check

An axial electron and eight diametric 0.3 eV pairs cover 0.1°, 1°, 2° and 4° at several bearings. The reference gives 12/16 off-axis arrivals with four C2 interceptions. Each split design gives 16/16. A direct mirror comparison stops before the first allowed odd multipole (1118.13 mm). A second control rotates the full vector field through π and traces both members of every pair. This handles genuine hexapole asymmetry. The maximum rotated deviation over the three split trials was 0.0285 pm, below the 1 pm check. We also compare energy, interception identity, integration steps, winding support, and the reconstructed reference table.

Mixed orders in the reference TL22 basis reach 13.9 mT across the sampled bore inside allowed multipole windows. The forbidden-order residual of the combined reference is below 5 × 10⁻¹⁶ T. For the all-round Microprobe trial, residual mixed orders produced 6.82 pm of same-field mirror error. Projecting that trial onto its round component reduced the maximum to 0.0072 pm. Probe-mode multipoles and all reference files stay intact.

## Si [110] imaging and legacy angular checks

The [current detector scan](projector_validation.md) scores electron arrivals after the calibrated projector. Use its [integer count image](data/si110_hits_relay/si110.png) and [scattered paths](data/si110_hits_relay/haadf_paths.png) for detector analysis. The figures and dip values below document earlier 60–120 mrad angular integration checks. They contain normalized fractions and omit post-specimen transport.

![Full-bandwidth detector scan and central profile](si110_relay.png)

The original unadjusted 4,096-launch trace has 17.51 nm RMS radius. The relay reduces this to 0.178 nm at 100 µm. With a 60 µm insert the same geometry yields 536 arrivals, 44.73 pA, 17.03 mrad α95 and 0.0631 nm RMS. The reconstructed wave FWHM is 65.67 pm. An independent 16,384-launch run (seed 8107) gives 2,266 arrivals, 49.79 pA, 17.06 mrad, 0.0701 nm RMS and 67.24 pm wave FWHM. Neither uses a slit or phase plate.

The model reconstructs three energy-resolved pupils from the FEM arrivals, propagates complex amplitudes through four static Si planes with abTEM and integrates 60–120 mrad detector intensity. The 512² wave grid has 4 pm pitch. A padded raster includes individual source translations before summing intensities by current. The 17 × 17 image samples the [001] dumbbell with 17.01 pm spacing. Both runs give local maxima 136.09 pm apart and midpoint dips of 77.08% and 78.85% relative to the weaker column. See the [independent scan](si110_independent.png) and [detector values](data/si110_independent.npz). This is elastic scattering in a 0.770 nm slab. Phonons, dose noise, scanning distortions and detector response are omitted. The pupil boundary is inferred and the highest-energy group still carries a sampling warning. The current variation between seeds also limits precision.

The [separate augmented case](si110_augmented.png) uses the [frozen relay, ideal energy selector and C2 phase plate](hybrid_probe.md). We verified the digest of the archived run711 landing file and recalculated the [2D detector signal](data/si110_augmented.npz) from all 12,984 arrivals out of 100,000 launches. That scan gave 46.36 pA, 35.79 pm wave FWHM and 97.50% dip. A fresh 4,096-launch augmented scan gave a 97.61% dip.

The project's [geometric screen](../../src/temsim/fem/probe_screen.py) separately requires 100,000 launches, D95 ≤ 0.136 nm, RMS ≤ 0.068 nm and α95 between 27 and 33 mrad. The archived augmented population passes. The 60 µm trial resolves the simulated doublet but fails that screen. With its actual 60 µm stop, eight of sixteen off-axis diagnostic electrons arrived and the remaining eight were intercepted in opposite pairs at C2.

## Reproduce from PowerShell

Use new output directories. The worker rejects existing output directories. Run from the checkout with the supplied Python environment.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
$relay = 'docs/nanoprobe/data/relay_screen_trial.json'
& $py "$t/condenser_response.py" tmp/response-new.json
& $py "$t/mode_projection.py" tmp/survey-new.json --source-mm 70.97082986362534 --step-a .25
& $py "$t/illumination.py" tmp/design-new --split --mode nano_probe nano_probe_large_angle micro_probe --gun-cache tmp/emission-new.npz
& $py "$t/plot_illumination.py" tmp/design-new tmp/three-modes.png
& $py "$t/illumination.py" tmp/finer-new --split --pitch-mm .75 --mode nano_probe nano_probe_large_angle micro_probe --gun-cache tmp/emission-new.npz
& $py "$t/illumination.py" tmp/spot-new --relay $relay --current C1=-10.5 --focus-lens C3 --gun-cache tmp/emission-new.npz
& $py -m temsim.fem.symmetry --output tmp/reference-pairs-new.json
& $py -m temsim.fem.symmetry --proposal tmp/design-new/micro_probe/proposal.json --output tmp/micro-pairs-new.json
& $py "$t/si110_image.py" tmp/relay-new --variant neither --aperture-um 60 --gun-cache tmp/emission-new.npz
& $py "$t/illumination.py" tmp/independent-new --relay $relay --aperture-um 60 --count 16384 --seed 8107
& $py "$t/si110_image.py" tmp/scan-new --illumination tmp/independent-new/nano_probe
& $py "$t/si110_image.py" tmp/augmented-new --archived
```

Use `--manual` with `--split` to specify the relay, insert, zoom and focus explicitly. The default split presets are tied to the bundled reference. Full results include the per-winding current map, field identity, focus tests, rejected or unresolved intervals and a representative display subset. The scan commands above now produce integer `detected[y,x]` and a per-position electron balance. Only the older angular checks use `signal_fraction[y,x]`.
