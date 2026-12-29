# Hard-Edge Lens FEM

Hard-Edge Lens FEM is one of the three calculation methods of the workbench (with Thin lens and Ideal coil).
It traces electrons from the emitting tip to the specimen entrance through fields solved by the finite element method (FEM). The [separate phase-plate study](nanoprobe/hybrid_probe.md) reconstructs diffraction there and tests a thin Si specimen with abTEM.
The GUI key is `hard_edge_lens_fem`. The executor lives in `tools/nanoprobe_total_field/`.
The column-side integration lives in `src/temsim/physics/joint_fem_column.py`.

This document explains the physical model, the simplifications and where each setting lives.
The decisions behind the model were made on 2026-12-05 and 2026-12-06.

## Reproduce the default Normal beam

The [current projector settings](../configs/physics/normal_projector_cartridge.json) retain the incident objective. With Normal B at 100,000× or 50 mm on the designated receivers, a 600 mm insertion after the objective houses five transfer lenses, two iron hexapoles, two air-core hexapole trims and a dodecapole. A single imaging reference energy includes the mean source excess. Individual rays keep their own energies. The joint 3D field includes a shield around TL11. All multipole drives are off in diffraction. The post-specimen objective uses 42 winding packs, seven pole discs and a return sleeve. [Reverse field and grid sensitivity](nanoprobe/project_b8.md) include the response of the iron to the powered objective. The incident trace stays fixed during projection. Use `--prior-chromatic` for the historical prescribed trim, `--prior-band` for the earlier field setting, `--prior-joint` for the first joint design, `--original-insert` for the first physical pair, `--equivalent` for the historical impulse model, `--previous` for the four-image relay with the reflected objective or `--baseline` for the original search.

Open **Ray Diagram → Column Rays → Hard-Edge Lens FEM**. The **B · Dual-gap** default validates the installed fields and starts a fresh trace. Select **tecnai** to reproduce the original Normal halo assembly. The GUI waits for measured arrivals before enabling projection and HAADF. **Restore default** returns to B. Both designs retain a 100 µm C2 opening and the full energy spread without a phase plate or energy filter.

The [B cartridge](nanoprobe/dual_gap.md) replaces only the first two winding responses. Each launch solves the linear axisymmetric C1/C2 subassembly. The solver zeros both original drives before inserting the new maps. The [B settings](../configs/physics/dual_gap.json) specify both condenser currents and all 16 downstream winding values. The two objective windings remain in series. [Base Normal settings](../configs/physics/fem_normal.json) retain the apertures and the original tecnai excitation. The full-column inputs and geometry editor still describe the single-gap assembly. The B calculation combines its separately solved insert with that downstream basis.

At the default 100,000 launches, 76,584 rays reach the specimen at 770.247 pA with a geometric α95 of 29.558 mrad. The [single ray diagram](nanoprobe/fem-position-xy.png) follows the same display electrons from the emitting tip through the specimen plane to the fluorescent screen at 3314.15 mm with the 600 mm projector insert. See [the gun exit distribution](nanoprobe/normal_gun.md) and [the matched wave and Si [110] verification](nanoprobe/dual_core.md) for the measurement and its limitations. B defaults to a 768 × 768 double-precision multislice grid. The probe validation and the detector calculation use different energy group counts.

Use **Beam analysis** to show or hide **Position X-Y**. Click the ray diagram, drag the vertical cursor, enter **Axial Z** or choose **Tip**, **Specimen** or **Receiver**. The upper plot shows recorded tip positions. The lower plot follows your chosen plane. Colours identify the source azimuth when a tip position is available. The view rotates with **Angle** and keeps its zoom until you refit or select another plane.

At the specimen and receiver, **Beam observation** uses the entire current-weighted population when the landing files match this trace. The display draws at most 2,048 points per endpoint. Elsewhere it interpolates only between recorded positions on the same path. The labels distinguish these representative samples from full arrival counts. The receiver shows the projected open beam without specimen scattering.

For a matched CPU run, use a clean Windows x64 checkout with CPython 3.12.10. Run these commands from its root in PowerShell. Use a new checkout if your existing `.venv` must keep a different Python or library version. The normal application installer remains available for general use.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements/normal-win-py312.txt -e .
.\.venv\Scripts\python.exe -m pip check
.\tools\verify-normal.ps1
```

[The verification script](../tools/verify-normal.ps1) checks the [pinned CPU dependencies](../requirements/normal-win-py312.txt) and uses the current checkout for both code and instrument files. It creates a new `tmp/normal-<id>` directory on every run. The first stage writes `beam/result.json`, `beam/landings.npz` and display paths. The second passes those exact arrivals to the 17 × 17 Si [110] HAADF scan, checks the source handoff and recounts the detector channels. Inspect `haadf/si110.png` and `haadf/audit.json`. Use `-BeamOnly` to skip the scan. No previous cache, optional CAD runtime or field rebuild is needed.

The launch count, seeds and signed currents are explicit. Floating-point results and individual sampled counts can vary with the processor or numerical libraries. Compare physical quantities, source identities and the detector audit across computers. The independent geometric resolution screen may fail even when both consistency checks pass.

For a manual beam-only check using an existing installation, choose a new output directory.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_V3_ROOT = (Get-Location).Path
$py = ".\.venv\Scripts\python.exe"
$out = "tmp/normal-" + [guid]::NewGuid().ToString("N")
& $py tools/nanoprobe_total_field/replay.py $out
Get-Content "$out/result.json" -Raw | ConvertFrom-Json |
    Select-Object emitted,gun_exit,C2_transmitted,sample,sample_nA,source_sampling
```

The default run prints **Normal replay PASS** after checking the field identity, excitation, launch settings, source parents, absolute currents, landing and path consistency, the gun crossover and four column crossovers. The verifier regenerates source weights and recomputes specimen metrics from the new arrivals. Append `--tecnai` to use the original single-gap setting. The table and values below refer to that historical single-gap example only. The tested Windows environment used Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1.

| Stage | Weighted trajectories | Current |
| --- | ---: | ---: |
| Tip, angular quadrature, base seed 1249 | 100,000 | 15 µA |
| Gun exit | 87,662 | 196.241558 nA |
| Through C2 | 34,316 | 137.105478 pA |
| Specimen | 34,316 | 137.105478 pA |

The 100,000 trajectories comprise six complete scrambled angular nets with 65,536, 32,768, 1,024, 512, 128 and 32 launches. Their seeds run from 1249 through 1254. Each net integrates the original tip and contributes in proportion to its launch count. Each sample carries an absolute current. Sum `landings.npz` → `current_uA` and multiply by 1,000,000 for pA at the specimen. The emitter weights are unequal and remain unchanged through physical stops. The display subset in `paths.npz` has no role in this sum. The Normal column has four crossovers and α95 of 29.6913 mrad. The [100,000-launch check](nanoprobe/normal_halo.md) measures geometric D50 of 111.39 pm, D95 of 435.70 pm and RMS radius of 111.71 pm. Count and angle pass the Si [110] screen. D95 and RMS radius exceed the limits. **Normal replay PASS** refers to internal consistency of that run. The resolution test remains independent. See the [three-seed study](nanoprobe/normal_sixfold.md) for the earlier, higher-statistics wave measurements.

- `python -m temsim.joint_fem <output>` and `replay.py <output>` write `proposal.json`, `result.json`, `landings.npz` and `paths.npz` directly under the output directory. The GUI worker `illumination.py <output>` places the same files in `nano_probe/`. Independent runs take a new output path.
- To compare another sample, choose the same count and seed in **Apply mode…** and pass `--count` and `--seed` to replay. Changing either changes the quadrature. For historical comparisons in the GUI, choose **Load reference designs…**. Use `illumination.py <output> --relay docs/nanoprobe/data/normal_sixfold/relay.json --aperture-um 100 --count 4096 --seed 1249` to reproduce the [previous quick trace](nanoprobe/data/normal_sixfold/preview/result.json). `population_trace.py <output.json>` exports statistics and the independent geometric screens.
- `projector_trace.py` launches Normal into `<output>-illumination` unless given `--incident`. `si110_image.py` launches Normal into `<output>/illumination` unless an existing beam or other design is selected. Pass the same trace to projection with `--incident` and to plotting, HAADF, `normal_default_wave.py`, `normal_default_check.py` and `normal_default_plot.py` with `--illumination`. Without that argument, `plot_projector.py` looks for the matching local illumination beside the camera projections. For the default relay the scan origin tracks the vacuum probe maximum before scattering. Pass `--no-register-peak` to repeat with the geometric centroid. For [Normal B TEM imaging and diffraction](nanoprobe/project_b8.md), give the same beam to `tem_camera.py --illumination`. Omitting the illumination selects the separate Microprobe reference.
- **Legacy reference** and `replay.py <output> --legacy-reference` reproduce the original 100,000 paired rays and historical file format. For the uncorrected excitation with angular sampling use `illumination.py <output> --reference`. The projector and plot tools accept `--reference` for the archived beam. Custom rebuilds and C1 aperture control keep their own references.

## 1. Purpose and name

The method answers this question: which beam does the designed column deliver when each lens is a real magnetic circuit, but each lens acts only near its own working gap?

"Hard edge" means that every lens field is cut to an axial window around its gap. Outside the window the field is exactly zero.
Truncation removes distant stray fields. Windings can still share a magnetic circuit or have overlapping windows. In particular, the present C1 and C2 responses peak in the same gap. See the [Nanoprobe optical review](nanoprobe/nanoprobe_optical_review.md) for the measured overlap, source-image checks and sampling limits.

## 2. Pipeline

See [the current Nanoprobe relay trial](nanoprobe/nanoprobe_hexapole_validation.md) for the near-axis field correction and validation. The [earlier flux study](nanoprobe/nanoprobe_relay_optimisation.md) describes the round field. The [condenser study](nanoprobe/condenser_geometry_study.md) compares three C1/C2 geometries separately.

Run `tools/nanoprobe_total_field/rebuild.py <new output dir> --prepare-only` to validate the independent physical inputs and electrode grid. The default inputs are [winding geometry, material identities and tip seeds](../configs/physics/fem_rebuild_inputs.json), [Normal drives](../configs/physics/fem_normal.json) and the FEM gun voltage. Use `--settings <settings.json>` for edits or `--profile <working-point.json>` to start explicitly from a different instrument. Omit `--prepare-only` to run all stages.

1. **Electrostatics** (`electric.py`, `gun_shield_electric.py`). The gun electrodes, the accelerator model (Section 6) and the grounded column liners are solved in an axisymmetric cut-cell FEM. The result is saved as a transport field.
2. **Magnetostatics** (`magnetic.py`). The complete 3D magnetic circuits of the gun and column are solved: coils, pole pieces, yokes, cartridges and sleeves.
3. **Bore tables** (`bore.py`). A common linear finite element matrix is reused to solve each excited winding. Each contribution is sampled in the beam bore and clipped to its own window before summation.
4. **Tip transport and column trace.** Particles are emitted from the tip model and traced through the electric field and the bore tables to the gun exit, then through the column.
5. **Checks and report** (`field_check.py`, `report.py`). They cover field continuity at the gun/column interface, the gun crossover rule (Section 8), the column crossover rules and the figures.

Outputs are never overwritten. Every run writes into a new directory.

The standalone FEM workers check CPU and memory headroom before admission. They reserve at least 25% of the host at launch and use at most half the logical CPUs, respecting lower thread limits. On Windows the rebuild job and common solver workers also cap committed memory. This limits the workbench's allocation. Other applications can change total system use while a run is in progress.

## 3. Magnetic model

* **Complete circuits.** The FEM includes the whole iron path of each lens: pole pieces, yokes and the shared C1/C2 pole-piece cartridge. The objective circuit is closed through its pole gap. Lens strength per ampere is therefore that of the closed circuit, not of a bare coil.
* **Linear iron** (`[magnetic] material_model = "linear"`). Saturation and B-H curves are not used. Each iron region has a constant relative permeability. By default this is the maximum secant `B / (mu0 H)` of its material curve (about 18300 for `armco_pure_iron`, about 96200 for `permenorm_5000_h2`). Material names are labels only. Values can be overridden per material in `[magnetic.relative_permeability]` and per named region in `[magnetic.region_relative_permeability]`.
* **Rotationally symmetric round lenses** (`[bore] round_lens_symmetry = true`). Round lenses keep only the `m = 0` term. Multipoles keep their own excited order within `multipole_window_margin_mm` of their winding.
* **Linear superposition.** With linear iron, the field is linear in the currents. A current scan resizes the selected winding contributions in the verified basis of the active working point. Geometry, permeability and the electric field stay fixed during that scan.

## 4. Hard-edge windows

### What counts as magnetic geometry

Round lenses retain the rotationally symmetric return, pole tips, functional bore and working gap. The mechanical CAD includes the one-sided sample-holder opening through the objective housing and return bridge. For Hard-Edge, [the winding and material matcher](../tools/nanoprobe_total_field/installed_cad.py) reads the bridge's complete annulus directly from its current section before that lateral cut. A change in bore, radial profile, axial extent or assigned iron still reaches the geometry check. This simplification applies to local mounting access. It leaves the independent multipole orders, physical aperture stops and [mechanical collision checks](mechanical/instrument/README.md) intact.

### Window definition

Implemented in `src/temsim/physics/hard_edge_lens.py` and applied in `bore.py`. Settings are in `[hard_edge]` of `configs/physics/nanoprobe_total_field.toml`.

### Window length

In a field-free bore of radius `R` bounded by high-permeability walls, the magnetic scalar potential obeys the Laplace equation with a constant wall potential.
The slowest-decaying separable solution is `J0(j01 r / R) exp(-j01 |z| / R)`, with `j01 = 2.405` the first zero of the Bessel function `J0`.
Source: J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Sec. 3.7-3.8.

The on-axis field therefore falls to a fraction `eps` of its gap value within

```
L = ln(1 / eps) * R / j01
```

For `eps = residual_fraction = 1e-3` this gives `L = 2.87 R`.
Higher multipole orders decay faster (first zero of `J_m`), so `j01` is the conservative choice.

### Window placement

| Source | Working gap | Bore radius `R` |
| --- | --- | --- |
| Round lens with `<key>_upper_pole` / `<key>_lower_pole` children | Axial space between the two poles | Larger pole bore |
| Single-gap base cartridge (`magnetic_lens_keys`) | Nonmagnetic separator shared by both lenses | Widest cartridge pole bore |
| B dual-gap insert | One common window encompassing both pole gaps | Entry and exit bore radii at the respective edges |
| Round lens without pole children | `pole_gap_mm` centred on `optical_reference_local_z_mm` | Lens bore |
| Multipole or dipole winding | Axial extent of its coils | Its own part's bore, else the widest bore at its centre |

The window is the gap extended by `L` on each side.
Each excited source (non-zero current) has its own window. A source contributes zero outside that window, including inside any other source's window.
Gaps and bores are read from the shared column manifest, so a geometry change applies here automatically.

### Shield planes and smoothing

* `shield_planes_from_tip_mm` lists hard planes that no window may cross. A window is cut at the nearest plane on either side of its gap. A plane inside a working gap is an error. The default plane is the gun exit (450 mm from the tip), so no column lens field enters the gun.
* `edge_smoothing_mm = 0` gives a pure step. A positive value adds a raised-cosine ramp of that length outside each window edge. Cuts at shield planes stay hard.

### Divergence-free edges

The window multiplies each winding's vector potential, not its field: `B_w = curl(m A) = m B + m'(z) z_hat x A`, in the gauge `A_r = 0`, where `A_theta(r, theta) = (1/r) * integral_0^r r' B_z(r', theta) dr'` (`physics/hard_edge_lens.py: windowed_field`).

* Inside a window and outside it, the table is the native field times `m`.
* Where `m` changes, a radial field `B_r = -m' A_theta` is added. On the sample grid `m'` is the central difference of the sampled window, so at a hard edge the two nodes on either side of the step carry it, and its axial integral is `-A_theta` times the step.

Multiplying the field alone would leave `div B = m' B_z` at each edge: `B_z` would step to zero with no radial field. That breaks Busch's theorem. Every ray crossing an edge would keep a spurious canonical angular momentum, and the probe would get a skew first-order landing term (about 8 um/rad on the Nanoprobe Normal design of 2026-12-09, with D95 0.44 um instead of 0.12 um).

Receipts record this as `hard_edge_lens.windowing = "divergence-free-vector-potential-v1"`. The field check accepts contributions on the edge nodes only for receipts with that tag.

### Native and truncated tables

| File | Content |
| --- | --- |
| `*-gun.npz`, `*-column.npz` | Hard-edged bore tables used for tracing |
| `*-gun-native.npz`, `*-column-native.npz` | Complete-circuit field before masking, for comparison |
| `*-windings.npz` | Individually clipped winding contributions used for scans |
| `*-bore.json` (`hard_edge_lens` record) | Windows, gaps, decay lengths, basis checksum and superposition error against the full native potential |

`field_check.py` compares the native tables with the full native field and independently reconstructs the tracking tables from the checked winding basis. The field section shows the native pole-piece field. Its single-electron overlay uses the clipped transport field from the same working point.

## 5. Segmented accelerator sleeve

This is shared geometry (`configs/instruments/gun/FEG.toml`, `accelerator_guard_geometry = "outer_divider_segmented_sleeve_v1"`).
The inner accelerator sleeve is cut into one segment per accelerator ring. Cuts are at the midpoints between ring centres, with `sleeve_segment_gap_mm` gaps.
Each segment has the role `divider_tube` and is wired to its ring's divider potential.
A continuous floating sleeve (`outer_divider_floating_sleeve_v1`, still supported) takes one mean potential and forms strong electrostatic lenses at its ends. The segmented sleeve removes that floating conductor.
All segments share the `magnetic_sleeve` material. In the FEM they are the regions `feg_accelerator/magnetic_sleeve_<n>`.

## 6. Accelerator field model

Implemented in `src/temsim/physics/uniform_accelerator.py` and selected by `[electrostatic] accelerator_field`.

### `uniform`: pure acceleration (default)

* **Gun-lens region**, from the tip to the downstream face of the exit anode. The electrode FEM field is used unchanged, so the gun lens stays fully non-uniform. In this solve, every accelerator ring and sleeve segment is held at the exit-anode potential, so the accelerating field does not leak back through the anode aperture.
* **Accelerator**, from the exit-anode face to the grounded outlet liner. The potential rises linearly in `z` from the anode potential to the high tension, at every radius. The field is purely axial (`E_r = 0`), so the accelerator only accelerates. It has no lens action and cannot form a crossover.
* **Downstream** of the outlet, the potential is the full high tension, so the column is field-free.

Electrode geometry is unchanged: rings, sleeve segments and liners still stop particles that hit them.

**What this omits.** A real accelerator acts as a lens wherever `E_z` changes along the axis, because `E_r = -(r / 2) dE_z/dz`. Its main lens action sits at the entrance and exit apertures (Davisson-Calbick, `f = 4 V / dE`). This mode leaves both out on purpose. The gun crossover is then set by the gun lens alone.

The receipt of the electrostatic stage records the model under `accelerator_field_model`: the mode, the window and the electrodes held at the anode potential.

### `fem`: solved accelerator field (reserved)

The rings and sleeve segments are solved at their divider potentials, and the accelerator's own lens action is included.
This mode is kept for the future non-uniform accelerator model.

## 7. FEM-own gun-lens excitation

The gun-lens voltage (kV, relative to the tip) is a Hard-Edge Lens FEM excitation. It is not taken from the shared `FEG.toml` default, and the other methods do not read it.
It is resolved in this order (`temsim.fem.profiles.fem_gun_lens_voltage_kv`):

1. the rebuild setting `gun_lens_voltage_kv`;
2. the run's `excitation.json`;
3. `[excitation] gun_lens_voltage_kv` in the FEM config.

The GUI FEM excitation dialog has a "Gun lens voltage (kV, from tip)" field.

The gun lens controls the total beam current available to the column. In the uniform accelerator mode, an early crossover lets the beam diverge through the lens-free accelerator, and most of it lands on the sleeve. Moving the crossover downstream keeps the beam narrow and raises the current at the gun exit.

A 2026-12-06 scan ran a full rebuild at each voltage. Every value passed the one-crossover rule:

| Gun lens (kV) | 0.05 | 0.1 | 0.3 | 0.5 | 0.6 | 0.7 | 0.8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Median crossover (mm from tip) | 27 | 28 | 35 | 50 | 74 | 143 | 304 |
| Current at the gun exit (nA) | 2.1 | 2.3 | 5.7 | 21 | 54 | 188 | 682 |

At 0.8 kV the crossover spreads over 230-419 mm, and 7 % of the current no longer crosses. The default is 0.7 kV: the largest current with a single, compact crossover (134-148 mm, p10-p90).

## 8. Gun crossover rule

The rule lives in `[feg_gun]` of `configs/operating_modes/topology_references.toml`: exactly one crossover between the tip and the gun exit.
The check is `optics/relative_crossovers.gun_crossover_report` (schema `gun-axis-crossings-v1`), and its result goes into the report as `gun_crossovers`. It works as follows:

1. Only particles that reach the gun exit are used, each weighted by its emitted current.
2. On each sample plane, each particle's position is taken relative to the current-weighted beam centroid.
3. Its crossings are the sign changes of that position projected on the particle's own gun-exit direction. A 2 % hysteresis prevents grazing approaches from counting.
4. The beam's crossover count is the current-weighted median of the per-particle counts. The rule passes when this equals the expected count.
5. The report also gives the current share of each count and, for each crossing index, the p10/p50/p90 position. Marginal rays that cross more often (aberrations) therefore stay visible.

## 9. Method isolation

* The method reads only its own excitations: `fem_normal.json`, `[excitation]`, rebuild settings and any explicitly selected alternate profile. It never reads the thin-lens or ideal-coil stores, and they never read it.
* Physical geometry (coils, poles, yokes, cartridges, sleeves, electrodes) comes from the shared manifests. A geometry change applies to every method.
* Method-only physics parameters stay in `configs/physics/nanoprobe_total_field.toml`: permeability, hard-edge windows, the accelerator field model and the gun-lens default.
* Ray Diagram, single-electron emission and lens current scans use the same selected FEM working point. If the installed geometry or FEM configuration changes, rebuild the fields before tracing. The historical scan can still be opened for comparison.
* The lens scan starts with a 0.1° launch cone at the gun. Use the aperture and specimen counts to check transmission before interpreting focus or aberrations.

## 10. Configuration keys

| Key (in `configs/physics/nanoprobe_total_field.toml` unless noted) | Meaning |
| --- | --- |
| `[magnetic] material_model` | `"linear"`: constant permeability per iron region |
| `[magnetic.relative_permeability]`, `[magnetic.region_relative_permeability]` | Permeability overrides per material label or named region |
| `[bore] round_lens_symmetry`, `multipole_window_margin_mm` | Azimuthal content kept in the bore tables |
| `[hard_edge] enabled` | Turn hard-edge truncation on or off |
| `[hard_edge] residual_fraction` | `eps` in the window length `L = ln(1/eps) R / 2.405` |
| `[hard_edge] edge_smoothing_mm` | Raised-cosine ramp length outside window edges (0 = hard) |
| `[hard_edge] shield_planes_from_tip_mm` | Hard planes no window crosses (default: gun exit, 450 mm) |
| `[electrostatic] accelerator_field` | `"uniform"` (pure acceleration) or `"fem"` (solved, reserved) |
| `[excitation] gun_lens_voltage_kv` | FEM default gun-lens voltage, kV from the tip |
| `FEG.toml accelerator_guard_geometry`, `sleeve_segment_gap_mm` | Shared sleeve geometry |
| `topology_references.toml [feg_gun]` | Expected gun crossover count |

## 11. Limitations

* **Linear iron.** Saturation is ignored, so strongly excited lenses (especially the objective) are too strong per ampere.
* **Hard edges.** These are a modelling choice. The small field outside each window and any lens-to-lens coupling through stray field are removed on purpose. The native tables keep them for comparison.
* **Uniform accelerator.** The accelerator's entrance and exit lens action is absent. Gun-lens settings found in this mode do not carry over to the `fem` mode or to a real gun.
* **Mesh resolution.** The mesh is a starting resolution. Beam observables need a mesh comparison when accuracy matters.
* **Saved data.** Saved working points and results under `configs/operating_modes/` are reference only. Use fresh calculations for conclusions.
* **Probe criteria.** Probe-mode evaluation criteria are not defined yet.
