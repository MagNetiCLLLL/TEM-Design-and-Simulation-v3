# Hard-Edge Lens FEM

Hard-Edge Lens FEM is one of the three calculation methods of the workbench (with Thin lens and Ideal coil).
It traces electrons from the emitting tip to the detector through fields solved by the finite element method (FEM).
The GUI key is `hard_edge_lens_fem`. The executor lives in `tools/nanoprobe_total_field/`.
The column-side integration lives in `src/temsim/physics/joint_fem_column.py`.

This document explains the physical model, the simplifications and where each setting lives.
The decisions behind the model were made on 2026-12-05 and 2026-12-06.

## 1. Purpose and name

The method answers this question: which beam does the designed column deliver when each lens is a real magnetic circuit, but each lens acts only near its own working gap?

"Hard edge" means that every lens field is cut to an axial window around its gap. Outside the window the field is exactly zero.
The lenses therefore cannot couple through stray field. Each lens can be adjusted and understood on its own, as in a real column where the lenses are magnetically shielded from one another.

## 2. Pipeline

`tools/nanoprobe_total_field/rebuild.py <new output dir> --settings <settings.json>` runs the stages in order:

1. **Electrostatics** (`electric.py`, `gun_shield_electric.py`). The gun electrodes, the accelerator model (Section 6) and the grounded column liners are solved in an axisymmetric cut-cell FEM. The result is saved as a transport field.
2. **Magnetostatics** (`magnetic.py`). The complete 3D magnetic circuits of the gun and column are solved: coils, pole pieces, yokes, cartridges and sleeves.
3. **Bore tables** (`bore.py`). The field in the beam bore is sampled into polar tables for the gun and for the column, and the hard-edge mask (Section 4) is applied.
4. **Tip transport and column trace.** Particles are emitted from the tip model and traced through the electric field and the bore tables to the gun exit, then through the column.
5. **Checks and report** (`field_check.py`, `report.py`). They cover field continuity at the gun/column interface, the gun crossover rule (Section 8), the column crossover rules and the figures.

Outputs are never overwritten. Every run writes into a new directory.

## 3. Magnetic model

* **Complete circuits.** The FEM includes the whole iron path of each lens: pole pieces, yokes and the shared C1/C2 pole-piece cartridge. The objective circuit is closed through its pole gap. Lens strength per ampere is therefore that of the closed circuit, not of a bare coil.
* **Linear iron** (`[magnetic] material_model = "linear"`). Saturation and B-H curves are not used. Each iron region has a constant relative permeability. By default this is the maximum secant `B / (mu0 H)` of its material curve (about 18300 for `armco_pure_iron`, about 96200 for `permenorm_5000_h2`). Material names are labels only. Values can be overridden per material in `[magnetic.relative_permeability]` and per named region in `[magnetic.region_relative_permeability]`.
* **Rotationally symmetric round lenses** (`[bore] round_lens_symmetry = true`). Round lenses keep only the `m = 0` term. Multipoles keep their own excited order within `multipole_window_margin_mm` of their winding.
* **Linear superposition.** With linear iron, the field is linear in the currents. Per-winding unit fields can therefore be scaled and added, which `excitation_field.py` uses.

## 4. Hard-edge windows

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
| Lenses sharing a soft-magnetic pole-piece cartridge (`magnetic_lens_keys`) | The cartridge's nonmagnetic separator, shared by all its lenses | Widest cartridge pole bore |
| Round lens without pole children | `pole_gap_mm` centred on `optical_reference_local_z_mm` | Lens bore |
| Multipole or dipole winding | Axial extent of its coils | Its own part's bore, else the widest bore at its centre |

The window is the gap extended by `L` on each side.
Only excited sources (non-zero current) open a window. The mask is the union of the windows.
Gaps and bores are read from the shared column manifest, so a geometry change applies here automatically.

### Shield planes and smoothing

* `shield_planes_from_tip_mm` lists hard planes that no window may cross. A window is cut at the nearest plane on either side of its gap. A plane inside a working gap is an error. The default plane is the gun exit (450 mm from the tip), so no column lens field enters the gun.
* `edge_smoothing_mm = 0` gives a pure step. A positive value adds a raised-cosine ramp of that length outside each window edge. Cuts at shield planes stay hard.

### Native and truncated tables

| File | Content |
| --- | --- |
| `*-gun.npz`, `*-column.npz` | Hard-edged bore tables used for tracing |
| `*-gun-native.npz`, `*-column-native.npz` | Complete-circuit field before masking, for comparison |
| `*-bore.json` (`hard_edge_lens` record) | Windows, gaps, decay lengths and the fraction of on-axis `integral B^2` kept (`axial_B2_kept_gun`, `axial_B2_kept_column`) |

With the closed circuits, the windows keep more than 99.999 % of each lens's on-axis `integral B^2`.

`field_check.py` applies the same mask before it compares fields, so the checks test the fields that are actually traced.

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
It is resolved in this order (`joint_fem.fem_gun_lens_voltage_kv`):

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

* The method reads only its own excitations: the saved working point, `excitation.json`, `[excitation]`, and the rebuild settings. It never reads the thin-lens or ideal-coil stores, and they never read it.
* Physical geometry (coils, poles, yokes, cartridges, sleeves, electrodes) comes from the shared manifests. A geometry change applies to every method.
* Method-only physics parameters stay in `configs/physics/nanoprobe_total_field.toml`: permeability, hard-edge windows, the accelerator field model and the gun-lens default.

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
