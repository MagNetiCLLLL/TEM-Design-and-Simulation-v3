# CLAUDE.md

## Language rules

- Chat with the user in **Chinese**, even when the user writes in English.
- Write everything that goes into files in **English**: code, code comments, docstrings, commit messages, Markdown, configs and Claude Docs.

## FEM comparisons

Keep the installed column and EELS FEM meshes fixed across runs. Preserve node coordinates, element counts, connectivity, ordering, material partitions and interpolation rules. Check mesh identities before comparing excitation, beam or detector settings. Change discretization only for an explicitly requested mesh study, in separate outputs. A repeatable fixed-mesh solution alone does not establish mesh convergence.

## Project

`temsim` (package `tem-design-simulation` 3.0.0, GPL-3.0, Python 3.11–3.13) is a PySide6 desktop TEM/STEM design and simulation workbench. It is driven by TOML module definitions in `configs/` and precomputed field data, with an optional CUDA extra.

| Path | Role |
| --- | --- |
| `src/temsim/physics/` | Numerical core: wave propagation, potentials, axisymmetric field solvers, particle and ray integration, CUDA kernels |
| `src/temsim/gui/` | Qt workbench: main window, assembly, ray diagram, alignment, probe correction panels |
| `src/temsim/optics/` | One module per column element: lenses, deflectors, stigmators, apertures, correctors, energy filter, gun |
| `src/temsim/column/` | Module stacking and optics layout (`layout.py: _base_specs`) |
| `src/temsim/specimen/`, `detector/` | Specimen models and transport; cameras, STEM detectors, EDS, EELS |
| `src/temsim/cad/`, `assembly/` | Mechanical geometry, isolated CAD backend, parts, assembly models and studies |
| `src/temsim/fem/` | Hard-Edge Lens FEM profiles, relay trials, scans and single-electron traces |
| `src/temsim/diagnostic_electron/` | Captured diagnostic scenes, virtual-electron worker and history |
| `src/temsim/experiments/`, `working_point/` | Experiment recipes and records, archive I/O, evidence and export |
| `src/temsim/` (root modules) | Module manifest, simulation pipeline, calculation cache, CLIs and compatibility imports |
| `configs/` | Instrument catalog and modules, materials, specimens, operating modes, saved field data |
| `tools/nanoprobe_total_field/` | FEM meshing, solving, replay and checking scripts |
| `tests/` | FEM and optics subpackages, plus package and worker integration tests |

The method audit at `38208f4` counted **1,114 Python modules** (881 in `src/temsim`, 116 tools, 116 tests and `main.py`). Count source files in these four locations when updating the diagram. Build scripts, dependencies and generated copies are outside that scope.

## Environment and commands

Use the project interpreter `.venv/Scripts/python.exe` (Python 3.12). `temsim` resolves to `src/` from it. The STEP CAD worker uses a separate environment in `environment/cad/`.

- Install or repair: `python setup.py` (`--cpu-only`, `--gpu`, `--cad-only`)
- Launch the GUI: `Start.cmd` or `.venv/Scripts/python.exe main.py`
- Run tests: `PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests`
- Headless classical experiments (no QApplication): `.venv/Scripts/python.exe -m temsim.experiment_cli {plan,run,resume,export} ...`
  - `plan --default-nanoprobe --rays N --step-mm S --axes axes.json --output new.temexp` captures a Nanoprobe working point with ideal coils.
  - Outputs are never overwritten; pass a new `--output` path.
- Corrector field solve/sample: `.venv/Scripts/python.exe -m temsim.corrector_field_cli {solve,sample} ...`
- Probe-corrector conjugacy check (FEM): `PYTHONPATH=src .venv/Scripts/python.exe tools/nanoprobe_total_field/conjugacy.py <new report.json>`. Relations and tolerances are in `configs/operating_modes/corrector_conjugacy.toml`; the method-independent math is `physics/corrector_conjugacy.py`. Crossover counts per interval are in `configs/operating_modes/topology_references.toml` and appear as `relative_crossovers` in a FEM replay result.
- FEM total-field scripts: run from `tools/nanoprobe_total_field/` (they import siblings such as `common`, `trial`, `report`), with `PYTHONPATH=src`. Example: `replay.py <destination> --profile <working point>`.

Long runs (FEM solves, particle traces) should run in the background.

## Calculation methods

The GUI exposes three calculation methods. Each is a separately excited instrument with its own excitation store, so a calibration in one does not carry over to another (`gui/simulation_menu.py: editor_optics_mode`, `editable_optics.select_optics_mode`).

| Method | Code mode | Excitation store |
| --- | --- | --- |
| Thin lens | `simulation_mode = "ideal_thin"` | `state.thin_lens_planes` |
| Ideal coil | `"unified"` + `round_lens_field_model = "copper_coil"` | `state.ideal_coil_inputs` |
| Hard-Edge Lens FEM (GUI key `hard_edge_lens_fem`) | GUI worker `illumination.py` and CLI `replay.py` in `tools/nanoprobe_total_field/` | `configs/physics/fem_normal.json` and `nanoprobe_total_field.toml` |

Thin-lens working points live in `configs/operating_modes/catalog.toml` under `thin_lens_working_points` and are applied by `thin_working_points.py` (on first thin entry and when a preset is applied in thin mode). In thin mode the objective acts as its pre-field, one plane above the specimen (`specimen_offset_mm`), and the probe-corrector hexapoles are zero because thin-lens Cs is zero.

Hard-Edge Lens FEM solves the complete magnetic circuits (linear iron, rotationally symmetric round lenses), then zeroes the exported bore field outside each excited lens's axial window and across shield planes (`[hard_edge]` in `configs/physics/nanoprobe_total_field.toml`, math in `physics/hard_edge_lens.py`). A window is the working gap or multipole winding extent plus `ln(1/eps) R / 2.405` on each side; the default shield plane is the gun exit. The bore tables `*-gun.npz` / `*-column.npz` are hard-edged; `*-native.npz` keep the complete-circuit field.

The FEM accelerator is uniform by default (`[electrostatic] accelerator_field = "uniform"`, `physics/uniform_accelerator.py`): the gun lens keeps its non-uniform FEM field, the accelerator only accelerates (linear potential, `E_r = 0`, no lens action), and `"fem"` is reserved for the future non-uniform mode. The gun-lens voltage is a FEM-own excitation (`[excitation] gun_lens_voltage_kv`), and the gun must form exactly one crossover (`[feg_gun]` in `topology_references.toml`). Full description: `docs/hard_edge_lens_fem.md`.

The legacy Gaussian-field modes (`custom`, `ideal`, `unified` with Gaussian round lenses) are not one of the three methods in use.

### Methods must not interfere or be mixed

The three methods must stay fully isolated. One method must never read, initialise from, or write to another method's excitations, presets, overrides, working points or results. Do not combine methods within one calculation or comparison step.

Physical geometry is shared: coils, pole pieces, yokes and other parts live in the column manifest, and a change to them applies to every method. The manifest may also hold parameters that only one method reads. Excitations are not shared: each method keeps its own, adjusts them independently and saves its own defaults (for example, without pole pieces the ideal-coil method may need a much larger excitation to focus than FEM does). Method-only physics parameters, such as FEM permeability, stay in that method's own config.

- When changing any of these code paths, confirm the isolation still holds and say how it was checked.
- Ideal-coil providers use installed winding currents and signed multipole biases. Presets, Gaussian excitation percentages and FEM operating points cannot set those currents. Explicit edits in amperes take precedence.
- Keep active deflector commands and gun voltage on the live components. On a method switch, `editable_steering.py` stores inactive commands under the corresponding method profile. Commands entered before the first method selection belong to that method.
- Validate installed field inputs before starting a fresh Normal trace. Never show archived rays, detector counts or probe summaries as current results. Only explicit reference selections may open a historical design. Rebuild from `configs/physics/fem_rebuild_inputs.json` unless the user chooses another profile.
- Present every ray diagram from the emitting tip through the gun, specimen plane and projection lenses to the final screen. Use the same electron IDs across segments. Show any magnified sections alongside the full diagram. For a different selected receiver, label its actual plane. If part of a path is missing, regenerate it before presenting the diagram.
- Smoke tests cover `test_ideal_coil_defaults`, `test_steering_isolation`, `test_simulation_method_guards`, `test_fem_default` and `test_normal_default`. Run full discovery for changes to mode transitions or serialized state.

### Independent column controls

Within each method, the illumination, specimen holder, projection optics, physical apertures, scan coils and readout have separate state. Keep this contract in the GUI, backend, presets, archives and tests.

- In both Microprobe and Nanoprobe, a condenser edit or a change of illumination must retain the active projection relay, lens currents, magnification, camera length, aperture and receiver. Trace the new incident population at those currents. Do not apply pending projector edits or recalibrate to recover lost transmission. Keep the main objective fixed in both directions.
- A projection switch changes the downstream projection settings and their conjugate target. Preserve the gun, illumination, probe corrector, main objective, incident population, specimen realization and pose, aperture insertion, scan commands and readout. Imaging relays the objective image and diffraction relays the objective back focal plane.
- The Sample tab owns the live specimen. No camera, detector, scan or projection action may replace it, change its seed, insert it or retract it. A diagnostic with a reference specimen must be explicit and isolated.
- Choosing a readout observes that installed surface with the existing fields, including any defocus and physical acceptance. Focusing at a different plane is a separate lens command. A scan uses the current beam, specimen, projection and receiver.
- Recompute dependent signals and invalidate stale ones. Preserve unrelated controls and report an unsupported combination in place. Check both directions of a switch with a non-default sample, scan, aperture and receiver. Compare physical input identities in addition to visible controls.

## Probe evaluation criteria

Probe-mode evaluation criteria are not defined yet and will be redefined later. Do not assume a metric definition (alpha95, D95 or others) or a target value; ask the user when one is needed.

## Saved data is reference only

The project has been iterated heavily. Saved parameters and results are for reference only:

- operating-mode presets and targets in `configs/operating_modes/catalog.toml`
- saved results and working points under `configs/operating_modes/*/` (for example `nanoprobe_total_field/`, `hpc_pupil/`)

Do not base conclusions, calibrations or acceptance checks on them; use fresh calculations. `tmp/` is a stale scratch area and is gitignored.

## Reference

Analysis of the Cs-corrected probe mismatch (findings, next steps, open questions): https://claude.ai/artifact/7fzvkjzkxwgr5dxoZwj7BQ
