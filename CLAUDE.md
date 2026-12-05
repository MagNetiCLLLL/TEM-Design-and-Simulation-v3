# CLAUDE.md

## Language rules

- Chat with the user in **Chinese**, even when the user writes in English.
- Write everything that goes into files in **English**: code, code comments, docstrings, commit messages, Markdown, configs and Claude Docs.

## Project

`temsim` (package `tem-design-simulation` 3.0.0, GPL-3.0, Python 3.11–3.13) is a PySide6 desktop TEM/STEM design and simulation workbench. It is driven by TOML module definitions in `configs/` and precomputed field data, with an optional CUDA extra.

| Path | Role |
| --- | --- |
| `src/temsim/physics/` | Numerical core: wave propagation, potentials, axisymmetric field solvers, particle and ray integration, CUDA kernels |
| `src/temsim/gui/` | Qt workbench: main window, assembly, ray diagram, alignment, probe correction panels |
| `src/temsim/optics/` | One module per column element: lenses, deflectors, stigmators, apertures, correctors, energy filter, gun |
| `src/temsim/column/` | Module stacking and optics layout (`layout.py: _base_specs`) |
| `src/temsim/specimen/`, `detector/` | Specimen models and transport; cameras, STEM detectors, EDS, EELS |
| `src/temsim/` (root modules) | CAD and part models, module manifest, simulation pipeline, calculation cache, design explorer, CLIs |
| `configs/` | Instrument catalog and modules, materials, specimens, operating modes, saved field data |
| `tools/nanoprobe_total_field/` | FEM meshing, solving, replay and checking scripts |
| `tests/` | Unit tests (currently only `test_lens_scan_analysis.py`) |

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
| FEM (material fields) | Separate executor: `tools/nanoprobe_total_field/replay.py`, `physics/joint_fem_column.py` | Saved working point (`working-point.json`, `excitation.json`, `.sol`) |

Thin-lens working points live in `configs/operating_modes/catalog.toml` under `thin_lens_working_points` and are applied by `thin_working_points.py` (on first thin entry and when a preset is applied in thin mode). In thin mode the objective acts as its pre-field, one plane above the specimen (`specimen_offset_mm`), and the probe-corrector hexapoles are zero because thin-lens Cs is zero.

The legacy Gaussian-field modes (`custom`, `ideal`, `unified` with Gaussian round lenses) are not one of the three methods in use.

### Methods must not interfere or be mixed

The three methods must stay fully isolated. One method must never read, initialise from, or write to another method's excitations, presets, overrides, working points or results. Do not combine methods within one calculation or comparison step.

- When changing any of these code paths, confirm the isolation still holds and say how it was checked.
- Known couplings to check and remove (from the analysis, not yet verified by a run):
  - `_initialize_coil_currents` copies FEM working-point currents into the ideal-coil store.
  - Thin-lens planes are converted from `percent` / `strength_m3` on first entry (`initialize_thin_stations`).
  - `simulation_mode_overrides` are keyed by simulation mode, so the `unified` override also loads in ideal-coil mode.
  - `direct_alignment_panel` loads the operating-mode catalog without the active simulation mode.

## Probe evaluation criteria

Probe-mode evaluation criteria are not defined yet and will be redefined later. Do not assume a metric definition (alpha95, D95 or others) or a target value; ask the user when one is needed.

## Saved data is reference only

The project has been iterated heavily. Saved parameters and results are for reference only:

- operating-mode presets and targets in `configs/operating_modes/catalog.toml`
- saved results and working points under `configs/operating_modes/*/` (for example `nanoprobe_total_field/`, `hpc_pupil/`)

Do not base conclusions, calibrations or acceptance checks on them; use fresh calculations. `tmp/` is a stale scratch area and is gitignored.

## Reference

Analysis of the Cs-corrected probe mismatch (findings, next steps, open questions): https://claude.ai/artifact/7fzvkjzkxwgr5dxoZwj7BQ
