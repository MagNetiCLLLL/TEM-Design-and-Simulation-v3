# TEM Design & Simulation v3

A PySide6 workbench for TEM and STEM instrument design, electron optics and specimen simulations. Start with [the documentation index](docs/README.md) for the FEM model and Nanoprobe studies.

For the **300 kV Si [110] design**, see the [optical plan, controls and reproduction commands](docs/nanoprobe/hybrid_probe.md). Choose Hard-Edge Lens FEM, select Nanoprobe Normal and open **Diffraction probe…** in the ray diagram to inspect the separate energy-filtered C2 phase-plate trial. The installed ray trace retains its original excitation.

Open **Help → Instrument mechanics** for the [full mechanical register](docs/mechanical/instrument/README.md), covering variants, shared components, dimensions, assigned materials, assembly checks and two fit studies. Open **Help → C1/C2 mechanical study** for the separate [condenser comparison](docs/references/cad-round-lenses.md).

## Run from a Windows checkout

Use Python 3.11–3.13. Run `python setup.py` to create or repair the environment, then launch [Start.cmd](Start.cmd). The optional STEP geometry worker has a separate interpreter installed by `python setup.py --cad-only`.

To run the tests from PowerShell, start at the repository root.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '4'
$env:QT_QPA_PLATFORM = 'offscreen'
& .\.venv\Scripts\python.exe -m unittest discover -s tests
```

The offscreen setting is for headless testing. Remove it with `Remove-Item Env:QT_QPA_PLATFORM` before starting an interactive session in the same shell.

## Where to make a change

| Task | Code | Scope |
| --- | --- | --- |
| Change a mechanical model | [cad](src/temsim/cad/) | Material shapes, winding geometry, meshes and optional [STEP workers](src/temsim/cad/backend/) |
| Assemble components | [assembly](src/temsim/assembly/) and [column](src/temsim/column/) | Part documents, sections, 3D surfaces, mechanical errors and optical layout |
| Edit an optical element | [optics](src/temsim/optics/) | Lens, deflector, aperture, corrector and electron gun models |
| Change a physical solver | [physics](src/temsim/physics/) | Fields, propagation, transport and numerical checks |
| Work with Hard-Edge Lens FEM | [fem](src/temsim/fem/) | Profile validation, excitation trials, single electrons, lens scans and display paths |
| Inspect a virtual electron | [diagnostic_electron](src/temsim/diagnostic_electron/) | Captured scenes, isolated worker, trajectories and session history |
| Define a sweep | [experiments](src/temsim/experiments/) | Design recipes, geometry changes, execution and records |
| Save or inspect a working point | [working_point](src/temsim/working_point/) | Archive format, export and evidence checks |
| Change image or spectrum formation | [specimen](src/temsim/specimen/) and [detector](src/temsim/detector/) | Sample interactions, camera and spectroscopy models |
| Change the application | [gui](src/temsim/gui/) and [app.py](src/temsim/app.py) | Qt workbench, dialogs, result views and startup |

The three optical methods share physical geometry. Thin-lens settings, ideal-coil inputs and FEM excitations stay independent. [Optics tests](tests/optics/) check the method boundaries. [FEM tests](tests/fem/) cover field and trace behaviour. [Package tests](tests/test_package_layout.py) check process paths, cache identities and compatibility imports.

## Inputs and outputs

| Location | Contents |
| --- | --- |
| [configs/instruments](configs/instruments/) | Instrument and component definitions |
| [configs/operating_modes](configs/operating_modes/) | Mode-specific references, presets and saved cases |
| [configs/operating_modes/hard_edge_fem](configs/operating_modes/hard_edge_fem/) | Active Normal profile, separate relay trial and matched C1 control. The two cases share verified assets |
| [configs/physics](configs/physics/) | Numerical and physical settings |
| [tools/nanoprobe_total_field](tools/nanoprobe_total_field/) | Standalone meshing, solving, replay, sampling and verification commands |
| [docs/nanoprobe](docs/nanoprobe/) | Study notes and their [numerical records](docs/nanoprobe/data/) |
| `tmp/` | Local scratch calculations. Give each new run its own destination |

[paths.py](src/temsim/paths.py) resolves instrument data from the checkout, an installation, or `TEMSIM_V3_ROOT`. Worker paths and implementation hashes follow the imported Python package. A configuration override therefore does not relocate the executable code.

## Import changes

New code uses the packages in the table above. Existing FEM imports and command entry points such as `python -m temsim.joint_fem`, `python -m temsim.single_electron`, `python -m temsim.fem_lens_scan`, `python -m temsim.cad_catalog` and `python -m temsim.assembly_error_study` remain available. For local scripts importing internal modules directly, use the following examples.

| Earlier import | Current import |
| --- | --- |
| `temsim.cad_geometry` | `temsim.cad.geometry` |
| `temsim.assembly_structure` | `temsim.assembly.structure` |
| `temsim.part_model_3d` | `temsim.assembly.part_model_3d` |
| `temsim.joint_fem` | `temsim.fem.profiles` |
| `temsim.fem_relay` | `temsim.fem.relay` |
| `temsim.diagnostic_particle_scene` | `temsim.diagnostic_electron.particle_scene` |
| `temsim.magnetic_test_particle` | `temsim.diagnostic_electron.model` |
| `temsim.design_experiments` | `temsim.experiments.recipes` |
| `temsim.working_point_archive` | `temsim.working_point.archive` |
