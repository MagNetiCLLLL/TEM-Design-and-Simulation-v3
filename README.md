# TEM Design & Simulation v3

A PySide6 workbench for TEM and STEM instrument design, electron optics and specimen simulations. Start with [the documentation index](docs/README.md) for the FEM model and Nanoprobe studies.

**Hard-Edge Lens FEM starts a fresh 100,000-electron Nanoprobe Normal trace with the B dual-gap cartridge.** The GUI and backend share [the two condenser drives and the B relay](configs/physics/dual_gap.json), [aperture settings](configs/physics/fem_normal.json), source sampling and absolute tip currents. [Normal B verification](docs/nanoprobe/dual_core.md) covers the full tip-to-screen ray diagram, the 128-group wave calculation and the separate Si [110] detector scan. [Gun exit measurements](docs/nanoprobe/normal_gun.md) include current-weighted distributions and individual electron states. Both projection and HAADF use the latest specimen arrivals.

In **Hard-Edge Lens FEM → EELS · Column…**, choose **Vacuum · no specimen** to [test the full beam path](docs/eels/vacuum/README.md) or **Si [110]** to include specimen scattering. The [200,000-electron gun-to-detector study](docs/eels/fixed/README.md) includes Si spectra, a separate 0.75 eV doublet test and fixed-current 3D FEM comparisons. Axial refinement is stable. Independent transverse meshes still disagree. The [100,000-electron study](docs/eels/joint/README.md) documents the earlier solver.

Choose **Vacuum · mono at object plane** in the column dialog for the [paired monoenergetic calibration](docs/eels/mono/README.md). Open **EELS · FEM…** for [post-column energy selection](docs/eels/README.md), an independent spectrometer calibration and unlabelled entrance-beam measurement. Inspect the 3D magnet and slit assemblies in Physical Layout.

Select **tecnai** or add `--tecnai` to replay the original single-gap assembly. See the [two sections, native fields and independent drive checks](docs/nanoprobe/dual_gap.md) and the [previous single-gap measurements](docs/nanoprobe/normal_halo.md). Follow the [CPU setup](docs/hard_edge_lens_fem.md#reproduce-the-default-normal-beam) and run [verify-normal.ps1](tools/verify-normal.ps1) for a clean trace and detector recount.

Use [coordinated C1/C2 control](docs/nanoprobe/installed_c12.md) to adjust the original shared-gap assembly. In **Hard-Edge Lens FEM → Apply mode…**, choose **Installed · coordinated C1/C2**. The beam report shows the fitted currents and weighted waist positions.

[Large Angle aberration correction](docs/nanoprobe/large_angle_correction.md) is enabled in the coordinated Large Angle mode. Select **Installed · fixed currents · 200 µm C1** to repeat the independent five-waist check at the calibrated excitation.

Select **Installed · higher-order correction · 200 µm C1** for the [higher-order fit and 65,536-launch comparison](docs/nanoprobe/large_angle_higher_order.md).

For the [Large Angle wave probe and chromatic checks](docs/nanoprobe/large_angle_threefold.md), select **Installed · threefold and chromatic correction · 200 µm C1**. The 4 µm C2 insert and new currents give a simulated wave D50 of 0.251 nm at 34.85 mrad with five column crossovers.

Choose **Installed · Cc and sidelobe correction · 200 µm C1** for the [lower-Cc Large Angle fit](docs/nanoprobe/large_angle_cc.md). With a 2.85 µm C2 insert it gives a simulated wave D50 of 0.193 nm and D95 of 0.604 nm at 35.10 mrad, with five crossovers and 251 pA at the specimen.

Choose **Installed · Current-preserving Cc correction · 200 µm C1** for the [fixed-aperture Large Angle refinement](docs/nanoprobe/large_angle_flux.md). This keeps both condenser drives and the 2.85 µm C2 insert fixed. The 262,144-launch comparison tracks every transmitted electron and its absolute weight.

Choose **Experimental · Objective field design · 200 µm C1** for the [objective-gap field study](docs/nanoprobe/large_angle_objective.md). It adds a target field in the bore to the linear FEM response and compares 524,288 launches using up to 64 energy channels. The target requires an independent magnetic circuit design.

Choose **Experimental · Objective coil FEM · 200 µm C1** for the [objective winding study](docs/nanoprobe/large_angle_coil.md). It solves the installed objective iron and series windings with seven auxiliary rings. On 1,048,576 launches the 128-channel wave gives D50 of 51.62 pm and D95 of 378.23 pm at 35.45 mrad and 249.20 pA. The design requires very high excitation and assumes linear magnetism. The GUI preview uses seven channels.

Choose **Experimental · Higher-order geometry · 200 µm C1** for the [fixed-current geometric correction](docs/nanoprobe/large_angle_geometric.md). On 1,835,008 matched launches the 128-channel wave gives D50 of 48.77 pm and D95 of 351.40 pm at 35.30 mrad, with five column crossovers. Both designs transmit 248.99 pA through a 2.85 µm C2 aperture. This simulation assumes linear magnetism and requires very high excitation.

Choose **Experimental · C83, C90 and outer current · 200 µm C1** for the [paired outer-current study](docs/nanoprobe/large_angle_outer.md). With 2,097,152 launches, the revised probe gives D50 of 48.50 pm and D95 of 348.25 pm at 35.81 mrad. Both settings deliver 249.05 pA through the same 2.85 µm C2 aperture and retain five column crossovers. The revised setting reduces integrated outer current but raises the strongest peak beyond 0.50 nm. It assumes linear magnetism at very high excitation.

For parallel TEM choose **Ray Diagram → Column Rays → Hard-Edge Lens FEM → B · Dual-gap · Microprobe · Parallel TEM**. Use **Si [110] TEM…** for camera exposures at 10,000× or diffraction at 50 mm. The dialog can trace a new B Microprobe if the current illumination is Nanoprobe. **Open results** retrieves 2,048 × 2,048 integer frames. The [convergent probe study](docs/nanoprobe/project_b8.md) uses a separate diagnostic exposure and 128 energy groups.

In **Projector**, use **Installed · linear, no saturation** and select **Lens fields…** after calibration to inspect each original pole section, winding and field width. See the [installed field profiles and Si [110] counts](docs/nanoprobe/installed_projector.md). The [compact geometry trial](docs/nanoprobe/projector_shape.md) repeats a common pole design at all four positions. [Nonlinear B–H options](docs/nanoprobe/projector_bh.md) remain available separately.

For either B beam, select **Projector → Imaging · camera** with the installed linear model. The adjacent selector switches between ten rotation-locked magnifications from 100× to 100,000×. In [parallel TEM Microprobe](docs/nanoprobe/tem_switch.md), **Diffraction · camera** offers eleven camera lengths from 50 to 5,000 mm on the same projector and fixed Ø28 mm DPA. **Auto match** finds the opposite preset with the smallest change in signed coil currents. Switch straight back to restore the original setting. Select a different preset to start a new match.

Each preset continues the same specimen arrivals and places the first real image at the fixed SA station. Choose **SA aperture** to insert a foil or retract it. The [TEM outlet study](docs/nanoprobe/tem_exit.md) describes the proposed wider tube. [Nanoprobe Normal](docs/nanoprobe/sa_multipoles.md) retains its own drives and outlet. The field survey uses the measured specimen α95 for Microprobe and a 30 mrad stress test for Nanoprobe Normal.

In **Ray Diagram → Column Rays**, select a calculation method and illumination mode. Use **Apply mode…** and **Beam & crossovers…** to compare the measured beam. Open [**Single electron**](docs/single_electron/README.md) to trace a manual launch in that column with its current specimen and receivers. Hard-Edge Lens FEM also offers **Si [110] HAADF…** for a two-dimensional detector scan and a separate symmetric launch check. See the [three-mode validation, limits and reproduction commands](docs/nanoprobe/illumination_validation.md).

Thin lens and ideal coil each have their own initial settings under `editor_defaults` in [catalog.toml](configs/operating_modes/catalog.toml). Switching methods in the same assembly restores that method's live optical controls. FEM uses its own illumination and projector settings. The **Mechanical** and **Assembly** views remain available across methods.

All three methods share the **Ray Diagram** navigation and **Position X-Y** panel. **Tip**, **Specimen** and **Receiver** use the selected method's own coordinates. **Specimen arrivals only** filters the drawing. Measurements use the original weighted population. The full Thin Lens Normal calculation opens at the specimen. See the [illumination and local startup checks](docs/thin_normal_startup.md).

The 300 kV **Ideal Coil** column gives **4,900×** imaging with four intermediate real images and a **50 mm** near-axis diffraction camera length. Compared with the [4,800× reference](docs/single_electron/regional_c3/README.md), Nanoprobe magnetic C3 falls by 0.2812 mm up to the IL entrance and by 0.0666 mm over the full projection path. The object-space RMS error at 30 mrad falls from 1.317579 to 1.315660 µm. IL, P1 and P2 use lower peak and turn-weighted RMS currents in both projections. The linked objective uses higher peak current, image rotation changes and the imaging beam has less clearance. The [four 100,000-electron GUI runs](docs/single_electron/entrance_c3/README.md) compare transmission, beam diameters, bore clearances, fifth-order aberration and upstream fields.

For the default 300 kV Thin Lens Normal column, use **Optical operating preset → Receiver…** to select the STEM stack, camera or fluorescent screen without retuning illumination. The 100,000× image relay has four intermediate specimen images. The 50 mm diffraction relay feeds the inserted receiver. See [full GUI ray diagrams, current accounting and the Si [110] scan](docs/thin_projector/README.md).

The FEM [full ray diagram](docs/nanoprobe/fem-position-xy.png) follows the open beam from the emitting tip through the specimen, image corrector, DL, IL, P1 and P2 to the fluorescent screen. Click the diagram or drag the cursor to inspect a plane in **Position X-Y**. **Angle** preserves the zoom. Choose **Fit rays** to see the entire column again. Compare the [measured beam waists and conjugate planes](docs/nanoprobe/data/project_b8/crossovers.png). Amber markers show intermediate specimen images.

The **Projector** selector also recalibrates for camera diffraction, camera imaging or HAADF diffraction. **Si [110] HAADF…** shows integer HAADF counts and **Scattered paths** shows the corresponding transport and landing radii. See [reproduction commands, calibration and detector checks](docs/nanoprobe/projector_validation.md).

For [full-bandwidth Nanoprobe Normal](docs/nanoprobe/normal_geometry.md), choose **Hard-Edge Lens FEM → Nanoprobe Normal → Apply mode… → Load reference designs… → Experimental · Higher-order geometry · 100 µm C2**. This uses the original C1, C2 and objective geometry, the full C2 opening and four column crossovers. The separate 128-channel wave comparison uses the same transmitted rays for the relay reference and the revised excitation.

The follow-up [Normal objective focus study](docs/nanoprobe/normal_focus.md) adds **Experimental · C50 and objective focus · 100 µm C2** in the same menu. It compares the new setting with the prior correction and checks which aberrations change when the objective moves the focus 40 nm. The report includes both ±100 nm scans.

The [Normal halo refinement](docs/nanoprobe/normal_halo.md) uses the vacuum probe peak as the Si [110] scan origin. Select **Load reference designs… → Previous · Sixfold and halo · 100 µm C2** to compare with the [preceding correction](docs/nanoprobe/normal_sixfold.md). The paired wave study measures C50, sixfold displacement and intensity, and the peak and integrated current beyond 1 nm. A separate comparison isolates the last 1.35 µA adjustment of the objective.

For the **300 kV Si [110] design**, see the [optical plan, controls and reproduction commands](docs/nanoprobe/hybrid_probe.md). Choose the **Legacy reference** in Hard-Edge Lens FEM and open **Diffraction probe…** in the ray diagram to inspect the separate energy-filtered C2 phase-plate trial.

Open **Help → Instrument mechanics** for the [full mechanical register](docs/mechanical/instrument/README.md), covering variants, shared components, dimensions, assigned materials, assembly checks and two fit studies. Open **Help → C1/C2 pole pieces and STEP models** for [both condenser sections and verified STEP assemblies](docs/references/cad-round-lenses.md).

## Run from a Windows checkout

Use Python 3.11–3.13. Run `python setup.py` to create or repair the environment, then launch [Start.cmd](Start.cmd). The optional STEP geometry worker has a separate interpreter installed by `python setup.py --cad-only`.

A new environment prepares a local 1,024-electron Thin Lens preview during installation. This adds one full calculation to setup. Use `python setup.py --skip-preview` to defer it or `.venv\Scripts\python.exe -m temsim.gui.prepare_preview` to prepare the current checkout separately. No results are downloaded. **File → Startup result → Automatic** first tries the last completed particle result, then the locally prepared preview. A named startup result takes priority. Selecting **None** requests a fresh calculation on launch.

An incompatible solver, changed optical defaults, failed external input check or damaged package prevents automatic reuse. Plot styling alone does not invalidate the beam. High-accuracy controls retain their own ray count and integration step across automatic preview restores.

To run the tests from PowerShell, start at the repository root.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '4'
$env:QT_QPA_PLATFORM = 'offscreen'
& .\.venv\Scripts\python.exe -m unittest discover -s tests
```

The offscreen setting is for headless testing. Remove it with `Remove-Item Env:QT_QPA_PLATFORM` before starting an interactive session in the same shell.

## How the three methods run

The audit at `38208f4` counted **1,114 Python modules** across `src/temsim` (881), tools (116), tests (116) and the entry point (1). The isolation changes add one runtime module and three test modules.

```mermaid
flowchart TD
    UI[MainWindow] --> Editor[simulation_pipeline.calculate]
    Editor --> Run[physics.simulation.run]
    Run --> Plan[core.build_propagation_plan]
    Plan --> Thin[Thin lens]
    Plan --> Coil[Ideal coil]
    ThinInputs[Thin planes and steering] --> Thin
    CoilInputs[Coil currents and steering] --> Coil
    UI --> Page[JointFEMPage]
    Page --> Worker[illumination.py]
    CLI[replay.py] --> Worker
    FEMInputs[Normal config and validated FEM fields] --> Worker
    Worker --> Rays[New specimen arrivals]
    Rays --> Projector[Projector]
    Rays --> Scan[HAADF]
```

The methods share mechanical definitions. Each keeps its own lens drives, deflector commands and gun voltage. Ideal coils start from installed winding currents and multipole biases. The imaging calibration above applies to the specified 300 kV configuration with the camera inserted.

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
| [tools/nanoprobe_total_field](tools/nanoprobe_total_field/) | FEM runtime workers for the GUI and CLI, plus meshing, sampling and research tools |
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
