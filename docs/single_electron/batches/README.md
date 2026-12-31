# Exact editor launches and high-accuracy batches

## Using the two controls

In **Ray Diagram → Single electron**, choose **Trace exact** after changing the tip coordinates, kinetic energy or local angles. The serial worker can retain verified fields, immutable propagation plans and compiled code. Changing any launch coordinate invalidates the particle state. A field, object or boundary edit also invalidates affected preparation. The worker validates the instrument snapshot, external inputs and implementation before reuse.

In **Column Rays**, choose **Thin Lens** or **Ideal Coil**, set **High-accuracy rays** to 100000 and **Step** to 0.05 mm, then click **Trace in batches**. This separate, modeless window runs a vacuum census with the straight column and the Cold FEG. Use the ordinary calculation for inserted specimens, residual gas, monochromators or energy filters. The existing 24 GiB check still applies to ordinary dense calculations. Switching methods or editing the instrument invalidates the batch display.

The batch worker samples the complete emission once. It partitions the original IDs and weights into 195 groups of 512 and a final group of 160. Up to five CPU workers integrate the gun with the existing adaptive tolerances. Each group has its own accepted-step clock. The column retains particle times, kinetic energies and the full-population checkpoint mesh. Ideal Coil combines up to 24 groups when both propagation stages fit the 2 GiB per-stage history budget. The memory budget for these arrays excludes the GUI, solver tables and working copies. A 0.05 mm maximum integration step still applies even when an intermediate display node is omitted. Thin Lens uses its analytical drift and lens events.

Each source has a weighted terminal outcome and a specimen phase-space row when it reaches that plane. A ray that passes the last receiver through an opening is an exit, with no detector count. A compact set of continuous paths is plotted from the emitter to each actual stop. The display subset has no effect on the census. In the unified field solver, the material contact is located on the integration chord. The plotted transverse coordinates of an interior material stop can be interpolated between saved nodes. A particle absorbed in the gun has a stop identity and axial coordinate, with no full transverse terminal record. The GUI keeps the private working directory only while the window is open.

## Exact-launch measurements

Windows Qt, Xeon w3-2425, RTX A4000 16 GiB, Python 3.12.10. Measurements use real main-window controls in non-visible native windows. Unrelated automatic previews were suppressed. Times span the exact-button request through the first completed plot paint. These runs used no interpolated launch or previous particle segment. The baseline was [81c878c](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/81c878c79f073edf1dc3cc919bcb5e69a312a8a6). Timings include variable CPU contention during other trace jobs.

| Vacuum diffraction, Nanoprobe | Old | New | Maximum XY difference | Specimen XY difference | BF XY difference |
|---|---:|---:|---:|---:|---:|
| Ideal Coil, initial process, X = 0.117 nm | 240.065 s | 94.957 s | 0.3463 nm | 0.01812 nm | 0.3297 nm |
| Ideal Coil, next launch, X = 0.119 nm | 214.419 s | 2.869 s | 0.4274 nm | 0.01520 nm | 0.3607 nm |
| Thin Lens, initial process, X = 0.117 nm | 35.669 s | 20.486 s | 0 | 0 | 0 |
| Thin Lens, next launch, X = 0.119 nm | 7.420 s | 2.020 s | 0 | 0 | 0 |

The paired launches used Y = 0, 0.3 eV, 0.01° polar angle and 0° azimuth. The recorded adaptive gun meshes differ slightly. We compare transverse Euclidean distances on the union of the two axial grids by linear interpolation of the saved paths. Both Ideal Coil maxima occur inside the gun, at 402.84 and 427.29 mm. BF is at 2874.15 mm. The largest final kinetic-energy difference is 1.40 × 10⁻⁸ eV. This is a numerical comparison to the previous implementation. It does not measure absolute instrument accuracy.

* [Ideal Coil Nanoprobe](single-nanoprobe.png) completed six further fresh X positions in 2.33–2.87 s. The matched second launch was 74.7 times faster. The first process included field preparation and fresh compilation.
* [Ideal Coil Microprobe](single-microprobe.png) took 63.21 s for the first request in another process with the prior compiler cache available. Five simultaneous changes of X, Y, energy, polar angle and azimuth took 2.40–2.59 s per launch. All reached BF. The five-second target holds for these resident-worker measurements. Startup remains above the target.

A separate comparison fixed the full 450 mm gun-exit state of source ID 74, including its clock and kinetic energy. The baseline took 201.063 s from gun exit to BF. The new CPU code took 101.933 s cold and 3.540 s warm. At the same 48,502 saved Z coordinates, maximum transverse change was 2.55 × 10⁻¹¹ nm and the specimen change was 6.88 × 10⁻¹⁴ nm. The sample time and kinetic energy agreed bitwise. A CUDA group of 128 actual exits gave bitwise-identical coordinates and specimen phase space for that electron relative to the new CPU path. This check isolates the column from changes in adaptive gun stepping.

The specialized solver evaluates annular and transverse winding expansions at the actual RK4 stages in float64. It retains time-dependent currents, induction work, finite material checks and one-sided endpoint samples. Out-of-domain cases fall back to the general solver. Repeated checkpoint dependency calculations share the fixed winding identities while checking each swept box independently. No column, projector or EELS FEM mesh or partition setting changed.

## Population verification

Vacuum, editor defaults, diffraction, 15 µA, 100,000 distinct source IDs per row. Both methods used the same 100 µm C2 diameter. Each instrument controller was switched in the native GUI. We checked the restored context, original weights, complete event census and plotted endpoints. Simulated macroparticle counts and weighted currents are reported separately.

| Full GUI diagram | Specimen | BF | DF | HAADF | C2 stopped | Uncollected exits | Gun + column time |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Thin Lens Nanoprobe](thin-nanoprobe.png) | 98,628 | 56,137 | 23,847 | 0 | 1,372 | 18,644 | 636.70 + 69.63 s |
| [Thin Lens Microprobe](thin-microprobe.png) | 98,628 | 56,137 | 23,847 | 0 | 1,372 | 18,644 | 636.70 + 69.12 s |
| [Ideal Coil Nanoprobe](coil-nanoprobe.png) | 100,000 | 100,000 | 0 | 0 | 0 | 0 | 1168.76 + 407.68 s |
| [Ideal Coil Microprobe](coil-microprobe.png) | 100,000 | 100,000 | 0 | 0 | 0 | 0 | 1063.43 + 358.14 s |

Thin Lens delivered 14.7942 µA at the specimen, 8.42055 µA at BF and 3.57705 µA at DF. Ideal Coil delivered 15 µA to BF. The Microprobe and Nanoprobe selections in this editor setup retain the same numerical drives. For both methods, the only difference in the captured instrument graph was the illumination label (STEM vs TEM). Within each method the 100,000 IDs, weights, specimen rows, terminal coordinates and event labels matched across the two modes. The test establishes delivery for these settings. The many waists in the coil diagram and the high BF fraction do not demonstrate calibrated TEM or STEM probes.

The thin pair reused one verified gun exit population across two independent column calculations. The two coil runs each executed the complete source separately. All 196 coil gun file checksums were identical. The Nanoprobe tests and the thin pair used GUI-captured settings and stage-wise execution, then verified each request again in the native batch window. The coil Nanoprobe job loaded the accelerated column kernel separately from its frozen gun solver. The Microprobe coil run used the ordinary **Trace in batches** button from launch through display. The three staged runs took 72.29, 71.73 and 411.49 s from submitting the prepared gun population to the completed GUI capture, respectively. The independent Microprobe coil run took 1425.07 s from the button press through capture. The reported stage times include competing jobs, rebuilding field tables and initial compilation where applicable. The previous dense Ideal Coil request failed its 30.17 GiB preflight, so there is no comparable 100,000-electron dense time.

A repeat thin column calculation plus GUI peaked at 1.15 GiB sampled host RSS. The coil Nanoprobe column plus GUI peaked at 12.67 GiB. The complete Microprobe coil process tree, including the GUI and gun phase, peaked at 12.67 GiB. These are sampled sums over processes in one task. They exclude GPU memory and may count shared system pages more than once. The old application-wide limit was left in place. The GUI draws 99 representative paths for Thin Lens and 96 for Ideal Coil.

### Sensitivity to group size

We reran the first 1,024 source IDs as one group instead of two groups of 512. The two independent runs used identical source IDs, weights, field grids and solver tolerances. A common adaptive clock in each gun group explains why changing the members can change accepted time steps. For comparison across instruments, keep 512 fixed.

| 512 vs 1024 | Maximum gun exit difference | Maximum specimen difference for shared arrivals | Changed terminal labels |
|---|---:|---:|---:|
| Thin Lens | 1.548 nm | 0.000489 nm | 2 of 1024 |
| Ideal Coil | 0.1021 nm | 0.06669 nm | 0 of 1024 |

Thin Lens rows 352 and 353 had C2 radii of 50,003.447 nm with 512 and 49,999.986 nm with 1024 at Z = 765 mm. That crosses the 50,000 nm radius threshold. The fixed-width result records two C2 stops. The wider calculation records two DF hits. These are boundary-sensitive classifications. Among matching terminal labels the maximum displacement was 172.11 nm in Thin Lens and 2.412 nm in Ideal Coil. This test is separate from the old-versus-new single-particle comparison.

## Reproduction

Run in a Windows checkout with the project environment and its normal import paths. For GPU acceleration, install the project's GPU extra with compatible CUDA runtime and NVRTC libraries. The GUI tries CUDA for eligible large Auto-mode groups. The CPU path remains available. Set `TEMSIM_COIL_BATCH_CUDA=0` to disable the optional kernel. This machine used a private CuPy 13.6 and NVRTC 12.6 environment. Validation ran with `required` for the eligible copper groups.

```powershell
$env:PYTHONPATH = "src;.;tools/nanoprobe_total_field"
$tool = "tools/nanoprobe_total_field/check_editor_batch_gui.py"
python $tool --method coil --probe nano_probe --output tmp/coil-single --exact .117 .119 .121 .123 .125 .127 .129
python $tool --method coil --probe micro_probe --output tmp/coil-varied --exact "0.150,0.11,0.345,0.028,17" "0.271,0.35,0.37,0.024,31" "0.366,-0.40,0.435,0.045,66" "0.601,0.45,0.545,0.12,110" "0.843,-0.31,0.251,0.242,176" "1.083,0.22,0.282,0.381,287"
$env:TEMSIM_COIL_BATCH_CUDA = "required"
foreach ($method in "thin","coil") {
    foreach ($probe in "nano_probe","micro_probe") {
        python $tool --method $method --probe $probe --output "tmp/check-$method-$probe"
    }
}
$evidence = "docs/single_electron/batches"
python tools/nanoprobe_total_field/compare_editor_exact.py "$evidence/before-1.npz" "$evidence/after-1.npz"
```

Use new output directories for repeated tests. [Recorded measurements](measurements.json) include the inputs, wall times, output digests and mesh checks. The four small trajectory archives are inspection data only. Indices 0 and 1 correspond to the two matched Ideal Coil launches. None of these files are used at startup or as solver inputs.
