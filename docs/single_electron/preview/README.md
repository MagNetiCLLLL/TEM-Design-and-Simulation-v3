# Single-electron preview measurements

These Windows Qt measurements cover six vacuum diffraction configurations. The links open the main window at the interpolated launch. [Individual timings, mesh identities and coordinate errors](measurements.json) accompany the [operating instructions](../README.md).

## Response

Replay and interpolation times are medians in milliseconds from pressing **Emit one electron** through the first completed plot paint. The maximum covers both types. The optional **Preview on edit** timer adds 45 ms after a committed edit. First and held-out times are single measurements in seconds. The first starts a worker for X = 0.110 nm after the instrument is ready. The held-out launch at 0.115 nm has no matching trajectory or reused particle path. The last column measures forcing an exact repeat with compatible segments.

| GUI and illumination | Replay ms | Interpolate ms | Max ms | First s | Held-out s | Segment repeat s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Thin Lens Nanoprobe](thin-nano_probe.png) | 53.53 | 54.42 | 92.06 | 26.71 | 10.95 | 4.008 |
| [Thin Lens Microprobe](thin-micro_probe.png) | 57.81 | 59.27 | 88.81 | 38.05 | 10.00 | 4.215 |
| [Ideal Coil Nanoprobe](coil-nano_probe.png) | 72.42 | 76.13 | 113.46 | 324.66 | 322.34 | 6.121 |
| [Ideal Coil Microprobe](coil-micro_probe.png) | 70.72 | 74.15 | 98.92 | 324.41 | 321.13 | 6.133 |
| [Hard-Edge FEM Nanoprobe](hard_edge_lens_fem-nano_probe.png) | 43.91 | 53.61 | 53.71 | 16.50 | 4.93 | 0.762 |
| [Hard-Edge FEM Microprobe](hard_edge_lens_fem-micro_probe.png) | 49.46 | 58.15 | 65.47 | 18.31 | 5.34 | 0.826 |

The 200 ms target was met for the measured warm previews. A new exact launch can still take minutes. These measurements do not establish a worst-case response under CPU saturation.

* Thin Lens and Ideal Coil each sampled 100,000 electrons from the GUI instrument's source. The four editor runs transported the specified single electrons through the column. They did not propagate all 100,000 source samples through each editor column. The editor defaults are 1,024 preview and 3,000 high-accuracy rays. The GUI preflight for 100,000 high-accuracy rays at 0.05 mm estimates 22.61 GiB for Thin Lens and 30.17 GiB for Ideal Coil. The latter exceeds the [24 GiB limit](../../../src/temsim/gui/calculation_controller.py). The editor selections retained the same drives across illumination labels for this setup. The matching errors reflect those shared numerical values. The runs test routing, without establishing distinct Microprobe calibrations.
* Hard-Edge FEM calibrated the column and projector with the 100,000-launch population, reusing 87,662 verified gun exits. Nanoprobe delivered 76,584 electrons to the specimen plane and Microprobe delivered 87,500. Single-electron controls still trace from the tip. All six runs matched the prior column, projector and EELS mesh identities.
* The editor timing runs used eight replay and eight interpolation clicks per configuration after the drawing and identity checks were optimized. A new Qt session verified each original exact trajectory's full request digest before loading the three controls. First, held-out and segment times come from the original exact runs. The FEM sessions performed four pairs of clicks each directly after tracing. Windows rendered the native widgets without taking focus.
* For Ideal Coil, four panels ran the three controls and the held-out launch in parallel. The held-out time ends at worker result delivery to its panel, excluding the main plot paint. The other methods ran sequentially through the plot paint. The main worker PID stayed unchanged in each session. Repeating an exact launch reused checkpoints and gave zero measured coordinate difference in all six cases. The repeat used 0.110 nm for Ideal Coil and 0.115 nm for the other two methods.

## Editing the launch directly

A separate run switched on **Preview on edit**. Timings begin at the Tip X value change and include the timer, cache decision and first completed plot paint. Each panel alternated four exact replays with four interpolated X values. The editor tests overlapped the additional FEM calibrations. The FEM panels used fresh column and projector calibrations with the same verified gun exits.

| Selection | Median replay ms | Median interpolation ms | Slowest edit ms |
| --- | ---: | ---: | ---: |
| Thin Lens Nanoprobe | 110.57 | 107.63 | 171.39 |
| Thin Lens Microprobe | 123.54 | 120.44 | 147.89 |
| Ideal Coil Nanoprobe | 127.42 | 134.64 | 172.53 |
| Ideal Coil Microprobe | 133.37 | 145.00 | 183.24 |
| Hard-Edge FEM Nanoprobe | 109.05 | 115.95 | 120.78 |
| Hard-Edge FEM Microprobe | 106.54 | 131.75 | 135.30 |

### Exact fallback in the Thin Lens Nanoprobe GUI

Starting with the same three controls, X = 0.140 nm fell outside the interval. The first request started a worker and took 21.82 s. In a private test session we then displaced the 100 µm C2 aperture by +48.17 µm in X and traced the three controls again. They all reached BF, with 1.001 to 1.004 µm of clearance. Although X = 0.115 nm was bracketed, the GUI launched an exact solve and reached BF in 5.18 s. Increasing the offset to +49.30 µm and repeating X = 0.115 nm stopped the electron at C2 in 1.92 s. No instrument defaults were changed.

## Independent interpolation check

Tip X was 0.110, 0.120 and 0.130 nm for the three controls. Replay used 0.120 nm. The preview at 0.115 nm used only the controls, with Y = 0, kinetic energy 0.300 eV, polar angle 0.010° and azimuth 0°. The withheld exact ray never entered the preview history before comparison. Errors are transverse distances between full trajectories evaluated on their combined axial coordinates. Each pair reached the same receiver with the same endpoint classification.

| Method | Illumination | Specimen nm | Receiver | Receiver nm | Maximum along path nm |
| --- | --- | ---: | --- | ---: | ---: |
| Thin Lens | Nanoprobe | 0.0000439 | BF | 6.991 | 6.994 |
| Thin Lens | Microprobe | 0.0000439 | BF | 6.991 | 6.994 |
| Ideal Coil | Nanoprobe | 0.02005 | BF | 0.3291 | 0.5830 |
| Ideal Coil | Microprobe | 0.02005 | BF | 0.3291 | 0.5830 |
| Hard-Edge FEM | Nanoprobe | 0.01384 | Fluorescent screen | 607.001 | 607.001 |
| Hard-Edge FEM | Microprobe | 0.12272 | Fluorescent screen | 51.674 | 51.674 |

The middle control's validation residual cannot guarantee the error of a new launch. The independent Nanoprobe FEM screen error exceeded 500 nm. Each configuration has only one withheld X value. Use **Trace exact** for quantitative coordinates and detector decisions. A preview contributes no count.

## Dynamic coil field

At 180 field queries, the two warm comparisons took 2.447 and 2.319 ms per query with direct winding evaluation, and 0.559 and 0.482 ms with the local expansion cache. That gives a factor of 4.4 to 4.8 for field sampling alone. The first pass including initialization took 20.60 ms per cached query versus 2.63 ms direct. Maximum absolute differences on these queries were 8.47 × 10⁻²² T and 3.07 × 10⁻²¹ V/m. These are local checks. The full trace still integrates the gun and column, evaluates fields at intermediate stages and processes geometry contacts.

## Reproduce

Use the project environment on Windows and a fresh output directory per run. The following command runs one configuration. Choose `thin`, `coil` or `hard_edge_lens_fem` and `nano_probe` or `micro_probe`. Add `--serial-coil` to run all four coil launches sequentially. The command performs four pairs of warm clicks in the same session, saves the complete GUI and checks exact segment reuse. FEM may need additional time for the initial population if no verified gun exits are available.

```powershell
$env:PYTHONPATH = "src;."
& .venv/Scripts/python.exe tools/nanoprobe_total_field/check_single_electron_gui.py --benchmark --method thin --probe nano_probe --output tmp/preview-thin-nano
```
