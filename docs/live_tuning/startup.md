# Fixed-grid FEM live startup and linked controls

[Live tuning](README.md) · [Timings, settings and field comparisons](startup.json) · [Prior run](latency.md)

## Measured startup

**The five-second target was missed.** The clock starts on the GUI call to
prepare the live worker. It stops when the GUI receives its last successful
range check, including 34 Nanoprobe or 22 Microprobe controls. The worker
column includes process startup, numerical imports, admission, field assembly
and verification against 64 reference trajectories. Some projector checks
overlap assembly. Checks left measures the rest, including the GUI notification.
All startup measurements are in seconds.

Both fresh runs launched 100,000 electrons at the tip with empty private
sessions and ran at the same time. Before the current changes, the earlier benchmark measured 12.932
and 11.672 seconds respectively. These wall times include competing work
and are single observations. Lead is how long before full acceptance the
checks finished. Capture is the subsequent user wait including creation
of all controls. Population acceptance is elapsed time from the start of
the GUI benchmark, separate from live preparation.

| Fresh population | Worker | Checks left | Actual total | Lead | Capture | Population accepted |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 7.106 | 5.282 | 12.387 | 44.72 | 0.199 | 483.9 |
| Microprobe | 7.202 | 4.177 | 11.378 | 28.90 | 0.195 | 466.3 |

Each additional GUI launched a fresh live process against the corresponding
100,000-electron result from this experiment. Only immutable numerical inputs
and verified gun exits were available for reuse. No live field responses,
tracer objects or validated ranges were transferred. Timings exclude loading
the result before the call to prepare. This machine had a Numba disk cache.
A first installation may spend more time compiling kernels.

The first three time columns are milestones from the same start. Launch
marks receipt of the checked launch inputs, bore marks the projection bore,
and relay marks the checked projector reference. Concurrent milestones
must not be added.

| Run | Launch | Bore | Relay | Worker | Checks left | Actual total |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe edge | 2.194 | 2.259 | 3.865 | 4.607 | 3.424 | 8.031 |
| Nanoprobe sweep A | 2.446 | 2.532 | 4.167 | 4.927 | 3.545 | 8.472 |
| Nanoprobe repeat | 2.203 | 2.381 | 4.404 | 4.902 | 4.097 | 8.999 |
| Nanoprobe sweep B | 2.132 | 2.218 | 3.785 | 4.541 | 3.457 | 7.999 |
| Microprobe edge | 2.497 | 2.593 | 4.006 | 4.838 | 2.160 | 6.998 |
| Microprobe sweep A | 2.296 | 2.378 | 3.850 | 4.756 | 2.524 | 7.280 |
| Microprobe repeat | 2.231 | 2.302 | 3.835 | 4.990 | 2.411 | 7.401 |
| Microprobe sweep B | 3.644 | 2.156 | 3.278 | 5.552 | 2.610 | 8.162 |

The first edge runs were sequential. In the [previous edge runs](latency.md)
the corresponding totals were 10.064 and 8.457 seconds. The later sweeps,
independent numerical checks and repeated edge tests overlapped in part.
The CPU load generators start after each worker finishes checking its ranges.

## GUI under load

On a Windows Xeon w3-2425 (6 cores, 12 logical processors), the test used
the native Qt platform, MainWindow, real sliders, subprocesses and plot
widget with WA_DontShowOnScreen. Time ends when a new plot packet finishes
painting. It excludes display scanout. Repaints of the same packet do not
count. A failed check for the requested final winding currents or matching
electron IDs aborts a run.

Measured 128 gestures and 863 adjacent intervals
with 9 intervals at or above 200 ms.
The longest interval was 365.7 ms. There were
3 first paints at or above 200 ms.
All 730 in-drag gaps were below 200 ms. The 9 longer gaps spanned release.
Of the 128 release-to-final waits, 4 took at least 200 ms.
The measurements do not establish a hard real-time guarantee on this machine.
The target applies to the largest interval, even if most gestures are fast.

Times are **median / p95 / maximum** in milliseconds. First starts at
the first slider input. In drag measures successive paints before release.
Across release spans the last pre-release and the next paint. Release to
final starts at release and ends at the requested final preview. Last pre
to final also includes any intervening packets. All gaps covers every
successive pair in a gesture. CPU is the mean busy percentage over gestures.
Pending counts final previews with at least one ray requiring full replay.

| Run | Gestures | Intervals | Pending | CPU | First | In drag | Across release | Release to final | All gaps | Last pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 64 | 445 | 8 | 100.0% | 82.0/147.1/206.2 | 46.2/87.5/126.0 | 88.1/162.4/182.4 | 76.2/128.5/161.0 | 49.7/105.8/182.4 | 90.1/162.4/182.4 |
| Microprobe | 64 | 418 | 18 | 99.9% | 94.3/167.3/224.6 | 52.2/106.5/151.7 | 103.4/305.1/365.7 | 84.9/215.0/296.4 | 59.3/141.4/365.7 | 106.4/305.1/365.7 |
| Nanoprobe edge | 7 | 61 | 1 | 100.0% | 83.8/116.4/122.9 | 44.1/87.1/99.8 | 80.5/115.0/120.0 | 65.8/98.5/100.8 | 45.3/91.8/120.0 | 80.5/115.0/120.0 |
| Nanoprobe sweep A | 25 | 176 | 3 | 100.0% | 78.1/124.6/154.7 | 44.7/85.1/126.0 | 90.8/170.0/182.4 | 75.2/127.4/139.7 | 47.8/101.5/182.4 | 90.8/170.0/182.4 |
| Nanoprobe repeat | 7 | 42 | 1 | 100.0% | 103.0/190.2/206.2 | 26.2/107.3/122.0 | 115.1/151.2/163.6 | 95.2/149.2/161.0 | 56.6/121.8/163.6 | 115.1/151.2/163.6 |
| Nanoprobe sweep B | 25 | 166 | 3 | 100.0% | 82.0/138.9/148.1 | 48.7/83.3/104.8 | 82.9/152.0/164.3 | 75.8/123.6/138.8 | 51.4/103.5/164.3 | 86.7/152.0/164.3 |
| Microprobe edge | 7 | 81 | 3 | 100.0% | 66.2/109.6/112.5 | 37.7/92.3/141.2 | 69.5/78.6/78.7 | 55.0/63.5/64.2 | 38.0/88.8/141.2 | 69.5/78.6/78.7 |
| Microprobe sweep A | 25 | 154 | 6 | 100.0% | 90.5/143.4/198.7 | 57.9/104.4/151.7 | 107.2/208.4/316.5 | 84.8/167.0/219.6 | 64.6/135.7/316.5 | 107.2/208.4/316.5 |
| Microprobe repeat | 7 | 60 | 3 | 100.0% | 82.3/108.3/110.0 | 49.8/91.4/144.2 | 98.1/141.8/147.0 | 83.1/108.6/114.7 | 51.3/128.5/147.0 | 98.1/141.8/147.0 |
| Microprobe sweep B | 25 | 123 | 6 | 99.9% | 100.5/198.5/224.6 | 63.7/110.9/149.9 | 119.7/334.5/365.7 | 104.8/253.4/296.4 | 73.7/200.7/365.7 | 127.4/334.5/365.7 |

Each edge run uses twelve CPU loops. Its first edit starts all drives
at +28.44% of the absolute current scale. It then checks four local edits,
a seven-drive change and a reversed all-drive change. Slider half-span is
max(30% of absolute current, 0.03 A). Each gesture sends 21 positions,
nominally 12 ms apart. Each sweep begins with C1 and C2 under twelve CPU
loops and continues through eight linked groups in forward, reverse and
shuffled order. The three rounds use ten CPU loops with zero, one and two
single-threaded matrix jobs respectively. A full confirmation was active
for 96 measured gestures. The raw data
include every completion timestamp relative to the first input.

| Run | Gestures | Intervals | Pending | CPU | First | In drag | Across release | Release to final | All gaps | Last pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe first | 1 | 10 | 0 | 100.0% | 77.5/77.5/77.5 | 43.5/64.8/71.6 | 78.6/78.6/78.6 | 77.2/77.2/77.2 | 43.7/75.4/78.6 | 78.6/78.6/78.6 |
| Nanoprobe R1 | 8 | 57 | 0 | 100.0% | 70.4/118.3/126.5 | 42.9/72.4/85.6 | 89.9/127.4/133.1 | 70.5/105.4/107.9 | 43.6/96.7/133.1 | 89.9/127.4/133.1 |
| Nanoprobe R2 | 8 | 61 | 3 | 100.0% | 84.7/115.8/117.0 | 46.2/90.5/105.0 | 71.9/154.7/182.4 | 70.0/118.8/129.3 | 48.7/99.7/182.4 | 71.9/154.7/182.4 |
| Nanoprobe R3 | 8 | 48 | 0 | 100.0% | 83.5/139.9/154.7 | 49.7/81.6/126.0 | 98.5/159.2/179.2 | 87.7/132.7/139.7 | 50.4/121.4/179.2 | 98.5/159.2/179.2 |
| Microprobe first | 1 | 9 | 0 | 100.0% | 97.1/97.1/97.1 | 70.2/128.7/151.7 | 67.5/67.5/67.5 | 66.5/66.5/66.5 | 67.5/125.4/151.7 | 67.5/67.5/67.5 |
| Microprobe R1 | 8 | 32 | 0 | 99.9% | 100.9/179.9/198.7 | 49.4/94.7/100.8 | 128.8/281.0/316.5 | 109.7/204.4/219.6 | 57.7/175.2/316.5 | 128.8/281.0/316.5 |
| Microprobe R2 | 8 | 63 | 3 | 100.0% | 90.9/126.2/137.1 | 61.8/106.7/120.1 | 93.0/143.5/154.3 | 75.1/108.6/115.3 | 67.6/111.0/154.3 | 93.0/143.5/154.3 |
| Microprobe R3 | 8 | 50 | 3 | 100.0% | 86.7/115.7/127.4 | 60.6/101.5/117.2 | 122.4/168.6/181.7 | 81.7/129.9/130.3 | 63.3/135.1/181.7 | 122.4/168.6/181.7 |

This breakdown is for sweep A. Sweep A overlapped an independent audit
process during part of each run. Sweep B omitted this audit. A second
full-population job could still be confirming a prior change. No other
synthetic stress generator was active during the gestures of either sweep.

### Separate Microprobe run

After both background confirmations finished, a separate GUI process repeated
the Microprobe sweep with the same stress generators and its own full confirmation.
Its live worker took 5.548 seconds and the remaining checks took 2.222 seconds,
totaling 7.770 seconds. This run is separate from the 128 paired gestures.
The longest interval was 181.5 ms. In sweep B the Nanoprobe
full confirmation was also running during part of the Microprobe sweep.
These timings alone cannot isolate the effect of concurrent work.

| Run | Gestures | Intervals | Pending | CPU | First | In drag | Across release | Release to final | All gaps | Last pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Microprobe alone | 25 | 232 | 6 | 99.9% | 80.7/110.6/135.3 | 46.9/99.1/146.7 | 78.6/134.4/181.5 | 72.8/112.5/153.3 | 50.2/106.9/181.5 | 90.2/142.6/181.5 |
| All runs including the separate sweep | 153 | 1095 | 32 | 100.0% | 86.3/150.0/224.6 | 49.1/100.0/151.7 | 94.5/201.7/365.7 | 79.2/156.4/296.4 | 51.8/119.8/365.7 | 95.6/201.7/365.7 |

Across the 153 gestures, all 935 in-drag intervals and seven additional
intervals after release were under 200 ms.
Three first paints, nine intervals spanning release and four waits for
the final preview took at least 200 ms. The last two metrics overlap.
The combined row gives more weight to Microprobe because of the extra sweep.

### Alternative CPU allocation discarded

A diagnostic moved the preview worker to the opposite end of the physical
core pool before applying the thread limit. The longest interval rose to
370.9 ms on this host. That change was reverted.
These rows are excluded from the measurements for the retained implementation.
The JSON preserves these events under **withdrawn_affinity_test**.

| Run | Gestures | Intervals | Pending | CPU | First | In drag | Across release | Release to final | All gaps | Last pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 32 | 134 | 4 | 100.0% | 109.2/185.2/247.8 | 63.2/112.0/142.6 | 144.8/255.5/285.9 | 109.6/197.9/206.3 | 74.1/195.0/285.9 | 144.8/255.5/285.9 |
| Microprobe | 32 | 183 | 9 | 100.0% | 103.9/192.9/226.4 | 60.7/107.7/155.8 | 124.5/316.1/370.9 | 110.5/225.3/301.2 | 69.8/158.9/370.9 | 124.5/316.1/370.9 |

## Full population and verification

The live display uses 16 identified rays after matching the 64-ray
reference. An off-axis ray that leaves the validated near-axis table
keeps its known prefix until full transport. Such previews cannot provide
the detector census. The following counts and statistically weighted
currents come from full transport to the fluorescent screen. The final
settings increased the magnitudes of both negative condenser currents
by 14.94% while holding the projector currents fixed.

| Mode | Setting | Emitted | Specimen | Screen | Screen pA |
|---|---|---:|---:|---:|---:|
| Nanoprobe | initial | 100,000 | 76,584 | 76,584 | 770.246972 |
| Nanoprobe | final | 100,000 | 57,724 | 57,724 | 319.655063 |
| Microprobe | initial | 100,000 | 87,500 | 87,500 | 1865.737699 |
| Microprobe | final | 100,000 | 43,694 | 43,694 | 196.528514 |

For the C1+C2 gesture, arrival flags and surviving IDs agreed with the full
population. Maximum absolute coordinate discrepancies for surviving rays
were measured at the specimen and screen.

| Mode | Survivors | Specimen pm | Screen nm |
|---|---:|---:|---:|
| Nanoprobe | 11/16 | 0.0040058 | 5.84e-08 |
| Microprobe | 9/16 | 0.016439 | 8.177e-07 |

A separate audit compares each signed field response and five linked
groups at six offsets. Each offset is one of 0.37, -0.5, 10.44, -14.94,
22.44 or 24.84 times max(1% of the absolute current, 0.001 A).
It assembles fields directly at the requested excitation and reintegrates
the same IDs without the preview interpolation bank or projector checkpoints.
All specimen, replay and detector masks agreed. Largest absolute coordinate
differences follow. This audit is separate from timed startup checks.

| Mode | Comparisons | Column nm | Specimen pm | Projector nm | Screen nm |
|---|---:|---:|---:|---:|---:|
| Nanoprobe | 234 | 0.0018626 | 1.8266e-06 | 0.00056152 | 7.5936e-05 |
| Microprobe | 162 | 0.00046566 | 6.6746e-06 | 2.5091e-05 | 9.118e-06 |

The column, projector and EELS mesh hashes match the prior run. Mesh nodes,
element counts, partitioning, interpolation and RK steps are unchanged.
EELS was checked for identity only.

## Implementation

- Overlap the first CPU sample with imports and mesh verification. Check
  the verified launch inputs against the active solver, field assets,
  installed geometry, source settings and statistical weights. This adds
  about 94 MB to each private default gun session. Only the read-only live
  worker consumes this handoff. Missing or incompatible data take the
  existing reconstruction path.
- For a constant potential across the entire active electric stencil,
  avoid expanding identical zero coefficients. The magnetic field still
  uses the original axial nodes, radii and winding supports. Compare
  winding windows alongside the independent reference calculation.
- Reuse the same verified geometry and axial spline within one projector
  solve. Write magnetic flux coefficients in integration order with a
  numerical reference check and fallback.
- For two illumination drives, compare independently assembled and
  interpolated column trajectories for all 16 IDs per drive. Pass the four
  sets of specimen states through the unchanged projector in one call.
  Check the two sets of errors separately. The series OL and all projector
  controls retain individual checks. A failed batch falls back to single
  checks. Interruption never publishes an unfinished response.

## Reproduction

Run from the repository root in PowerShell with the project environment.
Use fresh output directories. Start the two cold commands in separate
shells for the concurrent case. The example runs each mode in sequence.
Stress starts up to twelve temporary CPU-bound tasks. The field audit
does not require GUI stress.

~~~powershell
$env:PYTHONPATH = 'src;.;tools/nanoprobe_total_field'
$env:NUMBA_NUM_THREADS = '4'
$env:NUMBA_THREADING_LAYER = 'workqueue'
$py = '.venv/Scripts/python.exe'
$bench = 'tools/nanoprobe_total_field/benchmark_live_gui.py'
foreach ($mode in 'nanoprobe','microprobe') {
    $base = "tmp/$mode-cold"
    & $py -Bu $bench --mode $mode --output $base --cold-only
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$mode-edge" --edge-only --stress
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$mode-sweep" --stress
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$mode-audit" --audit-fields
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$mode-repeat" --edge-only --stress
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$mode-sweep-b" --stress
}
& $py -Bu $bench --mode microprobe --source tmp/microprobe-cold --output tmp/microprobe-isolated --stress
~~~
