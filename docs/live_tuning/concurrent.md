# FEM live tuning under concurrent population transport

[Live controls](README.md) · [Measurements](concurrent.json) · [Previous benchmark](startup.md)

## Startup

A fresh private GUI session emitted 100,000 electrons at the tip for each
mode. The two sessions started concurrently. Neither session had a saved
gun exit or live response. The system had a Numba disk cache. A fresh install
can take longer. Both use the fixed column and projector meshes from the
previous run. The locked EELS mesh was checked for identity only.

All times in the next two tables are in seconds. The live clock starts at
PathPreview.prepare and ends when the GUI receives all successful range
checks. Worker includes process startup, numerical imports, admission,
field assembly and the reference trace. Some checks can finish during
assembly. Remaining checks covers the time from worker readiness to the
final response. Prior is the concurrent cold total from the previous build.
Lead measures how long before the full population was accepted the checks
finished. Capture is the subsequent time to capture, add and arm all controls.
Acceptance is measured from the start of the GUI benchmark and includes
the initial full trace.

| Mode | Drives | Prior | Worker | Remaining checks | Actual total | Lead | Capture | Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 34 | 12.387 | 4.762 | 4.738 | 9.500 | 47.75 | 0.246 | 448.5 |
| Microprobe | 22 | 11.378 | 5.358 | 2.932 | 8.291 | 31.89 | 0.195 | 432.5 |

For subsequent sweeps a new GUI process opens the verified population
from this experiment, with its matching gun and field inputs. It starts
a new live process without any initialized tracer, winding responses or
calibration checks. Launch, bore and relay are milestones along concurrent
paths from the same start. Their times overlap.

| Run | Launch | Bore | Relay | Worker | Remaining checks | Actual total |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe edge | 2.584 | 2.575 | 4.027 | 5.033 | 3.310 | 8.342 |
| Nanoprobe paired | 2.467 | 2.512 | 3.759 | 4.643 | 3.398 | 8.041 |
| Microprobe edge | 2.754 | 2.761 | 4.230 | 5.236 | 2.059 | 7.295 |
| Microprobe paired | 2.745 | 2.738 | 4.167 | 5.238 | 1.912 | 7.151 |

Both concurrent cold runs finished their live checks earlier than in the
previous build. The five-second target was missed. With verified launch
inputs, the previous first edge runs took 8.031 and 6.998 seconds compared
with 8.342 and 7.295 seconds here. The two edge runs do not show a speedup.
These are wall-clock observations on one host. The cold population runs
also overlapped regression tests during the earlier gun calculation.

## Windows GUI timings

The Xeon w3-2425 host has 6 physical cores and 12 logical processors. The
benchmark runs MainWindow with a real Qt event loop, controls, subprocesses
and pyqtgraph. The native Windows widget is hidden with WA_DontShowOnScreen.
Timing ends on completion of a paint with a new ray packet and excludes
scanout. Duplicate repaints do not count. Every final preview must reflect
the exact requested currents and have matching incident and downstream IDs.

Times are **median / p95 / maximum** in milliseconds. First is elapsed time
from first input to first paint. In drag and across release are adjacent
paint intervals before and spanning slider release respectively. All gaps
also includes any subsequent adjacent paints. Release to final and last pre
to final measure the wait for the requested final packet from release and
from the last preceding paint. These metrics overlap. CPU is the mean host
busy percentage over gestures. Pending counts final packets that require
full off-axis replay for one or more rays.

Of 64 first frames, 0 took at least 200 ms. Across 526 adjacent pairs, 0 reached that threshold (0 during a drag, 0 across release, 0 after release). Of the waits from release to the final requested preview, 0 took at least 200 ms.

| Run | Drags | Intervals | Pending | CPU | First | In drag | Across release | Release to final | All gaps | Last pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 32 | 229 | 4 | 99.8% | 81.1/131.3/136.6 | 43.0/90.3/111.4 | 88.6/151.2/158.5 | 71.9/118.3/141.9 | 46.6/105.5/158.5 | 92.1/151.2/158.5 |
| Microprobe | 32 | 297 | 9 | 99.9% | 79.9/125.2/132.6 | 42.6/107.2/157.0 | 81.1/166.2/182.5 | 70.6/131.5/149.4 | 46.3/116.6/182.5 | 83.1/166.2/182.5 |
| All | 64 | 526 | 13 | 99.8% | 79.9/131.2/136.6 | 42.9/98.8/157.0 | 86.2/156.2/182.5 | 71.9/129.0/149.4 | 46.6/110.2/182.5 | 88.6/156.2/182.5 |
| Nanoprobe edge | 7 | 56 | 1 | 100.0% | 74.7/129.5/131.4 | 42.7/98.7/105.5 | 94.4/150.8/158.5 | 67.9/127.4/141.9 | 43.3/105.7/158.5 | 94.4/150.8/158.5 |
| Nanoprobe paired | 25 | 173 | 3 | 99.8% | 87.0/131.1/136.6 | 43.6/87.9/111.4 | 87.4/148.6/153.9 | 74.4/115.1/121.6 | 48.0/103.1/153.9 | 89.9/148.6/153.9 |
| Microprobe edge | 7 | 76 | 3 | 100.0% | 73.8/126.4/127.8 | 43.0/101.3/157.0 | 82.1/91.9/92.8 | 65.7/87.9/87.9 | 44.1/99.8/157.0 | 82.1/91.9/92.8 |
| Microprobe paired | 25 | 221 | 6 | 99.8% | 86.1/120.4/132.6 | 41.8/108.2/147.7 | 80.1/173.7/182.5 | 77.8/132.5/149.4 | 53.2/117.0/182.5 | 93.9/173.7/182.5 |

The edge tests cover an initial all-drive change of +28.44% on the
absolute current scale, four local edits, a seven-drive change and a
reversed all-drive change. Each slider spans ±max(30% of absolute
current, 0.03 A). Each gesture sends 21 positions nominally 12 ms apart.
The paired sweeps start with a C1+C2 drag, followed by three rounds of
eight groups in forward, reverse and shuffled order. Edge tests and the
first drag of each sweep run with twelve temporary CPU load processes.
The three rounds use ten load processes and zero, one and two additional
single-threaded matrix jobs, respectively.

### Individual rounds of linked changes

The first drag to trigger a new confirmation is outside these three
rounds. Each round includes both the all-drive change and the
smaller groups.

| Run | Drags | Intervals | Pending | CPU | First | In drag | Across release | Release to final | All gaps | Last pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe R1 | 8 | 48 | 0 | 99.3% | 72.0/122.6/136.6 | 47.0/79.0/86.8 | 87.9/133.7/148.9 | 71.4/102.2/111.4 | 50.1/96.2/148.9 | 87.9/133.7/148.9 |
| Nanoprobe R2 | 8 | 63 | 3 | 100.0% | 89.2/129.3/130.7 | 45.0/87.5/93.4 | 83.9/133.9/147.3 | 69.2/112.7/121.6 | 46.9/93.1/147.3 | 83.9/133.9/147.3 |
| Nanoprobe R3 | 8 | 52 | 0 | 100.0% | 83.9/127.6/131.2 | 41.3/94.1/111.4 | 105.7/144.7/153.9 | 79.7/114.8/115.6 | 48.0/113.6/153.9 | 105.7/144.7/153.9 |
| Microprobe R1 | 8 | 56 | 0 | 99.5% | 81.7/123.7/132.6 | 37.9/74.7/110.7 | 100.8/157.6/177.9 | 77.6/133.5/149.4 | 40.3/106.2/177.9 | 100.8/157.6/177.9 |
| Microprobe R2 | 8 | 85 | 3 | 100.0% | 83.6/113.2/118.4 | 59.4/108.2/118.5 | 72.4/150.9/156.5 | 71.2/120.2/130.3 | 59.6/112.9/156.5 | 72.4/150.9/156.5 |
| Microprobe R3 | 8 | 67 | 3 | 100.0% | 85.1/117.8/118.8 | 33.6/100.1/147.7 | 92.2/169.4/182.5 | 81.6/118.9/133.1 | 41.6/129.1/182.5 | 119.7/169.4/182.5 |

### Two active GUI confirmations

For each paired sweep a second GUI restored the opposite mode and
submitted its own C1+C2 change with 100,000 launches. The measuring GUI
waited for the first 4,096-electron column block in the other process
before starting the load. Both applications continued through full
projection. The table below counts only gestures within the companion's
measured confirmation window for which the measuring GUI stayed on the
same busy confirmation from input to the final preview. Windows
perf_counter provides a common clock. Confirmation windows include
transitions between column and projection processes. The overlap category
does not claim that every instant was spent in a numerical kernel.

Of 48 first frames, 0 took at least 200 ms. Across 371 adjacent pairs, 0 reached that threshold (0 during a drag, 0 across release, 0 after release). Of the waits from release to the final requested preview, 0 took at least 200 ms.

| Run | Drags | Intervals | Pending | CPU | First | In drag | Across release | Release to final | All gaps | Last pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe paired | 24 | 163 | 3 | 99.8% | 81.1/131.2/136.6 | 44.8/88.6/111.4 | 88.2/148.6/153.9 | 72.5/115.2/121.6 | 48.4/105.0/153.9 | 92.2/148.6/153.9 |
| Microprobe paired | 24 | 208 | 6 | 99.8% | 83.2/118.7/132.6 | 40.7/102.4/147.7 | 86.9/174.7/182.5 | 78.2/132.6/149.4 | 51.4/115.8/182.5 | 96.8/174.7/182.5 |

All observed first frames and frame intervals were below 200 ms. The
previous test saw a worst interval of 365.7 ms during Microprobe operation.
The new paired test controls the start of the second GUI confirmation,
so the workloads are not identical. The results do not establish a hard
real-time guarantee. The short-term CPU reservation can lengthen full
confirmation during continuous slider activity.

A separate psutil observer sampled the two Windows illumination processes
about every 220 ms. The rows show changes in the number of allowed logical
processors. An initial unrestricted mask may appear before admission.
These are process affinity limits. They do not measure sustained CPU usage.
The JSON retains change samples relative to the measuring GUI clock.

| Measured mode | Process | Allowed logical processors |
|---|---|---|
| Nanoprobe | main | 12 → 4 → 1 → 4 → 1 → 4 |
| Nanoprobe | peer | 12 → 4 → 1 → 4 → 1 → 4 → 1 → 4 → 1 → 4 |
| Microprobe | main | 12 → 4 → 1 → 4 → 1 → 4 → 1 → 4 |
| Microprobe | peer | 12 → 4 → 1 → 4 → 1 → 4 → 1 → 4 |

## Numerical checks

The display worker verifies 64 matched trajectories and then uses 16
identified electrons for responsive previews. A ray leaving the near-axis
region keeps its verified prefix until full transport. The following counts
are from the complete 100,000-electron traces. Each final confirmation
raises the magnitudes of both negative condenser currents by 14.94%.
Projector currents are held fixed. All four population records agree with
the previous benchmark, including statistically weighted screen current.

| Mode | Setting | Launched | Specimen | Screen | Screen pA |
|---|---|---:|---:|---:|---:|
| Nanoprobe | initial | 100,000 | 76,584 | 76,584 | 770.246972 |
| Nanoprobe | final | 100,000 | 57,724 | 57,724 | 319.655063 |
| Microprobe | initial | 100,000 | 87,500 | 87,500 | 1865.737699 |
| Microprobe | final | 100,000 | 43,694 | 43,694 | 196.528514 |

Surviving display IDs and hit flags were compared with the matching
full calculation after the C1+C2 edit. Maximum coordinate errors follow.

| Run | Survivors | Specimen pm | Screen nm |
|---|---:|---:|---:|
| Nanoprobe paired | 11/16 | 0.0040058 | 5.8398e-08 |
| Microprobe paired | 9/16 | 0.016439 | 8.1768e-07 |

Each channel and five linked groups were also tested at six signed offsets
against independently assembled fields and direct numerical integration.
The specimen, replay and detector masks must agree. These separate audits
are excluded from the startup clock. Each audit began after the last
timed drag and overlapped the waiting period for the full confirmations.
The accompanying 376 regression tests passed.

| Mode | Comparisons | Column nm | Specimen pm | Projector nm | Screen nm |
|---|---:|---:|---:|---:|---:|
| Nanoprobe | 234 | 0.0018626 | 1.8266e-06 | 0.00056152 | 7.5936e-05 |
| Microprobe | 162 | 0.00046566 | 6.6746e-06 | 2.5091e-05 | 9.118e-06 |

## Changes

- During one private live admission, the two field builders share a source
  digest. The worker reads the installed sources again before release.
  A changed digest invalidates the admission. The scope ends on exception.
- Live column continuation computes transverse corrections for the four
  Taylor rings. The radial spline still uses the entire stencil and every
  axial field ring remains in the flux calculation.
- At fixed projector currents, the ordinary and refined transfer checks run
  concurrently with construction of the transport object. The insert
  reuses the verified 42-channel splines and skips unchanged supports.
- Independent opposite-current tests can resume at an existing unrounded
  checkpoint only after the entire common field prefix, including half
  steps and the shared boundary, matches bit for bit. A mismatch restarts
  transport from the entrance. OL keeps both physical halves linked.
- During a drag, a Windows session-local shared timestamp tells both
  column and projector jobs to yield display CPUs. A monitor checks at
  20 ms intervals, including during long numerical blocks. Within 450 ms
  of activity the smaller mask stays in effect. It expires automatically
  when no display worker renews it. The column also adjusts Numba's
  thread count at block boundaries. No particles are discarded.

## Reproduction

Use the project environment in PowerShell and fresh output directories.
Run the two cold commands concurrently from separate shells for the
concurrent case. Run the remaining commands in sequence. The stress
option intentionally loads the CPU and starts up to twelve temporary
load processes. The companion is a separate GUI process with private
settings and output.

~~~powershell
$env:PYTHONPATH = 'src;.;tools/nanoprobe_total_field'
$env:NUMBA_NUM_THREADS = '4'
$env:NUMBA_THREADING_LAYER = 'workqueue'
$py = '.venv/Scripts/python.exe'
$bench = 'tools/nanoprobe_total_field/benchmark_live_gui.py'
& $py -Bu $bench --mode nanoprobe --output tmp/ncold --cold-only
& $py -Bu $bench --mode microprobe --output tmp/mcold --cold-only
foreach ($mode in 'nanoprobe','microprobe') {
    $k = $mode.Substring(0,1)
    $other = if ($k -eq 'n') { 'm' } else { 'n' }
    $base = "tmp/$($k)cold"
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$($k)edge" --edge-only --stress
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$($k)peer" --stress --concurrent-with "tmp/$($other)cold"
    & $py -Bu $bench --mode $mode --source $base --output "tmp/$($k)check" --audit-fields
}
~~~
