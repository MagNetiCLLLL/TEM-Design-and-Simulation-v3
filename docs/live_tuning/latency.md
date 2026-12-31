# FEM live tuning from cold fields to the last paint

[Controls](README.md) · [Event timings and validation data](latency.json) · [Previous measurement](extreme.md)

Across 92 gestures with the default worker limits, all first paints and
824 adjacent plot intervals were under 200 ms in this sample. The longest
gap was 189.9 ms. There were 21 final preview packets with pending particles.
The two-thread diagnostic and the earlier scheduling measurements are
reported separately. The five-second cold preparation target remains open.

## Preparation

On the Windows test machine the first live worker still needed **more than five
seconds**. Timings run from the first call to prepare through notification that
all 34 Nanoprobe or 22 Microprobe drives are available. Checks for projector
drives can overlap column assembly. The second column of times measures only
the checks left after both sides are available. All times in these two tables
are in seconds.

The first two 100,000-electron runs started together at the emitting tip
with empty gun and projector sessions. These runs used the new field handoffs
and signed field checks before adding speculative projection checks and
the last scheduling adjustment. Population acceptance is elapsed time from
the benchmark start. The short wait after capture was possible because
preparation was already finished.

| Mode | Worker | Checks left | Actual total | Capture to ready | Population accepted |
|---|---:|---:|---:|---:|---:|
| Nano | 9.072 | 3.860 | 12.932 | 0.261 | 414.8 |
| Micro | 9.226 | 2.446 | 11.672 | 0.171 | 462.9 |

The [earlier runs](extreme.md) took 18.98 and 17.52 seconds for worker
preparation and checks. The next table uses **new live workers** with the
verified 100,000-electron inputs generated above. No live response bank or
prepared range was restored. These are cold starts of the live worker with
Numba disk cache available. They exclude the original gun run, the time to open
a result and any one-time compilation on a new installation.

| Run | Worker | Checks left | Actual total | Releases with pending rays |
|---|---:|---:|---:|---:|
| Nano, contention | 8.009 | 2.808 | 10.817 | 3 |
| Micro, contention | 26.779 | 1.122 | 27.901 | 6 |
| Nano, extra | 7.063 | 3.177 | 10.240 | 1 |
| Micro, extra | 6.902 | 1.319 | 8.220 | 3 |
| Nano, single GUI | 7.555 | 2.978 | 10.532 | 1 |
| Micro, single GUI | 6.919 | 1.355 | 8.274 | 3 |
| Nano, edge repeat | 7.347 | 2.717 | 10.064 | 1 |
| Micro, edge repeat | 7.090 | 1.366 | 8.457 | 3 |

The contention runs overlapped another GUI and a separate numerical sweep.
Micro's startup in particular overlapped Nano's stress load. Extra runs
exercised a near-limit first edit with background confirmations still running.
The single-GUI scripts ran sequentially without the independent sweep.
Micro started while Nano's prior full result was finishing. Edge repeats
used the checked-in benchmark, including a Nano run during regression testing.
The stress load for a run starts after its own checks. These samples do not
give a bound on arbitrary background load or on future scheduling delays.

## Paint latency

The GUI runs on a Xeon w3-2425 with 6 cores and 12 logical CPUs. It uses
the Windows Qt platform, the actual MainWindow, sliders, child processes and
pyqtgraph viewport, with WA_DontShowOnScreen. Timing ends after a distinct
plot packet's paint event. Display scanout and physical mouse latency are
outside this measurement. Repaints of the same packet do not count.

Each entry is **median / 95th percentile / maximum** in milliseconds.
First starts at the first input. In-drag intervals end before release.
Across release measures the last paint before release to the next paint.
Release to final ends at the paint for the requested final currents.
Pre to final starts at the last pre-release paint and includes any intervening
paint. All gaps includes every adjacent pair inside the gesture. CPU is
the mean system busy percentage sampled over gestures.

| Mode | Drags | In-drag gaps | All gaps | CPU | First | In drag | Across release | Release to final | All gaps | Pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nano combined | 46 | 318 | 364 | 100.0% | 77.2/123.9/138.4 | 41.8/84.0/135.1 | 81.1/143.4/189.9 | 66.7/121.6/148.8 | 45.3/102.7/189.9 | 81.1/143.4/189.9 |
| Micro combined | 46 | 413 | 460 | 100.0% | 73.0/110.1/137.8 | 40.4/96.9/155.7 | 74.3/129.7/168.9 | 62.6/118.6/152.9 | 43.2/99.6/168.9 | 74.3/129.7/168.9 |
| Nano, contention | 25 | 154 | 179 | 100.0% | 79.7/121.8/138.4 | 43.0/81.5/135.1 | 77.7/179.3/189.9 | 68.8/125.6/148.8 | 46.1/105.2/189.9 | 77.7/179.3/189.9 |
| Micro, contention | 25 | 202 | 227 | 100.0% | 79.0/112.9/137.8 | 45.8/96.2/133.0 | 78.3/134.8/168.9 | 72.3/126.1/152.9 | 50.4/106.9/168.9 | 78.3/134.8/168.9 |
| Nano, extra | 7 | 56 | 63 | 100.0% | 74.3/102.4/103.7 | 41.0/80.0/114.8 | 74.5/120.0/122.6 | 66.4/90.9/91.9 | 41.7/87.8/122.6 | 74.5/120.0/122.6 |
| Micro, extra | 7 | 70 | 78 | 100.0% | 69.4/106.2/108.3 | 37.6/99.8/155.7 | 76.5/93.8/100.9 | 57.8/74.8/74.9 | 39.7/100.1/155.7 | 76.5/93.8/100.9 |
| Nano, single GUI | 7 | 55 | 62 | 100.0% | 71.8/122.0/127.0 | 41.5/87.7/103.0 | 80.9/137.2/143.4 | 68.5/117.7/126.9 | 42.2/100.1/143.4 | 80.9/137.2/143.4 |
| Micro, single GUI | 7 | 71 | 78 | 100.0% | 68.6/102.8/103.6 | 36.2/98.0/134.7 | 68.4/83.4/87.1 | 57.3/71.6/72.4 | 37.2/96.9/134.7 | 68.4/83.4/87.1 |
| Nano, edge repeat | 7 | 53 | 60 | 100.0% | 78.1/119.4/122.8 | 41.5/83.2/91.1 | 88.9/103.7/103.9 | 64.7/97.9/101.2 | 42.8/91.4/103.9 | 88.9/103.7/103.9 |
| Micro, edge repeat | 7 | 70 | 77 | 100.0% | 72.0/105.4/107.2 | 39.2/95.9/148.5 | 71.3/86.9/89.0 | 59.1/74.5/80.0 | 40.4/94.9/148.5 | 71.3/86.9/89.0 |

The contention runs comprise the first C1+C2 gesture under 12 CPU loops,
then three rounds of eight linked groups, including all available channels.
Each gesture sends 21 slider steps nominally 12 ms apart. The rounds use
10 loops and zero, one or two single-threaded matrix workers. The controller
also reported an active confirmation for the 24 later gestures per mode.
The seven-gesture tests start all channels together at +28.44% of the
absolute reference scale. They include local C1, C2, OL and P2 changes, a
seven-drive edit and a final negative all-channel edit. Small currents use
a 0.03 A minimum slider half-span. A centered slider is tick 5000.

| Mode | Drags | In-drag gaps | All gaps | CPU | First | In drag | Across release | Release to final | All gaps | Pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nano first | 1 | 9 | 10 | 100.0% | 74.0/74.0/74.0 | 42.7/66.8/71.9 | 74.0/74.0/74.0 | 60.7/60.7/60.7 | 45.5/73.1/74.0 | 74.0/74.0/74.0 |
| Nano R1 | 8 | 49 | 57 | 100.0% | 76.5/94.9/100.6 | 42.3/73.1/75.8 | 80.7/122.8/131.7 | 67.9/99.7/105.7 | 45.2/91.6/131.7 | 80.7/122.8/131.7 |
| Nano R2 | 8 | 56 | 64 | 100.0% | 90.5/118.2/124.3 | 46.1/86.2/105.1 | 76.8/127.4/143.4 | 70.4/114.0/130.6 | 49.2/95.4/143.4 | 76.8/127.4/143.4 |
| Nano R3 | 8 | 40 | 48 | 100.0% | 81.7/129.0/138.4 | 43.6/86.9/135.1 | 95.9/189.3/189.9 | 69.7/130.4/148.8 | 46.3/126.9/189.9 | 95.9/189.3/189.9 |
| Micro first | 1 | 11 | 12 | 100.0% | 74.0/74.0/74.0 | 74.1/105.0/113.5 | 67.9/67.9/67.9 | 53.3/53.3/53.3 | 72.5/104.1/113.5 | 67.9/67.9/67.9 |
| Micro R1 | 8 | 52 | 60 | 100.0% | 68.9/128.3/137.8 | 36.1/71.1/110.4 | 90.7/151.6/168.9 | 72.6/133.7/152.9 | 39.6/99.3/168.9 | 90.7/151.6/168.9 |
| Micro R2 | 8 | 78 | 86 | 100.0% | 83.7/109.5/113.4 | 50.0/96.9/122.8 | 70.0/126.5/130.2 | 69.0/96.1/104.5 | 53.6/97.2/130.2 | 70.0/126.5/130.2 |
| Micro R3 | 8 | 61 | 69 | 100.0% | 83.1/104.2/106.5 | 48.1/89.8/133.0 | 88.9/133.2/136.0 | 75.0/125.3/127.3 | 54.1/115.1/136.0 | 88.9/133.2/136.0 |

These timings measure the live preview. After matching 64 reference
trajectories, the worker displays 16 identified electrons. It clips
intercepted paths and marks off-axis paths that need full replay as pending.
The pending column counts final packets with at least one such path. It
does not count these particles as detector hits. The 100,000-electron
background computation remains authoritative for the beam and current.

### Earlier stress failures

| Mode | Drags | In-drag gaps | All gaps | CPU | First | In drag | Across release | Release to final | All gaps | Pre to final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nano, before scheduling fix | 25 | 46 | 71 | 100.0% | 115.2/204.5/240.7 | 73.1/111.2/171.1 | 186.8/370.6/380.8 | 145.4/280.9/344.8 | 90.3/341.4/380.8 | 186.8/370.6/380.8 |
| Micro, before scheduling fix | 25 | 208 | 233 | 100.0% | 81.2/113.6/139.2 | 46.3/94.7/131.2 | 86.2/138.7/173.3 | 73.6/127.3/142.5 | 51.6/100.5/173.3 | 86.2/138.7/173.3 |
| Nano, forced two threads | 7 | 36 | 43 | 100.0% | 106.2/156.4/165.1 | 22.7/117.4/132.1 | 150.9/218.6/234.2 | 117.5/151.5/158.0 | 61.5/169.7/234.2 | 150.9/218.6/234.2 |

In the earlier concurrent run Nano exceeded 200 ms on 11 gestures. The
scheduler now accounts for load outside the admitted worker and allows the
active threads to move within the original CPU pool. It preserves configured
thread limits. The separate diagnostic with a two-thread ceiling also had
a 234.2 ms crossing. The default tests do not establish the same performance
on a machine with that limit.

## Particle and field checks

At the first settings 87,662 of 100,000 electrons reached the gun exit.
The final full run increased the absolute current of both negative C1 and
C2 supplies by 14.94%. Projector currents were held fixed within each
mode. The screen receives open-beam trajectories. Current uses the statistical
weight of each arriving electron.

| Mode | Setting | Emitted | Specimen | Screen | Screen pA |
|---|---|---:|---:|---:|---:|
| Nano | initial | 100,000 | 76,584 | 76,584 | 770.246972 |
| Nano | final | 100,000 | 57,724 | 57,724 | 319.655063 |
| Micro | initial | 100,000 | 87,500 | 87,500 | 1865.737699 |
| Micro | final | 100,000 | 43,694 | 43,694 | 196.528514 |

For the first gesture, the preview agreed with the full population on
specimen arrival and screen hit flags for all selected IDs. These are the
largest coordinate differences among surviving IDs.

| Mode | Survivors | Specimen pm | Screen nm |
|---|---:|---:|---:|
| Nano | 11/16 | 0.00401 | 5.84e-08 |
| Micro | 9/16 | 0.01644 | 8.18e-07 |

A separate test assembled the fields at the requested currents directly,
ran the column integrator and traced survivors through the full projector.
For each drive and five linked groups the signed offsets were 0.37, -0.5,
10.44, -14.94, 22.44 and 24.84 times max(0.01 × absolute current, 0.001 A).
Across all 396 comparisons, the arrival and replay masks agreed. For
survivors the screen hit flags and finite path masks agreed. The table
reports maximum absolute coordinate differences. A specimen coordinate
difference is unrelated to the probe diameter.

| Mode | Checks | Column nm | Specimen pm | Projector nm | Screen nm |
|---|---:|---:|---:|---:|---:|
| Nano | 234 | 0.001863 | 1.827e-06 | 0.0005615 | 7.594e-05 |
| Micro | 162 | 0.0004657 | 6.675e-06 | 2.509e-05 | 9.118e-06 |

The column, projector and EELS mesh IDs and hashes are recorded under
the identity of each contention run. No element count, mesh partition,
integration step or full-population acceptance rule changed. EELS was
checked for mesh identity only.

## Implementation and reproduction

The private session reuses verified winding data and an untrimmed projection
bore. It checks field provenance, array digests and residuals before reuse.
A rejected handoff triggers ordinary assembly. The worker checks all initial
paths before it adopts the projector work done during column preparation.
For each linear field it takes a signed sample and tests the opposite sign
against an independent assembly and trace. The trajectory through the new
field is integrated for every display update. The projector can restart at a
verified unchanged prefix. A changed input or cancellation cannot publish an
unfinished field combination. This approach can cost more than a local ray
polynomial for small edits.

Use PowerShell from the checkout root with the project environment installed.
The benchmark writes to new, disposable directories. To run a fresh population
and the full sweep together, omit both --source and --cold-only. Repeat with
microprobe and fresh output names. Use --edge-only with --source and --stress
for the seven-gesture test. The load option starts up to twelve temporary
CPU-bound processes on this machine.

~~~powershell
$env:PYTHONPATH = 'src;.;tools/nanoprobe_total_field'
$env:NUMBA_NUM_THREADS = '4'
$env:NUMBA_THREADING_LAYER = 'workqueue'
$py = '.venv/Scripts/python.exe'
$bench = 'tools/nanoprobe_total_field/benchmark_live_gui.py'
& $py -Bu $bench --mode nanoprobe --cold-only --output tmp/nano-cold
& $py -Bu $bench --mode nanoprobe --source tmp/nano-cold --output tmp/nano-sweep --stress
& $py -Bu $bench --mode nanoprobe --source tmp/nano-cold --output tmp/nano-edge --stress --edge-only
~~~
