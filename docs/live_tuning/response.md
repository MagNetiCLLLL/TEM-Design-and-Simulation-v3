# FEM live preview under CPU load

[Controls](README.md) · [Per-gesture measurements and residuals](response.json) · [Previous numerical preview](all-drives.md)

## Warm response in the Windows GUI

Each cell with three values reports median / P95 / maximum in milliseconds.
The adjacent column counts observations at or below 200 ms. Each drive
has three single-control gestures. Ten selected drives have two additional
gestures each. Drag counts intervals between distinct paints while the
slider remains down. Full detector results arrive separately.

### All 188 gestures, including wider drags and combined edits

| Mode or drive | CPU | First (ms) | ≤200 | Drag (ms) | ≤200 | Release (ms) | ≤200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal | 98.9% | 29.1 / 37.0 / 157.7 | 112/112 | 28.0 / 37.5 / 130.0 | 1735/1735 | 27.0 / 76.4 / 171.3 | 112/112 |
| Microprobe | 100.0% | 27.7 / 86.2 / 155.0 | 76/76 | 27.0 / 48.4 / 124.9 | 1159/1159 | 26.1 / 75.4 / 163.5 | 76/76 |

### Three individual sweeps of all 56 mode and drive combinations

| Mode or drive | CPU | First (ms) | ≤200 | Drag (ms) | ≤200 | Release (ms) | ≤200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal | 98.8% | 28.6 / 32.9 / 37.5 | 102/102 | 27.8 / 35.1 / 93.6 | 1623/1623 | 26.7 / 41.3 / 92.9 | 102/102 |
| Microprobe | 100.0% | 27.5 / 35.3 / 155.0 | 66/66 | 26.5 / 41.3 / 65.5 | 1040/1040 | 25.6 / 62.5 / 73.3 | 66/66 |

The time between the last in-drag paint and the released frame includes
time before release. A separate check of that entire gap gives the following
values. The longest gap was on OL with Image TL11 also adjusted in both modes.

| Mode | Last drag paint to final paint (ms) | ≤200 |
|---|---:|---:|
| Nanoprobe Normal | 27.8 / 54.7 / 198.5 | 112/112 |
| Microprobe | 27.1 / 71.4 / 192.0 | 76/76 |

### Nanoprobe controls of interest

All five gestures per drive, including wide and stacked edits

| Mode or drive | CPU | First (ms) | ≤200 | Drag (ms) | ≤200 | Release (ms) | ≤200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 99.5% | 31.1 / 132.7 / 157.7 | 5/5 | 31.0 / 47.2 / 83.8 | 68/68 | 50.8 / 82.4 / 86.8 | 5/5 |
| C2 | 99.7% | 32.3 / 61.7 / 69.0 | 5/5 | 29.7 / 44.3 / 77.2 | 72/72 | 28.0 / 70.5 / 80.6 | 5/5 |
| ADL | 99.4% | 29.5 / 117.2 / 138.8 | 5/5 | 28.9 / 47.4 / 78.5 | 70/70 | 28.3 / 81.9 / 90.1 | 5/5 |
| HPOL Y | 99.2% | 30.1 / 62.1 / 68.7 | 5/5 | 28.9 / 52.4 / 57.9 | 73/73 | 27.5 / 69.9 / 80.2 | 5/5 |

Three single-control sweeps per drive

| Mode or drive | CPU | First (ms) | ≤200 | Drag (ms) | ≤200 | Release (ms) | ≤200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 99.2% | 30.0 / 32.6 / 32.9 | 3/3 | 30.8 / 40.3 / 47.3 | 47/47 | 30.5 / 61.1 / 64.5 | 3/3 |
| C2 | 99.4% | 29.4 / 32.0 / 32.3 | 3/3 | 28.9 / 33.5 / 34.8 | 48/48 | 26.9 / 27.9 / 28.0 | 3/3 |
| ADL | 98.9% | 28.5 / 30.4 / 30.6 | 3/3 | 27.9 / 34.1 / 34.5 | 48/48 | 26.8 / 28.2 / 28.3 | 3/3 |
| HPOL Y | 98.6% | 30.1 / 35.4 / 36.0 | 3/3 | 28.6 / 37.5 / 55.1 | 48/48 | 26.8 / 27.4 / 27.5 | 3/3 |

### Load by round

| Mode or drive | CPU | First (ms) | ≤200 | Drag (ms) | ≤200 | Release (ms) | ≤200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal 1 | 96.4% | 26.7 / 31.0 / 32.9 | 34/34 | 26.5 / 30.8 / 47.4 | 541/541 | 25.5 / 34.6 / 41.3 | 34/34 |
| Nanoprobe Normal 2 | 100.0% | 28.5 / 31.8 / 32.9 | 34/34 | 27.8 / 31.6 / 43.9 | 544/544 | 26.5 / 31.0 / 32.1 | 34/34 |
| Nanoprobe Normal 3 | 100.0% | 30.7 / 36.2 / 37.5 | 34/34 | 30.1 / 42.2 / 93.6 | 538/538 | 28.7 / 67.6 / 92.9 | 34/34 |
| Microprobe 1 | 100.0% | 26.7 / 30.6 / 54.4 | 22/22 | 25.5 / 31.1 / 45.3 | 350/350 | 24.3 / 40.8 / 43.7 | 22/22 |
| Microprobe 2 | 100.0% | 27.3 / 32.5 / 36.2 | 22/22 | 26.1 / 38.3 / 65.5 | 346/346 | 25.4 / 64.2 / 73.3 | 22/22 |
| Microprobe 3 | 100.0% | 29.2 / 61.3 / 155.0 | 22/22 | 28.5 / 49.9 / 59.8 | 344/344 | 27.6 / 67.1 / 68.3 | 22/22 |

### Wider drags and independent projector changes

Each row below covers five drives. Both modes use C1, C2 and OL.
Nanoprobe adds ADL and HPOL Y. Microprobe adds C3 and Mini.
Wide gestures move from +1260 to +1380 ticks in steps of six.
Stacked gestures hold Image TL11 at +5 ticks and move one incident drive
from +2 to +42 ticks in steps of two. The latter include a fresh numerical
projection from the estimated specimen state. Both groups ran after the
third sweep with all twelve load processes present.

| Mode or drive | CPU | First (ms) | ≤200 | Drag (ms) | ≤200 | Release (ms) | ≤200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal wide | 100.0% | 31.1 / 35.7 / 36.6 | 5/5 | 31.8 / 45.8 / 55.4 | 93/93 | 30.3 / 50.5 / 50.8 | 5/5 |
| Nanoprobe Normal stacked | 100.0% | 133.8 / 153.9 / 157.7 | 5/5 | 50.2 / 88.4 / 130.0 | 19/19 | 86.8 / 155.1 / 171.3 | 5/5 |
| Microprobe wide | 100.0% | 32.3 / 33.5 / 33.7 | 5/5 | 31.7 / 54.1 / 68.1 | 94/94 | 29.5 / 42.0 / 44.6 | 5/5 |
| Microprobe stacked | 100.0% | 142.2 / 152.4 / 153.7 | 5/5 | 49.6 / 73.6 / 124.9 | 25/25 | 104.1 / 152.6 / 163.5 | 5/5 |

### Protocol

- Windows, Python 3.12.10, Xeon w3-2425 with 6 cores and 12 logical processors.
  Native Qt MainWindow at 2350 × 1320 with isolated settings and hidden window.
  The timer ended when the actual ray plot paint event returned. The experiment
  excludes monitor scanout and OS input-device latency.
- Reopen verified vacuum results, Plan B, seed 1249, 100,000 emitted electrons,
  87,662 gun exits, 100 µm C2 aperture, 50 mm diffraction and a fluorescent
  screen 3314.15 mm from the tip. Gun exits and field bases were available.
- Capture all controls, add their default ranges and wait for preparation.
  Start a full C2 update at +34 ticks. After at least 4096 electrons in
  column transport, reset the display to the capture. All timed gestures
  started with a real population calculation active. It continued while
  newer slider edits coalesced. Let the final +34 tick request finish.
- Start ten independent CPU loops for round 1. Add one single-threaded
  512 × 512 matrix product loop for round 2 and another for round 3.
  CPU is the mean of system utilization over individual gestures.
  Other numerical work overlapped parts of the test. The Microprobe
  sweep ran alongside the Nanoprobe projection and regression tests.
- Visit every drive in panel order, reverse order, then a permutation from
  NumPy default_rng(168). Scroll the active row into view and call the Qt
  slider's press, value change and release operations. One tick is 1/5000
  of the half-span, normally 1% of absolute current with a minimum half-span
  of 1 mA. Send 18 updates per gesture with a requested 12 ms event loop
  between changes. Round 1 uses odd offsets 1 through 33 then 34. Round 2
  uses −8 through −144 in steps of −8. Round 3 uses 20 through 360 in steps
  of 20. Release immediately after the last change. Return to the captured
  value between gestures and verify recovery of the original paths.
- First measures from the first slider change to the first distinct painted
  preview. Release measures from slider release to the completed paint for
  the matching final serial and current. JSON frames_ms contains offsets from
  the first change. Its final entry is the released frame. For drag intervals,
  difference only earlier offsets at or before duration_ms. Each changed
  preview has matching incident and projected IDs. A projector-only change
  leaves the incident paths unchanged. In the JSON, integer kind values
  0 through 2 denote rounds 1 through 3. The change flags refer to the
  incident and projected coordinates, respectively.
- These are warm samples from one workstation. Cold setup, out-of-range
  fallback, multiple simultaneous changes within the same lens group,
  memory pressure and clipping can delay the next usable preview. The
  measurements do not establish a worst-case latency bound.

## Preparation and numerical checks

| Mode | Capture to ready (s) | Further idle checks (s) | Usable ranges | Quartic ranges |
|---|---:|---:|---:|---:|
| Nanoprobe Normal | 13.92 | 10.31 | 34 | 5 |
| Microprobe | 14.63 | 6.94 | 22 | 5 |

The live worker first reproduces the captured trajectories on the original
grid. It prepares only the added controls and prioritizes C1, C2, ADL and
HPOL Y. Input interrupts the checks. After 750 ms of quiet the worker
can resume. Tables live for one capture with a 256 MiB coefficient limit.

Start with the default half-span. Fit a quadratic through the center
and both endpoints. Check both half-radius currents numerically. If needed,
include the half-radius currents in a quartic fit and check four separate
currents at ±1/4 and ±3/4 of the radius. Shrink the interval when those
checks fail. Require matching IDs, finite trajectories, all hits, at most
50 nm per coordinate across the diagram, 0.5 pm at the specimen and 1e−7
in exit slope at check points. These tests sample the interval and cannot
bound arbitrary clipping transitions between checks. No extrapolation is
used. An unsupported change returns to numerical transport.

The temporary diagram draws 16 of 64 matched rays, with normal smoothing
restored after acceptance. It preserves every axial plane of each drawn ray.
The double precision exit state allows a separately adjusted projector
to trace all 64 incident states through its current fields. Both halves
of OL follow the same supply. The live path never produces counts or a
quantitative detector reading.

### Independent comparison with numerical RK transport

Each drive was tested at −0.83, −0.17, +0.37 and +0.91 times its accepted
radius. At 1.01 times the radius every drive rejected interpolation. For
the combined check each incident control was offset by +0.37 radii with
Image TL11 scaled by 1.00001. IDs and hit masks agreed for the 224 individual
checks and hit masks agreed in all 22 combined checks. Values are maximum
absolute coordinate differences over sampled trajectories. They measure
display error, independent of beam diameter or detector resolution.

| Mode | Individual settings | Incident (nm) | Specimen (pm) | Projected (nm) | Screen (nm) | Combined projected (nm) |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal | 136 | 0.0149 | 0.1164 | 9.977 | 9.977 | 0.1749 |
| Microprobe | 88 | 0.0149 | 0.1164 | 0.9738 | 0.4752 | 0.003047 |

### Completed C2 population checks

For each mode the same C2 edit supplied a provisional packet and an
accepted 100,000-launch calculation. The full solver retained the original
projection currents. All 64 matched IDs and their screen hit masks agreed.
Counts are actual simulated arrivals. Current uses electron weights.

| Mode | C2 (A) | At specimen | Screen hits | Screen (pA) | Specimen error (pm) | Screen error (nm) |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal | -1.012931116 | 76,584 | 76,584 | 770.247 | 5.684e-05 | 5.032e-05 |
| Microprobe | -7.18443953361 | 87,500 | 87,500 | 1,865.738 | 0.05821 | 3.022e-05 |

The illumination, projector and EELS mesh locks were checked. Their node
counts, partitions and integration grids are unchanged. EELS transport
was outside this screen timing experiment.

## Nanoprobe Normal by drive

| Drive | Radius (A) | Degree | First frames (ms) | Drag P95 / max (ms) | Releases (ms) |
|---|---:|---:|---:|---:|---:|
| C1 | 0.0363716 | 2 | 32.9 / 30.0 / 29.2 | 40.3 / 47.3 | 30.5 / 26.9 / 64.5 |
| C2 | 0.01013 | 2 | 32.3 / 29.1 / 29.4 | 33.5 / 34.8 | 25.9 / 26.9 / 28.0 |
| C3 | 0.0391346 | 4 | 28.6 / 29.3 / 34.6 | 34.9 / 38.8 | 27.3 / 27.2 / 27.6 |
| Mini | 1.3726 | 2 | 30.3 / 31.4 / 33.7 | 39.8 / 54.6 | 41.3 / 27.2 / 32.5 |
| OL | 0.119618 | 4 | 28.1 / 32.6 / 31.0 | 35.4 / 52.9 | 26.5 / 27.2 / 30.8 |
| ADL | 0.0812622 | 2 | 26.7 / 28.5 / 30.6 | 34.1 / 34.5 | 26.4 / 26.8 / 28.3 |
| TL22 | 1.49033 | 4 | 28.4 / 29.5 / 32.0 | 34.9 / 40.3 | 28.3 / 27.4 / 30.0 |
| TL21 | 1.44629 | 4 | 27.9 / 29.5 / 37.5 | 39.3 / 93.6 | 26.3 / 27.5 / 92.9 |
| TL12 | 0.951369 | 4 | 28.0 / 29.7 / 36.6 | 35.0 / 43.5 | 28.0 / 30.4 / 28.0 |
| HP1 | 0.0657614 | 2 | 26.7 / 28.9 / 32.1 | 41.0 / 57.8 | 25.9 / 32.1 / 40.3 |
| HP2 | 0.124028 | 2 | 27.7 / 31.3 / 29.3 | 37.5 / 41.4 | 36.3 / 30.9 / 27.8 |
| HPC X | 0.376981 | 2 | 27.7 / 32.9 / 31.1 | 34.2 / 43.9 | 25.5 / 31.0 / 30.6 |
| HPC Y | 0.154521 | 2 | 28.1 / 29.1 / 30.9 | 34.7 / 50.1 | 25.4 / 26.7 / 27.1 |
| HPOL X | 0.108342 | 2 | 28.5 / 29.6 / 32.5 | 34.5 / 57.1 | 28.0 / 29.8 / 44.0 |
| HPOL Y | 0.328772 | 2 | 30.1 / 28.6 / 36.0 | 37.5 / 55.1 | 25.9 / 27.5 / 26.8 |
| QPOL X | 0.001 | 2 | 25.3 / 29.0 / 30.3 | 50.4 / 54.3 | 26.4 / 26.4 / 51.1 |
| QPOL Y | 0.001 | 2 | 27.7 / 29.1 / 32.8 | 34.2 / 43.3 | 26.1 / 26.7 / 29.1 |
| DL | 0.0675515 | 2 | 25.6 / 27.5 / 29.8 | 31.3 / 33.2 | 23.1 / 24.2 / 30.0 |
| IL | 0.00612604 | 2 | 25.6 / 27.8 / 27.0 | 29.9 / 30.2 | 23.2 / 24.0 / 37.2 |
| P1 | 0.0255416 | 2 | 24.4 / 28.4 / 30.8 | 30.0 / 46.0 | 23.3 / 23.9 / 27.2 |
| P2 | 0.0491392 | 2 | 25.1 / 26.6 / 29.1 | 30.3 / 33.5 | 23.0 / 24.6 / 24.2 |
| Image TL11 | 0.0309275 | 2 | 25.3 / 31.0 / 28.7 | 31.0 / 36.9 | 22.7 / 25.6 / 29.5 |
| Image TL12 | 0.0219374 | 2 | 25.4 / 27.8 / 28.6 | 30.7 / 33.7 | 21.3 / 24.0 / 25.8 |
| Image TL21 | 0.0623791 | 2 | 25.3 / 26.3 / 31.2 | 31.5 / 34.8 | 23.6 / 24.1 / 27.1 |
| Image TL22 | 0.0488514 | 2 | 25.3 / 26.7 / 27.5 | 29.5 / 31.2 | 23.8 / 24.3 / 26.6 |
| Image ADL | 0.0228288 | 2 | 25.2 / 26.5 / 28.3 | 29.0 / 30.6 | 23.5 / 23.9 / 24.9 |
| Image HP1 | 0.0547565 | 2 | 25.2 / 26.6 / 29.4 | 39.7 / 56.1 | 24.3 / 23.7 / 73.3 |
| Image HP2 | 0.0141985 | 2 | 27.5 / 26.8 / 32.4 | 31.2 / 35.4 | 23.1 / 24.3 / 28.1 |
| Image DP X | 0.108243 | 2 | 28.2 / 26.5 / 29.8 | 30.9 / 43.9 | 23.7 / 24.2 / 24.6 |
| Image DP Y | 0.446728 | 2 | 25.2 / 26.1 / 31.7 | 30.1 / 34.7 | 23.1 / 23.8 / 24.3 |
| Image HX1 X | 0.0010677 | 2 | 25.3 / 26.3 / 30.4 | 40.4 / 45.9 | 23.3 / 28.3 / 40.3 |
| Image HX1 Y | 0.001 | 2 | 25.4 / 28.1 / 30.5 | 31.2 / 41.1 | 23.1 / 24.5 / 29.5 |
| Image HX2 X | 0.00722055 | 2 | 25.1 / 27.5 / 29.3 | 31.1 / 31.9 | 24.5 / 23.9 / 30.3 |
| Image HX2 Y | 0.00240552 | 2 | 26.7 / 26.7 / 30.7 | 44.0 / 50.5 | 33.7 / 23.8 / 26.2 |

| Drive | Gesture | First (ms) | Drag intervals | Longest gap (ms) | Release (ms) | Interpolated |
|---|---|---:|---:|---:|---:|---|
| C1 | wide | 31.1 | 18 | 55.4 | 50.8 | yes |
| C2 | wide | 32.4 | 19 | 34.1 | 30.3 | yes |
| OL | wide | 36.6 | 19 | 44.5 | 29.7 | yes |
| ADL | wide | 29.5 | 18 | 46.6 | 49.2 | yes |
| HPOL Y | wide | 29.3 | 19 | 41.3 | 28.7 | yes |
| C1 | stacked | 157.7 | 3 | 83.8 | 86.8 | yes |
| C2 | stacked | 69.0 | 5 | 77.2 | 80.6 | yes |
| OL | stacked | 133.8 | 1 | 130.0 | 171.3 | yes |
| ADL | stacked | 138.8 | 4 | 78.5 | 90.1 | yes |
| HPOL Y | stacked | 68.7 | 6 | 57.9 | 80.2 | yes |

## Microprobe by drive

| Drive | Radius (A) | Degree | First frames (ms) | Drag P95 / max (ms) | Releases (ms) |
|---|---:|---:|---:|---:|---:|
| C1 | 0.0762285 | 4 | 29.2 / 32.6 / 30.8 | 49.5 / 56.2 | 28.5 / 50.3 / 29.0 |
| C2 | 0.0718493 | 4 | 30.2 / 31.7 / 155.0 | 43.3 / 65.5 | 43.7 / 73.3 / 28.1 |
| C3 | 0.033 | 4 | 30.6 / 36.2 / 31.7 | 34.6 / 37.9 | 27.2 / 28.1 / 29.6 |
| Mini | 8.29749 | 4 | 30.2 / 30.3 / 31.2 | 50.0 / 59.8 | 27.2 / 31.8 / 67.9 |
| OL | 0.119618 | 4 | 29.6 / 31.5 / 30.4 | 39.1 / 47.1 | 27.3 / 64.6 / 27.2 |
| DL | 0.00932472 | 2 | 26.5 / 28.7 / 29.9 | 51.3 / 56.1 | 23.9 / 26.3 / 44.0 |
| IL | 0.0341019 | 2 | 26.7 / 26.6 / 31.7 | 49.7 / 52.3 | 24.0 / 25.7 / 51.8 |
| P1 | 0.114845 | 2 | 26.1 / 26.6 / 28.6 | 49.9 / 54.1 | 23.6 / 56.3 / 68.3 |
| P2 | 0.0272098 | 2 | 26.7 / 28.1 / 27.8 | 31.3 / 46.4 | 24.2 / 24.5 / 43.9 |
| Image TL11 | 0.0325356 | 2 | 27.1 / 26.6 / 62.9 | 54.6 / 57.0 | 26.1 / 24.3 / 46.9 |
| Image TL12 | 0.00580735 | 2 | 26.9 / 27.3 / 27.5 | 36.4 / 44.1 | 24.3 / 47.3 / 26.1 |
| Image TL21 | 0.0577653 | 2 | 28.0 / 26.7 / 27.4 | 28.5 / 36.5 | 24.4 / 25.8 / 26.0 |
| Image TL22 | 0.0572846 | 2 | 29.5 / 27.3 / 30.4 | 29.2 / 32.0 | 23.9 / 24.4 / 24.6 |
| Image ADL | 0.0621558 | 2 | 25.9 / 27.2 / 27.7 | 29.3 / 43.2 | 23.7 / 24.8 / 25.2 |
| Image HP1 | 0.001 | 2 | 26.6 / 27.1 / 31.2 | 32.3 / 51.7 | 22.3 / 24.4 / 25.5 |
| Image HP2 | 0.001 | 2 | 26.0 / 26.7 / 31.2 | 31.4 / 38.4 | 24.2 / 24.4 / 24.6 |
| Image DP X | 0.001 | 2 | 25.5 / 26.8 / 26.7 | 29.2 / 33.1 | 23.5 / 24.4 / 28.7 |
| Image DP Y | 0.001 | 2 | 25.4 / 26.9 / 27.3 | 29.1 / 30.5 | 23.4 / 25.1 / 25.0 |
| Image HX1 X | 0.001 | 2 | 26.6 / 27.6 / 27.1 | 29.6 / 57.4 | 21.1 / 24.6 / 28.6 |
| Image HX1 Y | 0.001 | 2 | 26.5 / 27.6 / 27.3 | 41.5 / 51.7 | 25.2 / 43.5 / 24.9 |
| Image HX2 X | 0.001 | 2 | 54.4 / 27.4 / 27.5 | 31.4 / 36.1 | 41.5 / 24.3 / 25.9 |
| Image HX2 Y | 0.001 | 2 | 25.3 / 27.3 / 27.1 | 29.0 / 30.5 | 24.3 / 24.8 / 25.1 |

| Drive | Gesture | First (ms) | Drag intervals | Longest gap (ms) | Release (ms) | Interpolated |
|---|---|---:|---:|---:|---:|---|
| C1 | wide | 32.3 | 19 | 44.4 | 29.5 | yes |
| C2 | wide | 33.7 | 19 | 53.4 | 28.8 | yes |
| OL | wide | 30.6 | 19 | 56.9 | 28.2 | yes |
| C3 | wide | 32.7 | 18 | 68.1 | 44.6 | yes |
| Mini | wide | 31.5 | 19 | 54.2 | 31.7 | yes |
| C1 | stacked | 153.7 | 4 | 52.2 | 104.1 | yes |
| C2 | stacked | 67.5 | 7 | 63.4 | 108.9 | yes |
| OL | stacked | 147.0 | 1 | 124.9 | 163.5 | yes |
| C3 | stacked | 142.2 | 6 | 74.1 | 66.2 | yes |
| Mini | stacked | 65.9 | 7 | 66.5 | 81.7 | yes |
