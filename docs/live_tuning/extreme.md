# FEM live tuning at large current changes

[Controls](README.md) · [Per-gesture data](extreme.json) · [Previous benchmark](wide.md)

## What the user waits for

The initial 100,000-electron run in each mode started at the tip without
a gun or projector session. At the first matched projector packet the
private worker built the column and projector fields and checked all
34 or 22 ranges. This overlapped the full trace. The final approved
relay, landing identity, settings and every display trajectory must agree
before the controller adopts that work. A failed job drops its preflight.

Times below are in seconds. Head start is the time from the last range
check to acceptance of the full population. Capture includes adding all
sliders in the GUI, starting live tuning and waiting for all checks.
Application startup and the original population trace are separate.

| Mode | Worker preparation | Range checks | Background total | Head start | Capture to ready |
|---|---:|---:|---:|---:|---:|
| Nanoprobe | 11.46 | 7.52 | 18.98 | 41.79 | 0.275 |
| Microprobe | 9.72 | 7.80 | 17.52 | 12.76 | 0.205 |

The five-second target was met for the additional wait after Capture.
**The computation itself still exceeds five seconds.** Both initial
sessions overlapped other work on the same host. The worker can also
wait for capacity on an already saturated machine. Empty compiled-code
caches and rebuilding a field basis can take longer.

When a verified result is already open without a prepared worker, the
dock has much less opportunity to overlap the work. These new processes
used the verified unit fields and source data from the fresh runs.
The main sweep and first-plot check were separate starts. Times are in
seconds from Capture, including any remaining work started at dock open.

| Mode | Main ready | Main checks | Main total | Separate first-plot total |
|---|---:|---:|---:|---:|
| Nanoprobe | 8.43 | 7.25 | 15.68 | 15.20 |
| Microprobe | 7.56 | 4.82 | 12.39 | 12.82 |

## CPU load and response

Each group below reports median / P95 / maximum in ms. First runs from
the initial value change to completion of the first distinct plot paint.
Continuous measures gaps between paints while the sliders are held.
Released runs from slider release to the paint containing the final
requested settings. Last gap is the interval between the last two completed
paints. In five gestures an intermediate packet finished painting
after release. These paints do not count towards the in-drag intervals.
For example, the slowest Microprobe release spanned 232.9 ms from
the last pre-release paint to the final one. An intermediate paint
split this span into gaps of 117.6 and 115.2 ms. The final paint
followed release by 155.1 ms.

| Test | Drags | Gaps | CPU | First | Continuous | Released | Last gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 123 | 1033 | 100.0% | 57.7/89.2/148.8 | 33.9/66.6/110.0 | 69.5/98.1/145.5 | 77.8/117.1/191.6 |
| Microprobe | 84 | 877 | 99.9% | 48.6/90.3/112.2 | 28.4/66.8/132.5 | 60.5/103.8/155.1 | 69.3/111.8/126.0 |

| Test | Drags | Gaps | CPU | First | Continuous | Released | Last gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe 1 | 41 | 371 | 100.0% | 57.1/78.4/118.4 | 30.3/61.0/76.8 | 67.5/91.0/145.5 | 76.4/111.0/191.6 |
| Nanoprobe 2 | 41 | 327 | 100.0% | 58.2/90.3/100.2 | 39.7/75.3/110.0 | 73.5/95.3/107.2 | 78.0/115.6/117.1 |
| Nanoprobe 3 | 41 | 335 | 100.0% | 60.7/89.3/148.8 | 32.7/64.6/95.8 | 67.7/101.2/123.6 | 83.4/128.3/140.3 |
| Microprobe 1 | 28 | 272 | 99.6% | 46.6/83.4/112.2 | 26.8/59.8/95.1 | 56.6/92.9/99.1 | 68.5/111.6/119.6 |
| Microprobe 2 | 28 | 313 | 100.0% | 48.2/93.5/97.8 | 29.4/70.8/132.5 | 58.2/103.9/113.4 | 70.1/106.5/126.0 |
| Microprobe 3 | 28 | 292 | 100.0% | 50.8/88.8/97.7 | 28.8/66.8/98.8 | 64.6/130.9/155.1 | 77.6/112.9/117.4 |

| Test | Drags | Gaps | CPU | First | Continuous | Released | Last gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe single | 102 | 908 | 100.0% | 56.2/66.3/90.3 | 32.2/62.2/102.9 | 66.9/97.7/123.6 | 77.1/115.4/140.3 |
| Nanoprobe combined | 21 | 125 | 100.0% | 75.1/118.4/148.8 | 46.5/80.6/110.0 | 75.9/101.2/145.5 | 89.8/135.5/191.6 |
| Nanoprobe all | 3 | 14 | 100.0% | 118.4/145.8/148.8 | 76.6/102.4/110.0 | 96.3/140.6/145.5 | 128.3/185.3/191.6 |
| Microprobe single | 66 | 737 | 99.9% | 46.2/70.8/85.2 | 27.4/52.3/98.8 | 57.0/99.4/145.1 | 68.6/107.0/126.0 |
| Microprobe combined | 18 | 140 | 99.8% | 74.2/100.0/112.2 | 47.2/89.1/132.5 | 70.0/112.1/155.1 | 78.1/115.6/117.4 |
| Microprobe all | 3 | 21 | 99.6% | 97.7/110.7/112.2 | 71.9/95.1/132.5 | 97.5/149.3/155.1 | 101.5/113.9/115.2 |

There were 207 gestures and 1910 continuous intervals.
There were 0 first frames, 0 continuous intervals and 0 release waits
of at least 200 ms in this sweep. Instrument motion is simulated by real
Qt slider signals. These results describe this workstation and workload.
They do not guarantee latency for all currents, machines or load patterns.

### First drag

During development one first drag in Nanoprobe took 230 ms and one
Microprobe refresh gap took 235 ms. The final GUI paints the first
packet before reflowing status text and avoids listing dozens of
currents in a wrapped label. A normal-priority Windows GUI thread may
temporarily run one level higher during active dragging. A 400 ms timer
and preview shutdown restore its priority. Population workers retain
their existing resource limits. Full transport waits while a handle is
held even if a single event-loop turn exceeds 180 ms.

In a fresh window, after checking all ranges without a test edit, 12
CPU loops ran for at least 1.2 s. C1, C2, C3, Mini, OL, Image TL11 and
P2 moved together. C1 in range, C2 at a negative offset and all
controls together followed. A receiver hit curve can disappear if no
displayed electron reaches the detector. In this check the first
paint took 103.5 ms and 117.8 ms respectively.

| Test | Drags | Gaps | CPU | First | Continuous | Released | Last gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 4 | 28 | 100.0% | 83.9/112.8/114.5 | 17.1/75.8/88.5 | 73.4/101.2/104.4 | 107.5/161.6/168.1 |
| Microprobe | 4 | 29 | 100.0% | 79.8/113.9/117.8 | 16.5/90.9/176.9 | 77.2/96.7/99.3 | 98.9/135.6/139.3 |

A second first-use run started a new physical projector solve and
transport from the fresh 100,000-launch specimen records. The first
edit used the original smaller sweep, with the same seven controls at
+1.008% to +1.08% of the reference magnitude, or the minimum span.
The preflight ran during the projection.

| Test | Drags | Gaps | CPU | First | Continuous | Released | Last gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 4 | 20 | 100.0% | 134.0/154.0/156.1 | 17.5/120.2/150.0 | 171.7/198.6/201.2 | 182.0/226.2/230.2 |
| Microprobe | 4 | 25 | 100.0% | 88.0/105.1/107.1 | 16.6/97.1/178.1 | 103.1/114.3/115.4 | 120.4/148.1/152.6 |

The extra Nanoprobe stress run overlapped other jobs. Three logical CPUs
were assigned to the preview at capture. One C2 release took 201.2 ms.
This prompted two changes after the main sweep. The worker reassesses
available capacity 400 ms after projection completes, within the original
limits. If a preview is in flight and a full job has not begun, release
restarts the 180 ms grace period even after a long pause. Neither changes
the active full-job path measured in the three main rounds.

Here are the new first-use runs with those changes. Both repeated the
smaller sweep with 12 load processes. The overlapping background tasks
and available CPU capacity can vary between runs. This is a repeat
measurement. They do not isolate each change's contribution. The
Nanoprobe preview again had three logical CPUs at capture. The C2
release took 111.1 ms. With all 34 controls moving, the last paint
during the drag preceded release by 31.3 ms and the final paint
followed it by 183.0 ms. This left a 214.3 ms gap across release,
so a strict 200 ms bound on all consecutive paints remains unmet.

| Test | Drags | Gaps | CPU | First | Continuous | Released | Last gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 4 | 20 | 100.0% | 117.5/138.3/140.1 | 17.3/115.0/115.0 | 115.5/173.5/183.0 | 174.5/210.0/214.3 |
| Microprobe | 4 | 33 | 100.0% | 80.7/113.4/116.6 | 40.1/91.2/125.2 | 74.1/86.6/88.6 | 81.2/102.6/105.5 |

| Mode | Preparation (s) | Checks (s) | Background (s) | Capture to ready (s) |
|---|---:|---:|---:|---:|
| Nanoprobe | 9.19 | 12.45 | 21.63 | 0.232 |
| Microprobe | 15.20 | 4.97 | 20.18 | 0.212 |

### Limits of a partial preview

The worker follows 16 fixed IDs after checking the 64 full reference
paths. It integrates the nonlinear equations in the combined fields
at the original RK nodes. A winding with an opposite-sign check passing
100 times tighter coordinate and slope tolerances can scale the field
increment by up to 100. Other checked windings retain a limit of 8.
This is a numerical guard on the local field test. It gives no global
error bound on nonlinear trajectories. No trajectory polynomial is
extrapolated. Changes outside those guards may require ordinary tracing.

A known stop terminates a trajectory before the specimen. A trajectory
outside the central field table only has a valid prefix. It is marked
incomplete and awaits full polar transport. Neither class has a
projected ray. The display keeps the full receiver axis and labels any
partial packet. These are previews only. They cannot update the accepted
population, beam current or detector signal.

Of the 207 final preview packets, 10 had at least one off-axis
prefix. The time measurements above include them. The following counts
are only for the 16 displayed IDs. A surviving specimen ray can also
miss the receiver.

| Mode | Round | Controls | Incomplete | Before-specimen stops | Receiver hits |
|---|---:|---|---:|---:|---:|
| Nanoprobe | 2 | C3 | 3 | 0 | 13 |
| Nanoprobe | 2 | C1, C2, C3, Mini, OL | 2 | 5 | 1 |
| Nanoprobe | 2 | C1, C2, C3, OL, Image TL11, P2 | 2 | 5 | 1 |
| Nanoprobe | 2 | All | 10 | 5 | 1 |
| Microprobe | 2 | C1, C2, C3, Mini, OL | 9 | 7 | 0 |
| Microprobe | 2 | C1, C2, C3, OL, Image TL11, P2 | 5 | 7 | 0 |
| Microprobe | 2 | All | 9 | 7 | 0 |
| Microprobe | 3 | C3 | 1 | 0 | 15 |
| Microprobe | 3 | C1, C2, C3, Mini, OL | 13 | 0 | 0 |
| Microprobe | 3 | All | 13 | 0 | 0 |

## Verification

The column, projector and EELS mesh locks and partition checks passed.
The fixed grids, solver step sizes, interpolation rules, materials and
winding placement are unchanged. The EELS detector was outside this
screen experiment. For a repeated round projector solve, the original
five unit loads are reassembled. A private solution requires a matching
mesh, solver, partition, library versions and digest and must pass
the original residual checks for each right-hand side.

In 264 independent settings the reference rebuilt the requested fields
without the display superposition and used the installed transport
kernels. The off-axis replay mask, source IDs, known stop classification,
finite observation spans and receiver hit masks agreed. Off-axis prefixes
were checked only through their verified samples. The maximum absolute
coordinate differences below describe preview fidelity, not probe size.

| Mode | Settings | Column (nm) | Specimen (pm) | Projection (nm) | Hit screen (nm) |
|---|---:|---:|---:|---:|---:|
| Nanoprobe local | 39 | 0.08196 | 0.08372 | 1.579 | 1.579 |
| Nanoprobe extreme | 117 | 0.0004657 | 1.539e-06 | 0.0005615 | 6.176e-06 |
| Microprobe local | 27 | 0.1192 | 0.4096 | 0.6215 | 0.4662 |
| Microprobe extreme | 81 | 0.0004657 | 6.675e-06 | 2.509e-05 | 9.118e-06 |

### Full population checks

The main job changed C1 and C2 together by −14.94 nominal increments
(increasing their magnitudes by 14.94%) and kept the physical projection
settings. The landing records were joined by original electron ID.
All 16 arrival classifications agreed in each mode. Coordinate errors
use the surviving preview IDs. The applied currents were temporary
benchmark settings. The default operating point is unchanged.

| Mode | Baseline screen hits | Adjusted sample | Adjusted screen | Weighted pA | Surviving IDs | Specimen error (pm) | Screen error (nm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 76,584 | 57,724 | 57,724 | 319.655 | 11/16 | 0.004006 | 5.84e-08 |
| Microprobe | 87,500 | 43,694 | 43,694 | 196.529 | 9/16 | 0.01644 | 8.177e-07 |

## Reproduction

- Windows, Xeon w3-2425, 6 cores and 12 logical processors, Python 3.12.10.
  Use the native Qt platform. The real 2350 × 1320 MainWindow was hidden
  with WA_DontShowOnScreen. The timer ended on return from plot painting.
  Input hardware, the window compositor and monitor scanout were excluded.
- Run Plan B in vacuum at 50 mm diffraction to the 3314.15 mm fluorescent
  screen. Use seed 1249 and the 100 µm C2 aperture. Both launches produced
  87,662 gun exits. Use a current half-span of 30% or at least 30 mA in
  the stress test, with 5000 ticks from center to each endpoint.
- After every range is checked, start a C1 and C2 job at −2490 ticks.
  At the first 4096-electron column batch, return the preview to center.
  Ten CPU loops ran during round one. Add a single-threaded 512 × 512
  matrix product job for each subsequent round. Each measured gesture
  had a full job active. Other numerical tasks overlapped parts of the runs.
- Visit all drives in GUI order, reverse order and a NumPy default_rng(168)
  permutation. Then visit the combinations listed below. Move all linked
  sliders in the same event-loop turn. Use 21 values with a requested
  12 ms event loop after each except the last. Start at 1500, −2170 and
  4140 ticks with increments of 12, −16 and −20. The first all-control
  sweep starts at 1560 with steps of −5. Release immediately after the
  last change. Require the final packet and its completed paint, reset
  to center, and repeat. After the last round restore the C1/C2 job and
  let the full trace finish without the synthetic load.
- In extreme.json, main kind values 0–2 identify the three rounds.
  frames_ms is relative to the first change, ending with the release
  paint. The separate first-plot records use kind 0–3 in gesture order.
  Verification entries contain drive names, normalized offset, specimen
  arrivals, pending paths, hits and four errors in table order. Group 3 is
  a specimen arrival, 6 is intercepted and 7 is incomplete.

## Maximum times by winding or combination

| Mode | Control | First | Continuous | Released | Last gap |
|---|---|---:|---:|---:|---:|
| Nanoprobe | C1 | 60.7 | 79.1 | 107.2 | 108.1 |
| Nanoprobe | C2 | 65.2 | 48.0 | 91.0 | 115.7 |
| Nanoprobe | C3 | 78.9 | 102.9 | 108.8 | 124.7 |
| Nanoprobe | Mini | 63.6 | 65.7 | 77.0 | 91.9 |
| Nanoprobe | OL | 90.3 | 95.8 | 123.6 | 140.3 |
| Nanoprobe | ADL | 63.5 | 86.4 | 98.0 | 101.3 |
| Nanoprobe | TL22 | 64.6 | 64.9 | 85.2 | 86.1 |
| Nanoprobe | TL21 | 82.1 | 55.7 | 76.4 | 84.3 |
| Nanoprobe | TL12 | 60.9 | 61.4 | 77.1 | 101.7 |
| Nanoprobe | HP1 | 61.1 | 81.2 | 86.7 | 101.9 |
| Nanoprobe | HP2 | 64.6 | 68.4 | 82.4 | 83.4 |
| Nanoprobe | HPC X | 61.7 | 62.0 | 85.2 | 111.0 |
| Nanoprobe | HPC Y | 65.9 | 70.9 | 79.8 | 80.7 |
| Nanoprobe | HPOL X | 64.0 | 66.3 | 98.2 | 99.0 |
| Nanoprobe | HPOL Y | 62.4 | 102.3 | 82.7 | 85.5 |
| Nanoprobe | QPOL X | 60.7 | 72.8 | 74.6 | 110.6 |
| Nanoprobe | QPOL Y | 66.3 | 77.2 | 75.0 | 82.1 |
| Nanoprobe | DL | 49.5 | 62.2 | 54.7 | 63.2 |
| Nanoprobe | IL | 46.6 | 47.3 | 79.3 | 117.1 |
| Nanoprobe | P1 | 47.9 | 71.0 | 74.1 | 102.3 |
| Nanoprobe | P2 | 46.2 | 58.4 | 75.0 | 59.4 |
| Nanoprobe | Image TL11 | 48.8 | 70.8 | 63.6 | 77.8 |
| Nanoprobe | Image TL12 | 53.1 | 76.6 | 70.8 | 71.9 |
| Nanoprobe | Image TL21 | 48.6 | 69.6 | 69.4 | 70.5 |
| Nanoprobe | Image TL22 | 48.6 | 83.7 | 54.7 | 83.4 |
| Nanoprobe | Image ADL | 46.1 | 68.7 | 51.3 | 54.0 |
| Nanoprobe | Image HP1 | 45.2 | 65.4 | 66.0 | 68.5 |
| Nanoprobe | Image HP2 | 47.5 | 58.5 | 66.4 | 69.0 |
| Nanoprobe | Image DP X | 46.0 | 71.4 | 78.3 | 93.5 |
| Nanoprobe | Image DP Y | 45.3 | 51.5 | 101.6 | 116.6 |
| Nanoprobe | Image HX1 X | 45.9 | 66.9 | 65.1 | 67.9 |
| Nanoprobe | Image HX1 Y | 46.7 | 49.1 | 52.7 | 53.7 |
| Nanoprobe | Image HX2 X | 46.0 | 66.8 | 61.8 | 77.9 |
| Nanoprobe | Image HX2 Y | 57.7 | 60.9 | 52.9 | 55.6 |
| Nanoprobe | C1, C2 | 66.6 | 75.2 | 77.2 | 90.1 |
| Nanoprobe | C1, C2, C3, Mini, OL | 89.1 | 75.4 | 101.2 | 127.8 |
| Nanoprobe | C2, ADL, HPOL Y, QPOL X | 75.5 | 81.0 | 76.5 | 90.3 |
| Nanoprobe | DL, IL, P1, P2 | 63.2 | 50.2 | 70.4 | 71.0 |
| Nanoprobe | Image TL11, Image TL12, Image HP1, Image HX1 X | 53.0 | 70.2 | 58.5 | 62.3 |
| Nanoprobe | C1, C2, C3, OL, Image TL11, P2 | 109.2 | 88.5 | 93.5 | 135.5 |
| Nanoprobe | All | 148.8 | 110.0 | 145.5 | 191.6 |
| Microprobe | C1 | 67.8 | 84.0 | 88.0 | 104.2 |
| Microprobe | C2 | 68.1 | 69.5 | 99.8 | 100.8 |
| Microprobe | C3 | 85.2 | 98.8 | 145.1 | 119.6 |
| Microprobe | Mini | 71.2 | 64.0 | 76.1 | 92.4 |
| Microprobe | OL | 73.7 | 67.7 | 113.4 | 126.0 |
| Microprobe | DL | 53.1 | 58.4 | 79.0 | 80.1 |
| Microprobe | IL | 53.5 | 72.3 | 71.8 | 99.6 |
| Microprobe | P1 | 48.6 | 66.5 | 65.5 | 80.1 |
| Microprobe | P2 | 47.6 | 51.2 | 70.0 | 79.0 |
| Microprobe | Image TL11 | 61.5 | 68.6 | 77.2 | 78.5 |
| Microprobe | Image TL12 | 47.9 | 86.6 | 107.1 | 107.9 |
| Microprobe | Image TL21 | 47.5 | 65.3 | 90.2 | 104.0 |
| Microprobe | Image TL22 | 46.0 | 67.7 | 64.3 | 68.5 |
| Microprobe | Image ADL | 63.4 | 59.2 | 80.1 | 83.2 |
| Microprobe | Image HP1 | 45.9 | 49.0 | 66.4 | 68.6 |
| Microprobe | Image HP2 | 48.5 | 60.6 | 57.1 | 75.7 |
| Microprobe | Image DP X | 49.0 | 53.9 | 45.6 | 58.3 |
| Microprobe | Image DP Y | 45.8 | 45.5 | 56.9 | 71.9 |
| Microprobe | Image HX1 X | 45.8 | 59.5 | 72.9 | 87.2 |
| Microprobe | Image HX1 Y | 44.5 | 58.2 | 77.9 | 78.8 |
| Microprobe | Image HX2 X | 47.2 | 59.0 | 66.1 | 93.6 |
| Microprobe | Image HX2 Y | 56.5 | 65.3 | 44.2 | 47.1 |
| Microprobe | C1, C2 | 63.0 | 73.4 | 73.5 | 87.3 |
| Microprobe | C1, C2, C3, Mini, OL | 87.5 | 110.6 | 99.1 | 112.0 |
| Microprobe | DL, IL, P1, P2 | 75.7 | 49.7 | 75.9 | 76.6 |
| Microprobe | Image TL11, Image TL12, Image HP1, Image HX1 X | 71.3 | 69.8 | 58.0 | 59.0 |
| Microprobe | C1, C2, C3, OL, Image TL11, P2 | 97.8 | 101.2 | 104.5 | 117.4 |
| Microprobe | All | 112.2 | 132.5 | 155.1 | 115.2 |
