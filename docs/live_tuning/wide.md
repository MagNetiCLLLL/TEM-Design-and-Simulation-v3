# FEM live tuning outside the local range

[Controls](README.md) · [Per-gesture data](wide.json) · [Earlier measurements](response.md)

## Results

The main sweep used a native Windows Qt window, 100,000 launches, a full
population job and 10–12 load processes. All 207 gestures stayed below
200 ms on this workstation. Each mode had three rounds of single-drive
edits outside the fitted trajectory range, followed in each round by
simultaneous changes to several controls, including every drive at once.

Times are median / P95 / maximum in ms. First starts at the first slider
change and ends on completion of the first distinct plot paint. Drag gap
measures intervals between successive in-drag paints. Release runs from
slider release to the completed paint with the final serial and all
requested settings. Final gap spans the last drag paint to that final
paint, including the time before release.

| Mode or group | Drags | CPU | First | Drag gap | Gaps | Release | Final gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 123 | 99.8% | 77.0/97.4/125.8 | 49.9/72.8/94.9 | 464 | 75.6/115.3/123.1 | 94.2/126.5/137.3 |
| Microprobe | 84 | 100.0% | 69.6/102.7/130.8 | 49.4/82.3/112.9 | 315 | 84.9/125.6/150.5 | 96.4/142.8/171.6 |

| Mode or group | Drags | CPU | First | Drag gap | Gaps | Release | Final gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe single | 102 | 99.8% | 74.4/90.3/103.7 | 49.0/67.0/86.0 | 380 | 72.9/114.3/121.6 | 93.5/120.8/137.3 |
| Nanoprobe combined | 21 | 99.9% | 86.6/111.3/125.8 | 60.3/83.4/94.9 | 84 | 88.8/115.4/123.1 | 107.6/128.0/130.0 |
| Nanoprobe all at once | 3 | 100.0% | 111.3/124.4/125.8 | 76.2/90.4/92.4 | 11 | 93.0/98.6/99.2 | 118.8/123.7/124.3 |
| Microprobe single | 66 | 100.0% | 67.6/92.5/108.6 | 48.7/67.9/103.1 | 251 | 80.6/118.2/126.6 | 93.3/124.9/144.6 |
| Microprobe combined | 18 | 100.0% | 88.4/123.9/130.8 | 65.5/98.9/112.9 | 64 | 104.6/139.0/150.5 | 123.2/160.6/171.6 |
| Microprobe all at once | 3 | 100.0% | 114.8/121.9/122.7 | 94.7/106.5/112.9 | 11 | 134.9/136.8/137.0 | 158.6/170.3/171.6 |

| Mode or group | Drags | CPU | First | Drag gap | Gaps | Release | Final gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe 1 | 41 | 99.5% | 72.5/93.8/109.6 | 48.5/70.8/85.4 | 152 | 73.5/99.2/115.4 | 92.9/118.3/134.9 |
| Nanoprobe 2 | 41 | 100.0% | 79.9/95.4/111.3 | 49.9/76.4/86.0 | 144 | 78.0/111.9/121.6 | 94.2/127.6/137.3 |
| Nanoprobe 3 | 41 | 100.0% | 80.8/103.7/125.8 | 51.1/71.5/94.9 | 168 | 77.4/118.6/123.1 | 97.4/124.3/127.5 |
| Microprobe 1 | 28 | 100.0% | 67.9/102.7/108.6 | 48.6/71.7/92.8 | 99 | 87.3/126.0/150.5 | 97.7/148.1/154.0 |
| Microprobe 2 | 28 | 100.0% | 70.0/93.0/122.7 | 49.7/81.0/100.1 | 105 | 88.0/124.2/134.9 | 94.7/131.6/171.6 |
| Microprobe 3 | 28 | 100.0% | 72.6/107.2/130.8 | 49.8/89.4/112.9 | 111 | 83.2/118.4/137.0 | 96.9/129.2/158.6 |

The first version of the optimization had a 210.9 ms release with all
34 Nanoprobe drives moving. Overlapping projector field assembly with
column transport and fusing scratch resets with additions reduced the
worst release in the repeated Nanoprobe sweep to 123.1 ms.

## Startup

The previous build was 69eb1d7. Ready and Check are sequential times in
seconds from Capture to the first numerical preview capability and then
through all selected range checks. The comparison uses their sum. The
last column includes the head start from opening the live dock, before
Capture, in the current run.

| Mode | Previous total | Ready | Check | Total | Reduction | From dock open |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 24.23 | 8.67 | 7.54 | 16.22 | 33.1% | 17.44 |
| Microprobe | 21.57 | 8.12 | 5.06 | 13.18 | 38.9% | 14.25 |

These are new preview processes with a verified session and compiled
kernels available. Starting the application, solving the original fields
and waiting for initial CPU admission on an already saturated system are
outside the timed drag test. A separate Nanoprobe startup after changing
the compiled modules and while other jobs were active took 13.48 s to
ready plus 9.50 s for the checks. A computer without compiled kernels
can take longer.

### First use of the plot

A separate fresh window in each mode began with 12 load processes and
no previous slider edit. Its first gesture changed C1, C2, C3, Mini, OL,
Image TL11 and P2 together beyond the local interval. The first paints
took 174.7 ms and 197.2 ms respectively. The same axes were retained.
C1 within range, C2 outside range and all controls together followed.
No running population job was required for this separate startup check.
These eight additional gestures are summarized below.

| Mode or group | Drags | CPU | First | Drag gap | Gaps | Release | Final gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanoprobe | 4 | 100.0% | 109.2/166.0/174.7 | 44.6/117.2/138.9 | 29 | 96.1/119.5/120.7 | 122.2/135.0/136.7 |
| Microprobe | 4 | 100.0% | 141.1/189.0/197.2 | 59.1/150.6/197.7 | 29 | 96.9/107.0/107.7 | 125.9/145.7/147.9 |

The main sweep and the separate first-use test have different starting
conditions. Neither constitutes a latency guarantee. Startup, unprepared
windings, aperture losses, fallback transport and other hardware can
change the response. A preview never supplies population counts.

## Method

The parent window can start preparation on showing the live dock with
an accepted result. Source setup overlaps the projector solve. Only
the read-only preview reuses the installed wall radii after checking
the solver, numerical library, grid, physical inputs, dimensions and
digest. Full jobs always assemble mechanical stops. A mismatch forces
a rebuild. The worker verifies all original matched paths, then keeps
the 16 displayed IDs for an open beam. It retains the complete input
packet when the initial detector has misses.

Single-drive estimates remain bounded by tested current intervals.
A signed field increment measured at one endpoint must reproduce a
separate numerical trace at the opposite endpoint. The worker can then
combine checked column Taylor coefficients, radial flux polynomials and
multipole samples at every original RK node. This uses the installed
linear magnetic model. The nonlinear rays are integrated through the
combined field. OL updates both sides together. No trajectory polynomial
is extrapolated. The worker restores scratch from a fixed capture so
edits cannot accumulate drift. Changed field blocks have a 256 MiB
budget in addition to scratch and trajectory tables. Missing terms,
excessive scaling (over eight times a checked field increment) or a
failed numerical guard can require ordinary tracing or a new set of IDs.

Illumination, projector and EELS mesh locks passed. Node coordinates,
connectivity, material partitions and RK grids are unchanged. The
receiver in this experiment was the fluorescent screen, without EELS.

### Repeat the timing protocol

- Use Windows, Python 3.12.10, Xeon w3-2425, six cores and twelve logical
  processors. The 2350 × 1320 MainWindow was hidden with WA_DontShowOnScreen
  and used the Windows Qt platform. Timer endpoints came from returning
  plot paint events. Physical monitor scanout and input hardware are excluded.
- Open a verified Plan B vacuum result, seed 1249, 100,000 launches, 87,662
  gun exits, 100 µm C2, 50 mm diffraction and a screen at 3314.15 mm.
  Capture all controls. Use twice the normal half-span for each slider,
  2% of the absolute current or 2 mA minimum, with 5,000 ticks per half.
  Wait for all checks before starting the timed gestures.
- Start a real C2, C3 and Mini adjustment at +9 ticks. After 4096 column
  electrons, return the display to center. Ten ordinary CPU loops ran in
  round 1. Add one and then two single-threaded 512 × 512 matrix product
  loops in rounds 2 and 3. Other numerical jobs overlapped some tests.
  CPU is the mean system utilization during the measured gestures.
- Use the actual Qt slider down, value and release signals. Visit single
  controls in panel order, reverse order and a NumPy default_rng(168)
  permutation. The three tick sequences start at 2520, −2520 and 2710
  with steps 16, −10 and −10, using 18, 18 and 19 changes respectively.
  Grouped gestures use 19 changes from 10, −50 and 50 with steps 20, −100
  and 120. Move all members in the same event, request 12 ms of event
  processing between changes, and release immediately after the final
  change. Verify the center after every gesture. Let the +9 tick update
  finish once the load processes are stopped.
- In wide.json the main kind values 0–2 are round indices. frames_ms is
  relative to the first edit and ends with the release paint. change
  records whether incident and projected coordinates changed. The
  separate first_plot_check uses kind values 0–3 in gesture order.

## Independent numerical checks

For each winding, compare at −0.83 and +0.37 fitted radii and outside
at −1.08 and +1.12 radii. Mixed checks use five groups at four offsets
(−0.2, +0.4, −0.8 and +0.87 radii). All 264 checks matched IDs and
receiver hit masks. Entries below are maximum absolute coordinate
differences. In the JSON each check stores the control or group, radius
in A (zero marks a group), signed fraction and four errors in column order.

| Mode and case | Settings | Incident (nm) | Specimen (pm) | Projected (nm) | Screen (nm) |
|---|---:|---:|---:|---:|---:|
| Nanoprobe local | 68 | 0.08196 | 0.08373 | 5.534 | 5.532 |
| Nanoprobe outside | 68 | 0.0004657 | 2.22e-07 | 5.773e-08 | 5.773e-08 |
| Nanoprobe mixed | 20 | 2.274e-07 | 0 | 1.119e-07 | 1.119e-07 |
| Microprobe local | 44 | 0.1192 | 0.4366 | 0.6215 | 0.4662 |
| Microprobe outside | 44 | 7.276e-06 | 0 | 3.876e-07 | 3.876e-07 |
| Microprobe mixed | 20 | 5.821e-05 | 0 | 2.454e-07 | 2.454e-07 |

### Full confirmation of C2, C3 and Mini

The accepted jobs held all projector settings. For each mode all 16
preview IDs matched the full landing and screen records. Detector
current is the sum of individual arrival weights. Comparison to the
full landing states includes the displayed coordinate rounding.

| Mode | Specimen | Screen hits | Screen (pA) | Specimen error (pm) | Screen error (nm) |
|---|---:|---:|---:|---:|---:|
| Nanoprobe | 76,584 | 76,584 | 770.247 | 1.848e-05 | 6.278e-08 |
| Microprobe | 87,500 | 87,500 | 1,865.738 | 0.02571 | 2.093e-07 |

## Individual timings

The three individual first and release values below are in round order.
The two maximum gaps include all rounds.

## Nanoprobe by control

| Drive or group | First (ms) | Maximum drag gap (ms) | Release (ms) | Maximum final gap (ms) |
|---|---:|---:|---:|---:|
| C1 | 94.2 / 82.0 / 87.3 | 73.8 | 89.0 / 113.2 / 100.4 | 127.6 |
| C2 | 93.3 / 84.4 / 97.6 | 67.6 | 91.1 / 91.7 / 114.4 | 127.5 |
| C3 | 65.8 / 85.7 / 81.5 | 64.6 | 84.0 / 58.8 / 87.6 | 103.7 |
| Mini | 78.1 / 84.7 / 83.6 | 77.7 | 79.8 / 78.5 / 72.9 | 106.3 |
| OL | 86.9 / 89.1 / 80.8 | 86.0 | 96.7 / 121.6 / 93.3 | 137.3 |
| ADL | 83.0 / 84.1 / 80.9 | 62.2 | 84.0 / 58.3 / 89.8 | 104.5 |
| TL22 | 77.1 / 80.0 / 87.3 | 70.7 | 61.1 / 101.2 / 75.6 | 103.6 |
| TL21 | 77.1 / 80.7 / 103.7 | 63.5 | 72.5 / 95.6 / 96.9 | 99.4 |
| TL12 | 76.1 / 80.6 / 81.0 | 62.1 | 58.5 / 80.7 / 118.6 | 119.6 |
| HP1 | 77.2 / 79.9 / 80.1 | 70.7 | 78.6 / 58.0 / 62.2 | 101.6 |
| HP2 | 77.7 / 82.9 / 83.3 | 63.1 | 88.3 / 66.6 / 92.6 | 119.9 |
| HPC X | 77.0 / 82.6 / 82.6 | 67.6 | 74.6 / 98.0 / 117.6 | 120.8 |
| HPC Y | 77.0 / 83.2 / 82.7 | 67.5 | 57.3 / 78.0 / 103.6 | 118.5 |
| HPOL X | 59.1 / 79.3 / 81.4 | 66.5 | 80.6 / 78.0 / 91.1 | 106.0 |
| HPOL Y | 75.9 / 81.9 / 85.6 | 70.9 | 73.5 / 93.5 / 82.5 | 113.6 |
| QPOL X | 77.0 / 90.4 / 85.7 | 61.4 | 100.1 / 61.1 / 121.4 | 122.8 |
| QPOL Y | 77.0 / 95.4 / 87.2 | 64.7 | 67.9 / 78.6 / 117.4 | 120.7 |
| DL | 68.2 / 70.1 / 73.9 | 52.3 | 93.3 / 75.5 / 85.2 | 100.7 |
| IL | 72.5 / 66.8 / 65.7 | 54.0 | 69.0 / 71.2 / 59.7 | 73.6 |
| P1 | 68.0 / 69.7 / 70.2 | 54.7 | 91.4 / 73.4 / 44.7 | 94.2 |
| P2 | 65.6 / 65.8 / 66.9 | 49.4 | 56.7 / 46.2 / 60.2 | 75.3 |
| Image TL11 | 63.4 / 66.2 / 65.9 | 52.4 | 55.0 / 57.3 / 66.1 | 93.7 |
| Image TL12 | 63.8 / 67.3 / 70.5 | 52.7 | 43.5 / 70.6 / 60.3 | 74.9 |
| Image TL21 | 65.6 / 68.3 / 69.1 | 50.1 | 56.9 / 79.1 / 79.5 | 95.4 |
| Image TL22 | 65.2 / 65.6 / 74.9 | 80.0 | 52.7 / 59.0 / 49.6 | 73.2 |
| Image ADL | 64.4 / 65.7 / 68.9 | 51.0 | 88.8 / 91.3 / 72.8 | 93.8 |
| Image HP1 | 42.4 / 64.1 / 65.2 | 49.0 | 65.6 / 88.1 / 56.4 | 90.6 |
| Image HP2 | 62.0 / 63.4 / 69.1 | 48.7 | 40.6 / 87.3 / 51.8 | 89.9 |
| Image DP X | 63.2 / 73.2 / 64.2 | 50.6 | 65.2 / 42.6 / 49.2 | 75.3 |
| Image DP Y | 62.2 / 63.6 / 64.5 | 52.3 | 52.2 / 58.8 / 59.8 | 76.5 |
| Image HX1 X | 62.2 / 81.3 / 64.6 | 55.2 | 40.1 / 70.0 / 44.9 | 85.7 |
| Image HX1 Y | 62.8 / 63.9 / 66.5 | 60.4 | 52.3 / 72.5 / 41.9 | 75.4 |
| Image HX2 X | 62.0 / 63.3 / 69.1 | 51.1 | 55.8 / 53.1 / 72.5 | 82.4 |
| Image HX2 Y | 62.3 / 57.9 / 65.8 | 51.0 | 51.5 / 50.1 / 66.3 | 69.3 |
| C1 + C2 | 82.0 / 65.7 / 83.7 | 77.6 | 85.3 / 111.9 / 98.9 | 114.9 |
| C1 + C2 + C3 + Mini + OL | 86.6 / 92.4 / 91.7 | 94.9 | 115.4 / 97.0 / 88.8 | 130.0 |
| C2 + ADL + HPOL Y + QPOL X | 85.9 / 91.5 / 89.6 | 69.4 | 79.2 / 88.2 / 123.1 | 128.0 |
| DL + IL + P1 + P2 | 52.2 / 53.8 / 65.3 | 64.2 | 65.6 / 52.2 / 58.2 | 74.8 |
| Image TL11 + Image TL12 + Image HP1 + Image HX1 X | 71.3 / 72.5 / 73.5 | 55.2 | 89.6 / 64.8 / 54.3 | 92.9 |
| C1 + C2 + C3 + OL + Image TL11 + P2 | 93.8 / 105.7 / 106.5 | 77.2 | 89.1 / 96.7 / 82.6 | 124.8 |
| All 34 | 109.6 / 111.3 / 125.8 | 92.4 | 99.2 / 93.0 / 77.4 | 124.3 |

## Microprobe by control

| Drive or group | First (ms) | Maximum drag gap (ms) | Release (ms) | Maximum final gap (ms) |
|---|---:|---:|---:|---:|
| C1 | 80.4 / 84.1 / 86.6 | 81.4 | 104.2 / 94.2 / 106.2 | 144.6 |
| C2 | 99.9 / 84.6 / 86.3 | 68.2 | 95.5 / 82.9 / 106.0 | 122.3 |
| C3 | 102.7 / 80.8 / 86.2 | 103.1 | 93.7 / 119.7 / 119.6 | 122.3 |
| Mini | 79.7 / 90.9 / 82.9 | 81.2 | 118.4 / 117.7 / 116.0 | 120.9 |
| OL | 108.6 / 82.6 / 93.0 | 69.5 | 100.0 / 126.6 / 83.2 | 127.6 |
| DL | 70.9 / 73.0 / 72.3 | 52.9 | 96.4 / 87.9 / 84.5 | 127.8 |
| IL | 68.8 / 67.9 / 74.6 | 55.4 | 77.8 / 79.0 / 63.6 | 93.2 |
| P1 | 66.8 / 70.6 / 84.4 | 52.4 | 81.1 / 93.2 / 83.2 | 98.7 |
| P2 | 66.6 / 67.4 / 67.5 | 52.3 | 78.3 / 76.6 / 66.4 | 93.7 |
| Image TL11 | 64.4 / 68.9 / 80.4 | 51.6 | 73.6 / 88.2 / 78.0 | 93.5 |
| Image TL12 | 66.9 / 66.5 / 68.8 | 80.3 | 76.3 / 66.5 / 89.0 | 94.1 |
| Image TL21 | 68.9 / 65.9 / 67.1 | 77.0 | 67.7 / 67.6 / 70.2 | 97.6 |
| Image TL22 | 66.2 / 69.4 / 69.7 | 79.2 | 80.0 / 76.1 / 77.3 | 94.5 |
| Image ADL | 66.9 / 68.4 / 66.2 | 50.2 | 99.5 / 63.6 / 67.5 | 114.5 |
| Image HP1 | 66.0 / 67.2 / 67.0 | 67.5 | 87.4 / 88.2 / 75.3 | 91.1 |
| Image HP2 | 63.8 / 66.6 / 64.3 | 84.4 | 63.1 / 88.7 / 62.7 | 91.2 |
| Image DP X | 61.9 / 63.7 / 66.0 | 77.2 | 75.7 / 84.2 / 74.8 | 91.2 |
| Image DP Y | 62.0 / 65.1 / 66.5 | 51.7 | 76.2 / 62.7 / 63.5 | 91.5 |
| Image HX1 X | 64.0 / 65.2 / 64.8 | 49.4 | 73.2 / 109.1 / 65.0 | 111.7 |
| Image HX1 Y | 63.9 / 64.8 / 66.2 | 68.4 | 79.7 / 75.2 / 85.3 | 113.6 |
| Image HX2 X | 64.5 / 68.9 / 67.8 | 68.0 | 107.8 / 76.6 / 89.8 | 110.4 |
| Image HX2 Y | 61.9 / 76.2 / 64.8 | 52.7 | 95.0 / 65.3 / 77.9 | 109.4 |
| C1 + C2 | 102.7 / 82.9 / 86.1 | 67.0 | 83.7 / 107.2 / 112.0 | 125.9 |
| C1 + C2 + C3 + Mini + OL | 88.3 / 93.3 / 130.8 | 98.9 | 88.1 / 103.3 / 113.6 | 132.5 |
| DL + IL + P1 + P2 | 77.6 / 81.3 / 83.7 | 78.6 | 87.3 / 96.2 / 95.7 | 111.0 |
| Image TL11 + Image TL12 + Image HP1 + Image HX1 X | 73.0 / 73.4 / 73.0 | 79.6 | 112.6 / 66.6 / 69.7 | 116.1 |
| C1 + C2 + C3 + OL + Image TL11 + P2 | 88.4 / 92.4 / 93.2 | 92.8 | 150.5 / 92.3 / 105.9 | 154.0 |
| All 22 | 98.9 / 122.7 / 114.8 | 112.9 | 130.1 / 134.9 / 137.0 | 171.6 |
