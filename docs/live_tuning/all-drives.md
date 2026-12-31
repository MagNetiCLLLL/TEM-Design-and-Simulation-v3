# Plan B FEM live tuning by winding

Use [Live tuning](README.md) after a successful linear B projection.
[Per-gesture data and full-population checks](all-drives.json) include
the requested current, actual paint timestamps relative to the first
slider change, time of release, paint cost, CPU utilization and whether
the illumination and projection trajectories changed.

## Native Windows GUI response

Intel Xeon w3-2425, 6 cores and 12 logical CPUs, Python 3.12, Windows Qt.
One hidden 2350 × 1320 MainWindow ran at a time. A verified Plan B vacuum
session supplied 100,000 launches, seed 1249, 87,662 gun exits, a 100 µm
C2 aperture, 50 mm diffraction and a fluorescent screen 3314.15 mm from
the tip. The existing verified unit fields and gun exits were available.
These are warm timings after preparation. No screen scanout was timed.

All times are milliseconds. The summary gives median / P95 / maximum.
Values below 100 ms count as meeting the 200 ms upper target. The
per-drive tables give both individual releases. Two gestures per winding
cannot establish a latency guarantee.

| Mode | CPU | First new frame | Drag interval | ≤200 ms | Release | ≤200 ms |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal | 97.1% | 148.9 / 201.4 / 243.5 | 88.6 / 129.6 / 164.0 | 380/380 | 155.8 / 204.5 / 239.5 | 63/68 |
| Microprobe | 96.5% | 111.0 / 179.8 / 232.8 | 59.2 / 103.7 / 151.4 | 470/470 | 112.9 / 180.7 / 195.8 | 44/44 |

The test captured all available currents together, added every slider
with its default range and waited for the preview worker. A separate
C2 edit started a full population job. After the first 4096-electron
column batch the test returned the display to the captured settings
and started nine ordinary CPU load processes. 112 of 112 measured
gestures began while the full job was active. The stress job was
cancelled after the measurements. The independent full confirmations
below ran to completion.

Each winding was scrolled into view and moved out and back with real Qt
slider press, value change and release signals. The outbound offsets
were +1 through +34 ticks, the return offsets +33 through +1. Each
tick except the last allowed a requested 12 ms Qt event loop turn.
The final tick immediately preceded release. Each pair ended with a
separate unmeasured reset to the exact captured current. The checks
required one changed drive and, for every projection-only adjustment,
unchanged upstream coordinates. Every winding changed the recorded
downstream paths except for the two very small Microprobe DP trims
discussed below. Resets
had to reproduce both trajectory arrays.

The first-frame timer starts at the first slider change. Drag intervals
use consecutive distinct packets painted while the slider is down.
Release runs from slider up through completion of the actual ray plot
paint for the final serial. Intermediate or superseded replies cannot
end the timer. CPU is the mean of per-gesture system samples. A missing
interval means fewer than two completed intermediate frames, never a
zero-time refresh.

An earlier contention test overlapped multiple independent computations
and ten CPU load processes. The Nanoprobe display worker started with
two CPUs. Its 68 releases measured 244.6 / 397.8 / 434.1 ms. That run used shorter
gestures and preceded the final field-update changes. It illustrates the
effect of competing work and is excluded from the one-window measurements.

## Microprobe dodecapole sensitivity

The Microprobe diffraction relay starts at zero DP current. For each
of DP X and DP Y the two releases above used +6.8 µA and +0.2 µA.
The new commands produced new field coefficients and completed new
paints. At these settings the coordinates of the 64 close-to-axis rays
were numerically identical to the original ones. The leading transverse
term varies with the fifth power of displacement. This is a weak test
of the dodecapole, even though it exercises the command and paint path.

A separate sweep of each quadrature changed the computed coordinates at
10 mA, 1 A and 25 A. At 25 A the maximum coordinate changes along the
rays were 1.0945 × 10⁻⁹ mm (X) and 1.0937 × 10⁻⁹ mm (Y). Both at 6.8 µA
and 25 A, the reassembled field, multipoles, RK coefficients, identified
trajectories and hit flags matched an independent full rebuild byte for
byte. These are numerical sensitivity checks, not an operating point
recommendation or evidence of a visible spot displacement.

A second 100,000-launch GUI run tested both DP controls with a
temporary ±50 A slider range. Both produced different downstream
coordinates at +25 A and +0.25 A while preserving all upstream coordinates.
Release times were 134.4 and 122.0 ms for X and 137.9 and 108.6 ms for Y.
These four additional gestures are separate from the default-range table.

## Physical checks

| Mode and edits | Specimen | Screen hits | Screen pA | Status |
|---|---:|---:|---:|---|
| Nanoprobe Normal initial | 76,584 | 76,584 | 770.246972 | PASS |
| Nanoprobe Normal objective | 76,584 | 76,584 | 770.246972 | MEASURED |
| Nanoprobe Normal corrector | 76,584 | 76,584 | 770.246972 | MEASURED |
| Microprobe initial | 87,500 | 87,500 | 1865.737699 | PASS |
| Microprobe objective | 87,500 | 87,500 | 1865.737699 | MEASURED |
| Microprobe corrector | 87,500 | 87,500 | 1865.737699 | MEASURED |

The initial rows are the verified starting populations. The objective
test then changed OL (+2 slider ticks), Mini (+3) and C3 (+4) together,
plus TL21 (+3), HP2 (+2) and HPOL Y (+5) for Nanoprobe. Both series packs
and the post-field used the same OL current. DL, IL, P1 and P2 were held.
The corrector test then changed Image TL11 (+5), HP1 (+3), HX1 X (+3)
and DP Y (+4), preserving those objective settings and the SHA-256 of
the incident landing file. Each count is a traced particle count. The
current sums the angular quadrature weights of actual screen hits.

For both edits in both modes, all 64 matched electron IDs, incident and
projected coordinates and hit flags agreed exactly with the full runs.
The final preview build also replayed these settings against the same
arrays. Manual measurements do not certify conjugacy or resolution.
The display paths do not supply a detector count. Full population
transport runs asynchronously, outside the 200 ms preview target.
The four GUI confirmations took 145.84 and 104.48 s for Nanoprobe and
134.42 and 32.88 s for Microprobe, respectively. These runs included
concurrent work and some fresh unit-field preparations. They were run
separately from the single-window drag timing and are not a steady-state
population throughput comparison. The Nanoprobe corrector edit moved
the manual relay outside the specimen wave transfer criterion. Vacuum
screen hits remain available. Restore the reference OL current and
calibrate the projection to recover the preset.

No FEM element, partition, radial or axial step, or RK observation
was removed. The projector joint solve used the same Q1 grid
(91 × 19 × 1230, 1,990,980 elements, 3,935,740 unknowns). EELS mesh
verification ran separately. These screen checks did not acquire an
EELS spectrum.

| Mesh | SHA-256 |
|---|---|
| Illumination | `fb8db0a8084fcd091b6109eada211af34fcb8a2b93fef375717c221322959999` |
| Installed projector | `25d85bf8aad03bdeba00f63cf0127c6795d7a25fae7864ae66641af16d63f732` |
| EELS | `37576c8d4df3d55a2f8a9639c33f0168c4dac13882b0377d41915b2675a8c40f` |

## Results by winding

### Nanoprobe Normal

| Winding | CPU | First frame, out / back | Drag intervals | Median / P95 / max | Release, out / back |
|---|---:|---:|---:|---:|---:|
| C1 | 99.7% | 210.1 / 198.2 | 5 | 150.8 / 162.3 / 164.0 | 205.9 / 239.5 |
| C2 | 99.7% | 186.5 / 189.2 | 4 | 143.7 / 149.9 / 150.7 | 195.1 / 209.8 |
| C3 | 98.3% | 203.2 / 161.0 | 7 | 118.6 / 132.0 / 135.5 | 164.0 / 183.0 |
| Mini | 96.7% | 243.5 / 151.7 | 9 | 106.4 / 125.5 / 131.5 | 155.0 / 194.1 |
| OL | 97.9% | 196.6 / 190.0 | 4 | 139.9 / 152.5 / 154.7 | 186.7 / 187.9 |
| ADL | 96.8% | 231.7 / 158.0 | 8 | 110.1 / 122.1 / 127.3 | 206.1 / 157.0 |
| TL22 | 98.0% | 166.8 / 156.0 | 9 | 110.4 / 119.8 / 121.6 | 193.9 / 162.8 |
| TL21 | 98.0% | 165.5 / 155.3 | 8 | 110.6 / 122.7 / 127.1 | 163.5 / 176.1 |
| TL12 | 96.4% | 172.7 / 151.7 | 8 | 111.2 / 121.6 / 125.5 | 154.9 / 160.8 |
| HP1 | 96.6% | 161.2 / 146.7 | 9 | 104.9 / 124.1 / 128.0 | 113.0 / 159.5 |
| HP2 | 97.9% | 195.2 / 149.3 | 10 | 104.6 / 127.4 / 138.7 | 186.1 / 184.5 |
| HPC X | 97.2% | 160.9 / 153.6 | 9 | 107.3 / 123.2 / 123.7 | 158.6 / 150.2 |
| HPC Y | 95.8% | 156.1 / 162.0 | 10 | 109.9 / 121.9 / 130.2 | 183.1 / 177.8 |
| HPOL X | 96.8% | 142.5 / 156.7 | 8 | 108.8 / 122.2 / 124.4 | 152.4 / 168.1 |
| HPOL Y | 97.0% | 160.6 / 154.8 | 9 | 108.2 / 117.6 / 118.4 | 202.0 / 156.3 |
| QPOL X | 96.7% | 156.9 / 153.4 | 9 | 108.4 / 120.0 / 122.0 | 192.8 / 155.2 |
| QPOL Y | 96.6% | 167.5 / 156.7 | 9 | 104.8 / 135.9 / 149.1 | 164.6 / 141.1 |
| DL | 97.7% | 125.5 / 125.7 | 11 | 89.7 / 100.9 / 104.1 | 132.6 / 137.7 |
| IL | 97.4% | 121.4 / 113.2 | 16 | 77.2 / 84.6 / 85.8 | 129.6 / 101.9 |
| P1 | 94.2% | 97.2 / 91.7 | 27 | 59.8 / 66.3 / 92.4 | 92.9 / 87.8 |
| P2 | 96.1% | 80.2 / 86.5 | 57 | 48.8 / 53.3 / 63.4 | 72.9 / 85.7 |
| Image TL11 | 98.7% | 140.1 / 148.5 | 7 | 111.9 / 123.4 / 127.4 | 165.3 / 149.3 |
| Image TL12 | 96.0% | 151.3 / 140.0 | 7 | 114.8 / 121.5 / 123.9 | 156.4 / 151.0 |
| Image TL21 | 96.2% | 152.5 / 139.0 | 7 | 110.2 / 116.0 / 116.6 | 169.2 / 145.2 |
| Image TL22 | 95.8% | 142.7 / 132.4 | 8 | 107.3 / 115.8 / 116.9 | 160.4 / 173.5 |
| Image ADL | 97.2% | 142.8 / 144.7 | 7 | 110.3 / 128.9 / 132.5 | 167.4 / 158.2 |
| Image HP1 | 96.8% | 121.9 / 120.7 | 12 | 85.4 / 95.0 / 97.3 | 130.8 / 100.9 |
| Image HP2 | 96.0% | 118.3 / 121.4 | 12 | 85.1 / 102.8 / 121.1 | 111.7 / 112.7 |
| Image DP X | 98.9% | 121.6 / 128.8 | 12 | 87.2 / 89.5 / 90.5 | 126.3 / 138.0 |
| Image DP Y | 96.8% | 121.2 / 123.3 | 12 | 85.6 / 91.9 / 96.2 | 115.7 / 127.0 |
| Image HX1 X | 95.5% | 117.4 / 118.3 | 12 | 84.2 / 90.3 / 91.2 | 116.0 / 131.0 |
| Image HX1 Y | 97.0% | 120.5 / 123.5 | 13 | 85.1 / 97.5 / 111.2 | 111.7 / 110.5 |
| Image HX2 X | 97.2% | 120.7 / 124.1 | 13 | 85.7 / 118.7 / 161.6 | 103.0 / 140.2 |
| Image HX2 Y | 96.7% | 123.6 / 121.0 | 12 | 85.9 / 89.4 / 89.8 | 115.2 / 117.7 |

### Microprobe

| Winding | CPU | First frame, out / back | Drag intervals | Median / P95 / max | Release, out / back |
|---|---:|---:|---:|---:|---:|
| C1 | 99.6% | 181.2 / 180.4 | 7 | 126.9 / 142.1 / 148.4 | 195.8 / 181.7 |
| C2 | 97.7% | 159.6 / 156.0 | 10 | 111.1 / 137.9 / 151.4 | 188.0 / 169.3 |
| C3 | 97.5% | 176.3 / 141.2 | 12 | 95.2 / 110.7 / 119.0 | 126.3 / 151.4 |
| Mini | 96.2% | 232.8 / 122.5 | 17 | 79.9 / 93.4 / 99.4 | 141.5 / 133.4 |
| OL | 96.7% | 167.8 / 162.2 | 9 | 106.4 / 111.5 / 112.3 | 175.5 / 149.5 |
| DL | 96.8% | 106.1 / 107.8 | 17 | 73.0 / 76.7 / 77.5 | 114.8 / 112.9 |
| IL | 95.8% | 96.5 / 98.3 | 28 | 61.2 / 67.6 / 109.5 | 97.2 / 89.5 |
| P1 | 96.2% | 89.4 / 94.5 | 28 | 59.4 / 62.6 / 65.0 | 88.2 / 97.9 |
| P2 | 96.4% | 83.0 / 81.0 | 57 | 48.5 / 52.3 / 68.8 | 76.7 / 74.9 |
| Image TL11 | 99.0% | 110.6 / 118.8 | 15 | 81.2 / 93.0 / 103.3 | 130.1 / 113.6 |
| Image TL12 | 95.9% | 119.6 / 111.3 | 12 | 82.8 / 91.9 / 95.4 | 118.9 / 109.6 |
| Image TL21 | 94.6% | 117.3 / 117.3 | 13 | 81.5 / 87.1 / 87.7 | 107.8 / 117.3 |
| Image TL22 | 96.8% | 107.2 / 111.6 | 17 | 79.7 / 91.6 / 115.4 | 112.9 / 126.1 |
| Image ADL | 96.3% | 116.1 / 120.5 | 13 | 80.7 / 84.4 / 85.2 | 116.9 / 115.6 |
| Image HP1 | 95.4% | 93.0 / 91.9 | 28 | 56.5 / 59.4 / 61.0 | 95.0 / 117.0 |
| Image HP2 | 97.2% | 93.0 / 92.0 | 32 | 56.9 / 61.4 / 69.7 | 87.2 / 88.4 |
| Image DP X | 95.4% | 114.1 / 120.1 | 15 | 79.1 / 82.9 / 84.8 | 122.9 / 102.6 |
| Image DP Y | 96.0% | 112.1 / 130.7 | 17 | 76.5 / 85.5 / 86.9 | 118.8 / 108.7 |
| Image HX1 X | 96.3% | 96.7 / 94.3 | 29 | 57.0 / 61.7 / 62.5 | 93.4 / 82.5 |
| Image HX1 Y | 96.1% | 89.0 / 93.2 | 31 | 56.5 / 62.9 / 67.0 | 85.5 / 83.3 |
| Image HX2 X | 95.0% | 90.4 / 94.0 | 32 | 56.6 / 75.3 / 98.3 | 83.1 / 86.6 |
| Image HX2 Y | 96.7% | 95.3 / 96.9 | 31 | 56.6 / 60.9 / 61.2 | 86.2 / 78.2 |
