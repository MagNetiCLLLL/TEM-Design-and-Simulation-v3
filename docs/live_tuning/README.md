# Live tuning verification

## Using the controls

In **Ray Diagram → Live tuning → Calculation**, click **Capture current settings**.
Select the active lens, click **Add range**, give the lower and upper bounds and
press **Start live tuning**. Thin Lens uses signed axial field in T. Ideal Coil
uses the series current in A. Independently driven winding packs retain their
individual prescriptions and have no scalar slider. Detector geometry belongs
to the separate bank readout.

Use a range containing the current value to avoid an initial clamp. After
startup only touched controls are submitted. A 50 ms timer coalesces events.
Releasing the slider submits its final value immediately. If a calculation
is running, the latest request follows it. An intermediate frame is marked
pending. Cancellation drops unsent changes. Changing solver clears the live
controls and detached bank. The automatic section archive waits 1.5 seconds
after an accepted live frame. Explicit save remains available.

The dock reports progress within the active step and the elapsed time since
the latest submission. Exact frame hits and reuse of just the gun are labeled
separately. A live edit changes the actual instrument and propagates its
effect downstream. Adjusting C2 preserves independently set P2 excitation,
and adjusting P2 leaves the C2 excitation intact.

## Hard-Edge Lens FEM

Select Plan B **Nanoprobe Normal** or **Microprobe**. Wait for the trace to
finish and open **Ray Diagram → Live tuning**. Click **Capture current settings**,
choose an illumination or projection winding and click **Add range**. Repeat
for additional drives. Set limits in signed amperes around the captured value.
Click **Start live tuning**. Drag a slider or type a current and press Enter.
The initial limits are ±1% with a minimum half-span of 1 mA. The applied
current is reported separately from the slider request.

Both illuminations expose C1, C2, C3 and Mini. Nanoprobe also exposes ADL,
TL22, TL21, TL12, HP1, HP2 and the X/Y pairs on HPC, HPOL and QPOL.
The installed linear B projector provides DL, IL, P1 and P2 after successful
projection. The main objective stays fixed. This panel uses the active count,
seed and 100 µm C2 aperture. The normal 100,000-launch default is unchanged.

The dock submits after 180 ms of inactivity or immediately on release.
During a solve only the latest value for each waiting drive survives.
Illumination changes retrace through the held projection system.
Projection changes start from the same incident electrons at the specimen.
The GUI can reuse verified gun exits and 3D unit-current fields within a
session. A change of the relevant inputs or invalid temporary data forces
a fresh calculation. Column and EELS mesh definitions are unchanged.

**Cancel live tuning** drops queued edits and interrupts a running live job.
Completed changes remain applied. Switching methods clears the live controls.
Manual projection displays **MEASURED** and the actual transfer parameters.
Off-conjugate operation still gives open-beam receiver hits. It suspends
specimen wave transfer until the relay supports that transfer again.
Use **Calibrate** to return to the specified projection target. The Sample
tab, scan controls and receiver choice remain separate.

### Default 100,000-electron measurements

**Capture current settings** starts a background process for the ray diagram.
Leave the dock open while it checks the launch and the current field basis.
Wait for **Live preview ready** after starting live tuning. During a drag, the
process drops superseded requests. It retraces the matched display particles
through the same integration planes and physical stops. When a particle leaves
the supported inner field or is lost upstream, the diagram waits for a new
matched set from the population worker. Zoom and the selected Z are retained.

The diagram marks provisional trajectories **Full counts pending**. It clears
the previous quantitative readout until the 100,000-launch calculation has
finished. Only that calculation supplies detector totals and weighted currents.
A session can revisit up to eight accepted settings. The GUI rechecks the
solver, mesh locks, source data, active settings and particle files before
reloading a match. Verification runs in the background. Moving the slider
back to its original tick restores the captured binary current exactly.

| Plan B mode | C2 diagram | P2 diagram | C2 window capture | P2 window capture | C2 full calculation | P2 full calculation |
|---|---:|---:|---:|---:|---:|---:|
| Microprobe | 0.664 s | 0.696 s | 0.789 s | 0.828 s | 170.03 s | 243.03 s |
| Nanoprobe Normal | 0.594 s | 0.696 s | 0.703 s | 0.790 s | 191.12 s | 183.38 s |

The Windows 11 benchmark used a hidden native 2350 × 1320 application window,
Qt 6.8.3, Python 3.12.10 and a Xeon w3-2425. It operated the actual dock and
slider signals. The first four timing columns are medians of four non-centre
changes per control after warm-up. Each move followed the previous redraw
while a population job was active. Diagram timing ends when Qt updates the
curves. Window timing includes rendering and copying the entire window using
QWidget.grab(). Neither measures monitor scanout. A separate run measured
one completed full calculation per control under varying concurrent CPU load.
Worker CPU subsets differed between runs. In those runs the first C2 preview
took 2.313 s for Microprobe and 0.953 s for Nanoprobe. Preparation after the
initial result took about 34 s and 17 s respectively. These are measurements
on one machine. Revalidating and restoring an exact C2 or P2 return in a
separate session took 0.94–1.51 s without another particle trace.

To repeat the comparison, use seed 1249, the default 100 µm C2 aperture,
50 mm diffraction and the fluorescent screen at 3314.15 mm in vacuum.
Use the initial ±1% ranges. From tick 5000 move C2 to 5080, 5082, 5084,
5080 and back to 5000. Then move P2 to 5050, 5052, 5048, 5050 and back to
5000. For the full runs, let the first change of each control finish before
returning to the starting point. A manual P2 change deliberately moves the
relay off its nominal calibration. The Nanoprobe readout suspended specimen
transfer while retaining the open-beam count.

The same freshly traced, verified 87,662 gun exits were used in both modes.
Microprobe delivered 87,500 screen hits and 1865.738 pA. Nanoprobe delivered
76,584 and 770.247 pA. The counts persisted for the two small edits. P2 left
the incident landing digest unchanged and C2 left the projector currents
unchanged. For both edits in each mode, all 64 display IDs, their coordinates
at 2359 upstream and 2677 downstream observation planes, and screen hit flags
matched the full results exactly. Against the previous Microprobe code,
the default and C2-adjusted illumination files were byte-identical. The
default projection particle file was also byte-identical. Its JSON values
matched with a different key order. The old C2 comparison stopped at the
specimen. The new calculation continued to the screen.

The illumination, projection and EELS mesh archives passed their existing
checks. Grid counts, partition definitions and integration steps were held
fixed. This benchmark did not acquire a new EELS spectrum.

[Timing samples, settings and checksums](fem-100k.json) ·
[Microprobe preview](microprobe-live-100k.png) ·
[Microprobe full result](microprobe-full-100k.png) ·
[Nanoprobe preview](nanoprobe-live-100k.png) ·
[Nanoprobe full result](nanoprobe-full-100k.png)

### Earlier 1,024-electron measurements

[Full Windows GUI from emitting tip to fluorescent screen](fem-live.png) ·
[FEM measurements and independent projection checks](fem-measurements.json)

Windows tests used the application window with real workers and isolated
application storage. Each initial launch used 1,024 electrons, seed 1249,
Plan B, a 100 µm C2 aperture, diffraction and a fluorescent screen at
3,314.15 mm. Cold times include creating the window, tracing and calibrating.
Edit times run from the last input until the updated ray diagram. The runs
shared CPU resources with other jobs. These figures do not predict response
at 100,000 launches.

| Trial | Cold start | First edit | Second edit | Open-beam screen hits | Weighted current |
|---|---:|---:|---:|---:|---:|
| Nanoprobe Normal | 229.67 s | P2 8.91 s | C2 27.55 s | 782 | 751.34 pA |
| Nanoprobe Normal repeat | 162.41 s | P2 8.56 s | C2 26.42 s | 782 | 751.34 pA |
| Microprobe | 210.41 s | C2 71.80 s | C1 82.00 s | 896 | 1,865.74 pA |

On both Nano runs, P2 moved by +0.01% to 4.91441055140925 A. The incident
population digest stayed identical. The diffraction transfer magnitude
changed from 50.000 to 50.011 mm. A C2 burst of 31 positions ended at
−1.01283792 A and produced one illumination request. The incident digest
changed and all projector currents stayed fixed. Both runs matched on
currents, landing digests, mesh identity, hit counts and weighted current.
Microprobe retained its own selected projection currents during both edits.
The diagram displays 64 matched paths. Hit counts use all screen arrivals.

In a separate +0.1% P2 test, the projection worker with reused FEM unit
fields produced a transfer magnitude of 50.10615 mm. All 11 output arrays
matched a fresh solve at the same setting bit for bit and the result records
agreed. These checks establish reuse consistency on the fixed mesh. They
do not measure mesh convergence or specimen resolution.

## Microprobe diffraction

Microprobe diffraction reports measured angles and current at or above the
0.5 mrad reference. Spot counts and background determine spot visibility.
An unmeasurable cone remains unresolved.

## Measurements

[Recorded timings and comparisons](measurements.json) come from one Windows
host with varying concurrent load. They are observations, never solver inputs.
The Qt main window ran offscreen with real calculation workers, isolated
application storage and 1,024 Preview rays. The timer runs from the slider
edit to delivery after the window processes the result. It includes GUI work.
A zero worker time on a repeat still incurs validation and display time.

| Thin Lens Normal, C2 axial field | First frame | New setting, median of 4 | Exact repeat, median of 2 | Final frame after burst |
|---|---:|---:|---:|---:|
| Cold launch, final-live | 194.12 s | 5.52 s | 1.91 s | 9.32 s |
| Fresh process with validated section, live-repeat | 8.14 s | 6.64 s | 2.76 s | 10.59 s |

The second run explicitly supplied a verified section from the first. Its
first-frame time excludes loading and verifying the file. This is a reuse
test, not an automatic application startup measurement.

For reproduction use C2 at 0.11197052688414391 T with bounds ±3%, then
move the 0–10000 slider through 5351, 5831, 6347, 7189, 5351, 5831. Wait for
each frame before moving again. Finally generate 21 positions starting at
5400 with increments of 77 and a nominal 16 ms pause. Both tests produced
two frames during the burst including the final 0.11327386381708 T setting.
The initial, four individual, two repeated and final frames matched across
runs for incident x, y, z, alive and the detector records. Three of five
detector readouts were available. No specimen-resolution claim follows
from this check.

An earlier separate comparison used the C2 **aperture diameter** at 0.1 mm
with the same relative range, seed section and slider pattern. Immediate
automatic saves produced five files totaling 1.197 GB. The delayed version
produced one 239 MB file. The runs differed in host load. The clearest
benefit is reduced disk traffic.

The cache identity comparison evaluated five input sets with alternating
scan state, EELS and EFTEM. All 18 product identities per set matched the
original deep-copy implementation. Median time for producing those hashes
from an existing payload went from 561 to 81 ms. This excludes propagation.

The Ideal Coil controls and field response were tested separately. The
original cold calibration had no complete traces at the 380 s timeout.
A later run verified incremental progress up to 1.10% and cancellation
while 0 of 17 full traces had completed. No end-to-end Ideal Coil frame
time is available. Separate comparisons of 216 winding queries retained
the field values, derivatives and winding exclusions.

| Plan B FEM, 1,024 launches through the specimen plane | Fresh | Reusing gun |
|---|---:|---:|
| Nano, higher concurrent load | 48.48 s | 54.50 s |
| Micro, independently adjusted C1 | 29.09 s | 26.69 s |
| Nano, lower concurrent load | 32.24 s | 23.42 s |

All three FEM comparisons matched every path and landing array byte for
byte. These times end at the specimen plane and exclude projection and
camera simulation. Reusing the gun alone does not guarantee a faster total.
