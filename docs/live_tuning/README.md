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

The installed linear B system provides 34 signed drives in Nanoprobe
Normal and 22 in Microprobe. The panel keeps the launch count, seed and
100 µm C2 aperture. The default remains 100,000 launches.

| Group | Controls | Nanoprobe | Microprobe |
|---|---|---:|---:|
| Condensers | C1, C2, C3, Mini | 4 | 4 |
| Shared objective | OL | 1 | 1 |
| Probe relay and corrector | ADL, TL22, TL21, TL12, HP1, HP2, HPC X/Y, HPOL X/Y, QPOL X/Y | 12 | 0 |
| Projectors | DL, IL, P1, P2 | 4 | 4 |
| Image corrector | Image TL11, TL12, TL21, TL22, ADL, HP1, HP2, DP X/Y, HX1 X/Y and HX2 X/Y | 13 | 13 |

The **Image** prefix identifies downstream windings. X and Y are the
signed normal and skew currents. Editing one preserves its partner. The
installed HP pole clocking stays fixed. Microprobe uses the round-only
incident model and can still energize individual image multipoles.
The projection controls require a completed linear B projection.

**OL** has a single nonzero series current. Choose a range that stays on
one side of zero. An edit updates both incident packs and the downstream
objective field, including the response of the installed iron. The 42
post-field compensation windings keep their individual settings. The
hard-edge model reports the cartridge's reverse leakage separately and
does not feed it back into the pre-specimen field. Image and projection
edits reuse the same incident population. The panel does not refit the
other lens currents to recover the nominal target after an edit.

The dock sends the final preview immediately on release. A full job
waits until the last held slider is released. If a preview is still in
flight and the full calculation has yet to start, the full calculation
waits up to 180 ms from release. Numeric entry uses the same timer.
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

### All winding controls with 100,000 launches

See the [concurrent GUI measurements](concurrent.md) for actual startup
times, worst-case frame intervals, numerical comparisons and reproduction
commands. The [previous startup measurements](startup.md),
[previous release intervals](latency.md),
[earlier large-change measurements](extreme.md), [combined-drive measurements](wide.md),
[first local interpolation measurements](response.md),
[earlier numerical checks](all-drives.md) and C2 results below document
previous implementations.

When the initial projection provides matching paths, the preview worker
can prepare all available ranges during population transport. The full
result must match those inputs and paths before the panel uses this work.
An already open result can start preparation when the dock opens. The
panel reports usable ranges for the selected drives only. C1, C2, ADL
and HPOL Y have priority when present. A new edit interrupts the checks.
A quiet period of 750 ms lets the worker resume.

On Windows, full illumination and projection workers within a login session
share a short activity signal. While a preview is using the CPU, those
workers yield part of their CPU allocation. The signal expires after
450 ms without a new preview request. Separate GUIs never exchange
currents, fields, paths or results through this signal.

**Field superposition** combines checked winding fields and integrates the
display trajectories at the requested currents, including small steps.
The worker builds each response from the capture and a negative increment,
then checks the opposite increment against independent field assembly and
transport. It can check projector drives while the column field is being
assembled. Two illumination-only checks can project their 64 combined
states together. Each drive must independently pass the comparison.
OL remains a single physical supply. **Interpolated paths**
is a local, single-drive fallback where a field response could not be
certified. Ordinary numerical tracing handles unsupported settings.
Capture again after a large adjustment to center the checks on the accepted
setting.

After verifying the original 64 paths the worker follows the same 16
electrons as the display for an open beam. A capture with detector misses
keeps the wider packet and the plot samples both hits and misses. Every
preview keeps the zoom. **Intercepted before specimen** ends at the
last observed plane before a known stop. **Off axis** marks an incomplete
path that needs the full polar calculation. Disable **Specimen arrivals
only** to see these prefixes alongside surviving rays. Neither kind has
a projected segment. The accepted result restores the complete display
sample and normal line smoothing. Use accepted results for counts, currents
and quantitative probe measurements.

### Earlier continuous C2 drags with 100,000 launches

The ray diagram schedules one full-viewport Qt paint for a new frame. It
keeps the user's zoom, antialiasing and all observation points. The private
preview worker follows the same 64 identified electrons on the original
RK grid. It skips projector checkpoints when a new incident beam requires
a complete projection at unchanged excitation. A release supersedes queued
drag commands. Older replies cannot supply the final frame, even if their
shared buffer has already been overwritten.

On Windows the display worker uses up to four admitted CPUs. When the
display is active, the illumination worker temporarily yields up to four
CPUs at population batch boundaries, keeping at least one. The next batch
after 450 ms of inactivity can reclaim the original allocation. Background
confirmation workers use below-normal priority. No system-wide scheduling
setting changes. On a busy host this can extend the full calculation.

#### Timing the actual Qt ray diagram

One native Windows Qt main window (2350 × 1320, hidden) ran at a time.
The test reopened a verified Plan B session in vacuum, with seed 1249, a
100 µm aperture, 50 mm diffraction and the 3,314.15 mm fluorescent screen.
It reused verified gun exits and unit fields. The changed C2 setting had
no saved projector checkpoint.

The test pressed the C2 slider, moved it 50 times with a requested 12 ms
Qt event loop turn after each change, then moved it once more immediately
before release. The timer stopped only when the last paint used the
packet corresponding to the released slider value.
The first drag ended at tick 5080. After the column worker reported its
first 4,096 electrons, the test made three more drags, six with four extra
busy processes and six with nine. It returned to 5080 for the full
confirmation. Each of these drags started during a population calculation.

Intervals below measure consecutive new frames painted while the slider
was down. Release measures the time from slider up to the end of the
matching ray plot paint event. The two metrics exclude monitor scanout.
CPU is the mean of the per-gesture system utilization samples. P95 uses
linear interpolation. The release groups have only six observations at
each elevated load, so the table includes the maximum and counts as well.

| Mode | Load | CPU | Interval median / P95 / max (ms) | ≤200 ms | Release median / P95 / max (ms) | ≤200 ms |
|---|---|---:|---:|---:|---:|---:|
| Nanoprobe Normal | Background job | 47.4% | 101.4 / 151.3 / 159.3 | 28/28 | 129.6 / 161.8 / 165.4 | 3/3 |
| Nanoprobe Normal | High | 77.6% | 95.2 / 123.9 / 135.4 | 63/63 | 144.1 / 162.0 / 164.9 | 6/6 |
| Nanoprobe Normal | Saturated | 97.3% | 126.0 / 145.7 / 159.3 | 37/37 | 197.8 / 221.1 / 223.4 | 3/6 |
| Microprobe | Background job | 49.5% | 75.3 / 100.6 / 137.0 | 45/45 | 108.2 / 116.0 / 116.9 | 3/3 |
| Microprobe | High | 78.8% | 77.6 / 116.6 / 132.6 | 102/102 | 128.5 / 144.4 / 147.0 | 6/6 |
| Microprobe | Saturated | 97.7% | 108.0 / 120.0 / 122.9 | 53/53 | 179.4 / 186.5 / 187.4 | 6/6 |

All 90 intervals during continuous dragging met the 200 ms target at
near-saturation. Three of six Nanoprobe releases exceeded 200 ms. The first frame
of the first gesture after worker preparation took 258.2 ms for Nanoprobe
and 233.3 ms for Microprobe. Under saturation the median time from press
to first frame was 179.7 and 157.9 ms respectively. The median cost of the
ray plot paint event itself was 29.8 and 30.0 ms. Median 51-tick input
durations with just the population job were 1.26 and 1.35 s respectively.

In the earlier single 51-tick trials at `87c21dd`, input took 7.10 s for
Nanoprobe and 7.64 s for Microprobe. The earlier trials measured the last
packet at arrival, before painting. They had different CPU workloads.
Use the earlier values only as context for the input delays.

The full 100,000-electron confirmation ran during the drags. Its elapsed
time includes contention and the reduced CPU allocation during interaction.
Only the full population supplies specimen and detector totals.

| Mode | C2 (A) | Gun exit | Specimen | Screen | Weighted screen current | Full job |
|---|---:|---:|---:|---:|---:|---:|
| Nanoprobe Normal | -1.01283792 | 87,662 | 76,584 | 76,584 | 770.247 pA | 82.33 s |
| Microprobe | -7.18377852021977 | 87,662 | 87,500 | 87,500 | 1865.738 pA | 74.70 s |

At tick 5080 the illumination and projector path archives matched revision
`87c21dd` byte for byte in every array, including current weights, stop
records and screen hits. The specimen arrival digest and post-specimen
crossover reports matched. Each preview coordinate and hit flag for the
64 displayed IDs matched the full result at that setting. The illumination,
projection and EELS mesh locks passed. This vacuum measurement used the
screen and did not run an EELS exposure.

[Measurements and per-gesture times](c2-drag-100k.json) ·
[Nanoprobe GUI](nanoprobe-drag-100k.png) ·
[Microprobe GUI](microprobe-drag-100k.png)

### Earlier C2 live tuning with 100,000 launches

C2 changes the incident beam. The GUI retraces both illumination and
projection at the held projector currents. The matched display contains 64
identified particles from the emitting tip to the fluorescent screen. The
detector total and weighted current wait for the population calculation.
No detector value is inferred from the displayed fraction.

The population solver now builds the inner ten radial outputs of the RK
interpolator first. It retains every native input ring in the flux integral
and uses the original angular samples, radial spacing, full RK grid and
aperture events. If any substep requires a missing interpolation neighbour,
the solver repeats the affected block on all rings and keeps them for the
remaining blocks. Independent crossover windows run concurrently, retaining
the particle order within each covariance. The projector batches trajectories
for vector instructions without changing the floating-point equations.

The display worker verifies its initial paths against the population. During
live edits it updates the affected field coefficients and transfers the
matched paths through a private, digest-checked buffer. A checked NPZ exchange
remains available. Zoom, aperture markers and the fixed layout survive the
first repaint. Superseded crossovers, intermediate planes and quantitative
readouts stay hidden until the new result arrives. On Windows, the preview
worker checks available CPUs again when initial projection has finished.
A busy host can still limit its CPU allocation. Only the interactive display
worker receives above-normal priority.

#### Native Windows GUI measurements

On a Xeon w3-2425, each session ran one hidden 2350 × 1320 Qt main window
with a real C2 slider. Plan B used the default 100,000 launches, seed 1249,
a 100 µm C2 aperture, vacuum, 50 mm diffraction and a fluorescent screen
3,314.15 mm from the tip. Both sessions reused verified gun exits and unit
fields. The initial column and projection were calculated again.
The first C2 edit moved from tick 5000 to 5080 after the display worker
was ready. No projector checkpoint for the edited illumination was supplied.

Paint latency runs from the slider change through the return of the ray
viewport's paint event with the requested paths. It excludes monitor scanout
and subsequent processing of other Qt events. The raw file also gives the
time to the next event-loop turn. This distinction matters when comparing
with the earlier GUI timings below. The high-load series adds four busy CPU
processes, the saturation series nine. CPU percentages cover each edit
through the following event-loop turn. A population calculation can overlap
the series. Each new test value follows the preceding update by 100 ms.

| Mode | First paint | High CPU mean | High-load median | P95 | ≤200 ms | Saturated CPU mean | Saturated median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Microprobe | 225.6 ms | 84.1% | 166.6 ms | 201.9 ms | 14/16 | 100% | 273.2 ms |
| Nanoprobe Normal | 236.7 ms | 74.5% | 168.8 ms | 199.9 ms | 15/16 | 99.3% | 277.2 ms |

The display worker was ready 70.67 s and 63.37 s after window construction
began respectively. Initial results followed at 72.36 s and 82.09 s.
Other numerical tests ran during part of this series. Both high-load medians
met the target. First paints, occasional individual updates and all 12
saturated updates in each mode exceeded 200 ms.

| Mode | Edited C2 | First full confirmation | Gun exits | Specimen | Screen | Weighted screen current |
|---|---:|---:|---:|---:|---:|---:|
| Microprobe | −7.18377852021977 A | 53.44 s | 87,662 | 87,500 | 87,500 | 1,865.738 pA |
| Nanoprobe Normal | −1.01283792 A | 62.25 s | 87,662 | 76,584 | 76,584 | 770.247 pA |

At both the initial and edited C2 settings, the specimen arrival digest,
post-specimen crossover report, screen current and all saved trajectory and
receiver arrays agreed with revision `b4f1e69`. The first display packet
matched the subsequently accepted source IDs, coordinates and hit flags
in each mode. The illumination, projector and EELS mesh locks all validated.
No EELS exposure was needed for this open-beam screen test.

#### Reopened session and shorter intervals

The final GUI also starts the next queued calculation before presenting an
intermediate frame and defers the changing time label while dragging. For
the repeat, the test reopened the initial trace with verified gun, field
and projection checkpoint files, as in the earlier single-mode test. It
moved P2 to 5050 and back, moved C2 to 5080, then returned C2 to 5000.
Checkpoint reuse requires matching specimen states, energies, weights,
geometry, solver identity and upstream coefficients. All specimen arrivals
still contribute to the result. The comparison uses one timed release per
configuration. CPU scheduling and cache state can affect the timings.

| Mode | Column before → after | C2 full confirmation before → after | Reduction | Restore original |
|---|---:|---:|---:|---:|
| Microprobe | 18.90 → 12.53 s | 50.42 → 40.42 s | 19.8% | 1.81 s |
| Nanoprobe Normal | 17.58 → 12.00 s | 51.91 → 42.56 s | 18.0% | 1.61 s |

Column time starts just after scalar verification and ends at 87,662
completed gun exits. Full confirmation includes the projection and screen
statistics. The shorter series paused 55 ms after each processed update.

| Mode | First C2 paint | Mean CPU | Median | P95 | ≤200 ms | Median at ≥99% mean CPU |
|---|---:|---:|---:|---:|---:|---:|
| Microprobe | 254.0 ms | 73.5% | 181.2 ms | 228.6 ms | 12/16 | 302.0 ms |
| Nanoprobe Normal | 243.9 ms | 73.6% | 186.7 ms | 245.4 ms | 9/16 | 316.6 ms |

A further 51-tick continuous C2 drag delivered 31 intermediate frames
in each mode. Including GUI processing, the scripted drags took 7.64 s and
7.10 s. Release to final matched preview took 396 and 486 ms respectively.
Thus isolated paint latency does not guarantee steady frame pacing. The
Microprobe screenshot shows the accepted edit. The Nanoprobe screenshot
reopens the accepted edit on the Position X-Y tab. Both show the full
tip-to-screen diagram.

[Measured times and array checks](c2-100k.json) · [Microprobe GUI](microprobe-c2-100k.png) · [Nanoprobe GUI](nanoprobe-c2-100k.png)

### Earlier live projection measurements with 100,000 launches

The initial linear Plan B projection can prepare the display worker in parallel
with the detector calculation. **Capture current settings** checks this worker
against the accepted calibration, launch, controls and matched paths. A mismatch
discards the preparation. If needed, capture starts a fresh worker.
Wait for **Live preview ready** after starting live tuning. During a drag,
the GUI labels an intermediate frame with the currents it represents and
queues the latest request. After release an older response cannot update
the requested preview. The worker retraces the matched display particles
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

#### GUI latency

The Windows test used a native hidden 2350 × 1320 Qt window on a Xeon w3-2425
with Python 3.12.10 and PySide6 6.8.3. Each mode ran separately with a full
population job in the background. Times are medians of four non-centre slider
changes. Curve timing ends when the plot has new data. Paint timing includes
the next completed Qt viewport paint, excluding screenshot capture and
physical monitor scanout.

| Mode | P2 curves | P2 paint | C2 curves | C2 paint | Screen arrivals | Screen current |
|---|---:|---:|---:|---:|---:|---:|
| Microprobe | 141 ms | 189 ms | 238 ms | 294 ms | 87,500 | 1865.738 pA |
| Nanoprobe Normal | 136 ms | 193 ms | 248 ms | 297 ms | 76,584 | 770.247 pA |

P2 met the 100–200 ms target on median. Individual P2 paints reached 208 ms
and 201 ms respectively. The first C2 paint including layout took 444 ms
and 521 ms. C2 changes the incident states and requires both sections of the
column to be traced. A separate continuous P2 drag through 50 slider values
produced 13 intermediate updates in each mode and delivered the final command.
Concurrent FEM jobs can increase latency. With one logical CPU admitted for
the preview in the stress runs, median C2 paints took 711 and 555 ms.

Preparation took 31.07 s and 58.50 s on the shared host. It finished 3.32 s
and 3.61 s before the initial projection results. With the worker ready, capture
through starting the two controls took about 0.11 s per mode. That interval
excludes application launch and initial FEM calibration. The initial results
arrived about 170 and 200 s after window construction began in these runs,
with verified gun exits available. When the full result was already loaded
and there was no worker to adopt, preparing the preview separately took
about 14 s in either mode, with the session field basis available.

#### All specimen arrivals

The full-result tests used individual GUI sessions with matching gun
and projector field caches. The table measures one release per control from
edit to confirmed detector totals. The return columns measure validation and
restoration of previously accepted data.

| Mode | P2 full GUI | C2 full GUI | Return P2 | Return C2 |
|---|---:|---:|---:|---:|
| Microprobe | 9.81 s | 50.42 s | 2.23 s | 2.31 s |
| Nanoprobe Normal | 9.66 s | 51.91 s | 1.81 s | 2.12 s |

A standalone release includes UI setup and validation. On the first P2
release in each session the curves
updated in 318 and 276 ms. Rendering and copying the entire window took the
elapsed time to 404 and 362 ms. These single events include the initial layout
change and are separate from the repeated viewport paint series above.

The same four logical CPUs ran the previous and new projectors in sequence on
the same specimen states, energies and weights. Each run used the new P2 value.
Times include the full ordered crossover statistics. They exclude worker launch,
unit-field preparation, GUI work and file validation outside the trace.

| Mode | Full trace at 811c4b4 | Full trace now | P2 with verified upstream states |
|---|---:|---:|---:|
| Microprobe | 58.73 s | 23.61 s | 2.76 s |
| Nanoprobe Normal | 51.46 s | 40.12 s | 3.01 s |

A session stores canonical states at observation planes before the four drives.
A P2-only edit in these tests reused the states up to 2912.723407 mm. The key
includes the exact inputs, mesh, stops, ordered weights and all upstream field
coefficients including the spline tails. A stop or changed hit population
requires a fresh trace so that the upstream statistics use the right population.
The solver retains the original RK4 stages. The special drift path requires
exactly zero multipole coefficients at all three field samples of a step.

The test used the default Plan B illuminations, seed 1249 and verified gun
exits from the same 100,000 launches. In vacuum at 50 mm diffraction, 87,662
particles exited the gun. The C2 aperture stayed at 100 µm, SA was out and
the screen was at 3314.15 mm. The fixed illumination, projection and EELS mesh
archives passed verification. This timing run did not acquire an EELS spectrum.

For the full tests, start at 5000 with the initial ±1% ranges. Change P2 to
5050 and back, then C2 to 5080 and back. Wait for acceptance at each step.
All stored projection arrays including coordinates, stops, detector hits and
currents matched the 811c4b4 baseline byte for byte across all ten states.
The 64 display IDs, positions at 2359 upstream and 2677 downstream planes,
and hit flags matched the full solution for both edits in both modes.
For the latency series, use C2 ticks 5080, 5082, 5084, 5080, 5000 followed by
P2 ticks 5050, 5052, 5048, 5050, 5000. Move again after each repaint.

[Timing samples and checks](projector-100k.json) ·
[Microprobe full GUI after P2](microprobe-projector-100k.png) ·
[Nanoprobe full GUI after P2](nanoprobe-projector-100k.png)

### Earlier 100,000-electron measurements at 811c4b4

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
