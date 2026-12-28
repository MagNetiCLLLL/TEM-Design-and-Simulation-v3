# Independent optical adjustments using the original C1 and C2

The [Large Angle correction](large_angle_correction.md) now runs by default for
coordinated Large Angle illumination. The 31.89 nm D95 below is the original
relay baseline. Clear **Apply Large Angle aberration correction** to reproduce it.

Open **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Apply mode…** and choose
**Installed · coordinated C1/C2**. Select **Trace**, then **Beam & crossovers…**.
The two controls change both winding currents. For direct current experiments, choose
**Installed geometry and currents** and enable C1 or C2 separately. Normal opens
on the original reference. Large Angle and Microprobe open on coordinated control.
The [split design](illumination_validation.md) remains a separate experiment.

## What can be adjusted

The 300-turn C1 and 540-turn C2 windings retain their original positions, poles,
iron, 540–560 mm shared gap and 512.424–587.576 mm field window. The linear solver
uses constant permeability at all drives. It includes neither saturation nor heating.
The two coils continue to share flux. Local independent adjustment comes from
compensating currents in the two original field responses.

- **Normal** controls the first weighted waist and the absolute paraxial radius ratio
  between the C2 foil and the entrance to the field table. Its second image is virtual.
- **Large Angle** controls the first waist and a real second waist beyond the C2 foil.
- **Microprobe** controls the first waist and a second waist upstream of that foil.
  The multipoles are off. Round illumination uses the azimuthal mean of the field.

Waist positions are axial distances from the tip. They do not specify transverse
spot diameter, transmitted current or the manufacturer's spot-size index. Observe
those effects at the aperture and specimen. The C2 insert clips the propagated rays
inside the original 100 µm opening. It leaves the solved electrode fields unchanged.

![Axial responses and the effect of moving each waist](data/installed_c12/controls.png)

## Measured independence

The [step checks](data/installed_c12/controls.json) use the same 4,096 weighted
launches, seed 1249 and 20 µm insert. There are 3,596 gun exits. For each new request,
the controller retraces the incident beam through the condenser. The two additional
runs stop after the optical fit. Only the reference run continues to the specimen.

| Microprobe request (mm) | Fitted C1 (A) | Fitted C2 (A) | First waist (mm) | Second waist (mm) |
|---|---:|---:|---:|---:|
| 549.897 and 709 | −7.94030 | −21.19448 | 549.896995 | 708.912724 |
| 549.997 and 709 | +130.88206 | −98.70924 | 549.996995 | 708.912670 |
| 549.897 and 699 | +8.31722 | −30.30148 | 549.896996 | 698.936964 |

Moving the first target by +0.100 mm changed the second waist by −0.0000535 mm.
Moving the second target by −10 mm moved it −9.97576 mm and left the first
within 0.000001 mm of its initial value. These are numerical differences for a
fixed beam and mesh. Absolute position errors can be larger. The controller accepts
errors below 0.003 mm on the first waist and 0.1 mm on the second.

### How the fit works

1. Assemble signed unit responses from the installed three-dimensional FEM solution.
   Compute a distance-weighted singular value decomposition of the two on-axis
   response columns. Normalize the weak and strong directions for optimization.
   Reject rank loss or a solution outside the selected optical branch.
2. Solve the near-axis Larmor equations in these coordinates and map back to signed
   amperes. The saved differential current matrix describes the local **pencil**
   response before beam feedback. It is unsuitable for large extrapolations.
3. Retrace the gun population using both winding responses and the physical bores.
   Interpolate the minimum of the current-weighted, centered transverse variance
   with common surviving ray IDs. The second Large Angle waist uses only rays
   transmitted through the foil. Update both drives together and repeat.
4. Match the downstream lenses and trace the entire column. The separate crossover
   check uses sampled planes and both transverse covariance directions. Its reported
   positions can differ from the interpolated feedback result by part of a grid step.

The [mesh comparison](data/installed_c12/mesh.json) found a field condition number
of 922.53, with a shape cosine of 0.99999676. Cancelling the common component with
−0.55837 A in C2 per +1 A in C1 leaves just 0.255% of the C1 field norm. The local
axisymmetric 0.25 mm mesh gives a residual shape cosine of 0.999917 relative to
the 3D result, with a magnitude difference of about 4.44%. The separate raw
paraxial transfer Jacobian has a condition number near 44,766 at the comparison
drive. Large opposing current changes are particularly mesh-sensitive. Refit
after changes to geometry, source or field samples. The measured independence is
local to the calibrated model and has no hardware precision guarantee.

## Whole-column validation

Each row uses the same gun launches at 300 kV and passes the one-crossing gun check
and its own [column intervals](../../configs/operating_modes/topology_references.toml).
The specimen is an endpoint. The table counts only the column waists.

| Run | C1 / C2 (A) | Insert (µm) | Waists | Sample rays | Sample pA | α95 (mrad) | Geometric D95 (nm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Normal](data/installed_c12/nano_probe/result.json) | +89.2472 / −55.4175 | 60 | 4 | 536 | 44.73 | 17.268 | 0.810 |
| [Large Angle](data/installed_c12/nano_probe_large_angle/result.json) | +18.9276 / −36.0805 | 13 | 5 | 3,014 | 658.62 | 35.580 | 31.892 |
| [Microprobe](data/installed_c12/micro_probe/result.json) | −7.9403 / −21.1945 | 20 | 6 | 3,538 | 1,734.33 | 0.239 | 789.824 |

For Normal the first waist is 598.328 mm and the foil gain is 4.3248.
For Large Angle they are two real waists at 549.963 and 818.200 mm.
A trial at 808 mm with a 10 µm insert left an unresolved candidate at 761 mm
before clipping. Wider openings also passed high-current peripheral rays.
Moving the second image downstream and using a 13 µm insert removed that candidate.
Keeping the Normal relay then gave only 3.66 mrad. The saved Large Angle setting
uses TL12 at −160.6 A and Mini at +10 A to increase angular magnification.
A 128-ray C3 adjustment left the full-beam focus 28.47 nm upstream. Fitting OL
with all 3,014 transmitted rays reduced the tangent RMS offset to +0.0012 nm.
**Large Angle still has a broad aberrated probe.** Its 31.89 nm D95 limits
high-resolution STEM even with the correct number of crossovers. These geometric
diameters are separate from a coherent wave probe or a spatial resolution test.

For Microprobe the 100 µm opening left unresolved candidates near the Mini and
objective. The 20 µm insert resolves both. Mini collimates at +829.78 A with
the original objective excitation. The central 100 nm radius contains 1,262
arrivals with an RMS slope of 0.0436 mrad.

The [single-electron checks](data/installed_c12/pairs.json) cover 96 antipodal
pairs per mode. All 288 pairs had matching endpoint types. In Normal, 42 pairs
hit the C2 aperture and 54 reached the specimen. All 96 in each other mode reached
the specimen. With the probe hexapoles on, inversion applies only before the first
odd field. The full-path control rotates both field and launch by π. For the round
Microprobe the full direct inversion applies. The maximum tested position residual
was 0.000261 pm against a 1 pm limit. Single-ray histories retain double precision
because one float32 step at tens of micrometres can exceed this limit.

## Si [110] camera

Choose **Si [110] TEM… → Installed C1/C2 · Microprobe** with the linear projectors.
A current coordinated Microprobe trial takes priority if one is active. New
exposures use that trial's own landing record. The saved examples below use the
reference Microprobe above, a 6.159 nm specimen and 10 s exposure.

![Si 110 imaging and diffraction with the original C1/C2](data/installed_c12/tem_camera_modes.png)

The measured central flux sets the incident dose of the coherent multislice
calculation. The two simulations use the same exit wave and separately propagate
it through their calibrated projector settings. Native images count simulated
camera arrivals. The 4,096 weighted source launches estimate flux, so their
number differs from the sampled camera electron count.

| Camera mode | Incident | Unresolved | Blocked | Missed | Detected |
|---|---:|---:|---:|---:|---:|
| [400,000× imaging TIFF](data/installed_c12/tem_imaging/camera.tif) | 5,306,166 | 5,805 | 673,456 | 0 | 4,626,905 |
| [500 mm diffraction TIFF](data/installed_c12/tem_diffraction/camera.tif) | 5,306,166 | 5,805 | 66,256 | 0 | 5,234,105 |

## Reproduce in PowerShell

Run from the project root with an unused output directory. The first command
with a gun cache creates it. The other runs check the cache identity before reuse.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$tools = 'tools/nanoprobe_total_field'
$out = 'tmp/c12-check'
$gun = @('--gun-cache', "$out/gun.npz", '--count', 4096, '--seed', 1249)
New-Item -ItemType Directory -Path $out
& $py "$tools/illumination.py" "$out/base" @gun --propose-only
& $py "$tools/installed_c12_mesh.py" "$out/base/nano_probe/proposal.json" "$out/mesh.json"
& $py "$tools/illumination.py" "$out/normal" @gun --coupled --mode nano_probe --focus-lens C3
& $py "$tools/illumination.py" "$out/large" @gun --coupled --mode nano_probe_large_angle --focus-lens OL --baseline-large-angle
& $py "$tools/illumination.py" "$out/tem" @gun --coupled --mode micro_probe
& $py "$tools/illumination.py" "$out/first" @gun --coupled --mode micro_probe --spot-mm 549.997 --propose-only
& $py "$tools/illumination.py" "$out/second" @gun --coupled --mode micro_probe --second-mm 699 --propose-only
& $py "$tools/c12_control_check.py" "$out/controls.json" "$out/tem/micro_probe/proposal.json" "$out/first/micro_probe/proposal.json" "$out/second/micro_probe/proposal.json"
& $py "$tools/c12_pairs.py" "$out/pairs.json" "$out/large/nano_probe_large_angle" "$out/normal/nano_probe" "$out/tem/micro_probe"
& $py "$tools/tem_camera.py" "$out/camera" --mode both --illumination "$out/tem/micro_probe"
```
