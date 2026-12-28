# Installed linear projector at 300 kV

Select **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Projector → Installed · linear, no saturation**. Use **Calibrate** and then **Lens fields…**. Select each lens to see its installed pole tips. **Full pole and coil section** adds the complete winding and pole extents. **Normalize each peak for display** changes the vertical plot scale only.

![Installed P1 with the four separately measured field widths](data/installed_linear/p1.png)

![Installed P2 with signed field amplitudes in tesla](data/installed_linear/p2.png)

## Geometry and fields

The calculation reads DL, IL, P1 and P2 from the installed FEM geometry recipe. Each winding has its own pole sections, returns and support window. The four lenses share one linear magnetic solve with constant ARMCO relative permeability 18,302.81846. No saturation or temperature model is active. The [compact trial](projector_shape.md) reuses the same pole profile at four locations and is excluded from these results. No geometry, excitation store or other calculation method is modified.

The field viewer measures the principal lobe of the magnitude of each winding's axial field. Half-height intersections are interpolated on the full transport grid before reducing the number of points for display. The optical solver uses the summed bore fields. Lengths below are in mm.

| Lens | Gap | Upper / lower bore radius | Coil length | Turns | FWHM, 0.500 mesh | FWHM, 0.375 mesh |
|---|---:|---:|---:|---:|---:|---:|
| DL | 23.5 | 33 / 20 | 90 | 360 | 38.438 | 38.423 |
| IL | 6 | 10.75 / 10.75 | 162 | 648 | 14.873 | 14.888 |
| P1 | 40 | 20 / 20 | 108 | 432 | 48.050 | 48.023 |
| P2 | 7 | 10.75 / 10.75 | 162 | 648 | 15.225 | 15.250 |

The largest width change between these grids is 0.162%. The two meshes were calibrated independently. At 500 mm the P1 current varies from 4.692 to 4.947 A despite close agreement in camera length. Multiple current combinations can reproduce the two paraxial constraints. This comparison does not establish uniqueness, coil-current convergence or hardware settings.

## Imaging and diffraction

The nominal mesh uses 0.500 mm pitch and 0.050 mm axial field sampling. All settings passed a refined integration and independent opposite-sign ray pencils along x and y. The [validation data](data/installed_linear/verification.json) include both grids, pole polygons, complete signed currents, transfer errors and checks on the received electrons.

| Mode | DL (A) | IL (A) | P1 (A) | P2 (A) | Measured scale | Counted hits |
|---|---:|---:|---:|---:|---:|---:|
| [TEM image](data/tem_imaging/camera.tif) | 41.68885 | 31.86339 | 48.09038 | 32.16139 | 400,000.065× | 1,595,570 |
| [TEM diffraction](data/tem_diffraction/camera.tif) | 7.33427 | 5.10894 | 4.69205 | 10.40095 | 500.000002 mm | 1,805,180 |
| [STEM HAADF](data/si110_hits_relay/si110.png) | 7.14376 | 8.71099 | 6.50598 | 3.77499 | 49.9999998 mm | 39,941 |

TEM keeps the existing split C1/C2 Microprobe illumination, with OL at −11.714 A. The fresh gun trace gave 3,584 specimen arrivals from 4,096 launches. The two coherent exposures of Si [110] use the same exit wave and 1,830,160 incident electrons each. The largest of three indexed diffraction centroid deviations is 0.111 pixel. The [camera frames](tem_camera_modes.png) reproduce the saved pixel events and numerical transfer arrays exactly.

STEM uses the original condenser geometry, the existing relay settings and a 60 µm C2 insert. OL is at −11.7138398041 A. The trace gave 536 specimen arrivals from 4,096 launches. All three channel files and the 289-pixel image reproduced exactly. The detector acceptance spans 39.98–123.14 mrad. Both Si columns are local maxima and the midpoint is 74.04% below the weaker column. Simulated counts include the exposure and scattering model. The incident weighted ray count has a different meaning.

## Symmetry and the P2 turn

The [paired launches](data/installed_linear/pairs.json) include 96 upstream pairs for each illumination and 264 additional specimen-plane pairs per recording mode. No pair had asymmetric interception. STEM includes a joint rotation of the launch and hexapole fields.

The separate 400,000× open-beam check launches the entire Microprobe population without sample scattering. Of 3,584 rays, 42 hit the camera, 3,540 meet a physical stop and two reach an axial turning point in P2 at 2,376.220 mm from the tip. This full-field diagnostic differs from the small illuminated crystal area used for the TEM camera simulation.

The usual propagation in z becomes singular as forward momentum vanishes. A suspected event is retraced from a valid checkpoint in arc length. A turn is accepted only if the axial direction cosine reaches zero with negative derivative before a wall, the momentum invariants hold and the event agrees under step halving. The paired source IDs are 3190 and 3191. The code stops at the first turn without following the subsequent upstream path. The open-beam archive uses stop index −3 for confirmed turns, −1 for a transmitted path and nonnegative values for physical stops. Indeterminate cases still raise an error. The count-image tracers retain their strict forward checks.

## Reproduce

Run in the project environment with fresh destinations. The final command compares the regenerated events with the corresponding installed examples and reruns all three calibrations on both meshes.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
& $py "$t/illumination.py" tmp/original-source --split --pitch-mm .75 --mode micro_probe --count 4096 --seed 1249
$source = 'tmp/original-source/micro_probe'
& $py "$t/tem_camera.py" tmp/original-tem --mode both --illumination $source
& $py "$t/si110_image.py" tmp/original-stem --variant neither --aperture-um 60
& $py "$t/projector_trace.py" tmp/original-open --mode imaging --target 400000 --incident $source --objective-um 30
& $py "$t/installed_pairs.py" tmp/original-pairs.json
& $py "$t/installed_validation.py" $source tmp/original-tem tmp/original-stem tmp/original-open tmp/original-check.json
```
