# Linear FEM with matched projector field strengths

For the four distinct installed pole sections and their recalibrated Si [110] images, see the [installed projector](installed_projector.md). This comparison uses a common compact cross section for all four trial lenses.

Open **Ray Diagram → Column Rays → Hard-Edge Lens FEM → Projector**. Choose **Installed · linear, no saturation** for the original geometry or **Compact poles · linear, no saturation** for the new field shapes. The original geometry remains the default. Both settings use the same incoming objective and illumination. The two [B–H calculations](projector_bh.md) remain independent options.

## What changes

The linear model applies B = μ₀ μᵣ H for every finite excitation. The stored relative permeability of the projector iron (ARMCO) is 18,302.81846. This finite coefficient stays fixed as H increases. There is no saturation threshold, thermal constraint or B–H extrapolation. Windings, pole sections, returns, apertures and the hard-edge windows still determine the spatial field and ray acceptance. The FEM field basis stays separate from the ideal-coil and thin-lens excitations.

The new option uses the existing compact design with a 6 mm gap, 10.75 mm bore radius and 480 turns. The FEM solve generates a separate response for each winding on a shared mesh. For a shape-only comparison, let bᵢ and cᵢ be the windowed axial responses per winding ampere in the installed and compact geometries. The conversion for lens i is

```
gain_i = sqrt( integral(b_i² dz) / integral(c_i² dz) )
compact coil A = gain_i × installed-equivalent input A
```

The same gain multiplies every radial sample of the compact response. OL has gain 1 and retains identical axial and off-axis samples. At equal input the isolated integral ∫Bz² dz is preserved for each downstream lens. Matching the integral leaves peak height, width, field overlap, rotation and thick-lens transport free to change. Use the projector tooltip to read the input and simulated winding currents separately. The saved calibration records both as `currents_a` and `coil_currents_a`.

![Installed and compact axial fields at equal input](data/projector_bh/compact_linear/shape/shape.png)

| Lens | Installed FWHM (mm) | Compact FWHM (mm) | Installed peak (T) | Compact peak (T) | Coil A per input A |
|---|---:|---:|---:|---:|---:|
| DL | 38.438 | 15.026 | 0.422 | 0.675 | 0.45985 |
| IL | 14.873 | 15.026 | 1.474 | 1.469 | 1.30969 |
| P1 | 48.050 | 15.026 | 0.516 | 0.942 | 0.55623 |
| P2 | 15.225 | 15.026 | 1.457 | 1.470 | 1.29802 |

The table holds the freshly calibrated installed 400,000× inputs fixed. The largest relative integral difference was 3.6 × 10⁻¹⁵. The compact profile loses image conjugacy at these inputs. Recalibration of DL, IL, P1 and P2 restores 400,000×, with |B| = 0.00463 mm in the independent symmetric-ray test. Reducing the mesh pitch from 0.500 to 0.375 mm changes the compact FWHM to 15.042 mm. The comparison is a numerical study of the specified model.

[0.500 mm calculation](data/projector_bh/compact_linear/shape/shape.json) · [0.375 mm calculation](data/projector_bh/compact_linear/shape/grid_0375.json) · [Field arrays before and after recalibration](data/projector_bh/compact_linear/shape/shape.npz)

## Si [110] after recalibration

![Counted TEM events in imaging and diffraction](data/projector_bh/compact_linear/tem_camera_modes.png)

Both 300 kV TEM exposures use the same coherent exit wave and a simulated dose of 1,830,160 electrons. The ideal camera records 1,595,570 hits in [imaging at 400,000×](data/projector_bh/compact_linear/tem_imaging/camera.tif) and 1,805,169 in [diffraction at 500 mm](data/projector_bh/compact_linear/tem_diffraction/camera.tif). Recounting every pixel and repeating the seeded sampling reproduced both frames. The largest centroid error for the [three indexed reflections](data/projector_bh/compact_linear/tem_diffraction/camera.json) was 0.0824 pixel.

![Si dumbbell and line profile from the HAADF scan](data/projector_bh/compact_linear/si110_hits_relay/si110.png)

The 50 mm HAADF scan keeps the 60 µm C2 insert and the same specimen arrivals for the three-band probe. Of 80,666,217 simulated incident electrons, 39,929 reached the annular detector at 39.98–120.30 mrad. The [channel recount](data/projector_bh/compact_linear/si110_hits_relay/audit.json) passed at all 289 scan positions. The midpoint lies 74.04% below the weaker Si column.

| Recalibrated simulated winding currents | DL (A) | IL (A) | P1 (A) | P2 (A) |
|---|---:|---:|---:|---:|
| [TEM imaging](data/projector_bh/compact_linear/tem_imaging/camera.json) | 2.890 | 12.665 | 13.826 | 17.235 |
| TEM diffraction | 3.221 | 11.625 | 3.745 | 10.553 |
| [HAADF](data/projector_bh/compact_linear/si110_hits_relay/si110.json) | 2.643 | 2.437 | 11.773 | 6.123 |

## Reproduce in a fresh output directory

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$t = 'tools/nanoprobe_total_field'
& $py "$t/projector_shape.py" tmp/shapes
& $py "$t/projector_shape.py" tmp/shapes-fine --pitch-mm 0.375
& $py "$t/tem_camera.py" tmp/linear-tem --mode both --compact-projector
& $py "$t/si110_image.py" tmp/linear-scan --trace docs/nanoprobe/data/si110_hits_relay --variant neither --compact-projector
```
