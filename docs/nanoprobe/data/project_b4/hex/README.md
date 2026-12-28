# Projection hexapoles and transfer stages

[Assembly and cuts](assembly.png) · [Bore field and backward leakage](field.png) · [Mesh study](verification.json) · [Coupled sensitivity](passive.json)

This is a proposed magnetic design for the image-side relay. All dimensions, turns and permeabilities are design choices. The drawings show the magnetic bodies. Fasteners, feedthroughs, winding leads, cooling and manufacturing allowances are outside the model.

Each 56 mm diameter, 22 mm long module contains six radial poles around an 8 mm bore, a cylindrical return yoke and two 1 mm annular endcaps. Each pole spans 24° and extends 12 mm axially. An 80-turn winding surrounds each leg. Its axial sides run from 14° to 22° on either side of the pole meridian at radii 8–18 mm. The return turns span 6.5–9.5 mm from the midplane on each side. Adjacent windings reverse sign. The 2.88 mm liner envelope has 1.12 mm radial clearance. The smallest gap between these seven magnetic bodies is 14 mm. The five round stages use a separate pole and pack definition.

## Field computation

The scalar-potential weak form solves ∇·[μ(Hs − ∇ψ)] = 0 in a three-dimensional cylindrical Q1 mesh. In the winding radial interval, the impressed radial field Hs equals NI divided by the pack depth, multiplied by two functions of angle and axial position. Both functions equal unity inside the winding and decrease linearly through the copper. Their curl contributions form closed axial side currents and azimuthal end currents. The winding region carries the actual distributed source term. The iron has constant relative permeability 2000 in the HP modules. Saturation and thermal effects are excluded.

Alternating poles allow an even reflection at the pole meridian and an odd reflection halfway to the next pole. The isolated solve also reflects the axial midplane. The outer radial and axial boundaries fix the potential to zero. A +30° rotation of the reference pole gives the normal-field convention By = G(x² − y²), Bx = 2Gxy. The solver uses millimetres and returns G in T/mm²/A.

The optical basis comes from the order-three potential at radius 2.5 mm. Inside that cylinder, each longitudinal Fourier component continues inward with the regular modified Bessel function I₃. Its cubic limit yields G. The particle integrator retains the scalar potential through degree five with its longitudinal field. A separate half-integer cosine expansion continues orders 3, 9 and 15 to finite radius to check this approximation. The comparison includes the 18–20 mm transport taper.

| Quantity per ampere | Nominal mesh | Refined mesh |
|---|---:|---:|
| Free unknowns | 18,216 | 64,610 |
| Peak G in T/mm²/A | 0.00484145 | 0.00486340 |
| Integrated G in T/mm/A | 0.0681323 | 0.0682112 |
| Absolute integral removed by taper | 1.936 ppm | 2.015 ppm |
| Relative vector L² error at r = 0.068 mm | 1.259 ppm | 1.332 ppm |
| Relative vector L² error at r = 0.130 mm | 1.261 ppm | 1.335 ppm |
| Relative vector L² error at r = 2.0 mm | 0.313% | 0.340% |

The L² norm integrates over angle and axial position at fixed radius. These errors measure the bore reduction on each mesh. Changes in the mesh itself are larger, with a 0.454% peak and 0.116% integral shift. Higher angular harmonics are mesh-sensitive near the bore wall. The attached [field archive](field.npz) contains the solved nodal potentials, coefficient curves and leakage samples. The runtime computes its own basis from geometry.

## Backward field

A separate unwindowed domain extends 3 m radially and axially from each isolated HP centre. The 77,025-unknown solve samples the maximum full vector norm over 121 angles in one symmetry sector. The sample is 490.800 mm upstream of HP1 and 650.800 mm upstream of HP2. The on-axis HP field vanishes by exact symmetry.

| Radius | HP1 in T/A | HP2 in T/A | Sum of sampled maxima in T |
|---|---:|---:|---:|
| 1.0 mm | 3.47 × 10⁻¹⁷ | 4.79 × 10⁻¹⁸ | 1.65 × 10⁻¹⁶ |
| 2.5 mm | 2.24 × 10⁻¹⁶ | 3.09 × 10⁻¹⁷ | 1.07 × 10⁻¹⁵ |

The last column uses [imaging currents](driven.json) of 4.56584 A and 1.46867 A. Taking absolute values before addition allows for independent clocking angles. The two HP currents are zero in diffraction. The five driven round lenses have a separate leakage assessment. The table excludes those round-lens fields.

Doubling the approximate exterior size from 1.6 to 3 m changes the coarse result at 2.5 mm by less than 0.13%. Mesh refinement shifts the same values by approximately 10% and 17%. At 18 mm upstream, adding endcaps cuts the matched-mesh field at 2.5 mm radius by a factor of 335. The shifted fringe cancellation gives a higher residual at the much more distant specimen with endcaps installed.

## Sensitivity to passive iron

The separate coupled calculation relaxes midplane symmetry and places both HP bodies on one mesh. It compares the pair alone against the same mesh with all five passive transfer stages and the passive objective return circuit. The polygonal faces are sampled at the element centres, giving a stepped approximation on slopes. The two HP meridians are aligned for this test so that a common angular sector suffices. The calibrated optical model allows individual clocking angles.

Adding round iron changes the order-three potential integral over ±30 mm by +0.71 ppm at HP1 and +1.43 ppm at HP2 on the 209,304-unknown mesh. The coarse and refined driven sums at 2.5 mm are about 2.8 × 10⁻²⁰ and 6.8 × 10⁻²⁰ T with this passive iron. Their spread precludes a precision prediction at that scale. Winding imbalance, feed leads, remanence and assembly errors can break the ideal cancellation. The isolated and coupled calculations are numerical sensitivity estimates only.

## Reproduction

From the repository root, choose fresh output paths. The scripts solve from geometry and active column definitions. The archived field and JSON outputs are never required as simulation inputs.

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m tools.nanoprobe_total_field.image_hex_fem tmp/new-hex --currents "4.565836065943097" "1.468674925325755"
.\.venv\Scripts\python.exe -m tools.nanoprobe_total_field.image_hex_passive tmp/new-hex/passive.json
.\.venv\Scripts\python.exe -m unittest discover -s tests/fem -p test_image_hex_fem.py
```
