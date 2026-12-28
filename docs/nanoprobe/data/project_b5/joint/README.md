# Joint magnetic verification of the image corrector

[Field profiles and leakage](joint.png) · [Numerical report](verification.json) · [Driven curves](driven.npz)

## Scope and geometry

This calculation covers the **incremental field produced by the image-corrector currents**. The same 3D mesh includes TL11, TL12, TL21, TL22, ADL, both independently clocked hexapoles, an air-core dodecapole and the unexcited objective iron. The much larger field from the objective winding itself and the downstream projector stages are excluded. The single-module sections, clocking and currents are design variables. They do not represent manufacturer measurements.

TL11 has a high-permeability sleeve at radii 31–36 mm, extending 19.5 mm on both sides of its centre at 1830 mm from the emitter. Each 3 mm endcap leaves a 4 mm bore radius. Relative permeability is 8000. The unshielded control replaces this iron with air on the very same mesh.

The two six-pole assemblies retain 80 turns per pole, 4 mm tip radius, 22 mm total length and 56 mm return diameter. Their first pole meridians lie at 30° and 30° plus 0.12678343 rad. The dodecapole at 2332 mm spans radii 4–7 mm. Its 80-turn distributed winding function is constant through ±9 mm, then falls linearly to zero at ±12 mm. The angular factors are sin(6θ) and −cos(6θ). A single current I at clock angle φ excites these quadratures with I cos(6φ) and I sin(6φ). This continuum winding approximation resolves the finite axial return of the current and excludes individual leads.

## Common 3D solve

The weak equation enforces a divergence-free flux μ(Hs − ∇ψ) with trilinear cylindrical elements. The radial impressed field Hs for each multipole has a curl forming the axial side currents and closing end turns. The round-coil impressed field points along z inside the finite pack interval and ramps linearly in radius through the copper. All winding responses use one material map. In this linear model, solving for nine unit load columns and multiplying by their simultaneous current vector is equivalent to applying the combined load in a single right-hand side.

The complete iron pattern repeats every 60°. The antiperiodic part of the field contains orders 3, 9, 15 and higher. The periodic part contains the axisymmetric field, order 6 and higher multiples of six. Both parity systems use the same grid, with cuts at the actual angular material boundaries of each pole set. The angular mass and stiffness matrices are diagonalized separately inside each pole sleeve and in the remaining volume. Static condensation couples the subdomains by enforcing common potential and normal flux at their shared interfaces. This retains all angular finite-element degrees of freedom and releases the axial midplane symmetry.

The bore reduction samples ψ on a 2.5 mm radius vacuum cylinder. For order zero the integrated axial Hs is removed before spectral differentiation. Each longitudinal frequency is continued toward the axis with the regular modified Bessel function of its angular order. The returned field coefficients use a complex normal and skew convention. With w = x + iy in mm, the leading transverse field obeys By + i Bx = conjugate(Gₘ) wᵐ⁻¹. The magnetic verification retains the unwindowed fringe. Optical tracking separately selects the local m = 0, 3 and 6 basis functions.

## Backward field at the specimen

Each signed Bz value below is the 1 mm axial average from the direct nodal potential difference across the specimen at z = 1599.1999975 mm. No hard-edge cutoff contributes to the reduction. The plotted continuous curves instead show the reconstructed pointwise field. In the nominal mesh the two estimates at the specimen agree within 1%.

| Insert excitation | Previous design, nT | Current drives without shield, nT | Current drives with shield, nT | Refined shield, nT | Reduction in magnitude at fixed drives |
|---|---:|---:|---:|---:|---:|
| Imaging, camera | +69.5164 | +70.4196 | −1.4096 | −1.4106 | 49.96× |
| Diffraction, camera | +82.2832 | +81.5757 | +4.3577 | +4.3239 | 18.72× |
| Diffraction, fluorescent screen | +82.2239 | +81.4768 | +4.2508 | +4.2183 | 19.17× |

The previous-design column is a fresh solve for the former winding currents and 0.10307398557163812 rad HP2 rotation. It has no TL11 shield or DP excitation. The remaining three columns use the current calibrated drives throughout. The TL11 contribution per ampere alone decreases from +24.076 to +0.328 nT/A. After shielding, other stages set the sign and magnitude of the residual. In imaging mode their five signed contributions are approximately +0.985, −6.272, +5.822, −2.810 and +0.865 nT in TL11, TL12, TL21, TL22 and ADL order. Axisymmetric leakage from the multipole currents is negligible under the exact winding symmetry.

## Mesh dependence and limits

| Quantity | Nominal | Refined |
|---|---:|---:|
| Nodes in r × θ × z, including sector endpoints | 51 × 19 × 432 | 86 × 23 × 622 |
| Coupled free unknowns across both parity systems | 758,950 | 2,292,140 |
| Exterior radial boundary and axial padding, mm | 800 | 1,250 |
| Magnitude of integrated HP1 coefficient, T/mm/A | 0.06818984 | 0.06847955 |
| Magnitude of integrated HP2 coefficient, T/mm/A | 0.06818936 | 0.06847890 |
| Magnitude of integrated normal DP coefficient, T/mm⁴/A | 0.00032967 | 0.00037773 |
| Magnitude of integrated skew DP coefficient, T/mm⁴/A | 0.00032878 | 0.00037687 |

The largest relative interface residual in these two solves is 2.1 × 10⁻¹¹. This tests the linear solve. The finite-element discretization has a larger impact. HP integrals shift about 0.425%. The normal DP integral increases 14.6% with refinement. An independent free-space Green-function calculation gives 0.00038721 T/mm⁴/A for the finite distributed winding, placing the nominal and refined estimates 14.86% and 2.45% below that reference. The full coupled calculation includes surrounding iron, so exact agreement with isolated vacuum is not required. DP amplitude and optical tuning remain sensitive to the chosen mesh. Both meshes explicitly resolve the air on either side of DP through ±28 mm. A regression test checks the resulting fringe symmetry.

The materials are linear with fixed permeability. The model omits saturation, hysteresis, heating, winding imbalance, feed leads and manufacturing errors. Sloping round-pole faces use cell-centre material selection. The outer boundary fixes scalar potential to zero, and changing both padding and density measures their combined sensitivity. The optics calculation uses a near-axis expansion and local windows. The reported unwindowed magnetic field is a separate check on those assumptions. The leakage values predict an ideal incremental on-axis response, with no claim about mechanical tolerances or a built instrument.

## Reproduction

Run from the repository root with fresh output paths. The verification tool reads the current and previous projector input configurations, physical geometry and installed objective definition. All magnetic fields are solved again. The scratch directory receives four full-resolution basis archives. The report directory receives the JSON, figure and driven field curves sampled at 0.1 mm.

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m tools.nanoprobe_total_field.image_joint tmp/new-joint-bases tmp/new-joint-report configs/physics/normal_projector_joint.json
.\.venv\Scripts\python.exe -m unittest discover -s tests/fem -p test_image_joint.py
```

For the optical retest, the nominal solve uses `scale=.65`, `padding=800.` and `dense_fringe=True`. The refined solve uses `scale=.90`, `padding=1250.`, `angular_scale=1.`, `radial_pitch=.2` and `dense_fringe=True`. The two parity systems and their basis names appear in the numerical report. The hash covers the four full-resolution arrays before transport windows or decimation. Small floating-point differences between BLAS and sparse-solver builds can change the exact byte hash.
