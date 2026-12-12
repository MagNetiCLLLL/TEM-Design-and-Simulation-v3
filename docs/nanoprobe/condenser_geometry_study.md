# Isolated C1/C2 gap comparison

For a subsequent joint FEM design study, start with two gaps and the existing outer yoke. This arrangement gave the strongest independent local response near the installed currents of the three sections tested. A radial return between the packs further separates their fields, but leaves very little first-order focusing response to C2 near 0 A. The installed common gap and all operating points remain unchanged.

## Geometry and assumptions

The later [mechanical comparison](../references/cad-round-lenses.md) adds real seating features, a wider pole bore and winding supports to the split design. It uses fresh common mesh lines for its own controls. Keep the results below with the original simplified sections.

The computation reads the active geometry recipe, its linear permeability receipt, the column geometry manifest and the C2 foil position. All local lengths are in millimetres from the gun exit at 450 mm from the tip. All cases retain the 9.6 mm bore radius, the 81–85 mm yoke, both outer end plates and the same winding packs. These occupy radii 48–78 mm, with 300 turns at 5–95 mm and 540 turns at 119–281 mm. Unit winding current is distributed uniformly in each pack.

| Section | Pole gaps, local mm | Change from installed |
| --- | --- | --- |
| Installed | 90–110 | None |
| Split | 40–60 and 190–210 | Mirror the original noses about the individual lens references at 50 and 200 mm. Trim the C1 shanks to fit and use three carrier segments. |
| Split with return | 40–60 and 190–210 | Add a radial iron plate at 97.5–102.5 mm, from the centre carrier at radius 45.375 mm to the yoke at radius 81 mm. |

The unbridged split changes only the inner cartridge. The plate option extends beyond the cartridge into the space between the winding packs. Both remain inside the magnetic housing. This is a design hypothesis. Mechanical assembly, cooling, insulation, vacuum interfaces, saturation and non-axisymmetric hardware need separate checks. No mechanical change or design requirement is inferred from an operating manual.

## Results

Values below use 0.75 mm maximum internal pitch and 170 mm exterior air padding. Field peaks are expressed from the tip. The second current pair is a sensitivity trial to illustrate excitation dependence.

| Section | C1 / C2 peak mm | C1 / C2 peak mT/A | Axial cosine | Condition at (−10, 0) A | Condition at (−10, −0.5) A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Installed | 550.00 / 550.25 | 15.65 / 28.02 | 0.999996 | 41,398 | 40,444 |
| Split | 500.00 / 650.00 | 12.37 / 21.11 | 0.557414 | 10.02 | 6.61 |
| Split with return | 500.00 / 650.00 | 15.72 / 28.22 | 0.001225 | 4,077 | 25.84 |

The field cosine uses both signed, unclipped on-axis unit fields over the same 315 mm path to the foil. The condition number is the ratio of the two singular values of the current Jacobian of the foil transfer row [A, B/L], where L = 315 mm. The row acts on the input pair [r, L dr/dz] in the Larmor frame at 300 keV. A smaller ratio indicates more comparable responses in the chosen coordinates. The smallest singular value at (−10, 0) A changes from 0.0000457/A to 0.0686/A for the split, and to 0.000271/A with the plate.

The round-lens focusing term scales with the square of the total axial field. At zero C2 current its derivative with respect to C2 scales with the product of the two unit fields. Reducing spatial overlap toward zero can therefore suppress the first-order C2 response. Conditioning alone cannot establish a usable probe size, transmission or optical working point.

## Numerical checks and limits

The linear, axisymmetric A-phi solver uses relative permeability 18,302.82 for the iron, a shared triangular mesh with centroid material classification, and zero vector potential on the axis and remote boundaries. Tapered faces are approximated on this mesh. The axial fields are resampled every 0.25 mm. For paraxial transfer only, a single common interval of 12.424–237.576 mm local is retained for all cases. It includes the outer trial faces and the active bore-based fringe allowance at each end. At the finest pitch the discarded field norm fraction is below 0.0015 for each coil. This window does not prescribe separate supports for C1 and C2.

| Internal pitch / exterior air mm | Installed condition | Split condition | Split with return condition |
| --- | ---: | ---: | ---: |
| 2 / 170 | 37,918 | 10.135 | 4,070 |
| 1 / 170 | 40,640 | 10.037 | 4,074 |
| 0.75 / 170 | 41,398 | 10.022 | 4,077 |
| 1 / 340 | 40,640 | 10.037 | 4,070 |

At (−10, 0) A the split condition changes by about 0.15% between the two finest meshes and less than 0.001% on doubling the exterior at 1 mm pitch. The common gap is nearly singular, so its precise condition number is more sensitive to mesh changes. Linear solver residuals are reported separately in [condenser_geometry_study.json](data/condenser_geometry_study.json).

Only two coils and their iron are present. Other magnetic circuits, measured field errors, nonlinear iron, acceleration, source distribution, clipping, aberrations and optics beyond the foil are excluded. This calculation produces a diagnostic report only. Any decision to adopt a changed geometry would require a new joint three-dimensional solution and beam validation with the original optical criteria.

## Reproduction

Run from the project root in PowerShell. Each run creates a new directory under `tmp/`.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$python = '.\.venv\Scripts\python.exe'
$out = (New-Item -ItemType Directory -Path ('tmp/condenser-' + [guid]::NewGuid())).FullName
& $python tools/nanoprobe_total_field/condenser_geometry_study.py "$out/study-run.json"
& $python -m unittest discover -s tests -p test_condenser_geometry_study.py
```
