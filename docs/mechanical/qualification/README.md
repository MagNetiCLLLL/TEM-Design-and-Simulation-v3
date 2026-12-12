# Corrector fits and vacuum continuity

The saved catalogue contains **13 module definitions, seven column variants and 84 assemblies**. Two checks deserve priority. Verify centring and angular registration at the steering inserts. Identify the mating hardware at the gun, optional blanker and recording inlet before treating the continuous axial vacuum path as a sealed mechanical assembly.

In the workbench, open **Help → Instrument mechanics**. Choose **Corrector fits** or **Vacuum continuity**, search for a part, joint or status, and select a row to inspect the assumptions. **Open qualification folder** locates the export. The view reads saved results and excludes unsaved instrument edits.

| File | Scope | Result |
| --- | --- | --- |
| [Corrector.csv](Corrector.csv) | One limiting interface per check and distinct column variant | 86 rows, 70 pass and 16 review |
| [Vacuum.csv](Vacuum.csv) | One row per saved module combination | 84 rows, all 84 review |
| [Fits.json.gz](Fits.json.gz) | Complete numerical results and source fingerprints | 27 TOML inputs, schema `temsim-mechanical-qualification-v1` |

A corrector row can apply to several assemblies. The vacuum totals count repeated interfaces across builds. The two tables use different denominators.

## Corrector fits

The [corrector study](../../references/corrector-fits.md) covers all five variants with correctors. The plain C2 and C3 columns contribute no corrector interfaces. All 86 evaluated margins are positive at nominal geometry and under the smaller perturbation. Six probe DPH inserts contribute 12 review rows, one each for the liner and pole interfaces. The four image-equipped variants contribute one DPH2 clocking review each.

| Interface | Nominal | Small perturbation | Combined perturbation |
| --- | ---: | ---: | ---: |
| Probe DPH outer cover to pole tips | 60.00 µm | 27.71 µm | −4.59 µm |
| Probe DPH carrier to liner | 60.00 µm | 27.71 µm | −4.59 µm |
| Image DPH2 saddle side to nearest pin stem | 272.34 µm | 208.45 µm | −34.61 µm |

The small case uses 15 µm relative offset, 5 µm per opposing face and 1 mrad relative tilt. The combined case uses 30 µm, 10 µm and 2 mrad. The image saddle side checks add 0.05° and 0.50° of relative clocking respectively. These illustrative bounds use finite engagement lengths and the saved mechanical angles. No manufacturing distribution or measured alignment error is assumed.

A negative scenario margin means that the allowance can consume the available space. It does not prove a collision in the installed geometry. With all other combined terms fixed, the limiting probe outer fit closes at 25.41 µm of offset and the image DPH2 fit closes at 0.423° of relative rotation. Each inverse limit varies one input at a time. The separate 35 µm probe support trial leaves only about 0.41 µm of margin and changes the interlayer bond. The installed support dimensions remain unchanged.

## Vacuum continuity

The [vacuum study](../../references/vacuum-continuity.md) found complete axial coverage across 8,886 bore sections and 7,386 conducting liner sections. Only 1,820 liner sections represent independent material shells. For 42 filtered paths, the check stops at the filter entrance aperture. The other 42 paths extend to the recording module exit.

Of **210 module joints**, 126 have two independent faces without radial overlap. Each of the following occurs in 42 assemblies. Values are nominal radial separations between coaxial end annuli.

| Joint | Gap |
| --- | ---: |
| Gun to column | 0.13 mm |
| Gun to blanker | 0.25 mm |
| Blanker to column | 0.63 mm |

The remaining 84 joints terminate at a component boundary at the recording inlet. A second physical OD is unavailable, so the overlap is unknown. An adapter or common housing could bridge a gap. A continuous model bore cannot establish sealing or leakage.

The 36 probe-corrected builds have a minimum uncut liner wall of 0.12 mm. Slots are excluded from that minimum. The 84 assemblies contain 156 aperture slots. Twelve assemblies declare supports for every strip and 72 lack at least one support definition. Feedthrough sealing, actuator travel, loaded strength, the curved filter branch and full three-dimensional interference remain outside this check.

## Evidence and status

The [patent discussion](../../references/corrector-fits.md#evidence-and-limits) distinguishes the rolled flexible winding in [US20090079531A1](https://patents.google.com/patent/US20090079531A1/en), the optional coil former in [JP2004241190A](https://patents.google.com/patent/JP2004241190A/en) and the three-or-more-field arrangement in [EP1941531A2](https://patents.google.com/patent/EP1941531A2/en). These are structural precedents. The dimensions, error scenarios and mechanical margins above apply to the project models.

- **Pass** means the tested condition holds in the stated scope.
- **Review** denotes a depleted allowance, missing mechanical evidence or an unresolved interface.
- **Error** flags a nominal fit failure or an inconsistent vacuum geometry check. Neither table contains errors in this snapshot.

Thermal growth, preload, assembly order and optical performance require independent evaluation. These reports do not modify the geometry, field models or working points.

## Reproduce the export

From the project root, use the project Python environment and a new destination. The [exporter](../../../src/temsim/cad/qualification.py) rejects an existing destination and checks the saved TOML fingerprints before publishing all three files. A fresh export can be compared with the bundled snapshot.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '1'
$env:OMP_THREAD_LIMIT = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$run = Join-Path 'tmp' ('qualification-' + [guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe -m temsim.cad.qualification --output $run
```

The CSV files retain scenario and joint details as JSON cells. The compressed JSON preserves the nested records and null values. A null overlap indicates a missing physical mating face. A null inverse limit means that reducing that particular error to zero would still leave no strictly positive clearance under the other assumed deviations.
