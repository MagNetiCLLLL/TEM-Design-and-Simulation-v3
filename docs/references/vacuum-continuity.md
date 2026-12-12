# Axial vacuum continuity

All 84 saved assemblies have continuous axial bore and conducting liner spans. All 84 require **mechanical review**. At least one pair of independent tube faces in each assembly has no radial overlap. Each column also ends against a component boundary for which the model supplies only one tube face. These observations establish where mating hardware needs evidence. They do not establish a leak or a vacuum seal.

## What the audit measures

The [catalogue visitor](../../src/temsim/manifest_editor.py) supplies each resolved assembly to [check_continuity](../../src/temsim/cad/vacuum_continuity.py). Distances are in millimetres along the installed global Z axis. ID and OD denote diameters. Positive Z points toward the recording system.

- **Axial coverage.** The source port is at zero. The check includes upstream gun hardware starting at −6 or −2.5. Adjacent module ports must agree. Each ordered chain must contain finite positive lengths and IDs and cover its expected span without missing or overlapping sections. The numerical comparison allowance of `1e-8 mm` only handles coordinate round-off.
- **Branch limit.** In 42 direct paths the endpoint is the recording module exit. In the 42 filtered paths it is the centre of the filter entrance aperture. The curved branch, its downstream devices and their vacuum interfaces remain outside this one-dimensional check.
- **Equivalent sections.** The [module resolver](../../src/temsim/column/module_assembly.py) supplies an expected sequence of owners, positions and dimensions. The check compares both installed chains with that sequence, including OD and wall thickness for conducting liners. This catches stale or damaged resolved geometry. It cannot independently validate the resolver's physical assumptions. Across all builds there are 8,886 bore sections and 7,386 conducting liner sections. A local aperture or deflector can narrow the model bore within a larger tube. The minimum model ID is 0.5 in 56 builds, 1 in 14 and 4 in 14. These values exclude a separate analysis of selected working apertures and beam envelopes.
- **Independent material.** The [liner material rules](../../src/temsim/cad/stage_holder.py) identify 1,820 independent liner sections across the catalogue. Component-owned conducting boundaries supply no second material shell. Repeated occurrences of the same part key retain their axial order.

## Interface findings

At each module plane the audit uses the actual end OD from the installed material profile when available. For coaxial faces A and B the signed radial overlap is `(min(OD_A, OD_B) − max(ID_A, ID_B)) / 2`. A negative value gives a radial gap. Zero gives edge contact. A positive value gives a nominal annular seat. This calculation assumes coincident axial faces and coaxial parts, without tilt, runout or manufacturing allowance.

| Module joint | Builds | Upstream ID / OD | Downstream ID / OD | Signed radial overlap |
| --- | ---: | ---: | ---: | ---: |
| Gun to column | 42 | 5 / 5.5 | 5.76 / 19.2 | −0.13 |
| Gun to blanker | 42 | 5 / 5.5 | 4 / 4.5 | −0.25 |
| Blanker to column | 42 | 4 / 4.5 | 5.76 / 19.2 | −0.63 |
| Column to recording system | 84 | 5.76 / 6.26 | Component boundary | Unknown |

The 210 joints comprise 126 pairs lacking face overlap and 84 component boundaries. The latter have a null overlap in the report. The downstream equivalent bore of 20 at the recording system cannot supply a mating OD. Before changing the drift or tube ID, identify any adapter or common housing at the gun and optional blanker, and the actual carrier interface at the recording inlet.

## Continuous column tube

The [material profile](../../src/temsim/cad/vacuum_tube.py) must terminate at the upper objective connector station with matching ID and OD. The nominal end diameters are 5.76 and 19.2. Local reductions in OD affect the radial wall. The thinnest uncut nominal wall is 0.12 in the 36 probe-corrected assemblies, 5.72 in the other 36 C3 assemblies and 6.72 in the 12 C2 assemblies. These minimums exclude intentional slots and do not specify a permissible wall thickness.

Each inserted strip needs a unique slot within the installed tube and clear of any assigned terminal wall. The 12 C2 builds have one slot each and the other 72 have two each, giving 156 in total. The [support check](../../src/temsim/cad/aperture_support.py) keeps declared rods and screws on the exterior side with the configured radial clearance. Only the 12 builds using [C3 with probe correction alone](../../configs/instruments/column/C3_ProbeCorrector.toml) declare both supports. The other 72 need additional dimensions. The slot boxes describe the cutouts. They do not specify a sealed feedthrough, actuator travel or the vacuum boundary around the carrier. See [aperture hardware](cad-gun-filter-apertures.md) for the reconstruction assumptions.

## Reading the report

The [qualification export](../../src/temsim/cad/qualification.py) includes one assembly per row in `Vacuum.csv` and the complete records under `vacuum` in `Fits.json.gz`. The `joins` list retains the two numerical bore IDs, both available physical faces, the interface plane and the contact classification. `tube_restrictions` lists local reductions of equivalent ID. `unverified_supports` lists strips lacking explicit external hardware dimensions.

| Status | Interpretation |
| --- | --- |
| `error` | An axial chain, installed section, port, material profile, slot or declared support fails a geometry check. Remaining measurements may be incomplete. |
| `review` | The axial model is consistent but at least one joint, support or branch still needs evidence. |
| `pass` | All checks in this scope are satisfied. Vacuum sealing, structural strength, alignment under load and leak performance require separate verification. |

Run the [regression tests](../../tests/cad/test_vacuum_continuity.py) from the repository root in PowerShell. The tests use in-memory copies for the damaged cases and leave the saved declarations unchanged.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '1'
$env:OMP_THREAD_LIMIT = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests/cad -p test_vacuum_continuity.py
```
