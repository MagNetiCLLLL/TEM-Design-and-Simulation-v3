# Full instrument mechanical register

Open **Help → Instrument mechanics** in the workbench. Filter **Open findings** by variant or part key. In **All checks**, search for `sample_holder` to compare travel and tilt. **Fit trials** shows the installed objective opening and two alternative C3 designs. **Parts**, **CAD regions** and **Raw record** provide dimensions, material assignments and sources. [Corrector fits and vacuum continuity](../qualification/README.md) have separate results. The viewer reads saved snapshots on demand without a field solve.

[Part register](Parts.csv) · [Material regions](Regions.csv) · [Checks](Checks.csv) · [Complete assemblies](Assemblies.csv) · [Detailed data](Inventory.json.gz)

## Coverage

The instrument catalog contains 912 variant-specific entries with 272 different keys. These include 734 rows with CAD material, 26 winding-only rows, 78 parent assemblies, 58 control channels without material, 3 virtual references, 6 additional entries without independent solids and 7 specimen envelopes. A shared key can refer to a different definition in a different variant. Use the **variant and key together**.

| Module file stem | Entries | Explicit material domains | Pass | Review | Conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| FEG | 11 | 1 | 18 | 2 | 0 |
| FEG_Mono | 13 | 0 | 17 | 6 | 0 |
| Thermionic | 8 | 0 | 8 | 5 | 0 |
| ElectrostaticBeamBlanker | 2 | 0 | 2 | 2 | 0 |
| C2 | 39 | 6 | 51 | 12 | 0 |
| C3 | 47 | 8 | 60 | 14 | 0 |
| C3_ProbeCorrector | 109 | 26 | 100 | 13 | 4 |
| C3_ImageCorrector | 110 | 20 | 87 | 18 | 0 |
| C3_ProbeCorrector_ImageCorrector | 167 | 30 | 122 | 20 | 0 |
| C3_BCOR | 127 | 25 | 97 | 19 | 0 |
| C3_ProbeCorrector_BCOR | 184 | 35 | 132 | 21 | 0 |
| NoEnergyFilter | 38 | 8 | 38 | 8 | 0 |
| EnergyFilter | 57 | 8 | 68 | 21 | 0 |
| **Total** | **912** | **167** | **800** | **161** | **4** |

The assembly resolver checked 84 combinations of 3 guns, optional blanking, 7 columns and 2 recording systems. It verified interface compatibility, unique part ownership and module placement for 14,366 resolved entries. The catalogue spans 2,413.15 to 3,914.4 mm from source datum to exit. The assembly file retains all 1,820 physical liner instances across selections, indexed by segment so repeated drift keys cannot overwrite each other. It excludes equivalent solver walls inside hardware.

The dimensional audit classified 10,318 numeric values, including position, operating limits and array elements. The material register groups 181,084 analytic CAD solids into 3,460 region records. Individual winding turns contribute many solids. Neither metric is a count of purchased components. The inventory uses saved module coordinates, default aperture position and nominal poses. It covers the resolved catalog, the common stage, projector stack, detector chamber, filter, source definitions, EDS definition and support grid catalog. Physical liner coordinates in the assemblies file are absolute.

## What needs attention

**Error** identifies a conflict in current geometry. **Review** identifies a contact, assumption, missing definition or unverified interface. **Pass** applies only to the stated nominal check. None of the 84 selections underwent a complete all-pairs moving-body simulation.

The four conflicts all occur in **C3_ProbeCorrector**. Two 2 mm cooling plates and two 0.5 mm insulation layers intersect the C3 iron end plates at radii 48–78 mm. Their combined overlap is 59,376.10 mm³. Both C3 alternatives below preserve the winding envelope and remain separate from the active configuration.

![Cross-sections of the C3 winding and objective access opening](Fit-trials.png)

| STEP assembly | Status | Geometry and verification |
| --- | --- | --- |
| [C3 winding seats](C3-seats.step) | Candidate | Recess each iron end plate 2.50 mm at radii 47.9–78.1 mm. A 6 mm backing remains with 0.10 mm radial allowance per edge. The magnetic return section changes. |
| [C3 split spreaders](C3-spreaders.step) | Candidate | Keep the iron intact. Place two 24 mm wide bands around the winding, each with 0.5 mm insulation, 2 mm copper and a 1 mm slit in the copper. The radial clearance to the yoke is 0.5 mm. |
| [Objective access](Objective-access.step) | Installed in mechanical CAD | The Ø12.5 mm housing opening also cuts the bridge on +X at local Z = 1,149.2 mm. This clears the former 577.42 mm³ shaft interference. The Ø7 mm shaft has 2.75 mm radial clearance in the bridge and 1 mm in the stage port. |

The [STEP results](Fit-trials.json) record baseline intersections, part identities, file hashes and reimported geometry. OpenCASCADE found no positive-volume overlap in either C3 candidate (11 solids, 55 pairs each) or the installed objective subset (12 solids, 66 pairs). [US3394254A, Fig. 3](https://patents.google.com/patent/US3394254A/en) provides a precedent for a circumferential jacket only. The [split bands](../../../src/temsim/cad/c3_spreaders.py) use project dimensions. Heat extraction and thermal performance remain unverified.

Hard-Edge retains the full round bridge and omits mounting openings. The installed side port leaves that field model unchanged and requires no magnetic requalification within it.

**Holder motion.** All seven columns pass the continuous 0–400 mm retraction check at zero tilt, including the EDS assemblies. All seven require tilt review. The inserted tip intersects the objective aperture at both trial angles of ±30°. See [motion checks and limits](../../references/cad-stage-holder.md#motion-checks-and-limits).

## Dimensions and material evidence

- [Source, aperture and filter hardware](../../references/cad-gun-filter-apertures.md). The FEG accelerator has seven sleeve segments with one shared material domain. A 46 mm radial space between the sleeve and ring does not specify how to support the sleeve. Thermionic ring spacing alone cannot determine thickness.
- [C1/C2 design](../../references/cad-round-lenses.md) and [column return paths](../../references/column-magnetic-hardware/README.md). Fourteen nominal liner contacts at the two condenser poles span the seven columns. Six variants still declare mixed cartridge material. Do not copy the single resolved grade across them.
- [Corrector hardware](../../references/cad-probe-corrector.md). The probe insert has 0.060 mm nominal radial clearance on each side. The liner reaches 0.120 mm wall thickness locally. A fit under load and at temperature remains unverified.
- [Objective winding](../../references/cad-objective-upper-hardware.md) and [pole dimensions](../../references/objective-pole-piece-dimensions.md). Each objective coil row has a 162 mm axial allocation. Its actual two material intervals are 145 mm each. The Ø80 mm coil ID in the probe-corrector column differs from the Ø60 mm in the other six variants.
- [Holder and supports](../../references/cad-stage-holder.md). A Ø3.05 mm grid fits the Ø3.10 mm seat with 0.025 mm nominal radial clearance. The register includes all ten grid types and the separate support material options. Tilt, retention and tolerances remain open.
- [Detectors and projection](../../references/cad-detectors.md). The two recording configurations use different intermediate-lens windings, 162 mm with 648 turns and 180 mm with 720 turns. The filter branch uses local path coordinates even where the z allocation is zero. Its camera enclosure remains unspecified. The six EDS heads have reconstructed dimensions.

Across 164 rows, 160 domains use ARMCO pure iron and seven use PERMENORM 5000 H2. These are explicit static model assignments. CAD classes, estimated support materials, vacuum passage and electrical properties are separate. The unassigned-material check flags 25 variant entries with at least one wholly unspecified region. Other material reviews include provisional aperture plates, sleeve polymers, seals and corrector components. A public patent can establish a plausible arrangement without determining a specific material grade or a manufacturing tolerance.

## Rebuild from the current configuration

Use the project interpreter from the checkout root. The [generator](../../../src/temsim/cad/mechanical_report.py) writes a new directory. Omit `--trials` to examine a modified catalog without assuming that the saved STEP studies still apply.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '1'
$env:OMP_THREAD_LIMIT = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$run = Join-Path 'tmp' ('instrument-' + [guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe -m temsim.cad.mechanical_report $run --trials
```

The exported CSVs retain their explicit units. Array values use JSON within cells. Use the compressed JSON for the full material library metadata, source links, nominal liner profiles, slot identities and detailed results. An empty grade indicates that no material assignment was found for that region. It does not assert that the region is iron or vacuum.
