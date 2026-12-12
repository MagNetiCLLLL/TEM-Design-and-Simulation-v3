# Magnetic hardware across the column variants

The [catalogue](../../../configs/instruments/catalog.toml) selects one of seven [columns](../../../configs/instruments/column/). C2 has no C3 lens. The six C3 variants share the C3 winding. Three have a probe corrector, four have an image corrector, and two of those four use B-COR. Combined columns contain both families. Treat a repeated component key as a variant-specific installation.

## Round-lens sections

All sizes are nominal millimetres. The first pair gives the pole bore and maximum outside diameter. ID and OD refer to the winding envelope and yoke respectively. A slash separates paired values. Selected dimensions are rounded to 0.001 mm here. Read the manifests for full precision.

| Family | Pole bore / OD | Winding ID / OD | Pack length | Turns | Yoke ID / OD |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 19.2 / 60 | 96 / 156 | 90 | 300 | 162 / 170 |
| C2 | 19.2 / 60 | 96 / 156 | 162 | 540 | 162 / 170 |
| C3 | 18 / 92 | 96 / 156 | 153 | 510 | 162 / 170 |
| Mini-condenser | 20 / 32 | 34 / 51 | 18 | 17 | 54 / 56 |
| Probe adapter | 20 / 66.33 | 78.33 / 91.05 | 32.76 | 23 | 99.05 / 170 |
| Probe TL12 | 20 / 66.33 | 78.33 / 93.63 | 22.86 | 19 | 101.63 / 170 |
| Probe TL21 | 20 / 66.33 | 78.33 / 93.316 | 22.95 | 19 | 101.316 / 170 |
| Probe TL22 | 20 / 66.33 | 78.33 / 93.511 | 22.95 | 19 | 101.511 / 170 |
| Image TL11 | 20 / 103.18 | 115.18 / 145.398 | 40.5 | 68 | 153.398 / 170 |
| Image TL12 | 13 / 73.7 | 85.7 / 101.065 | 41.4 | 35 | 109.065 / 150 |
| Image TL21 and B-COR TL31 | 13 / 62.645 | 75 / 99.960 | 32.4 | 45 each | 107.960 / 170 |
| Image TL22 and B-COR TL32 | 13 / 62.645 | 75 / 99.757 | 32.4 | 45 each | 107.757 / 170 |
| Image adapter | 13 / 58.96 | 75 / 89.515 | 32.4 | 26 | 97.515 / 170 |

C1 and C2 each supply one pole to the [shared-gap cartridge](../cad-round-lenses.md). Its two-gap trial stays separate. For the objective, the two pack intervals, two different winding IDs and two distinct return paths require a [separate table](../cad-objective-upper-hardware.md).

## Small hardware and material boundaries

| Component | Configured geometry and material | Interpretation |
| --- | --- | --- |
| Probe and image transfer lenses and adapters | Concentric pole sleeves with 2 mm radial wall and 2 mm axial length per end. Soft-magnetic return plates 0.4 mm thick span from sleeve OD to yoke ID. | Read each pair of saved material intervals. The empty space between its two members contains no sleeve or plate material. |
| Probe adapter and TL12, TL21, TL22 | Housing carries 0.1 mm insulation and a 0.5 mm passive copper plate at each winding end. | These are additional to the magnetic return plates. The image-side hardware has no matching cooling recipe. |
| C3 end layers | Housing carries 0.5 mm insulation plus 2 mm passive copper plate per end. | In the saved probe-only column these occupy part of the added magnetic end plates. See below. |
| Auxiliary multipole return sleeves | Probe QPH2, HPC, QPC, QPH1, HPOL and QPOL use Ø64 / 74. The image polarizer uses Ø68 / 78. | The soft-magnetic class specifies no measured alloy grade. |
| Hexapole roots | Six local sleeves per stage. Configured depth / wall are 1.2 / 0.55 on the probe side and 3 / 1.5 on the image side. | The pin material assignment covers pins only. Sleeve and yoke assignments require their own evidence. |

The [round pole bodies](../../../src/temsim/cad/round_lenses.py) and image hexapole pins reference [ARMCO pure iron](../../../configs/materials/magnetic/armco_pure_iron.toml). The [probe hexapole](../cad-probe-corrector.md) pins reference [PERMENORM 5000 H2](../../../configs/materials/magnetic/permenorm_5000_h2.toml). Treat these as pinned magnetisation references. Avoid applying one pole grade to the whole housing, support hardware or insulation. Copper winding counts do not identify a conductor alloy, packing fraction or cooling performance.

## Interference to resolve

In the [probe-only column](../../../configs/instruments/column/C3_ProbeCorrector.toml), the added C3 magnetic end plates span z = 380–388.5 and 541.5–550 at radii 46–81. Both insulating layers and both cooling plates occupy the same axial bands at z = 386–388.5 and 541.5–544, radii 48–78. These four material overlaps require a dedicated recess or a revised return profile before mechanical release. A proposed recess needs a fresh magnetic check. The other five C3 columns lack those added magnetic end plates.

## Public precedents

- [US5563415A](https://patents.google.com/patent/US5563415A/en) describes a magnetic return yoke around an excitation coil. Its low-voltage lens does not determine the dimensions of a TEM transfer lens.
- [US4306149A, Fig. 2](https://patents.google.com/patent/US4306149A/en) shows an auxiliary lens associated with the objective. It supports the placement concept only.
- [JP2004241190A, Figs. 6–7](https://patents.google.com/patent/JP2004241190A/en) discusses multipole mounting, winding formers and the cylindrical yoke. The project sleeve wall and root depth remain engineering choices.
- [JP2967966B2, Fig. 8](https://patents.google.com/patent/JP2967966B2/en) shows insulated cooling hardware at a winding. The [end-layer generator](../../../src/temsim/cad/round_lens_end_hardware.py) uses the local housing recipe. It makes no prediction of heat removal or eddy-current response.
