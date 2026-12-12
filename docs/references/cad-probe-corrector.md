# Probe corrector, insert clearances and material domains

The probe section is present in [C3 + Probe Corrector](../../configs/instruments/column/C3_ProbeCorrector.toml), [the B-COR combination](../../configs/instruments/column/C3_ProbeCorrector_BCOR.toml) and [the image-corrector combination](../../configs/instruments/column/C3_ProbeCorrector_ImageCorrector.toml). Dimensions below use millimetres and Z is local to the column. Follow the individual part keys when comparing the downstream image corrector. A matching channel abbreviation does not imply interchangeable hardware.

## Primary pole systems

| Parameter | Probe HP2 | Probe HP1 |
| --- | ---: | ---: |
| Centre Z | 694.500 | 850.850 |
| Mechanical length / effective length | 30 / 6 | 30 / 10 |
| Assembly OD / clear bore | 152 / 8 | 152 / 8 |
| Tip width / root width | 2.448 / 4.896 | 2.448 / 4.896 |
| Taper length / stem height | 5 / 7.280 | 5 / 7.240 |
| Yoke length / radial thickness | 16 / 5.610 | 16 / 5.610 |
| Coil window, width × height | 6.885 × 8.736 | 6.885 × 8.688 |
| Radial winding length / turns per coil | 6.885 / 2 | 6.885 / 2 |

The two effective lengths belong to the optical model. Each CAD pole remains 30 long. The [CEOS CESCOR product reference](https://www.ceos-gmbh.de/de/produkte/stemkorrektoren/cescor) recorded in the manifest gives a 255 × 337 × 255 external H × W × D reference. The mounting datums are unknown. Do not rescale the pole spacing or transfer-lens stack to the product height.

Each primary element has six radial winding positions. The [former model](../../src/temsim/cad/probe_hexapole_support.py) allocates 0.25 wall, 0.25 flange and 0.15 external insulation. The tangential bedding is (6.885 − 2 × 0.25 − 4.896) / 2 = 0.7445 per side. Axial bedding is 0.478 at HP2 and 0.474 at HP1. Root sleeves are 1.2 deep with a 0.55 wall. These dimensions represent the chosen reconstruction.

## DPH inserts and liner

The 14.5-long DPH inserts have 16 turns per coil in the definitions above. The conductor envelope spans diameters 6.20–7.80. A 0.040 carrier and 0.040 cover change the support diameters to 6.12 and 7.88. The axial end cover is a separate 0.040 allocation.

| Interface | Nominal radial calculation | Margin |
| --- | --- | ---: |
| Liner wall at each insert | (6.00 − 5.76) / 2 | 0.120 |
| Liner to carrier | (6.12 − 6.00) / 2 | 0.060 |
| Cover to pole bore | (8.00 − 7.88) / 2 | 0.060 |

The 6.00 OD lands occur at Z = 679–710 and 835.35–866.35. The transition cones outside the lands require an axial alignment check. Neither 60 µm reserve includes runout, carrier bonding variation, thermal growth or assembly offset. Bonded layers establish their mutual attachment only. The host attachment remains unspecified.

## Material scope and public references

Both primary pole-pin groups select the pinned [PERMENORM 5000 H2 magnetic reference](../../configs/materials/magnetic/permenorm_5000_h2.toml). The material scope is `pole_pins`. Return yokes and root sleeves need independent evidence. The former uses an unspecified insulating polymer and the bedding has an unspecified bonding material. DPH conductors carry the copper winding class. The separate DPH control entry is not another physical insert.

[JP2004241190A, Fig. 7 and bobbin alternative](https://patents.google.com/patent/JP2004241190A/en) describes winding a multipole coil on a separate member around a magnetic core. [US20090079531A1](https://patents.google.com/patent/US20090079531A1/en) describes layered printed multipole coils positioned about an axis. These precedents support the construction families. They do not establish the pole grade, turn count, laminate specification, coil packing or clearances in the table.

For the standalone probe-column variant, the round-lens winding packs of the adapter, TL22, TL21 and TL12 are respectively 32.76, 22.95, 22.95 and 22.86 long with 23, 19, 19 and 19 turns. Use the [round-lens notes](cad-round-lenses.md) for the distinction between support material and magnetic controls. Preserve explicit winding geometry on control channels that own physical conductors. A purely virtual scan plane adds no pole body.
