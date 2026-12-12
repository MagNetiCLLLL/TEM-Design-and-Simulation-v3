# Objective pole geometry and evidence

The seven [column definitions](../../configs/instruments/column/) use one fixed **5.4 mm** face-to-face gap. This value matches the symmetric S-TWIN examples in [Themis Z, page 3](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/Themis-Z-Datasheet.pdf) and [Spectra Ultra, page 4](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/spectra-ultra-ds0361-materials-science-datasheet.pdf). [Themis S, page 2](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/Themis-S-TEM-Datasheet.pdf) lists **5.6 mm**. The product family alone cannot determine the aperture clearance.

## Configured positions

These are local column coordinates in millimetres along the beam. Each pole is 62 mm long. The upper pole faces downstream and the lower pole faces upstream.

| Column variants | Upper pole | Gap centre | Lower pole |
| --- | ---: | ---: | ---: |
| C2 | 510.5–572.5 | 575.2 | 577.9–639.9 |
| C3, C3 with image corrector or B-COR | 760.5–822.5 | 825.2 | 827.9–889.9 |
| C3 with probe corrector, including both combined variants | 1084.5–1146.5 | 1149.2 | 1151.9–1213.9 |

## Local insert contour

The [meridional section builder](../../src/temsim/pole_geometry.py) measures distance from the rear connector toward the pole face on each side. All dimensions are in millimetres. The bore and outside dimensions in this table are diameters.

| Feature | Distance from rear | Geometry |
| --- | ---: | --- |
| Connector and inlet | 0–1.5 | Ø19.2 outside. Mouth Ø7.2 tapers to the Ø5.76 bore. |
| Hollow stem | 1.5–27 | Ø22 outside. The rear mounting plane is at 12. |
| Rear well | 12–27 | Ø50 cavity around the stem, 15 deep. Both concentric walls must survive CAD export. |
| Flange | 12–14.5 | Ø96 outside, 2.5 thick |
| Barrel and bevel | 14.5–27 and 27–38 | Ø92 barrel. An 11 mm bevel reaches the Ø84 shoulder. |
| Compound nose | 38–52.5 and 52.5–62 | Ø72 root to Ø28 knee, then Ø8 face. The current files omit a separate cylindrical face land. |

The manifest attributes the upper contour to five supplied views scaled by the project flange, length and connector dimensions. It records approximate ratios for the stem, rear well and mouth. The hidden depth and chamfer remain estimates. The lower contour mirrors the upper reconstruction. No public drawing here validates this complete contour or its machining tolerances.

Both pole bodies reference [ARMCO pure iron](../../configs/materials/magnetic/armco_pure_iron.toml) through pinned material records. This identifies a reference magnetisation curve. Actual alloy batch, heat treatment and joint behaviour remain unverified. The upper row's 40 mm terminal tube parameter belongs to the [separate vacuum liner](../../src/temsim/cad/vacuum_tube.py). A tube material assignment must be explicit to override the liner and cannot be inherited from the pole.

## Mechanical interpretation

[WO2021170762A1, Figs. 5 and 9](https://patents.google.com/patent/WO2021170762A1/en) illustrates opposing TEM poles and adjustable separation. The project keeps a fixed opening. [US20150021476A1, Figs. 1–2](https://patents.google.com/patent/US20150021476A1/en) illustrates an insert seated in a magnetic yoke. Its saturating waist differs from the split objective here. Neither patent supplies the dimensions above.

Check the [winding and return assembly](cad-objective-upper-hardware.md), [side-entry holder](cad-stage-holder.md) and [detector envelopes](cad-detectors.md) at their actual positions. A clear centre ray through a nominal gap does not verify the solid angle, shadowing, stage motion or pole alignment.
