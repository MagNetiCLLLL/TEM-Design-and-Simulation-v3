# Side-entry stage, sample holder and grid

The [shared stage definition](../../configs/subassemblies/sample_stage.toml) places the port, flange, body, shaft, handle and tip relative to the specimen. In [stage_holder.py](../../src/temsim/cad/stage_holder.py), X points out of the chamber and Z runs along the electron beam. The following dimensions use millimetres with the holder inserted, X = 0 on the beam axis and Z = 0 at the sample.

## Mechanical envelopes

| Part | X span | Section and interpretation |
| --- | ---: | --- |
| Side port | 87 to 180 | Ø12 outside, Ø9 inside. The shell opening is Ø12.5 on the +X side only. |
| Flange | 90 to 100 | Ø70 outside, Ø12 inside. |
| External body | 100 to 170 | Ø50 outside, Ø12 inside. |
| Shaft | 18 to 235 | Ø7. The cylindrical section starts outside the narrow tip region. |
| Handle | 235 to 315 | Ø40, modelled as a solid envelope. |
| Tip | −2.5 to 18 | Rounded end joined to a flat arm, width 5, thickness 1.2. Opening Ø2.4 and seat Ø3.1, 0.65 deep from the +Z face. |

The 5.4 mm stage allocation spans the axial beam-access region. The external flange spans 70 mm along Z. The previous 650 × 500 mm allocation is legacy metadata. The holder's 40 mm Z extent accommodates its handle. Checking the entire holder against the 5.4 mm beam-access interval would therefore flag a false collision.

## Nominal interface checks

| Interface | Calculation | Result |
| --- | --- | ---: |
| Shaft to port | (9 − 7) / 2 | 1.000 mm radial |
| Shaft to bridge opening in C3_ProbeCorrector | (12.5 − 7) / 2 | 2.750 mm radial |
| Port to housing opening | (12.5 − 12) / 2 | 0.250 mm radial |
| Port to flange and body | (12 − 12) / 2 | 0.000 mm radial |
| Grid to seat | (3.10 − 3.05) / 2 | 0.025 mm radial |
| Shoulder thickness below seat | 1.20 − 0.65 | 0.550 mm |
| Grid overhang onto shoulder | (3.05 − 2.40) / 2 | 0.325 mm radial |
| Opening beyond the nominal mesh field | (2.40 − (3.05 − 2 × 0.375)) / 2 | 0.050 mm radial |

The flange and body share a nominal contact diameter with the port. Joint type and tolerance are unspecified. Grid checks use the [support catalog](../../configs/specimen_supports/catalog.toml) with nominal 25 µm foil and a 375 µm rim. The resting surface is at Z = −0.05 mm. A 25 µm foil resting there would reach Z = −0.025 mm before any film, specimen or clamp. The sample datum therefore requires a separate mounting-height check.

## Materials and evidence

The stage and holder carry the CAD class `nonmagnetic_housing`. No alloy grade, surface finish, friction, joint preload or density follows from this label. The separate grid catalog offers copper, gold and a virtual support. Its bulk densities apply to the selected grid material alone. The stage CAD does not add a second grid body.

[WO2025134741A1](https://patents.google.com/patent/WO2025134741A1/en) describes a specialised retractable holder tip and a 7 mm shaft example. It supports the feasibility of that shaft scale. The external stage, tip seat and travel dimensions above are project choices. The [PELCO grid family](https://www.tedpella.com/grids_html/Pelco-TEM-Grids.aspx) is the nominal grid reference recorded in the catalog.

## Motion checks and limits

The [installed objective access](../mechanical/instrument/Objective-access.step) continues the Ø12.5 mm housing cut through the return bridge on +X in `C3_ProbeCorrector`. The opposite wall remains intact. Hard-Edge ignores mounting openings and retains the complete round section.

The [travel check](../../src/temsim/cad/holder_travel.py) covers every position from 0 to 400 mm of +X retraction at zero tilt. It uses a conservative box for the rounded tip and exact swept cylinders for the shaft and handle. All seven columns clear the checked solids by volume. The comparison includes the stage, objective poles, aperture, housing, return hardware and 18 EDS solids, totalling 33 fixed solids per column or 34 in `C3_ProbeCorrector`.

With the holder inserted, the nearest face of the objective aperture is 1.4 mm from the tilt axis. The tip has 0.8 mm of axial clearance at zero tilt. Its half-height envelope `0.6 cos(α) + 2.5 sin(|α|)` first reaches that plane at about 19.50°. OpenCASCADE measured 0.5385 mm³ of overlap between the actual modelled tip and aperture at each trial angle, −30° and +30° about X.

These two poses establish a review item for each column. The envelope angle is not an operating limit. Combined tilt and travel, other tilted interfaces, the retainer, seals, play, grid eccentricity and deflection remain unchecked. The mechanical motion is independent of crystal orientation and the optical sample state.
