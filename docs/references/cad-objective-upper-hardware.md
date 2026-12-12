# Objective winding, insulation and return path

The [C3 probe-corrected column](../../configs/instruments/column/C3_ProbeCorrector.toml) has one objective excitation winding, split into two packs of 580 turns. Both use the same current. The [interval resolver](../../src/temsim/magnetic_geometry.py) takes 5 mm off each end of each yoke interval to locate the copper packs. The coil row's 162 mm allocation at z = 1068.2–1230.2 does **not** describe either material pack.

## Material sections

All dimensions below are in millimetres. The axial coordinate starts at the column inlet and increases toward the recording system. ID and OD denote diameters. Upper and lower end plates in the first table both belong to the upstream pack.

| Region in the probe-only configuration | Axial interval | ID / OD | CAD material |
| --- | ---: | ---: | --- |
| Upstream cooling plate | 945.3–946.3 | 80.4 / 132 | Passive copper |
| Upstream end insulator | 946.3–946.5 | 80 / 132 | Unspecified insulator |
| Upper inner liner | 946.5–1091.5 | 80 / 80.4 | Unspecified insulator |
| Upper conductor allocation | 946.5–1091.5 | 80.4 / 132 | Insulated copper |
| Downstream end insulator | 1091.5–1091.7 | 80 / 132 | Unspecified insulator |
| Downstream cooling plate | 1091.7–1092.7 | 80.4 / 132 | Passive copper |
| Lower conductor allocation | 1206.9–1351.9 | 80 / 132 | Insulated copper |

The [upper pack builder](../../src/temsim/cad/objective_upper_hardware.py) reserves 0.2 mm radially for the inner insulation. The [wire model](../../src/temsim/cad/round_winding.py) puts individual copper turns and residual insulation inside each allocation. The electromagnetic model retains the homogenised pack. Neither cooling plate carries an excitation.

## Variant limits

| Column manifests | Coil ID / OD | Return hardware in addition to the Ø140 / 170 outer yokes |
| --- | ---: | --- |
| `C3_ProbeCorrector` | 80 / 132 | Ø61 / 140 end plates, 3 mm thick. Ø61 / 76 inner tubes. Ø140 / 170 bridge across the gap region. |
| `C2`, `C3`, `C3_BCOR`, `C3_ImageCorrector`, `C3_ProbeCorrector_BCOR`, `C3_ProbeCorrector_ImageCorrector` | 60 / 132 | Ø90 / 100 pole sleeves, 2 mm axial length. Ø100 / 140 return plates, 1 mm axial length. No explicit upper pack end layers. |

All variants use two 145 mm winding intervals and a Ø174 / 180 nonmagnetic structural housing. The separate Ø59.2 / 59.8 [electronics sleeves](../../src/temsim/cad/objective_sleeves.py) have a 0.3 mm wall of unspecified polymer. The nominal 0.1 mm outer radial gap to a Ø60 winding applies only to the six configurations using that bore. The probe-only variant instead places an inner magnetic tube around the sleeve. Its Ø61 bore leaves 0.6 mm nominal radial space where the two overlap.

**Side-entry conflict in the saved geometry.** The probe-only bridge occupies radii 70–85 at z = 1096.5–1201.9. The inserted Ø7 holder shaft crosses that annulus at z = 1149.2. An opening in the housing alone cannot clear a continuous bridge. Keep the axisymmetric field approximation distinct from a physical access cut. A production bridge needs a checked path for the full holder travel and an asymmetric magnetic assessment.

## Evidence and limits

[JP2967966B2, Fig. 8](https://patents.google.com/patent/JP2967966B2/en) depicts conventional winding-end cooling plates. Its discussion also identifies induced currents in conductive assemblies. The 1 mm plates and 0.2 mm insulation are project allocations. Channel geometry, electrical isolation of fasteners, heat removal capacity, joint reluctance and preload remain unknown. The return parts have a soft-magnetic class without individual alloy assignments. See the [pole profiles](objective-pole-piece-dimensions.md) for the separately assigned pole material and [stage interface](cad-stage-holder.md) for holder geometry.
