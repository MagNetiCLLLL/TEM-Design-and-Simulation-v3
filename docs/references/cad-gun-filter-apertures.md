# Source hardware, aperture mechanisms and the filter branch

Linear dimensions use millimetres. Source Z is local to each gun. The optional blanker has its own entrance datum. Filter distances follow the branch and must retain their named reference.

## Source variants

| Source | Accelerator extent in Z | Stages | Distinguishing hardware |
| --- | ---: | ---: | --- |
| [FEG](../../configs/instruments/gun/FEG.toml) | 30–370 | 7 | Outer rings 12 mm thick. Seven inner sleeve sections separated by 1 mm gaps. |
| [FEG + Mono](../../configs/instruments/gun/FEG_Mono.toml) | 80–420 | 10 | Electrodes 1 mm thick. Wien unit at Z = 26–76 with a 42 mm active length and Ø8 mm bore. |
| [Thermionic](../../configs/instruments/gun/Thermionic.toml) | 30–370 | 10 | Electrode thickness unspecified. CAD retains a single accelerator envelope. Wehnelt bore Ø4 mm and gun-lens bore Ø8 mm. |

The [shared FEG tip](../../configs/sources/FEG_tip.toml) declares W(310). The extractor begins at Z = 0.30 and is 1.00 thick. A 0.45 recess places the entrance to the Ø0.50 aperture at Z = 0.75 and leaves a 0.55 web. [US8736170B1, Fig. 5](https://patents.google.com/patent/US8736170B1/en) gives approximate example distances for the recess and tip spacing. The Ø4 counterbore is an engineering choice. The CAD label `electrode` alone leaves the extractor alloy unspecified.

The segmented [FEG accelerator](../../src/temsim/gun_accelerator_geometry.py) has a Ø10 nominal passage, a Ø9 exit-anode bore and a Ø18 sleeve OD. The smaller opening controls the local geometric limit. All seven sleeve sections share a pinned [PERMENORM 5000 H2](../../configs/materials/magnetic/permenorm_5000_h2.toml) magnetic assignment. Separate electrical potentials remain possible. The insulator's relative permittivity of 9.4 is a model value and does not identify its composition. [US9548182B2](https://patents.google.com/patent/US9548182B2/en) discusses staged accelerating tubes and insulation. It supplies no project ring count or sleeve grade.

The FEG + Mono slit occupies Z = 494.6–495.4 inside the C1 aperture allocation at 494–496. Check the common carrier and blade travel before treating these as independent movable parts. [US6452169B1](https://patents.google.com/patent/US6452169B1/en) describes the possibility of placing an energy-selection slit downstream of acceleration.

## Blanker and apertures

The [optional blanker](../../configs/instruments/beam_blanker/ElectrostaticBeamBlanker.toml) uses opposed plates 10 mm long with a 1 mm gap. A 0.10 mm thick aperture with a Ø0.20 mm opening is centred at local Z = 60. Plate width and thickness come from the [CAD reconstruction](../../src/temsim/cad/auxiliary.py). The plate alloy, feedthroughs, mounting and tolerances require separate definitions.

In [C3 + Probe Corrector](../../configs/instruments/column/C3_ProbeCorrector.toml), the C2 and C3 [strip supports](../../src/temsim/cad/aperture_support.py) have the following nominal sizes.

| Feature | C2 | C3 |
| --- | ---: | ---: |
| Allocated OD / axial length | 80 / 20 | 75 / 20 |
| Plate width / thickness | 6.5 / 0.2 | 6.5 / 0.2 |
| Rod width / thickness | 3 / 2 | 3 / 2 |
| Rod span along Y | 11.5–39 | 11.5–36.5 |
| Screw shank / head diameter | 1 / 2.4 | 1 / 2.4 |

The 4 bore in each mechanism bounds the opening range. Use the selected aperture for beam transmission. The material tube uses an explicit 0.2 slot allowance for these keys. The plate is tagged `platinum_user_identified_unverified`. The rod and screw use a nonmagnetic CAD class. [JP2007329043A](https://patents.google.com/patent/JP2007329043A/en) discusses a movable multi-hole plate. It does not verify this fastener, thread, plate grade or rod geometry. Variants without the support fields require separate review.

## Energy-filter path

The [filter subassembly](../../configs/subassemblies/energy_filter.toml) has three multipole carriers of length 22 mm before a 90° sector prism of radius 135 mm and pole gap 30 mm. The remaining seven carriers are 28 mm long with positions referenced to the prism exit. [US9966219B2](https://patents.google.com/patent/US9966219B2/en) supports the dispersing magnet, drift tube and spectrum-selection slit arrangement. The simulator supplies the dimensions.

The [section recipe](../../configs/physics/eels_magnets.toml) and the installed part dimensions define the [FEM sections](../../src/temsim/fem/eels_magnets.py) and [solid model](../../src/temsim/cad/eels.py). The prism sweeps the tapered shoes, backs, two return legs and four active copper packs around the same arc. Its end turns extend 14 mm along the straight tangents, leaving 7 mm at the entrance and 4 mm at the exit before the next carrier. Each M12 contains twelve pole tips, necks and return segments, twelve closed bulk coils, and a nonmagnetic sleeve. These are proposed dimensions. End turns contribute to mechanical fit only. A transverse field calculation does not resolve their three-dimensional fringe fields.

Select **Energy Filter** as the recording system and open **Physical Layout → Energy Filter** for a cutaway. Blue bands show the prism returns. Orange bands show winding footprints, including one opposed pair per carrier. Open **3D assembly**, select multipole 04, clear **Half section** and click **End view** to see all twelve poles. The slit uses the operating gap and centre when supplied, with two finite blades, moving carriages and fixed guides. The bias tube, shutter, camera deflector and dynamic-focus quadrupole have separate electrodes and dielectric supports. A visible support adds no field to the solver.

The slit is at exit distance 205. The dynamic-focus quadrupole ends at 231, exactly where carrier 08 starts. Carrier 10 ends at 429, exactly where the bias tube starts. Both interfaces have zero nominal axial reserve. Flanges, electrical isolation and assembly clearance require verification. The [detector ledger](cad-detectors.md) describes the EELS package and separate alignment readout.
