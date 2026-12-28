# Independent C1 and C2 control in the dual-gap cartridge

**B is the default insert for Hard-Edge Lens FEM Normal.** Use the **tecnai** entry in the working-point list for the original shared-gap design. This name is a user label for an engineering reconstruction. Neither model claims measured manufacturer dimensions.

[Interactive section](data/dual_gap/C1-C2.html) · [B STEP](data/dual_gap/C1-C2-B.step) · [Original STEP](data/dual_gap/C1-C2-tecnai.step) · [Mechanical checks](data/dual_gap/C1-C2-cad.json) · [Native controls](data/dual_gap/controls.json) · [Field samples](data/dual_gap/axis.csv)

## Assembly

![Longitudinal sections at equal scale](data/dual_gap/section.png)

The unchanged outer housing, 300 mm cartridge envelope, end plates, cylindrical yokes, continuous liner and 300 / 540 turn winding packs surround four tapered pole pieces. Two nonmagnetic locating rings separate the three carrier segments within one barrel. The annular return at local z = 97.5 to 102.5 mm connects the middle carrier directly to the yoke. It gives each coil a low-reluctance circuit through its own gap. See [pole geometry, fitting details and patent evidence](../references/cad-round-lenses.md).

The design takes the common cartridge and two gaps from [US6365898B1, Fig. 2](https://patents.justia.com/patent/6365898), the opposed tapered pole and location concept from [CN102169790B, Figs. 9–14](https://patents.google.com/patent/CN102169790B/zh), and separate magnetic circuits from [DE1614688B2, Fig. 1](https://patents.google.com/patent/DE1614688B2/en). The first example is an SEM. The 5 mm plate, fits and bore sizes were selected for this project's available space.

## Independent field test

![Native magnetic flux density and flux contours](data/dual_gap/flux.png)

Every solve includes both steel circuits. All iron uses constant relative permeability 18,302.81846 from the installed linear material recipe. Nonmagnetic regions have relative permeability 1. The axisymmetric A-phi FEM uses linear triangles, zero vector potential on the axis and a remote boundary. No saturation, thermal feedback, leakage from other column elements or angular variation is included. White curves follow constant magnetic flux through a disk, 2πrAφ. Their contour levels are relative to the maximum for each winding. The two maps share the same logarithmic magnitude scale.

Each winding receives +1 A in turn with the other at zero. The centre stations are fixed at local z = 50 and 200 mm, or 500 and 650 mm from the emitting tip. Crosstalk is the magnitude at the other centre divided by the driven centre magnitude. The comparison uses native fields before tapering or transport. The axial condition number uses both unscaled field profiles, in mT/A, sampled every 0.05 mm over the whole 300 mm section.

![Three assemblies with independent excitation of each winding](data/dual_gap/response.png)

| Assembly | Cosine of axial responses | Axial condition number | C1 into C2 | C2 into C1 |
| --- | ---: | ---: | ---: | ---: |
| Original shared gap | 0.999996 | 809.04 | One common gap | One common gap |
| B with the return plate removed | 0.550633 | 2.31 | 25.58% | 34.64% |
| B with radial return | 0.001192 | 1.75 | 0.0520% | 0.0674% |

The control removes only the radial plate from B. The middle carrier, unequal pole bores and locating recesses remain unchanged. The new B design has a full-rank, well-conditioned two-centre response. The two fields still overlap. Independent centre fields do not imply independent specimen focus, current or resolution.

| Fixed station | C1 drive (mT/A) | C2 drive (mT/A) | Main lobe FWHM (mm) |
| --- | ---: | ---: | ---: |
| C1 centre | 15.520570 | 0.018073 | 23.00 |
| C2 centre | 0.008071 | 26.826661 | 23.70 |

The centre response has condition number 1.7285. Its inverse supplies the following compensation currents on a mesh of 284,760 triangles, 0.5 mm nominal pitch and 170 mm exterior air. With those currents fixed, two further solves use simultaneous winding loads on a different mesh of 503,032 triangles, 0.375 mm pitch and 340 mm exterior air.

| Target C1, C2 (mT) | C1 (A) | C2 (A) | Direct C1 (mT) | Direct C2 (mT) |
| --- | ---: | ---: | ---: | ---: |
| 10, 0 | 0.64430645 | −0.00019384 | 10.007483 | 0.00000269 |
| 0, 10 | −0.00043407 | 0.37276363 | 0.00000308 | 10.007078 |

The final mesh changed the primary gains by 0.075% and 0.071%. The very small off-target fields test consistency within an ideal linear model. They do not specify absolute hardware accuracy. The report records numerical screening choices for this design, including raw crosstalk below 1%, centre condition below 3 and primary gain variation below 1%. No optical performance criterion enters this test.

### Contact sensitivity

The [contact calculation](data/dual_gap/contact.json) introduces a continuous radial air film at the plate-to-middle-carrier joint. Every case includes the same additional radial mesh lines. All other contacts remain ideal.

| Radial separation | C1 into C2 | C2 into C1 |
| ---: | ---: | ---: |
| 0 µm | 0.052% | 0.067% |
| 20 µm | 0.669% | 0.873% |
| 50 µm | 1.494% | 1.953% |
| 100 µm | 2.663% | 3.490% |

The return seat is sensitive to fit. A uniform film is an illustrative perturbation. Local roughness, assembly eccentricity and partial contact would require additional data and a three-dimensional model.

## Initial Normal beam check

The measurements and screenshots in this section document the first B excitation. See the [retuned default and its wave and detector results](dual_normal.md) for current performance.

The [paired transport record](data/dual_gap/transport.json) uses the same 100,000 weighted launches and the same 87,662 gun exits in both cases. The C2 opening stays at 100 µm. Among the 30 winding drives only C1 and C2 differ.

| Setting | C1 / C2 (A) | Arrivals | Specimen pA | Column waists | α95 (mrad) | Geometric D50 / D95 (pm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | −10 / 0 | 34,316 | 137.105 | 4 | 29.691 | 111.39 / 435.70 |
| B | −7.2758379751 / −1 | 76,534 | 768.040 | 4 | 29.706 | 147.57 / 652.62 |

B passes more current and has a broader geometric probe at this starting point. Both beams exceed the geometric Si [110] screening limits for D95 and RMS radius. Neither a wave-optical measurement nor a detector scan was part of this comparison. The current change reflects both the new poles and their starting excitation. The plate-only magnetic comparison above isolates the effect of the return.

[GUI field at the B drives](data/dual_gap/gui-B-pair.png) · [B ray diagram](data/dual_gap/gui-B-ray.png) · [Original ray diagram](data/dual_gap/gui-reference-ray.png) · [Mode selection](data/dual_gap/gui-dual-choices.png)

## Runtime and reproduction

The [initial pair](data/dual_normal/start.json) used C2 at −1 A. A first-order Larmor pencil at 300 keV used a virtual source near 71 mm from the tip. C1 matched the outgoing slope-to-height ratio of the original Normal beam at the 765 mm foil. Both initial cases kept the same downstream drives. The current [B configuration](../../configs/physics/dual_gap.json) includes its own downstream correction. Physical arrivals use full Lorentz transport with absolute source weights.

Both original C1/C2 responses are zeroed before inserting B. Its two maps share one continuous axial support, with the two outer fringes based on their 10 and 11 mm bore radii. The installed downstream field tables, tip and gun are retained. The full-column base manifest and the hardware editor retain the original geometry. The selectable B section is solved at runtime, independently of the archived whole-column field. Thin-lens and ideal-coil drives remain isolated.

Open **Magnetic field → FEM pole-piece field** after a trace. Select the two actual currents, either winding at +1 A, or the original reference field. **Help → C1/C2 pole pieces and STEP models** opens both geometry sections.

From the project root, use new output paths. The magnetic check writes three figures, the six axial profiles and the quantitative records. Only the CAD export needs Gmsh.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = ".\.venv\Scripts\python.exe"
$tools = "tools/nanoprobe_total_field"
$out = "tmp/dual-" + [guid]::NewGuid().ToString("N")
& $py "$tools/dual_gap_check.py" "$out/checks"
& $py "$tools/condenser_mechanics.py" "$out/mechanics" --dual-gap
& $py "$tools/replay.py" "$out/retuned-B" --gun-cache "$out/gun.npz"
& $py "$tools/normal_transport.py" docs/nanoprobe/data/dual_normal/start.json "$out/initial-B" --dual-gap --count 100000 --seed 1249 --gun-cache "$out/gun.npz"
& $py "$tools/replay.py" "$out/previous" --tecnai --gun-cache "$out/gun.npz"
& $py "$tools/illumination.py" "$out/manual" --split-return --current C1=-7.2758379751 --current C2=-0.75 --gun-cache "$out/gun.npz"
```

Only authenticated gun exits are shared across these runs. Each column is traced through its own field. The two single-coil tests on the magnetic field page do not require a new electron emission.
