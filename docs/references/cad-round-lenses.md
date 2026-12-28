# C1/C2 condenser mechanics and round-lens evidence

## B and the original tecnai insert

[Interactive sections](../nanoprobe/data/dual_gap/C1-C2.html) · [B STEP](../nanoprobe/data/dual_gap/C1-C2-B.step) · [tecnai STEP](../nanoprobe/data/dual_gap/C1-C2-tecnai.step) · [Geometry and STEP verification](../nanoprobe/data/dual_gap/C1-C2-cad.json)

Open **Help → C1/C2 pole pieces and STEP models**. Choose either section, select a part and press **Fit part**. The viewer compares mechanical designs independently of the FEM controls. The name tecnai identifies the original model by request. Both assemblies are engineering reconstructions.

Both designs use the same 300 mm barrel, Ø60 / 90.75 mm carrier envelope, Ø19.2 mm vacuum liner, windings, outer yokes, housings and end plates. Local z starts at the gun exit. The tecnai insert has one 90–110 mm gap. B has separate C1 and C2 face pairs at 40–60 and 190–210 mm. The Ø20 and Ø22 mm bores give 0.4 and 1.4 mm radial clearance around the liner. Each pair retains its own taper length, 19 mm for C1 and 22.8 mm for C2. Two nonmagnetic rings position the three carrier sections in a single stack. Each lip extends 1.35 mm into a 1.50 mm shoulder recess with 0.02 mm radial play.

The new 5 mm radial return plate occupies z = 97.5–102.5 mm between winding packs. It connects the central land at r = 45.375 mm to both outer yokes at r = 81 mm. The static linear FEM assumes perfect magnetic contact. The gap dimensions, bore diameters and return plate are design choices for this envelope. [DE1614688B2, Fig. 1](https://patents.google.com/patent/DE1614688B2/en) documents distinct condenser magnetic circuits, [CN102169790B, Figs. 9–14](https://patents.google.com/patent/CN102169790B/zh) shows opposed tapered poles and a locating ring, and [US6365898B1, Fig. 2](https://patents.google.com/patent/US6365898B1/en) shows an SEM condenser with two tapered gaps in one cartridge.

OpenCASCADE reimported 19 B solids and 14 original solids. The checks cover 171 B pairs and 91 original pairs, with no positive-volume interference. The two designs retain the same outer hardware. The steel polygons used in each export match the corresponding FEM inputs. These checks cover nominal geometry and allow direct contact between adjoining parts.

To regenerate both STEP files and check their steel sections against the FEM inputs, use a fresh output folder from the repository root.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe tools/nanoprobe_total_field/condenser_mechanics.py tmp/c12-export --dual-gap
```

## Earlier mechanical study without the return plate

The material below documents the earlier Ø20 mm relieved middle core and winding support trial. Its dimensions, tolerances and results refer only to that trial.

[Interactive section](../mechanical/C1-C2.html) · [Candidate STEP](../mechanical/C1-C2.step) · [Geometry, fit assumptions and numerical results](../mechanical/C1-C2.json)

![Installed and proposed condenser sections with enlarged views of a spacer register and the outlet stop](../mechanical/C1-C2.png)

### What the patents establish

The following publications provide precedents for individual features. The condenser examples include SEMs. The objective example has a different optical function and magnetic return path. All dimensions, fit allocations and current tests below come from this project. None is a manufacturer specification.

| Public document and location | Evidence | Design decision and limit |
| --- | --- | --- |
| [PL141550B2](https://patents.google.com/patent/PL141550B2/en), drawing, sleeve 7, slots 9 and sole claim | A detachable inner magnetic shield has transverse interruptions. The example uses copper spacers joining pole segments. | Carry two gaps in one removable inner stack. The example uses one winding, so it cannot establish two independent controls. The proposed piloted rings replace the soldered connection. |
| [US6365898B1](https://patents.google.com/patent/US6365898B1/en), Fig. 2 and description of assembly 72 | Two tapered gaps 75 and 77, two windings 84, housing 34 and separator ring 85 share a condenser assembly. | Keep a common housing and two winding packs, with room for an intercoil thrust ring. The original aperture discs and source geometry do not transfer. |
| [US2468403A](https://patents.google.com/patent/US2468403A/en), Fig. 1 and claims 1 and 4 | An alignment tube holds a stack against an inward stop with a removable retainer at the opposite end. | Locate at the inlet and close axially at the outlet. The retained vacuum liner has a separate clearance. Fastener and retainer details remain open. |
| [US4585942A](https://patents.google.com/patent/US4585942A/en), Fig. 1 and middle-pole flux discussion | A TEM objective uses three pole members, two coils and two nonferromagnetic tubular spacers. Polarity affects flux in the middle member. | Use two stepped spacers. Leave out the middle radial yoke connection in this condenser. Check saturation separately before accepting a reduced middle section. |
| [JP2920390B2](https://patents.google.com/patent/JP2920390B2/en), Figs. 1–3, inner cylinder 3 and covers 5a/5b | The assembly supports the winding on its inner cylinder and side plates while providing cooling. | Reserve space for an inner former and flange seats. The model does not implement the patent's flow path or assume a heat transfer coefficient. |
| [JP2967966B2](https://patents.google.com/patent/JP2967966B2/en), Figs. 1–2 and conventional sections in Figs. 6–7 | Coil contact surfaces, electrical insulation and cooling plates have distinct functions. Conductive loops influence transient response. | Recess the inlet insulator in the plate. Keep the spacer and support material classes generic pending thermal, vacuum and eddy-current analysis. |

The [round-lens CAD module](../../src/temsim/cad/round_lenses.py) also lists [WO2021170762A1](https://patents.google.com/patent/WO2021170762A1/en) for the objective and [US4306149A](https://patents.google.com/patent/US4306149A/en) for the mini-condenser. Those references supply no dimensions for this cartridge. The [operating manual review](../nanoprobe/nanoprobe_optical_review.md) addresses optical operation. It supplies no machining tolerances.

### Assembly and interfaces

Axial positions use local **z** in millimetres, increasing along the beam from the gun exit, 450 mm from the tip. Radii use **r**. The two use the same scale in each view. The [column manifest](../../configs/instruments/column/C3_ProbeCorrector.toml) and the active field geometry define the baseline. The generator checks the winding envelopes and turn counts, liner profile and resolved soft magnetic carrier before building the trial.

| Feature | Installed model | Proposed design |
| --- | --- | --- |
| Body and return path | Ø180 × 300 mm, yoke at r = 81–85 | Retained, with 5 mm axial space before the next aperture housing |
| C1 / C2 winding packs | r = 48–78, z = 5–95 and 119–281, 300 and 540 turns | Same positions, extents and turns. Each insulated winding is represented by its envelope. |
| Pole gaps | One at z = 90–110 | Two at z = 40–60 and 190–210. Four tapered noses on three magnetic cores. |
| Liner and pole bore | Liner OD 19.2, ID 5.76. Pole bore 19.2. | Liner unchanged, pole bore 20.0. The electron passage through the tube stays the same. |
| Winding support | C1 envelope starts flush against the inlet plate | 0.50 mm insulating pad inside a counterbore, leaving 4.50 mm of plate at the winding seat. Two 2 mm thick inner formers and three 4 mm flanges. |
| Axial closure | No separate supports in this simplified reference | Thrust ring at z = 99–115, collar at 285–294 and nominal 2 mm selective shim at 294–296 in the outlet recess. Total winding support span 291.5 mm. |

The three cores carry the pole faces directly. The two nonmagnetic rings have seating faces 20 mm apart and locating lips at both ends. Their overall length of 22.7 mm includes both lips. Only the shoulders set the gaps. The inlet register establishes the radial datum. The outlet stop accepts radial displacement to avoid forcing a second alignment datum. The winding shim closes the **winding** stack. It does not set either magnetic gap.

Two Ø60 mm reliefs enter from the accessible ends at z = 0–9 and 244.8–300. Each leaves 12 mm behind its adjacent taper root. The middle core has an external waist from z = 85 to 161.2 with 45° transitions and 6 mm lands beyond the taper roots. The minimum outside radius is 40 mm between z = 90.375 and 155.825. The resulting annulus has area 1,500π mm² compared with 864π mm² at a spacer seating face. This checks a gross section area only. It cannot exclude local magnetic saturation or stress concentrations.

### Clearance budget

The allowances below are illustrative radial bounds for a cold, coaxial assembly. They are intended to compare designs. They do not specify drawing tolerances.

| Check | Calculation in mm | Result in mm |
| --- | --- | ---: |
| Radial play per pilot | 0.020 ± (0.005 lip + 0.005 recess) | 0.010–0.030 |
| Minimum axial lip relief | 1.50 recess − 1.35 lip − 2 × 0.020 face error | 0.110 |
| Radial displacement through the stack | 0.030 datum + five fits at 0.030, counting the inlet and four spacer interfaces | 0.180 |
| Liner allowance | 0.180 displacement + 0.025 bore + 0.025 tube | 0.230 |
| Remaining at Ø19.7 | (19.7 − 19.2) / 2 − 0.230 | 0.020 |
| Remaining at Ø20 | (20.0 − 19.2) / 2 − 0.230 | 0.170 |
| Former after register offsets | 46.000 − 45.375 − 0.180, excluding former size variation | 0.445 |
| Remaining at the free end | 0.300 relief − 0.180 displacement − 0.010 surface errors | 0.110 |
| Minimum radial width of outlet seat | 45.375 − 42.300 − 0.180 − 0.010 | 2.885 |

The smaller bore gives a marginally better local condition number but would consume almost the entire fit allowance. The larger bore buys 0.150 mm of additional radial margin. Tilt, straightness, runout between features, temperature gradients, gravity deflection and assembly loads are excluded. Those could consume the remaining clearance.

### What was verified

The STEP exporter created **23 named solids** and read all 23 back. It compared every solid's volume against an independent integral of the revolved section, checked centroids and rejected loose faces. Of 253 part pairs, exact axial and radial bounds ruled out positive-volume overlap in 245. OpenCASCADE intersections on the other eight found no positive overlap. Face contact is intentional at the shoulders and winding seats. The test covers the nominal geometry and does not establish assembly access under all tolerances.

The [earlier gap study](../nanoprobe/condenser_geometry_study.md) found that adding a radial return between the coils nearly eliminated the first-order response to C2 near zero current. This comparison keeps the common outer yoke and recalculates the installed control alongside four split designs. The mesh lines include the extra interfaces, so the baseline differs slightly from the earlier run.

| Design | Magnetic iron, cm³ | Peak positions from tip, mm | Field cosine | Condition at (−10, 0) A | Condition at (−10, −0.5) A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Installed shared gap | 2,030.81 | 550.00 / 550.25 | 0.999996 | 41,497 | 40,539 |
| Two gaps, Ø20, no reliefs | 2,282.77 | 500 / 650 | 0.549370 | 10.300 | 6.803 |
| Ø20, end reliefs only | 2,121.42 | 500 / 650 | 0.549371 | 10.304 | 6.805 |
| Ø19.7, end reliefs and waist | 2,020.98 | 500 / 650 | 0.577030 | 9.789 | 6.498 |
| **Ø20, end reliefs and waist** | **2,019.15** | **500 / 650** | **0.576955** | **9.841** | **6.542** |

The candidate uses 11.55% less magnetic iron by volume than the unrelieved split design and 0.57% less than the installed design. Those percentages exclude the winding supports and all nonmagnetic components. The waist increases field overlap slightly relative to the end-relief-only design. Peak fields fall from 12.246 / 20.886 to 12.072 / 20.601 mT/A. At the comparison currents the response to the two controls remains distinct. The two controls still interact.

Calculations use the isolated linear axisymmetric model, relative permeability 18,302.82, ideal magnetic contact at seated iron interfaces, 300 keV beam energy and 170 mm exterior air padding. Each winding is excited separately at 1 A. Field cosine is measured on the full 315 mm interval to the foil. The first-order Larmor-frame transfer calculation retains the same local interval of 12.424–237.576 mm for both fields. The condition number is the ratio of singular values of the current Jacobian of the foil transfer row [A, B/L], with L = 315 mm. A smaller value means less disparity between the two control directions in these coordinates. At (−10, 0) A the smaller singular value rises from 0.0000456/A to 0.06769/A.

The table uses a maximum internal pitch of 0.75 mm. At 1 mm the candidate gives 9.861 and the shared gap 40,688 at (−10, 0) A. The candidate changes by about 0.21% between meshes. All relative linear system residuals are below 3 × 10⁻¹¹. Sharp corners, tapered edges and actual contact reluctance deserve separate refinement. Linear solver residuals measure numerical solution error for the discretised system only.

### Remaining qualification

1. Define retention, winding leads, alignment inspection, joint contact pressure, axial shim selection and a complete axial tolerance chain. Check assembly order, tool clearances and accessible edge radii.
2. Specify insulation, cooling, vacuum boundaries and material grades. Evaluate thermal growth, deflection, contact stresses, transient eddy currents and fastening features outside the axisymmetric approximation.
3. Verify nonlinear magnetic behaviour for both polarities and real joints, including the middle section. Rebuild the complete field and optimise currents for the new geometry before comparing beam transmission, specimen convergence, RMS and D95. Existing probe figures apply only to the installed geometry.

### Reproduction

Run the [generator](../../tools/nanoprobe_total_field/condenser_mechanics.py) from the project root. The destination must be new. It uses the main Python environment with Gmsh, runs on CPU and leaves the operating files untouched.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '1'
$env:OMP_THREAD_LIMIT = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$run = Join-Path 'tmp' ('condenser-' + [guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe tools/nanoprobe_total_field/condenser_mechanics.py $run
```

The [CAD source](../../src/temsim/cad/condenser_design.py) defines the trial dimensions. The [export checks](../../src/temsim/cad/section_step.py) verify the actual STEP file before publishing its hash. Compare the SHA-256 with the adjacent JSON from the same run. STEP metadata can change between exports. The [CAD tests](../../tests/cad/) exercise the supports, invalid fits, material assumptions, menu paths and STEP round trip.
