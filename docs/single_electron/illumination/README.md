# Independent illumination in the two editable columns

> This comparison predates the common 15 A objective and the recalibrated Ideal Coil projector. See [current Ideal Coil measurements](../relay/README.md) for the camera configuration.

The standard **C3 + Probe Corrector** instrument has independent Nanoprobe Normal and Microprobe prescriptions for [Thin Lens](../../../configs/operating_modes/thin_illumination.toml) and [Ideal Coil](../../../configs/operating_modes/coil_illumination.toml). Use **Apply illumination only**. Switching back restores incident drives edited for that probe. Applying the active probe again reloads its defaults. A different assembly, custom pack currents or Large Angle needs its own qualification.

The comparison uses the existing **diffraction** setting in each method, 300 kV, the 100 µm C2 aperture, vacuum at the specimen, and the installed HAADF, DF and BF receivers. Neither a camera nor a specimen signal was substituted. Projection, including the objective, is held at the previous setting of the corresponding method. Optical equivalence between methods is not assumed.

## Full GUI runs

| Method | Probe | Sample arrivals | D50 | D95 | α95 (mrad) | BF | DF | HAADF | Exit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Thin Lens | Nano | 100,000 | 0.0721 nm | 0.1525 nm | 30.0002 | 57,985 | 23,008 | 509 | 18,498 |
| Thin Lens | Micro | 100,000 | 2.1511 µm | 4.8846 µm | 0.00106864 | 100,000 | 0 | 0 | 0 |
| Ideal Coil | Nano | 100,000 | 0.1769 nm | 0.4331 nm | 0.815791 | 100,000 | 0 | 0 | 0 |
| Ideal Coil | Micro | 100,000 | 0.8398 µm | 1.9070 µm | 0.41537 | 100,000 | 0 | 0 | 0 |

D50 and D95 are diameters about the current centroid at the **sample center**, z = 1599.2 mm. α95 measures the cone relative to the current-weighted chief direction. The angle uses normalized 3D direction vectors. These are geometric quantities. Diffraction, coherence and specimen scattering were not included. In particular the small geometric diameter of the narrow-cone Ideal Coil probe cannot establish atomic resolution. Microprobe was tuned for broad, low-divergence illumination. No hard 0.5 mrad cutoff was imposed.

All four jobs account for 100,000 unique source IDs, 15 µA emitted and 15 µA at the specimen. Detector counts and currents come from terminal IDs and original source weights. Each ID here contributes 150 pA. `exit` denotes a trajectory that was still alive at the end of the simulated column and missed the active detector areas. It is excluded from detected current. The readout groups these IDs with other terminal labels. None of these runs lost an electron to C2 or a column wall.

The two probes of each method previously gave identical statistics at [10f9b3b](https://github.com/MagNetiCLLLL/TEM-Design-and-Simulation-v3/commit/10f9b3b60ce987b1c60f095add7c29220340d1af). Both thin configurations gave α95 = 29.547 mrad with 1,372 C2 interceptions and D95 = 0.15084 nm. Both copper configurations gave α95 = 0.31834 mrad and D95 = 586.05 nm. Matching 30 mrad and recovering the full thin population slightly increases its geometric D95. The [numerical record](measurements.json) includes the previous and current results, chief-ray offsets, checksums and timing.

### Native full-column diagrams

The dialog draws a representative subset of complete histories, including interceptions and detector hits. Statistics cover the entire population. Each plot has its own vertical scale.

![Thin Lens Nanoprobe full column](thin-nano.png)

![Thin Lens Microprobe full column](thin-micro.png)

![Ideal Coil Nanoprobe full column](coil-nano.png)

![Ideal Coil Microprobe full column](coil-micro.png)

## Why the Ideal Coil beam refocuses so often

The installed round windings model an air core. The reference currents match a Gaussian field at a specified plane. Matching this one value leaves the width, the integral of the squared axial field and the transfer matrix unconstrained. The original C1 and C2 references were 724.54 A × 300 turns and 371.97 A × 540 turns. The original peak magnitude of the **total** axis field between 450 and 765 mm was 1.968 T. The new Nano and Micro values are 0.0298 T and 0.0309 T.

The two unchanged objective packs are centered at 1469.0 and 1729.4 mm. Each carries 1591.53 A × 580 turns in this ideal calculation. Their combined on-axis peak is 6.562 T and their contribution at the specimen is 1.834 T. At 300 kV, the Larmor-frame paraxial rate is k = eBz/(2p) ≈ 0.23802 Bz rad/mm. A locally uniform field at that peak gives a focusing interval π/|k| ≈ 2.01 mm. This explains the dense oscillation near the objective. The true axial field varies and the numerical ray solver transports the laboratory coordinates.

The table counts minima of the **centered two-dimensional RMS radius** at a minimum relative prominence of 10% on matched histories of the cohort reaching BF. The physical transport step is 0.05 mm. The GUI retains a coarser set of coordinates for display. The count describes that subset and sampling. Neither coil branch matches the usual four or six illumination waists. A zero of a single X-Z curve, a waist of an ensemble and a conjugate image are different measurements.

| Ideal Coil | Matched paths | 450–765 | 765–1320 | 1320–1599.2 | 1599.2–1860 | 1860–2874.15 mm | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Installed | 96 | 33 | 17 | 89 | 85 | 30 | 254 |
| Nano | 96 | 0 | 3 | 80 | 85 | 30 | 198 |
| Micro | 96 | 0 | 3 | 80 | 85 | 29 | 197 |

The integral of |k|/π before the sample changes from 139.67 to about 83.13 and 82.88. From the specimen to BF it stays near 114. The diagnostic also forms 1,024 integration bins and constructs a bounded test function orthogonal to the eight editable winding responses. Its integral against the fixed field gives a numerical lower estimate of 734.94 T mm for the pre-specimen integral of |Bz|. This constrains the phase scale, not the number of waists. These bins are for one-dimensional analysis only. They do not discretize a FEM solve.

The individual OL, DL, IL, P1 and P2 axis arrays are identical in the three checks. The **total** field at the specimen changes from 1.85529 T to 1.82909 T and 1.83041 T because the incident coils also have tails beyond the specimen. No artificial field cutoff was used. Further removal of the strong objective-region oscillations would warrant a separate calibration of the shared objective and a new projection verification.

[Before calibration](before.json) · [Nanoprobe](coil-nano.json) · [Microprobe](coil-micro.json)

![Installed winding references and recorded envelope](before-field.png)

![Nanoprobe fields and recorded envelope](coil-nano-field.png)

![Microprobe fields and recorded envelope](coil-micro-field.png)

## Fit and limits

* **Thin Lens** uses signed sheet strengths and the unmodified objective. The full verified gun distribution gives maximum C2 radii of 46.96 and 10.63 µm. The internal minima computed in the drifts before the specimen are at 550.00, 1068.00, 1215.00 and 1420.00 mm for Nano, and 557.69, 733.64, 1176.35, 1339.53 and 1596.20 mm for Micro. The [existing Microprobe reference](../../../configs/operating_modes/illumination_targets.toml) calls for six, including two inside Mini → OL. For the same transmitted ensemble in this single thin drift, the centered second moment is quadratic in z and has at most one isolated minimum. The new setting meets five of the six requested positions. The six-waist check remains unsatisfied. An earlier four-waist Micro candidate gave a smaller α95 of 0.000099 mrad, but missed the specified upstream and corrector positions. [Fit with surface and center values](fit-thin.json)
* **Ideal Coil** uses signed series currents. Local shooting adjusts Mini on separate branches for on-axis focus or vanishing radial slope in the rotating frame. The laboratory angular spread retains Larmor motion. The search uses a near-axis expansion and a 128-ray subset. Re-emission and the full kernel verify the fitted candidates. A separate wide trial gave a 95th percentile slope of 30.47 mrad and D95 of 13.52 µm after refocusing on that branch. This one control does not rule out better solutions. The selected Nano branch prioritizes geometric focus over a 30 mrad cone. [Local fits and full-kernel controls](fit-coil.json)
* The four saved GUI requests were compared with the previous settings and again with fresh GUI captures after the switching and input checks were finalized. All 1,165 graph nodes match the corresponding previous capture after excluding only the incident drive values and their current-source metadata, with the local instrument directory normalized for the isolated Thin Micro run. The column, projector and EELS mesh identities match the previous runs. No FEM mesh, excitation file for projection, mechanical dimension or detector was changed.
* Thin Micro reuses the exact gun slices from Thin Nano after checking source, gun dependencies, weights, IDs and checksums. It transports every particle through its own column. The two Ideal Coil runs each trace from emission because the magnetic fringe field can enter the gun. All four transport jobs use the high-accuracy setting, 196 original source batches and 0.05 mm maximum column step. The GUI captures used the Windows Qt backend with private settings and a window rendered off screen. Full precision copper transport used CUDA. Timings reflect concurrent jobs. A reused gun's original time appears in the dialog total and is excluded from its new GUI wall time.

## Reproduce

Run from the project root with the project environment in PowerShell. Use fresh output folders. No historical trajectory is an input to the application. The last two field plots use the new runs. The old reference plot requires a matching unmodified reference run.

```powershell
$env:PYTHONPATH = "src;."
$gui = "tools/nanoprobe_total_field/check_editor_batch_gui.py"
python $gui --method thin --probe nano_probe --output tmp/tn --keep-gun
python $gui --method thin --probe micro_probe --output tmp/tm --verified-gun tmp/tn/data
python $gui --method coil --probe nano_probe --output tmp/cn
python $gui --method coil --probe micro_probe --output tmp/cm
python -m tools.nanoprobe_total_field.calibrate_thin_illumination --request tmp/tn/job.json --gun tmp/tn/data
python -m tools.nanoprobe_total_field.calibrate_coil_illumination tmp/fit-coil.json --check
python -m tools.nanoprobe_total_field.diagnose_coil_waists tmp/nano-fields --probe nano_probe --data tmp/cn/data
python -m tools.nanoprobe_total_field.diagnose_coil_waists tmp/micro-fields --probe micro_probe --data tmp/cm/data
```
