# Microprobe illumination with a nonlinear Mini and objective

The current trial uses the **216-turn Mini at +72.0 A**, both 580-turn objective packs at −11.714 A and TL12 at −196.802 A. The other upstream settings were calculated from a fresh split-condenser design. The 0.75 mm run found the required six intermediate waists and one gun crossover. This is a numerical candidate, with small margins both at the last Mini waist and at the top of the iron data. No installed geometry, coil defaults, camera exposure or HAADF record has been changed.

![Candidate section, on-axis field and weighted specimen landings](report_d/comparison.png)

## What changed

The reference Mini has a 10 mm bore radius and 12 mm pole gap centred 1,522.5 mm from the emitter. The trial keeps all three dimensions. Its winding extends from radii 14.5 to 26.5 mm with an unchanged axial length of 18 mm. A nominal 1 mm pitch gives 12 radial by 18 axial turns. The iron shank outer radius is reduced from 16 to 14 mm. The yoke increases from 1 to 3 mm in radial thickness and each end plate from 1 to 2 mm in axial thickness. The trial leaves 0.4 mm radial clearance to the grounded liner, 0.5 mm to the objective inner tube and 1 mm axial clearance to the upper objective pole.

The original linear design demanded 14,106 ampere-turns, or 92.20 A/mm² over the entire winding pack. The new trial requires **15,552 ampere-turns and 72.0 A/mm²**. Increasing turn count reduces the current supplied to each turn but increases total ampere-turns here. The winding area increased from 153 to 216 mm². Actual conductor current density will be higher because insulation and voids occupy part of this area. No winding temperature, insulation, lead clearance, cooling, supply or mechanical tolerance has been validated.

## Independent field and trajectory checks

| Study | Mesh pitch (mm) | Mini (A) | TL12 (A) | Max iron field (T) | D95 (µm) | Mechanical α95 (mrad) | Waist check |
|---|---:|---:|---:|---:|---:|---:|---|
| [Installed, original currents](report_a/study.json) | 1.25 | 829.777 | −171.000 | 2.66660 | 127.672 | 11.6444 | 5, fail |
| [Trial winding](report_a/study.json) | 1.25 | 72.5 | −192.156 | 2.64736 | 4.501 | 0.3907 | 6, pass |
| [Trial winding](report_b/study.json) | 0.875 | 72.5 | −192.594 | 2.77895 | 4.395 | 0.3847 | 6, pass |
| [Rejected trial](report_b/study.json) | 0.875 | 73.0 | — | 2.78558 | — | — | Outside curve |
| [Rejected trial](report_c/study.json) | 0.75 | 72.5 | — | 2.78181 | — | — | Outside curve |
| [Candidate](report_e/study.json) | 0.875 | 72.0 | −196.664 | 2.77234 | 3.398 | 0.2976 | 6, pass |
| [Candidate](report_d/study.json) | 0.75 | 72.0 | −196.802 | 2.77522 | 3.352 | 0.2945 | 6, pass |

[Installed and trial winding comparison at 1.25 mm](report_a/comparison.png) · [Candidate bore field array](report_d/joint-0.npz) · [Specimen arrivals](report_d/landings-0-0.npz) · [Candidate section and mesh](report_d/redesign.json)

1. The local joint axisymmetric solve uses the complete Mini and objective circuits from the FEM geometry recipe. Both use the verified 43-point ARMCO B–H curve. The retained legacy permeability values in the section metadata describe the source geometry only. The Newton solve uses the tabulated nonlinear response. A final quadrature point above 2.779371 T invalidates the field. In the 0.75 mm candidate the relative solve residual is 4.99 × 10⁻⁹. The iron field has just 0.00415 T of margin to the table limit. No convergence claim follows from two meshes.
2. The base mesh is refined by a factor of three near the objective tips, with 150 mm exterior padding. The joint Bz solution is kept over the union of both hard-edge windows. The incidence table has 0.25 mm axial sampling. Both old linear winding responses are removed before inserting the joint field. The radial field follows the radial flux integral of Bz, including its axial window edges. No nonlinear field is scaled to a different current.
3. In the 0.75 mm candidate, the axial Mini peak is +0.78223 T at 1,523.5 mm. The sample field is −0.73856 T. The nearby objective is much weaker than in the archived linear operating point. The remaining upstream magnetic responses, including TL12, remain linear. The post-specimen transfer must be calibrated against a matching objective before this design can supply camera or HAADF simulations.
4. Every calibration uses the same 1,024 angular launches from the tip at 300 kV. There are 512 opposite-direction pairs, 449 pairs exiting the gun and 448 pairs reaching the specimen, with 1.86574 nA of weighted current at the sample. Each trial traces both members through the full Lorentz column and compares physical stops. The maximum residual of opposite specimen positions is 0.000018 pm and the maximum residual over sampled float32 path positions is 0.05684 pm. These values check numerical symmetry, not instrument accuracy.
5. The pencil is used to propose collimating TL12 currents. The recorded two-dimensional weighted waist test determines the final status. In the 0.75 mm candidate the six measured waists occur at 589.015, 708.051, 1,179.035, 1,339.049, 1,522.583 and 1,584.021 mm. The fifth lies only 0.083 mm into its interval. D95 is the diameter enclosing 95% of the specimen current. The reported α95 uses mechanical ray directions, including magnetic rotation.

## Reproduction

Use a fresh output directory for each command. Run from the project root with the project interpreter. The exit cache is optional. It is checked against the source, seed, physical gun, electrodes and stepping parameters before reuse.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$py = '.\.venv\Scripts\python.exe'
$tool = 'tools/nanoprobe_total_field/mini_nonlinear.py'
$common = @('--count', '1024', '--seed', '1249', '--gun-cache', 'tmp/mini-trial-gun.npz')
& $py $tool tmp/mini-a @common --pitch-mm 1.25 --mini-a 72.5
& $py $tool tmp/mini-b @common --pitch-mm 0.875 --no-baseline --mini-a 72.5 73
& $py $tool tmp/mini-c @common --pitch-mm 0.75 --no-baseline --mini-a 72.5
& $py $tool tmp/mini-d @common --pitch-mm 0.75 --no-baseline --mini-a 72
& $py $tool tmp/mini-e @common --pitch-mm 0.875 --no-baseline --mini-a 72
```

The samples are geometric rays, before any specimen scattering. This trial establishes the illumination topology for this specific TEM Microprobe example. It does not establish a corrected STEM probe, a nonlinear projector, a wave-optical resolution or a manufacturing design.
