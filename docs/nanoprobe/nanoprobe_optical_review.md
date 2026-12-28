# Nanoprobe Normal optical review

**Historical numerical baseline.** This review records the first Cartesian-axis interpolation. See the [v2 flux correction](nanoprobe_relay_optimisation.md) and [v3 hexapole study](nanoprobe_hexapole_validation.md) for subsequent results. The manual references and the distinction between envelope minima and conjugate planes still apply.

11 December 2026 · Hard-Edge Lens FEM · 300 kV · corrected C3 column

**Finding.** The Normal/Large distinction is sound. The installed C1 and C2 windings currently provide almost the same axial field shape. A second issue is the location of the output source image relative to virtual DP12. Both issues survive a successful count of intermediate beam waists. A focused, calibrated or atomically resolving probe has yet to be demonstrated.

## Optical requirements

Distances below are measured from the emitting tip, positive downstream. A beam waist is a local minimum of the current-weighted transverse envelope. A conjugate plane is tested separately by tracing paraxial rays. A zero count of real waists cannot establish the position of a virtual image.

| Stage | Evidence and interpretation | Decision for this design |
| --- | --- | --- |
| Emitter to gun exit | Titan Alignments pp. 10–12 describes the first source crossover. Exactly one crossing of the current-weighted median surviving electron is a project definition. | Keep the specified single crossover. The fresh Normal run gives one crossing for all gun-exit current, with p10, median and p90 at 134.3, 142.5 and 148.0 mm. This test omits intercepted rays. |
| C1 and C2 | The Titan condenser manual §3.4.1 links spot number to a movable intermediate image and beam current. The design uses the C2 foil as a counting boundary. | Retain one waist in 545–765 mm as a project check. The observed 598.015 mm is downstream of the shared field peak. This does not verify an image between two distinct magnetic lenses or independent spot control. |
| C2 to C3 | In Probe Normal the intermediate image is virtual and C2 can be very weak. Large adds a real image (§3.4.3). A two-lens C2-off configuration is a different optical setting. | Retain zero real waists in 765–830 mm for Normal and one for Large. Only Normal was traced. Treat the current 0 A as a starting point. Keep the C2 aperture active. |
| C3 and ADL | The corrected architecture places a source image above ADL and uses the last condenser with ADL for aperture zoom (Müller et al., Fig. 2). | Keep one waist between C3 exit and ADL entrance. Normal gives 1010.021 mm in 1000–1070 mm. Test focus and semi-angle together over a range of excitations before claiming zoom. |
| ADL, HP2, TL22, TL21, HP1 | The source image near the doublet symmetry plane and the conjugacy of the two hexapole midplanes are different conditions. | The internal minimum is at 1208.014 mm, bracketed by 1207.054–1209.034 mm. The midpoint at 1208.150 mm is inside that bracket. Keep the extra zero-count intervals as design checks only. |
| TL12, scan coils and Mini | The design uses Mini as TL11. Two scan coils emulate DP12. Requiring the output waist to be beyond the lower scan-coil exit at 1420 mm excluded the virtual reference at 1384 mm. | Count in the TL12-to-Mini interval (1366.3–1512.5 mm) and report the DP12 offset separately. Do not force Mini off using the uncorrected column convention. The actual pivot still requires scan-coil calibration. |
| Objective pre-field and specimen | Alignments §11.6, p. 49 separates specimen focus from semi-angle calibration against a diffraction ring at fixed camera length. | Keep the specimen surface at 1599.200 mm as an observation endpoint. Zero extra waists before the surface cannot establish focus there. Report the surface distribution and distinct RMS and D95 estimates. |

The manual's nominal high-tension calibration uses the smallest C2 aperture (40 or 50 µm). The Thermo Fisher S-CORR tuning guide gives operating examples of about 21 mrad at 50 µm and 30 mrad at 70 µm. These describe specific settings. The simulator's 100 µm opening and weighted angular percentile have no such calibration. A measured diffraction-disc edge and a current percentile can differ. No new probe acceptance thresholds were added.

## Two tests that the waist counts missed

### C1 and C2 control

A fresh +1 A C2 solve used the same magnetic geometry and linear material model on a separately generated second-order mesh. The Normal solution has C2 at zero. Scaling a zero contribution cannot recover its current derivative. A verified auxiliary field now enables C2 scans about zero. The mesh is independent, so its discretisation error remains to be quantified.

| Axial-field diagnostic | Result |
| --- | ---: |
| C1 and C2 transport field peak locations | 550.0 mm each |
| Normalised inner product of the two transport responses | 0.99999676 |
| Native C2 peak before windowing | 28.195 mT/A at 550.0 mm |
| Native C2 field at 650 mm | 0.01340 mT/A |

The native C2 value at 650 mm is only 0.048% of its peak. Widening the numerical window alone would leave the main peak in the common gap. The near-parallel axial responses make two independent lens adjustments poorly conditioned. They do not establish rank loss for every off-axis observable. The existing shared-gap geometry is preserved. Before redesign, compare the response of specimen current, focus and angle to separate winding perturbations and a physically separated-gap variant on matched meshes.

### Corrector and output source image

The conjugacy command uses the active field knots, symmetric launch perturbations and the same polar interpolation as particle transport. In the innermost radial cell only the first angular harmonic contributes to the Cartesian derivative. This prevents a spurious linear term in a hexapole field. A line-focus separation is reported only for a resolved pair of roots of det(B), where B maps input slope to output position.

| Measurement | Fresh result | Meaning |
| --- | --- | --- |
| HP2 image relative to HP1 | −0.12662 mm, magnification magnitude 0.999931 | Inside the project's existing ±0.5 mm and ±0.02 checks. Principal magnifications 0.99993083 and 0.99993081. The earlier 1.57 mm line split is withdrawn. No real pair was resolved at this image. |
| HP1 image relative to the radial coma-free plane | +0.33276 mm | Inside the project's ±0.5 mm check at the configured 20 mrad probe and 1 mrad tilt. This is a test angle only. |
| Image of the TL22/TL21 midpoint | 1449.928 mm, **+65.928 mm** from DP12 | Minimum of the first-order position-per-angle norm in the output relay. Halving both the axial and angular steps changed the plane by less than 0.000003 mm. |
| Normal envelope minimum | 1451.005 mm, **+67.005 mm** from DP12 | Sampling bracket 1449.025–1453.045 mm. The independent paraxial estimate lies inside it. |

The positive offset is a mismatch to the nominal virtual plane. The published design gives no numerical tolerance for “near DP12”. Establish the effective pivot of the two scan coils before assigning the offset to a single lens. In a joint TL12, Mini and objective adjustment, monitor source position, HP1 conjugacy, specimen focus and scan pivot together. Moving the waist by itself can spoil the other relations.

## Specimen and sampling

The Normal case uses 15 µA at the tip, a 0.7 kV gun lens and C1/C2/C3 opening diameters of 1000/100/4000 µm. The control changes only C1 to 300 µm, re-solves electrostatics and reuses the same magnetic solution, source seeds and winding currents. Both 100,000-particle populations were retraced. Each working point passed all 35 asset checks. The shield handoff compares the two clipped transport tables.

| Case | Gun exit | Reached specimen | Current at specimen (pA) | RMS radius (nm) | D95 diameter (nm) | α95 (mrad) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal, paired seeds | 32,258 | 38 | 96.13 | 49.47 | 120.45 | 28.63 |
| C1 control, paired seeds | 6,236 | 38 | 96.13 | 49.47 | 120.45 | 28.63 |
| Normal, angular refinement, seed 21, 8192 launches | 7,184 | 2,892 | 143.19 | 30.83 | 108.77 | 28.72 |
| Normal, angular refinement, seed 22, 8192 launches | 7,198 | 2,814 | 140.27 | 30.04 | 108.18 | 28.53 |

- C1 reduces the gun-exit current from 187.69 to 22.17 nA. All 38 survivors at C2 reach the specimen in each fixed replay. This cohort cannot resolve a corresponding current change at the specimen. Four rays carry 77.4% of its current. The effective weight count is 4.07 rays or 2.04 diametric pairs.
- Halving the column step for the same 38 Normal survivors changed D95 by 0.0064 nm and displaced any landing by at most 0.00492 nm. This checks the integration of those trajectories only. It cannot check earlier aperture decisions, the emission model or FEM mesh convergence.
- Independent scrambled Sobol sampling reallocates trials across angular bands with absolute weights. The larger raw transmission fractions reflect that allocation. The calculation assumes uniform site and tangent azimuths conditional on the original joint distribution of radius and momentum. The last two runs have effective weight counts of 800 and 676 rays, corresponding to 211 and 195 source pairs. Two repeats do not establish uncertainty bounds.
- Metrics are current weighted about the centroid. D95 is twice the 95th percentile radius. α95 uses the arctangent of the slope magnitude relative to the mean slope. Each tangent projection minimises RMS and D95 independently. For seeds 21 and 22 the respective RMS offsets are −6 and +30 nm, while the D95 offsets are +120 and +184 nm. These are local straight-line projections. Field-traced through-focus distributions, radial and energy refinement, and wave-optical resolution remain unverified.

## Reproducing the checks

Run from the repository root in PowerShell with a new output directory. Each command completes before the next one starts. Keep the angular study separate from the paired replay used in the GUI.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '4'
$python = '.\.venv\Scripts\python.exe'
$run = New-Item -ItemType Directory -Path ('tmp/review-' + [guid]::NewGuid())
& $python tools/nanoprobe_total_field/conjugacy.py "$run/relay.json"
& $python tools/nanoprobe_total_field/replay.py "$run/normal" --legacy-reference
& $python tools/nanoprobe_total_field/replay.py "$run/control" --profile configs/operating_modes/hard_edge_fem/c1-aperture-control/working-point.json
& $python tools/nanoprobe_total_field/sampling_study.py "$run/angles.json" --budgets 1024 4096 8192 --repeats 2 --seed 17
& $python -m unittest discover -s tests
```

The conjugacy report's status covers the two declared hexapole relations. The separate `source_relay` diagnostic carries the DP12 offset. The paired report's `relative_crossovers` section describes sampled envelopes. The `geometric_probe` section holds the surface and tangent estimates. The C2 field receipt, `c2-unit-field.json`, gives the axial comparison and the identities used by the scan.

## Sources and scope

1. FEI, [Titan Condenser Manual](https://manualzz.com/doc/6703551/titan-condenser-manual), §§3.4.1 and 3.4.3. Public copy of the operating manual.
2. FEI, *Titan on-line help, Alignments*, pp. 10–12 and §11.6, p. 49, supplied as `Align.pdf`. See also *User Interface*, p. 81, for the two-lens modes.
3. H. Müller et al. (2006), [Advancing the Hexapole Cs-Corrector for the Scanning Transmission Electron Microscope](https://www.ceos-gmbh.de/en/produkte/stemkorrektoren/dcor-ascor/Mueller2006a.pdf), Fig. 2 and accompanying discussion. Optical design reference for the double-hexapole architecture.
4. Thermo Fisher Scientific, [S-CORR probe tuning guide](https://documents.thermofisher.com/TFS-Assets/MSD/manuals/nanoport-tuing-cs-probe-s-corr-user-guide.pdf), pp. 1–2. Instrument-specific operating examples.

The original uploads named `Titan condenser manual.pdf` and `SCORR User Manual.pdf` could not be reopened. The public condenser text and the S-CORR tuning guide were checked separately. The edition and detailed tolerances of the unavailable uploads could not be confirmed.
