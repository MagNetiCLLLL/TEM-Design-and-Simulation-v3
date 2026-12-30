# Si [110] EELS from the emitting tip to the spectrometer

New runs use the [fixed FEM meshes](meshes.md). See the [400,000-launch comparison](half/README.md) for the latest EELS settings.

This is the upstream half of the coupled measurement. The [column worker](../../tools/nanoprobe_total_field/eels_column.py) launches the existing **Normal B Nanoprobe** and follows unique source IDs through the specimen and the physical post-specimen lens train. A dedicated set of DL, IL, P1 and P2 currents images the sample on the spectrometer entrance. The TEM camera and screen are retracted. The ordinary TEM calibration, camera length, mechanical SA location and other calculation methods are unchanged.

## Reference run

The 100,000 launches use the same six randomized angular quadrature sets as the GUI, starting at seed 1249. Every track carries the original absolute current. All counts below refer to simulated trajectories. The 15 µA emission current is distributed very unevenly over those tracks. An unweighted histogram of hits and a histogram in calibrated current therefore answer different questions. Only an exposure model with a dwell time converts the latter to physical counting statistics.

| Plane | Unique trajectories | Sum of absolute weights |
|---|---:|---:|
| Tip | 100,000 | 15,000 nA |
| Gun exit | 87,662 | 196.24156 nA |
| C2 exit | 76,584 | 770.24697 pA |
| Sample surface, 1,599.1999975 mm | 76,584 | 770.24697 pA |
| Spectrometer entrance, 3,625.90 mm | 76,584 | 770.24697 pA |

No particle was duplicated to make up for an intercepted trajectory. This run had no additional projector losses. The field model at the entrance uses the fixed reference energy 300,000.55108034 eV, equal to the current-weighted mean incident kinetic energy. The actual sample incident energies span 300,000.2004 to 300,002.2470 eV. The unweighted mean and standard deviation were 300,000.53795 eV and 0.32083 eV.

### Specimen events

The [silicon model](../../src/temsim/fem/eels_silicon.py) samples exactly one outgoing state per incident ID. The table uses mutually exclusive categories. A core event always goes into the last row, including two events with multiple plasmon losses.

| Actual interaction at the specimen | Count | Current | Median loss |
|---|---:|---:|---:|
| Zero inelastic loss | 72,327 | 728.4813 pA | 0 |
| One plasmon only | 3,691 | 34.6779 pA | 16.6152 eV |
| Multiple plasmons only | 79 | 0.9855 pA | 33.6697 eV |
| At least one aggregate core event | 487 | 6.1023 pA | 147.0808 eV |

These are incident populations at the spectrometer. The EELS detector can reject them through its physical acceptance or energy window. Its measured spectrum must be assembled independently from actual final sensor coordinates.

- The bundled Si CIF supplies the [110] crystal, with X along [001] and Y along [1,−1,0]. Twenty-six repeats give 10.008125 nm thickness. A periodic two-plane Lobato potential from abTEM is propagated by multislice. A 17 × 17 grid of incident tilts spans ±36 mrad in each coordinate. Each launch samples its bilinearly mixed diffraction probability while keeping its own tilt. The 32 × 32 periodic cell gave a maximum elastic flux deviation of 1.41 × 10⁻⁷ before normalization. No input tilt fell outside the grid. A secondary check on 25 tilts increased the cell grid to 64 × 64. The average forward-order probability changed from 0.74684 to 0.74617.
- The [Si preset](../../configs/specimens/10_si_110.toml) uses the 200 keV total and plasmon mean free paths of 145 and 168 nm from [Iakoubovskii et al., Table I](https://doi.org/10.1103/PhysRevB.77.104102). The existing [specimen routines](../../src/temsim/specimen/inelastic.py) scale the valence and residual rates separately. At this beam energy the two component paths are 201.70 and 1,523.42 nm. Independent Poisson draws use each tilted path length. The thickness is divided by the incident axial direction cosine.
- [Egerton, equation 12 and Table 2](https://doi.org/10.1088/0034-4885/72/1/016502) supplies the damped bulk loss function, 16.7 eV Si characteristic energy and 3.2 eV damping. The sampling density is normalized between 1.12 eV and 99.2 eV. Each event also gets an independent dipole scattering angle sampled from the integrated angular distribution, with uniform azimuth. The 100 keV valence cutoff of 6.5 mrad is scaled at fixed transverse momentum. Core angles use a 20 mrad limit.
- The effective residual component is an approximate Si L threshold at 99.2 eV with an assumed inverse-cubic tail to half the beam energy. It is unsuitable for measuring chemical shifts or near-edge fine structure. Of all arrivals, 177 had losses above 170 eV, including 6 above 1 keV. The downstream report must distinguish out-of-band or unmodelled trajectories from measured detector electrons.

This projected interaction approximates each incoming ray by a tilted plane wave for its conditional elastic order probabilities. Different launches are incoherent. The sample uses a fixed interaction plane, additive small-angle kicks and independent elastic and loss events. The calculation omits thermal diffuse scattering, surface plasmons, event-depth dependence, a momentum-dependent dielectric tensor and interference between incident tilts. Its scope is a bulk low-loss spectrometer test.

## Dedicated FEM relay

The [relay solver](../../src/temsim/fem/eels_relay.py) keeps the five round transfer lenses, image multipoles, physical post-objective cartridge, objective and fixed SA mount from the Normal B high-angle corrected setting. It rebuilds the existing joint image-corrector field and the FEM projector windings. The new [spectroscopy point](../../configs/physics/eels_relay.json) applies only to the retracted-camera mode.

| Coil | Signed drive |
|---|---:|
| DL | +3.9486864 A |
| IL | +0.4491833 A |
| P1 | +2.1302375 A |
| P2 | +1.6618485 A |

The search bracketed image conjugates using thick-lens matrices from individual axial FEM profiles, fit DL–P2 to 200× and zero angular transfer at the actual entrance, and compared residual angular spread and 16.7 eV defocus. A selected four-coil solution was then checked by integration through the combined fields. It reduces the 30 mrad ring RMS X at 16.7 eV loss from 0.833 µm for a 430.6× candidate to 0.375 µm. The corresponding RMS X slope increases from 0.053 to 0.107 mrad.

For every run the code recomputes the first-order position transfer at the **filter aperture** and requires the signed scale within 0.01 of +200 and the angular block within 0.0001 mm of zero. The reference run returned +200.0000 and 1.41 × 10⁻¹² mm. This spectroscopy relay has three intermediate real images at 1,715.120346, 2,159.986930 and 2,607.578768 mm. The first is conjugate to the retracted SA plane. The EELS entrance receives the fourth real image.

The particle calculation uses 43,152 axial nodes, each ray's own reduced energy and unchanged winding currents. After the camera plane, the 39.25 mm field-free extension and 10 mm bore radius follow the [Energy Filter recording assembly](../../configs/instruments/project_and_recording_system/EnergyFilter.toml). The outgoing slopes come from the final mechanical direction cosines in the field-free adapter. At handoff the sector's outward local X points opposite to column X, so X and its slope both change sign. Y is unchanged. The RMS spread about the mean at the entrance is 0.02615 µm in X for zero-loss arrivals and 0.21842 µm for single-plasmon arrivals. The corresponding spreads in X slope are 0.05814 and 0.05827 mrad.

## Reproduce and audit

Use a new destination under the repository root. Run with the project environment and installed FEM inputs.

```powershell
$env:PYTHONPATH = "src;."
$worker = ".venv/Scripts/python.exe"
$out = "tmp/eels-column-" + [guid]::NewGuid().ToString("N")
& $worker -m tools.nanoprobe_total_field.eels_column $out --seed 91903
& $worker -m unittest tests.fem.test_eels_column tests.gui.test_method_sessions tests.gui.test_fem_default
```

A fresh launch also writes a sibling folder suffixed `-illumination`. An explicit `--beam` can continue a newly produced default B trace. That input is validated against the active profile, corrector and original angular weights before use. No saved spectrum or archived trajectory is loaded implicitly.

The outputs are `column.json` and `column.npz`. Call `tools.nanoprobe_total_field.eels_column.load_column(folder)` to verify and open them. Each `entrance` row contains outward X and vertical Y in mm and the two dimensionless slopes. The arrays `source_ids`, `energy_ev`, `incident_ev`, `loss_ev` and `current_uA` preserve the one-to-one measurement ledger. `specimen_ids` and `projector_stop` also cover blocked rays. `path_ids`, `groups`, `z_mm` and `xy_mm` are the 164 launch histories kept for display, including 36 stopped in the gun and 64 stopped before or at C2 exit. The first 64 entrance rows reproduce the other 64 trajectories. The verification checks these identities at both the sample and the sector coordinate change.
