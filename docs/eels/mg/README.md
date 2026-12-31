# Vacuum EELS with a regulated W(310) emitter

The calibrated high-gain window detected **1,052,722 of 1,056,142** projector survivors in one exposure. Two further magnet settings recovered 3,419 and 1 additional trajectory IDs. All incident histories were accounted for in the combined scan, as confirmed by the independent 1.6 mm/eV wide detector setting. This is coverage of the simulated sample across exposures. A single strip still has finite acceptance.

![Comparison of measured spectra and coverage](comparison.png)

## What the widths measure

| Measurement | Recorded hits | Weighted current (pA) | Count readout FWHM (eV) | Outer half span (eV) | Weighted PSF FWHM (eV) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous centre, full source | 853,016 | 1,277.890 | 0.39883 | 0.40451 | Right crossing outside strip |
| Calibrated centre, full source | 1,052,722 | 1,795.266 | **0.40245** | 0.40612 | **0.90574** |
| Mono at empty plane, line on axis | 1,056,142 | 1,804.852 | **0.24786** | 0.24589 | **0.92393** |
| Mono at empty plane, production currents | 1,048,546 | 1,667.474 | 0.24650 | 0.24539 | 0.85690 |
| Wide control, full source | 1,056,142 | 1,804.852 | 1.45329 | 1.44816 | 5.17175 |

Each direct hit contributes one count. Applying the finite detector PSF and 0.437 electron RMS read noise changes the central raw count width from 0.37929 to 0.40245 eV. The single-channel maximum is +8.97 meV from the independent zero. The validation fit is +4.44 meV from it. The calibrated reference is +0.63559185 eV on the original instrument scale. It came from 65,120 hits in a separate 100,000-launch exposure with seed 82671, before any validation exposure. No later fit is used to move the origin.

The proposal oversamples trajectories near the axis. **Current-weighted profiles best describe the simulated beam.** Their widths include the finite detector PSF and exclude the electronic noise term, whose conversion to pA needs an integration time. The count spectrum uses actual simulated impacts with their original multiplicity. Its narrower FWHM cannot be reported as the physical current resolution. Both the spread and on-axis mono weighted profiles have four half-height intervals. Their outer half spans are 0.92254 and 0.94424 eV. The flatter mono top makes a single FWHM a poor measure of added source broadening.

![Comparison of weighted and unweighted distributions](weighting.png)

The mono control includes spatial and angular spread, the projector and the analyzer. A single point at the detector would have an approximately 3.04 meV pixel-integrated PSF. In the paired same-current control, 1,045,128 IDs reach both strips. On these common IDs, the current-weighted RMS width grows from 0.25335 eV mono to 0.30991 eV with the emitter spread. The RMS of the paired shift is 0.18530 eV. Its difference from the incident energy shift has 1.17 meV RMS. This isolates the source contribution without subtracting squared FWHM values. Neither line has been deconvolved.

## Fixed optics and field solution

- The local normal field drives a finite-temperature Murphy–Good emission integral, with feedback from a stationary gun space-charge solve and a 15 µA extractor regulator. The apex field is 4.28244 V/nm. The driven extractor changes from 4.000 kV to 1.99010 kV in this source option. The installed 0.700 kV gun lens, anode, 300 kV accelerator, magnetic Normal B illumination, 100 µm C2 aperture, projector relay and mechanical structure are unchanged. The surface field is sensitive to probe distance. See the [field calculation and limitations](method.md) and [solver receipt](../../../configs/physics/fem_inputs/mg-source-v1/controller.json).
- The source is conditional on ideal uniform tungsten and an effective 2 nm launch boundary. It excludes contact-potential calibration and stochastic electron-electron scattering. No specimen or energy selection was used. The 22 µm survey guard remains installed.
- The gun mesh, magnetic column and projector discretizations and partitions are verified against the installed inputs. The round projector has 369,520 elements and the transfer FEM has 1,990,980 elements. The same EELS 3D volume with 400,929 nodes and 714,880 elements, 1,249 transverse nodes, 321 observation planes and 4,096 subdivisions was used throughout. The magnet scan changes the linear combination of the 31 winding responses.
- The four required magnetic-column crossovers persist. The changed extractor moves the estimated minimum RMS waist 1.220 µm downstream. At the fixed vacuum plane the geometric D50 and D95 are **52.504 nm and 71.925 nm**, with α95 = 29.625 mrad. The geometric Si screen fails. No refocusing was performed. This loss of focus matters for energy resolution. See the [illumination receipt](illumination.json).

| Validation station | Trajectories | Current |
| --- | ---: | ---: |
| Tip | 1,310,720 | 15.000 µA |
| Gun exit | 1,149,136 | 206.774 nA |
| C2 and empty object plane | 1,056,142 | 1.804852 nA |
| EELS entrance after projector | 1,056,142 | 1.804852 nA |
| Active strip, new centre | 1,052,722 | 1.795266 nA |

Validation uses ten 131,072-launch scrambled batches with seeds 62671 through 62680, comprising 655,360 azimuthal pairs. The central exposure has 85,638 effective current-weighted pairs. On separate batches, readout FWHM values span 0.37462–0.39367 eV for full spread and 0.24215–0.24705 eV mono. Fewer samples raise the noisy channel maximum and can narrow the contiguous half-height interval. The pooled values above use all hits and one detector readout per exposure.

## Long-tail audit

The former −0.15 eV centre left 59,159 trajectories at the slit and 143,967 off the active strip. Its last 16 channels still contained 15,977 hits. After centring, those losses fell to 981 and 2,439, respectively. The new high-gain central frame still has 271 hits in its last 16 pixels.

| Strip offset from new zero | Raw hits in exposure | Additional IDs | IDs used after overlap assignment |
| ---: | ---: | ---: | ---: |
| 0 eV | 1,052,722 | 1,052,722 | 1,042,942 |
| +1.6 eV | 48,318 | 3,419 | 13,198 |
| +3.2 eV | 10 | 1 | 2 |

The composite retains one measured hit per ID. At the two joins 162 hits were assigned to a neighbouring calibrated grid with a maximum displacement of 0.1363 meV. The survey covers −1.04977 to +4.25597 eV. There are 4,552 measured hits beyond +1 eV and 31 beyond +2 eV. The last hit is at +2.72020 eV. Only two hits are above +2.5 eV, so the far-tail shape remains statistically uncertain. The simulated sample has no remaining clipped IDs. This cannot guarantee coverage of the infinite theoretical distribution.

## GUI and replay

Open **EELS → Open run…** and select [runs/spread](runs/spread). For a new acquisition select **Vacuum**, **Cold FEG · Murphy–Good**, **13280 µm/eV · retuned zero loss**, **Extended survey**, **1,310,720** and seed **62671**. The independent calibration adds 100,000 launches. Each energy window is a new EELS acquisition from the same beam. The 64 paths on the screen are representative traces only.

- [Full GUI ray diagram, expanded transverse axis](spread-expanded.png) and [linear axis](spread-linear.png)
- [Calibrated GUI spectrum and tail](spread-spectrum.png), [weighted current](spread-current.png) and [mono spectrum](mono-spectrum.png)
- [Previous strip centre](baseline-spectrum.png) and [wide detector](wide-spectrum.png)
- [Validation metrics](validation.json), [all original detector channels](channels.csv), [deduplicated survey](survey.csv) and [field profile](cap.csv)
- [Physical model, references and reproduction commands](method.md)

![Gun to EELS detector](spread-expanded.png)

![Native GUI count spectrum and extended survey](spread-spectrum.png)
