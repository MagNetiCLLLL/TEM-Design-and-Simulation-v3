# Thin Lens Normal and first launch

![Full Thin Lens Normal ray diagram and DF-plane X-Y](thin-normal-gui.png)

## Measured illumination at 300 kV

The default cold FEG, C3 column and probe corrector are installed. The thin-plane model uses the physical gun, the 100 µm C2 aperture at Z = 765 mm, and its own equivalent lens fields. These are geometric probes. Wave broadening, material scattering and image resolution are outside this check.

The previous C1 and C2 focal lengths were 2.715 and 15.974 mm. The second waist fell near Z = 667.85 mm. The beam diverged for another 97.15 mm before reaching C2. Of 1,024 launches, 48 struck the wall before C2 and 974 stopped at the aperture. The incoming 95% radius was 2,610 µm against a 50 µm aperture radius. Both survivors reached the specimen. A second baseline run with 4,096 electrons delivered four.

The updated focal lengths relay the gun bundle through C2. These illumination settings remain fixed during [post-specimen calibration](thin_projector/README.md). Field signs specify lens polarity.

| Thin plane | Z from tip (mm) | Equivalent field (T) | Focal length (mm) |
| --- | ---: | ---: | ---: |
| C1 | 500.000 | 0.283222 | 28.4602 |
| C2 | 650.000 | 0.111971 | 123.7145 |
| C3 | 915.000 | 0.120555 | 148.2256 |
| ADL | 1088.200 | 0.026314 | 4000.0000 |
| TL22 | 1166.350 | −0.315028 | 32.5604 |
| TL21 | 1249.950 | 0.293339 | 37.5533 |
| TL12 | 1366.300 | 0.236731 | 49.4229 |
| Mini | 1522.500 | −0.153767 | 102.5000 |
| Objective pre-field | 1597.6999975 | 0.367642 | 1.499998 |

The GUI preview was newly computed from tip emission with 1,024 electrons. A separate 4,096-electron run provided a second gun population. Its full diagnostic object could not be serialized. The measured gun trace was retained, checked for particle identity, weights and travel times, then propagated again through the revised thin column. Both measurements use the original source weights. The thin model's 15 µA source and sampling differ from FEM. Current follows the weight reaching each plane divided by total emitted weight.

| Quantity | GUI preview | Independent population |
| --- | ---: | ---: |
| Emitted / at C2 | 1,024 / 1,024 | 4,096 / 4,096 |
| Incident C2 R95 (µm) | 40.695 | 40.691 |
| Stopped by C2 | 10 | 50 |
| At specimen | 1,014 | 4,046 |
| Transmission | 99.0234% | 98.7793% |
| Specimen current (µA) | 14.8535 | 14.8169 |
| Convergence α95 (mrad) | 30.000 | 29.557 |
| Surface geometric D50 / D95 (nm) | 0.01487 / 0.04773 | 0.01427 / 0.04845 |
| Centre geometric D50 / D95 (nm) | 0.07259 / 0.15530 | 0.07137 / 0.15150 |

The four intermediate illumination waists are near 529.94, 1067.57, 1215.00 and 1420.00 mm from the tip. The focus is at the upper specimen surface, Z = 1599.1999975 mm. The GUI specimen readout uses Z = 1599.2 mm, another 2.5 nm downstream. Always compare diameters at the same plane.

## Downstream interception

Previously the thin column lacked an objective exit field. A matched replay of the GUI sample exits lost 504 of 1,014 rays at the wall. The calibrated 50 mm relay loses none to the wall in this check. With the STEM stack inserted, DF receives 246 rays and BF receives 572. The other 196 pass between the active regions. [Detector counts and Si [110] results](thin_projector/README.md) distinguish these optical trajectories from specimen exposures.

## Reproduction and startup

Run these from the checkout using the project environment. The first two commands start at the electron gun. The last one uses the GUI calculation controller without opening a window and writes a checked preview under the local application cache.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
.\.venv\Scripts\python.exe tools\validate_thin_normal.py --rays 1024
.\.venv\Scripts\python.exe tools\validate_thin_normal.py --rays 4096
.\.venv\Scripts\python.exe -m tools.validate_thin_projection
.\.venv\Scripts\python.exe -m temsim.gui.prepare_preview
```

The automatic startup choice restores the last completed calculation, falling back to the prepared local preview and then to a fresh calculation. A named result or an explicit fresh-start preference takes precedence. The application validates the method, current preset definition, numerical implementation, external input inventory, package identity and data before use. Explicitly opening an archived result keeps its calculated controls. Automatic startup keeps the editable high-accuracy inputs separate from the 1,024-electron preview.

A Windows test used isolated settings and the real Qt main window. Timing includes Python imports and ends when the Ray Diagram result is available. The computer was also running validation jobs, so timings depend on load. With the calibrated projector, preparation took 214.6 s after initialization. A fresh process displayed the local preview in 29.0 s without submitting a calculation. Earlier startup tests with the illumination calibration alone gave the following results.

| Startup path | Time to result | New particle jobs |
| --- | ---: | ---: |
| Locally prepared preview | 27.3 s | 0 |
| Last completed preview, two launches | 24.9 and 26.1 s | 0 |
| Incompatible previous result, local preview available | 27.9 and 29.0 s | 0 |

All three paths retained 3,000 rays at 0.05 mm for high accuracy. The speedup comes from avoiding repeat transport. A genuinely new calculation still incurs the full gun and column integration cost.
