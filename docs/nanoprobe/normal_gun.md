# Normal mode electron gun

The Hard-Edge Lens FEM replay launches 100,000 weighted trajectories carrying **15 µA** from a spherical emitting cap. At the gun exit, **87,662 trajectories carry 196.242 nA**. This is 1.30828% of the emitted current. The simulation measures the exit at **450 mm from the apex**, downstream of the 1 mm diameter C1 aperture at 445 mm and upstream of the C2 stop and all specimen selection.

![Weighted radial and angular containment, kinetic energy and exit phase space](data/normal_gun/gun.png)

## Source and exit

The tip has a 100 nm apex radius and a 5° cone half-angle. The weighted median launch radius is 35.080 nm and the 95th percentile is 63.603 nm. Mean initial kinetic energy is 0.5384 eV with a 0.3352 eV standard deviation. The extraction potential is 4 kV and the electrostatic gun lens setting is 0.7 kV. The uniform accelerator runs from 36.5 to 370 mm with a potential rise from 4 to 300 kV relative to the tip. The replay preserves the full accepted energy distribution.

| Current-weighted quantity at 450 mm | Value |
| --- | --- |
| Mean kinetic energy, standard deviation | 300000.56184 eV, 0.29348 eV |
| Kinetic energy at P05 / P50 / P95 | 300000.220 / 300000.466 / 300001.151 eV |
| Mean speed, mean longitudinal speed | 232796592 / 232796503 m/s |
| Flight time, mean and standard deviation | 3.807669 ns, 0.774 ps |
| RMS radius, D50, D95 | 353.128 / 693.231 / 985.371 µm |
| Polar divergence at P05 / P50 / P95 | 0.32165 / 0.87214 / 1.19501 mrad |
| RMS polar divergence, maximum | 0.87516 / 1.20283 mrad |
| RMS horizontal and vertical slopes | 0.59448 / 0.64226 mrad |
| Position–slope correlation in x and y | 0.99981 / 0.99980 |
| Geometric RMS emittance in x and y | 2.777 / 3.326 µm·mrad |
| Normalized RMS emittance in x and y | 3.422 / 4.099 µm·mrad |

Diameters are twice the current-containment radii about the exit centroid. Slopes are transverse momentum divided by longitudinal momentum. Polar divergence is the arctangent of the magnitude of the centered slope vector. Its strong correlation with radius describes a diverging beam. The specimen convergence semiangle and wave probe size are evaluated separately downstream. Each projected RMS emittance is the square root of the determinant of the position and slope covariance matrix. The normalized calculation uses transverse mechanical momentum divided by electron mass and light speed in place of slope.

## Current accounting and precision

The simulation oversamples the small angular region that can reach the specimen. The scrambled Sobol nets have 65,536, 32,768, 1,024, 512, 128 and 32 launches with seeds 1249 through 1254. Each net represents 15 µA before pooling by its fraction of launches. Opposite rays are paired. Apertures remove absolute current without redistributing it to other rays. The extractor alone intercepts 9.205 µA in 7,672 trajectories. The complete [first-contact ledger](data/normal_gun/gun.json) accounts for the full 15 µA.

The 87.662% surviving ray fraction therefore differs substantially from current transmission. The reciprocal sum of squared normalized exit weights is 165.1. This measures weight concentration only. Pairing and shared parent states introduce correlations. Exit moments, the small x/y differences and the fine structure of the histogram depend on this finite quadrature. The reported standard deviation describes kinetic energy spread, without assuming a Gaussian line shape. It does not measure uncertainty in the current.

## Reproduction and per-ray data

From the repository root with the project environment active, use a fresh output directory.

```powershell
$env:PYTHONPATH = 'src'
python tools/nanoprobe_total_field/gun_diagnostics.py tmp/gun-verification
```

The default command recomputes the complete gun population. To reuse a local gun cache from the same replay, append `--gun-cache tmp/gun.npz`. The published run used a verified cache matching the source, seeds, fields, material stops, solver and numerical library versions. A separate CPU integration then reproduced all ten exit-state columns for 256 sampled survivors and the first-contact events of 36 stopped trajectories exactly. This checks reproducibility with the same integrator. It provides no independent experimental calibration.

The [per-ray archive](data/normal_gun/exit.npz) holds every gun survivor in launch order. `source_ids` index the original 100,000 launches and match the specimen archive's `ray_ids`. Each row includes `parent_ids`, absolute `current_uA`, three-component `position_m`, dimensionless three-momentum `u = p/(m_e c)` and `time_s`. The SHA-256 digest and numerical summaries are in [gun.json](data/normal_gun/gun.json). These files are for review. The GUI and replay compute their own diagnostics from live inputs in `result.json` under `gun_beam`.

```python
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.constants import c, e, m_e

directory = Path("docs/nanoprobe/data/normal_gun")
report = json.loads((directory / "gun.json").read_text(encoding="utf-8"))
path = directory / "exit.npz"
assert sha256(path.read_bytes()).hexdigest() == report["exit_archive_sha256"]
with np.load(path, allow_pickle=False) as rays:
    current = rays["current_uA"]
    u2 = np.sum(rays["u"]**2, axis=1)
    energy = (m_e*c*c/e) * u2 / (np.sqrt(1 + u2) + 1)
    print(len(current), 1000*current.sum(), np.average(energy, weights=current))
```
