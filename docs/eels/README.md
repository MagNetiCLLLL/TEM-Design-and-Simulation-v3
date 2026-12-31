# Post-column EELS energy selection

The [matched Normal B relay and regulated Cold FEG](matched/README.md) use 1,310,720 launches in vacuum. The study includes paired object-plane checks, full GUI paths, absolute detector currents, a monoenergetic control and current-weighted widths. Select **Weighted current** in the spectrum tab.

The [monoenergetic vacuum calibration](mono/README.md) compares a monoenergetic line at the empty object plane with the original gun energy spread. Both use the same 1,048,576 launches. A third control measures the response from the selector input. To run the object-plane calibration, select **Vacuum · mono at object plane** and **13280 µm/eV · retuned zero loss**.

For an [open-beam test](vacuum/README.md), open **Hard-Edge Lens FEM → EELS · Column…**, choose **Vacuum · no specimen**, choose **13280 µm/eV · retuned zero loss** and use **Run from gun**. The old **Si [110] EELS…** button now opens as **EELS · Column…** with Si [110] selected by default.

The [1,048,576-launch independent validation](stable/README.md) compares the original and retuned optics with a fixed Normal B column. It includes full native GUI paths and spectra, a 0.50 eV doublet at the specimen exit and filter entrance, and a ±5 meV median valley check without deconvolution.

Open **Hard-Edge Lens FEM → EELS · Column…** for the [524,288-launch native resolution comparison](native/README.md). It includes full ray diagrams, Si spectra, adjustable slit blades and a separate 0.50 eV test without deconvolution. Both the [column and spectrometer meshes](meshes.md) are fixed in operating mode.

The [400,000-launch comparison](half/README.md) includes the earlier 4,800 µm/eV focus and a separate response reconstruction.

The [200,000-launch study](fixed/README.md) documents the 0.75 eV calibration and fixed-current 3D FEM comparisons. Independent transverse meshes still disagree. The [100,000-launch study](joint/README.md) documents the earlier solver.

**The simulated spectrometer resolves 0, 1 and 2 eV loss at 300 kV under the entrance conditions below.** With a 0.9 eV slit centred on 1 eV, the detector receives 33,144 target electrons and 15 from the other two populations. A repeat with 0.1 eV spacing and the slit retracted produces one peak.

[Open spectrum](images/open.png) · [Unlabelled replay](images/replay.png) · [Blade acceptance](images/selected.png) · [Unresolved control](images/negative.png) · [All 2,048 channel counts](data/spectrum.csv) · [Independent recount](data/verification.json)

![Spectrum measured by the GUI from a file containing only positions, slopes and kinetic energies](images/replay.png)

## Use the workbench

Open **Hard-Edge Lens FEM → EELS · FEM…** or use the same button on the energy filter output page. The spectrometer has an independent calibration source at its entrance. Running it leaves the column drives, specimen and the legacy filter calculation unchanged. It does not implicitly reuse the displayed TEM exposure.

1. Set 300 kV, 100,000 electrons, 1 eV loss step, 0.30 eV source FWHM, 0.10 µm spot standard deviation per axis and 0.15 mrad semiangle. Select **Refine FEM mesh**, leave **Insert slit** clear and run. The channels come from the detector coordinates.
2. Select **Insert slit**. Enter centre 1 eV and width 0.90 eV. Run again. In **Slit plane**, amber counts arrivals at the blade entrance and cyan counts survivors there using their detector IDs. The plot uses the same local X for both distributions.
3. Clear the slit, change the step to 0.1 eV and run. A failed separation verdict is expected. A source label cannot turn an unresolved peak into three peaks.
4. To measure another distribution, choose **Load entrance NPZ…** and match the voltage to the zero-loss reference. Supply one unweighted electron per row. Use a numeric `entrance` array of shape (N,4) in the order [outward X in mm, vertical Y in mm, dX/ds, dY/ds] and an `energy_ev` array of shape (N,) containing positive kinetic energies in eV. Use 1 to 1,000,000 rows. A previous `electrons.npz` also works. Only these two arrays are read. Measured spectra carry no synthetic class verdict. Any domain loss, uncalibrated hit or empty readout flags an incomplete measurement.

For mechanical inspection, install **Energy Filter** as the recording system. Open **Physical Layout → Energy Filter → 3D assembly…**. Isolate a component, rotate, toggle the half section and inspect the end view. These views follow the instrument assembly. Inspect the independent calibration's actual blade coordinates on its own **Slit plane** tab.

[Layout](images/physical.png) · [3D half section](images/full.png) · [Sector winding and return path](images/prism.png) · [M04 end view](images/m12.png) · [Slit carriage](images/slit.png) · [Detector package](images/sensor.png)

## Mechanical and field model

The [Gatan GIF optical description](https://www.eels.info/Technologies/Instrumentation/Gatan-Imaging-Filter-GIF) motivates the entrance aperture, dispersing magnetic sector, selection at a dispersed crossover and downstream projection. The [Thermo Fisher Iliad description](https://www.thermofisher.com/us/en/home/electron-microscopy/products/transmission-electron-microscopes/iliad/features.html) describes a tapered prism and ten multipoles. The [Iliad Ultra datasheet, page 2](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/iliad-ultra-datasheet-ds0510.pdf) supplies the five 2,048-pixel strips, 14 µm pitch and separate alignment area. The design here combines those public concepts. The magnet dimensions, excitation, strip height and spacing, slit travel, operating point and performance estimates are simulator choices. No vendor field map or proprietary geometry is assumed.

The [branch dimensions](../../configs/subassemblies/energy_filter.toml) and [magnet cross sections](../../configs/physics/eels_magnets.toml) feed the mechanical and field models. The 5 mm entrance aperture precedes M01–M03. The reference bend starts at path distance 105 mm and turns 90° over a radius of 135 mm. M04–M07 precede the 522.058 mm slit plane. M08–M10 project the dispersed crossover to 792.058 mm. The model includes the following details.

- The sector has tapered pole faces separated by 30 mm on axis, two 180-turn winding packs, winding ends and two return legs.
- Each of ten carriers has twelve pole shoes, a common return and 36-turn coils. This experiment excites the quadrupole winding pattern. The prism current aligns the exit tangent. M03 and M09 refocus angular pencils at the slit and detector on each mesh.
- Two 1 mm thick blades, slides and guides set the energy window. The simulated dynamic-focus electrodes, shutter and strip deflector are grounded, the bias tube is inactive and the EFTEM camera is retracted. The sensor package includes backing and supports. This run counts geometrical hits on the central 0.8 mm high strip.
- The prism winding end clearances are 7 mm and 4 mm. There is 3.59 mm behind the sensor. OpenCascade built 300 solids. Bounding boxes gave 980 candidate pairs. Boolean tests with repeated translated carriers checked once found no positive-volume overlap. Two axial interfaces have zero nominal allowance, between the dynamic-focus quadrupole and M08 and between M10 and the bias tube. Mechanical inspection does not establish production tolerances. The optional CadQuery export backend was not exercised.

![Solved magnetic flux density across the sector and midplane profile](images/field.png)

[NGSolve](../../src/temsim/fem/eels_magnets.py) solves the transverse magnetic vector potential with third-order conforming elements, signed conductor current densities, linear iron with relative permeability 4,000 and an outer zero-potential boundary. The refined prism and multipole meshes have 19,776 and 19,998 triangles. The model uses 24 harmonic terms in each validated bore and finite raised-cosine axial envelopes with a longitudinal fringe term. The [transport solver](../../src/temsim/fem/eels_transport.py) advances relativistic trajectories with fourth-order Runge–Kutta in the rotating sector frame and exact field-free drifts. It applies mechanical stops on both sides of each step. The refined maximum step is 0.25 mm. Rays leaving a validated field disk are flagged separately from wall hits.

At 300 kV the calibrated prism drive is 1.04043 A and the reference field is 15.5677 mT. The [run record](data/open.json) gives the ten coil currents, field validation and calibration interval. Independent on-axis pencils calibrate the loss coordinate, then a monotone interpolation maps detector positions to energy. The slope is 2.74008 µm/eV in magnitude at the slit and 64.8538 µm/eV at the sensor, equivalent to 0.21587 eV per channel near zero. The sign reverses between planes. Only channels marked calibrated in the CSV are supported by the pencil sweep.

## Acceptance and limits

Each run uses 100,000 entrance electrons. The simulated source has a Gaussian spot, a uniform angular disk and Gaussian energy broadening. Seed 1249 fixes the same positions and slopes across the four runs. Source labels are consulted only after the peaks are measured. The blinded replay used a separate two-array input with no labels, pixels or detector counts. Every replayed electron hit the same pixel.

| Nominal loss | Open hits | Mean measured loss | Peak channel, zero-based | Width at half prominence | Correct assignment | Hits with slit |
|---|---:|---:|---:|---:|---:|---:|
| 0 eV | 33,334 | 0.00365 eV | 1024 | 0.476 eV | 99.619% | 7 |
| 1 eV | 33,333 | 1.00319 eV | 1028 | 0.423 eV | 99.892% | 33,144 |
| 2 eV | 33,333 | 2.00414 eV | 1033 | 0.406 eV | 99.925% | 8 |

The [open-beam test](../../src/temsim/fem/eels.py) requires three distinct prominent peaks with gaps of at least three channels. The valley count must be at most 20% of the lower neighbouring maximum. Here the ratios are 4.09% and 6.97%. Each class must reach 90% transmission and 95% correct assignment. Mean loss must agree within the larger of half a channel and 2% of the spacing. The zero-loss pivot sits at the boundary between two pixels, so the maximum channel centre is offset from the centroid.

The [selection test](data/selected.json) requires at least 90% target transmission and at most 1% leakage per other population. The slit opening spans −3.97313 to −1.50704 µm. The 2.46608 µm gap passes 99.433% of the target population. Target purity is 99.9548% of the 33,159 detected electrons. Of the 66,841 intercepted rays, 29 would have been counted incorrectly using only the front face. No software energy mask contributes to these counts.

![Finite slit acceptance from the GUI](images/selected.png)

The [negative control](data/negative.json) gives one peak with 100,000 arrivals. The [refined 100,000-electron repeats](data/refined.json) confirm a pass at 0.9 eV for seeds 1249 and 6245. The larger valley ratios are 13.91% and 13.71%. At 0.8 eV, seed 1249 gives three maxima but a 24.24% valley, failing the 20% criterion. The smallest tested spacing that passed was 0.9 eV. No exact resolution limit is inferred.

In the [12,000-electron screening sweep](data/sweep.json), increasing the entrance spot standard deviation to 0.50 µm merged the 1 eV-spaced lines. The 0, 100 and 200 eV test exceeded the validated field domain for the last population. The current near-zero calibration spans approximately ±178 eV on axis. These tests apply to this entrance distribution and calibration only.

The [mesh and orbit tests](../../tests/fem/test_eels_convergence.py) compare 105 pencils over 0–20 eV and independently integrate the prism in Cartesian coordinates. Halving the mesh pitch and propagation step changed the detector coordinate by at most 0.182 pixel with fixed currents and about 0.00035 pixel after refocusing. These checks test numerical consistency within the model. The CAD is three-dimensional, while the field solve uses transverse sections and modelled ends. The model omits full 3D end and inter-magnet coupling, magnetic saturation, heating, drift, electronics, charge sharing and detector point spread. It measures the selector from its entrance and does not establish whole-column specimen EELS performance.

## Reproduce

Run the following from the repository root in PowerShell with the project environment installed. Use a new output directory for each run.

```powershell
$env:PYTHONPATH = "src;."
$python = ".venv/Scripts/python.exe"
$task = "tools.nanoprobe_total_field.eels_fem"
$root = "tmp/eels-" + [guid]::NewGuid().ToString("N")
& $python -m $task "$root/open" --count 100000 --spacing-ev 1 --refine
& $python -m $task "$root/selected" --count 100000 --spacing-ev 1 --refine --centre-ev 1 --slit-ev 0.9
& $python -m $task "$root/control" --count 100000 --spacing-ev 0.1 --refine
& $python -m $task "$root/replay" --entrance "$root/open/electrons.npz" --refine
& $python -m $task "$root/repeat" --count 100000 --spacing-ev 0.9 --seed 6245 --refine
& $python -m tools.nanoprobe_total_field.eels_verify "$root/open" "$root/selected" "$root/control" "$root/replay" "$root/check"
& $python -m unittest tests.fem.test_eels tests.fem.test_eels_magnets tests.fem.test_eels_convergence tests.cad.test_eels_mechanics tests.gui.test_eels_layout tests.gui.test_fem_eels
```

Each run saves `result.json` and `electrons.npz`. The archive contains an entrance state, kinetic energy, stop event, slit measurements, detector coordinates and pixel ID per electron, together with a sample of trajectories. Pixel −1 means no active-strip hit. The verifier independently histograms the final coordinates, compares individual IDs and exports the four counts per channel. The GUI rejects inconsistent archives and changed magnet or assembly inputs. Stored examples in this directory are for review only.
