# Detector material, collection planes and support envelopes

The [detector CAD](../../src/temsim/cad/detectors.py) separates the EDS and EELS stack geometry from their signal models. The [recording-plane implementation](../../src/temsim/cad/recording_planes.py) handles the fluorescent screen, STEM detectors and camera. All linear dimensions below use millimetres unless marked otherwise.

## Projection chamber

The [chamber subassembly](../../configs/subassemblies/detector_chamber.toml) uses its entrance as zero. The [unfiltered recording module](../../configs/instruments/project_and_recording_system/NoEnergyFilter.toml) stores equivalent collection planes at module-local coordinates. With the chamber origin at 772.5, the upstream surfaces are as follows.

| Collection plane | Shape and nominal width | Open bore | Chamber Z | Module Z |
| --- | --- | ---: | ---: | ---: |
| HAADF | Annulus Ø22 | 4 | 7.25 | 779.75 |
| Fluorescent screen | Disk Ø80 | 0 | 127.25 | 899.75 |
| DF | Annulus Ø14 | 2 | 217.25 | 989.75 |
| BF | Disk Ø1.5 | 0 | 287.25 | 1059.75 |
| Camera | Square, side 57.344 | 0 | 399.75 | 1172.25 |

Each slab extends 0.50 downstream of its collection face. The inserted screen is perpendicular to the axial beam. Detector rims and rear faces delimit the nominal slabs. Sensor chemistry, slide mechanisms and insertion tolerances remain unspecified. A point-spread width describes signal blur and must not be used for mechanical thickness.

The Ø180 ID, Ø200 OD chamber spans 327.5. The camera lies beyond it. The unfiltered module adds a separate sleeve from Z = 1100 to 1172.75. The [filtered entry](../../configs/instruments/project_and_recording_system/EnergyFilter.toml) places the camera through the shared chamber file. Confirm downstream support and vacuum continuity independently for that variant. The CAD class `non_magnetic_structural` does not identify a specific alloy.

## EDS heads near the sample

The [EDS definition](../../configs/detectors/eds/EDS.toml) specifies a six-segment windowless silicon drift array. Six equally spaced azimuths are an engineering choice. The 32.06° elevation comes from one acquisition. The catalog distinguishes an unshadowed minimum of 4.45 sr from the 4.04 sr holder configuration. These angular quantities cannot determine a unique active face or working distance.

| CAD region per head | Configured dimension | Evidence limit |
| --- | ---: | --- |
| Silicon sensor | 0.45 thick | Silicon denotes the sensor technology. Active area and dead-layer thickness remain unknown. |
| Insulating support | 0.30 thick | No ceramic or polymer grade is assigned. |
| Shield | 0.25 wall, 0.50 back | Nonmagnetic housing class. Thermal connections, collimator and services remain open. |

The drawing places the tapered heads using the pole radius, elevation and a 1 mm display allowance. A complete tilt, shadow and collision study needs measured head outlines and the holder travel envelope. [US8410439B2, Fig. 2](https://patents.google.com/patent/US8410439B2/en) illustrates sample-facing TEM detectors below the upper pole. Segment geometry above remains a project reconstruction. See the [stage and holder](cad-stage-holder.md) for the adjacent hardware.

## EELS branch

The [energy-filter definition](../../configs/subassemblies/energy_filter.toml) locates the spectrum detector at path distance 475 from the prism exit. This distance follows the bent path. A zero module-local axial length on a branch entry does not imply a zero-thickness detector.

Five strips are each 28.672 × 0.8. The width agrees with 2,048 pixels × 14 µm. A provisional 1 mm centre pitch leaves 0.2 between strips. The overlapping alignment window is a readout reference and adds no sensor solid.

The reconstruction places a 0.010 scintillator ahead of a 1.0 optical backing. Frame margin is 1.0, housing depth 6.0 and wall 0.50, leaving 4.49 behind the optical stack before the rear wall. A proposed 0.30 silicon photosensor and a 0.60 insulating substrate occupy part of that space and leave 3.59 free. Electron arrivals are counted at the upstream strip faces. The exact scintillator, optical transfer, coupling media and quantum efficiency remain unspecified. [US7642513B2](https://patents.google.com/patent/US7642513B2/en) describes a scintillator and optical transfer to an imager. [US9966219B2](https://patents.google.com/patent/US9966219B2/en) describes the dispersing magnet, drift tube and spectrum selection. Neither establishes these package dimensions.
