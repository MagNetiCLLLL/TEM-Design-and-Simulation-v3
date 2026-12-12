# Corrector fits under offset, tilt and clocking errors

**Prioritise two checks before changing the optics.** Check centring of the probe steering inserts against both the liner and the hexapole tips. On the image side, check the relative angular registration of the DPH2 saddle and the HP2 stems. The saved geometry has positive nominal margins at all interfaces evaluated here. A combined perturbation consumes the margin in both families.

The [read-only calculation](../../src/temsim/cad/corrector_fits.py) evaluates mechanical interfaces in each shipped column variant. Optical controls do not add separate physical parts. HP denotes a primary hexapole and DPH denotes its steering insert. Each host has six pins. One row describes the limiting interface across the equivalent pins or opposed saddles. Counts refer to configurations, so the same design can occur repeatedly.

| Column | Interface checks | Positive in both scenarios | Review |
| --- | ---: | ---: | ---: |
| C2 and C3 without correctors | 0 | 0 | 0 |
| C3_ProbeCorrector | 8 | 4 | 4 |
| C3_ImageCorrector | 14 | 13 | 1 |
| C3_BCOR | 17 | 16 | 1 |
| C3_ProbeCorrector_ImageCorrector | 22 | 17 | 5 |
| C3_ProbeCorrector_BCOR | 25 | 20 | 5 |
| **Total** | **86** | **70** | **16** |

## Model and assumptions

Two deterministic scenarios bracket sensitivity near a small nominal radial gap. A 1 mrad tilt produces roughly 1 µm of lateral motion per millimetre from the pivot. These rounded perturbations are illustrative. No drawing tolerances, probability distributions or production yield are known.

| Scenario | Relative offset at midpoint | Error per opposing face | Relative tilt | Relative saddle clocking |
| --- | ---: | ---: | ---: | ---: |
| Small | 15 µm | 5 µm | 1 mrad | 0.05° |
| Combined | 30 µm | 10 µm | 2 mrad | 0.50° |

Each row combines adverse directions across one interface. Two face errors reduce the available space. The offset and face errors act along the reported clearance direction, including axial faces. The clocking term applies exclusively to the image saddle side bands. Different interfaces may have different limiting directions. The rows do not assume a single physical pose that realises all worst cases simultaneously.

For nominal separation $g$, offset $o$, error per face $e$, inclination $t$ in radians, lever arm $h$ and transverse reach $R$, the screen uses

$$
m = g - o - 2e - h\tan(t) - R\left(\sec(t)-1\right).
$$

The tilt bound covers the lateral motion of a finite cylinder about its midpoint and the projected thickness at a stationary opening. It is conservative for a finite moving member. The lever normally equals half the engagement length. For end faces the lever spans the transverse reach and $R$ is half the axial depth, which bounds the axial excursion. For the clocking check, the rotated band separation replaces $g$ before applying the bound.

The reported margin is the lower of the two scenario results. A nonpositive scenario margin with a positive nominal fit flags a loss of guaranteed clearance. Only a negative nominal separation is marked as a geometric error. A missing recipe or an edited CAD base requires independent review. The calculation assumes native unposed geometry at the saved basis angle, excluding transient rotations and operating adjustments.

Each inverse limit varies only one term while fixing the other terms at that scenario. Zero remaining margin is the contact boundary. A null inverse limit means no strictly positive clearance can be achieved by reducing only that error to zero. For example, if $D=g-o-2e$ is positive, the tilt boundary is

$$
t_{\rm lim}=2\arctan\left(\frac{D}{h+\sqrt{h^2+D(D+2R)}}\right).
$$

## Probe HP1 and HP2

All three probe-equipped variants contain both DPH insertions. The [laminate definition](../../src/temsim/deflector_support_geometry.py) adds the 40 µm inner carrier, the 40 µm outer cover and both 40 µm end covers. The resulting insert extends 14.58 mm, with inner and outer radii of 3.06 and 3.94 mm. The liner reaches a radius of 3.00 mm and the pole-tip bore radius is 4.00 mm. The calculation checks the largest liner OD in a sphere enclosing the insert, including local profile transitions.

| Probe interface | Nominal | Small | Combined |
| --- | ---: | ---: | ---: |
| Carrier to liner | 60 µm | 27.71 µm | −4.59 µm |
| Outer cover to tip bore | 60 µm | 27.71 µm | −4.59 µm |

For the limiting outer fit, holding the other combined terms fixed, contact occurs at approximately **25.41 µm offset**, **1.371 mrad tilt** or **7.71 µm error per face**. These three limits cannot be combined as a drawing specification. For example, reducing just the offset from 30 to 15 µm recovers about 10.41 µm of screened clearance. A change in the liner radius alone would leave the outer fit unchanged.

The optional sensitivity trial recomputes the two radial layers at 35 µm each while preserving the winding envelope and the end covers. The derived bond grows from 80 to 90 µm. Only **0.41 µm** remains in the limiting combined case. That leaves little allowance for effects outside this model. The trial remains separate from the installed material stack and gives no basis for specifying thinner insulation.

The probe former calculations use the full radial winding depth including both flanges. The reported bedding thickness is the residual adhesive layer between pin and former. It is occupied by bonding material. Adhesive cure, dimensional drift, dielectric properties and bond strength require separate evidence.

## Image HP1, HP2 and B-COR HP3

Image steering windings run around the pole shoes. A comparison to the central beam bore would misrepresent their fit. The calculation retrieves the six saved pin angles from the transformed CAD solids, the rectangular stem width and the four saddle winding windows. It also checks the inner saddle against the shoe, the outer saddle against the primary winding and both end bands against the stem ends.

For each axial side band, $r$ is the inner layer radius, $w$ the stem width and $a$ the smallest angle between the band and the pin centreline. The nominal tangential separation is $r\sin(a)-w/2$ where the band projects onto the rectangular stem. An adverse relative clocking angle $c$ reduces the angle to $\max(0,a-c)$. The screen takes the minimum over applicable saddle bands and pins. It uses the whole 33 mm winding height for tilt, even though the stem occupies a shorter central interval.

| Image interface | Nominal mm | Small mm | Combined mm | Clocking contact boundary with other combined terms fixed |
| --- | ---: | ---: | ---: | ---: |
| DPH1 band to HP1 stem | 2.6377 | 2.5743 | 2.3352 | 5.759° |
| DPH2 band to HP2 stem | 0.2723 | 0.2084 | −0.0346 | 0.423° |

The four image-equipped variants share the limiting HP2 basis angle of approximately −84.664°. Across the two image inserts the shoe, main winding and end-band nominal margins are 4.80, 1.08 and 7.66 mm respectively. The HP2 review concerns azimuthal registration. Rotating an optical correction basis could change field behaviour and requires independent optical validation. The mechanical study leaves all field angles untouched.

Both B-COR variants include HP3. Its native geometry has a bulk coil without a DPH3 insert. The analysis reads the rectangular coil window and sleeve seat directly from CAD. It checks tangential and axial space around the stem and radial distance to the root sleeve. All three remain positive in both scenarios.

## Evidence and limits

- [US20090079531A1](https://patents.google.com/patent/US20090079531A1/en) describes concentric windings on a flexible printed circuit rolled into a cylinder. The project supplies the laminate dimensions.
- [JP2004241190A](https://patents.google.com/patent/JP2004241190A/en), variation H09, describes an optional winding member around a magnetic core. No bedding thickness is taken from it.
- [EP1941531A2](https://patents.google.com/patent/EP1941531A2/en) describes a corrector with at least three coaxial hexapole fields and interposed round lenses. The field topology does not determine the installed mechanical clocking or support dimensions.

The [tests](../../tests/cad/test_corrector_fits.py) cover all variants, inverse limits, an internal liner step, altered clocking, incomplete hardware and input immutability. Thermal expansion, lead routing, nonuniformity, vibration, preload, assembly order, adhesive performance, electrical breakdown, non-axisymmetric housing details and the full three-dimensional tolerance stack remain outside the model.
