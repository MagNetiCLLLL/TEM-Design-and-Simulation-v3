# Regulated cold field emitter and vacuum EELS measurement

This archive used the original Normal B currents at commit `fac7591`. The record replay command below still applies. To regenerate those historical trajectories use that revision. New Murphy–Good launches use the [matched relay](../matched/README.md).

## Physical inputs

The source follows [Murphy and Good](https://journals.aps.org/pr/abstract/10.1103/PhysRev.102.1464) with a planar Schottky–Nordheim barrier evaluated locally on the installed spherical cap. The calculation uses the local current density formulation discussed by [Forbes](https://pmc.ncbi.nlm.nih.gov/articles/PMC6936271/). The total-energy law follows [Young](https://journals.aps.org/pr/abstract/10.1103/PhysRev.113.110). [W(310) gun measurements](https://pubs.aip.org/aip/rsi/article-abstract/84/1/013305/354602/W-310-cold-field-emission-characteristics) provide context for microampere-scale operation. The 15 µA target comes from the installed simulation. A uniform 4.32 eV work function at 300 K over the 100 nm radius, 80° cap is a model assumption. Neither a particular clean crystal nor its surface state has been measured here.

At each of 32,768 annuli, take the outward normal component of the accelerating field 0.1 nm outside the conductor, with magnitude F in V/nm. Use exact spherical ring areas. With φ in eV, f = 1.439965 F/φ², h = (1 + √(1−f))/2, l = 1 − h, m = 1 − l/h and complete elliptic integrals in parameter convention, the supply is

```text
t = √h E(m)
v = t − 2l √h K(m)
d = 2F / (3 b √φ t)                       b = 6.830890
p = kT / d
J = 1.541434e12 F² exp(−b φ^(3/2) v/F) / (φ t²) × πp / sin(πp)    A/m²
I = Σ J_i 2πR² (cos θ_i − cos θ_(i+1))
```

The finite-temperature approximation requires p < 1. Sampling uses the local d for the signed total energy relative to the Fermi level and for the transverse energy. The energy density is proportional to exp(ε/d)/(1 + exp(ε/kT)). Invert its beta CDF on a separate Sobol coordinate. A scrambled proposal with an unmodified full-law component improves the sampling of rays accepted by the gun. Normalize likelihood weights once to the integrated cap current at emission. Never renormalize after a stop. Azimuthal pairs share ε. Counts are integer intersections of simulated trajectories with the active strip. Absolute current uses their individual weights. The weighted histogram is relevant to the physical beam and can differ from the count histogram. A count is not a specified acquisition time or a measured laboratory electron.

## Regulator and numerical limits

The gun uses an axisymmetric linear triangular potential solve in r²,z on the original cut mesh. Factor the existing Poisson block once, obtain the response to a unit extractor change and solve the scalar emission-current equation at each iteration. Estimate the steady charge up to the exit anode with 4,096 full-law rays, including paths that end on conductors. Deposit −Iᵢ Δt with P1 shapes at the accepted segment midpoints and solve Poisson again. Check total signed charge against summed dwell times. This implements the mean-field feedback mechanism of [space charge near a sharp tip](https://people.sutd.edu.sg/ricky_ang/wp-content/uploads/2019/05/PoP2015a.pdf#page=3) with this instrument's geometry.

The original 4 kV uncharged solution gives 8.611 V/nm at the apex and an ideal bare supply of 61.86 mA under the assumed surface law. That extrapolation excludes screening and has no interpretation as collected current. To retain the specified emission, the regulated source alone takes the extractor to 1990.1001 V. Gun lens, acceleration, anode, Normal B magnetic excitations, 100 µm C2 aperture and mechanical dimensions stay fixed. The optional response is stored separately from the installed gun. The other source options still use the original field.

The third iteration changes the space-charge potential by at most 0.575 µV. Repeating the charge calculation with an independent net gives 14.99999945 µA and a maximum potential difference of 16.48 µV. Peak depression is 56.06 mV. At the same extraction setting, omitting charge gives 15.0665 µA. These figures quantify iteration and sampling precision for this discretization. Holding the solved potential fixed and moving the sampling point to 0.05, 0.10 and 0.20 nm gives 15.697, 15.000 and 13.811 µA. Piecewise field gradients on the fixed mesh cause visible structure in the local profile. Surface-field convergence has not been established.

The electrostatic convention at the 2 nm classical handoff is K[eV] = V[V] + ε[eV], referenced to the Fermi energy. The work function and image barrier enter the supply. The model does not separately resolve the outer tunnelling turning point, absolute contact potential, particle collisions, Boersch broadening or time-dependent surface changes. Deposited charge covers the classical handoff to z = 36.5 mm. Acceleration beyond this point follows the original uniform model. The zero is specific to the detector and the installed energy convention.

![Field, current and charge convergence](emission.png)

## Channel calibration and acquisition

The pre-existing kinetic energy reference is kept in every file. Raw loss coordinates use reference energy minus measured kinetic energy from the field-calibrated detector position. First acquire an independent 100,000-launch vacuum exposure with the previous strip centre at −0.15 eV. Fit a logistic edge times an exponential to its signed detector readout in a fixed 0.40–0.83 eV hardware band. Use the fitted maximum only as the zero reference. Report the separate validation mode and native maximum relative to it. Peak widths are measured directly at half height in native detector channels with linear crossing interpolation. The outer span covers the first and last channels at or above half maximum. A structured peak can have multiple half-height intervals. No smoothing or deconvolution enters these widths.

In the fixed linear FEM solution rescale all 31 winding currents by the ratio of magnetic rigidities at the requested and original strip centres. Recheck the orbit, the dispersion, the magnetic schedule and a 257-pencil position calibration for all 2,048 pixels of each exposure. The high-gain setting keeps the 22 µm guard and the 0.5 mm path step. Electronic response uses two integrated Gaussian components with an overall 2.5193 pixel FWHM plus independent 0.437 electron RMS signed read noise. Integer hits are never selected with their incident energy labels. Detector blur is applied once and there is no second Poisson draw.

The three exposures replay the same projector output with strip centres at the independently measured zero plus 0, 1.6 and 3.2 eV. For each launch ID select its measured hit closest to the centre of its strip, using only observed pixel coordinates. Use the native channel grid of the nearer window, changing grids at the two midpoints. Assign whole events to the nearest calibrated pixel and log the maximum remapping distance. For this reconstructed survey, integrate each selected impact's PSF on its physical strip first, then transfer the channel response to the common axis. Retain one signed read-noise sample per output pixel from the corresponding exposure. Verify both integer counts and absolute current against the exact union of IDs across frames. Each original exposure, including its unaltered readout, is archived separately. A scan increases coverage over multiple exposures without changing a single exposure's transmission. The GUI ray diagram and main count always describe the central exposure. The tail panel uses the verified multi-exposure spectrum.

Two mono controls retain every original position, direction and weight at the empty object plane, replace only the kinetic energy there by the projector reference and reintegrate through the projector and EELS. One puts the mono line at the detector centre and one retains exactly the production winding currents. The wide and old-centre controls retain the full energy distribution and identical projector histories.

## Reproduction

Use the project Python environment from the repository root. The source response and field meshes are versioned in `configs/physics/fem_inputs`. The controller output includes potentials and cut gradients only. Reference data never seed a new trajectory calculation.

```powershell
$env:PYTHONPATH = 'src;.'
$py = '.venv/Scripts/python.exe'
& $py -Bu -m tools.nanoprobe_total_field.mg_controller tmp/check-mg-source
& $py -Bu -m tools.nanoprobe_total_field.eels_mg all tmp/check-mg --emitted 1310720 --source-seed 62671
& $py -Bu -m tools.nanoprobe_total_field.eels_mg_audit tmp/check-mg tmp/check-mg-report
& $py -Bu docs/eels/mg/plots.py tmp/check-mg-report
& $py -Bu docs/eels/mg/figures.py --runs tmp/check-mg --dest tmp/check-mg-report
```

The first command independently rebuilds the regulated gun response for comparison. Acquisition verifies and uses the pinned response. Choose unused output directories for new runs. A faster independent replay from the committed detector coordinates uses the following commands.

```powershell
& $py -Bu -m tools.nanoprobe_total_field.eels_mg_audit docs/eels/mg/runs tmp/replay-mg
& $py -Bu docs/eels/mg/figures.py --runs docs/eels/mg/runs --dest tmp/replay-mg
```

The archive de-duplicates identical compressed NPZ members. Each exposure retains an independent SHA-256 digest. Replaying checks source identity, mesh receipts, handoffs, pixel assignment, currents, PSF and noise, then repeats the seams from the full per-particle histories. GUI display can read the smaller derived channel file after checking its receipt.
