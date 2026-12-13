# Paired-electron alignment in Hard-Edge Lens FEM

The search in `tools/nanoprobe_total_field/edge_alignment.py` starts at the
supplied FEM winding currents. Every trial emits a new 0.30 eV apex fan,
traces the gun and the column, and checks that the electrons reach the
specimen. Only the winding basis, field geometry and physical controls are
reused. The search has no required probe diameter or RMS radius.

## Signed half-turn constraint for a centred linear field

For a 180 degree rotation R about z, define T B(r) = R B(R r).
Round coils and quadrupoles have sign +1. Hexapoles have sign −1.
After checking the magnetic bodies and opposite coil polarities, apply
(B + sign × T B)/2 separately to each winding. The sum still contains
the intended hexapole field. Electron pairs can separate asymmetrically
inside the corrector. Check their actual midpoints at the specimen.

For a new hard-edge export, `winding_half_turn = true` in the bore
configuration requests projection of each winding before it enters the
saved basis and total. The optional C2 unit field must use the same policy.
The unwindowed native tables stay available for diagnostics.

For an existing linear field, set `"winding_half_turn": true` in the
`edge_alignment.py` search settings. This composes projected responses
in memory after exact verification of the original winding sum. It also
projects the per-ampere derivatives, including those for windings that
are currently switched off. The active field identity includes the policy
and signs. Do not apply the resulting currents alone to the original basis.
Search settings `gun` and `column` default to 8 and 4.

Use new output directories for each command, with the project environment,
`src` on PYTHONPATH and the current directory at the repository root.

```text
python tools/nanoprobe_total_field/edge_alignment.py SEARCH START.json SETTINGS.json --iterations 2
python tools/nanoprobe_total_field/order_alignment.py CHECK START.json --check-target SEARCH/selected.json --gun 8 --column 4 --winding-half-turn
python tools/nanoprobe_total_field/relay_validation.py FAN SEARCH/selected.json --standard --winding-half-turn
python tools/nanoprobe_total_field/precision_beam.py BEAM SEARCH/selected.json --count 4096 --seed 12132205 --tip-spread 0 --separate-strata --winding-half-turn
```

Repeat the final command from the reference currents with the same seed and
matching field policy. Compare only fresh complete pairs with equal emission
weights and identical C2 and specimen masks. Use the current-weighted D95 at
the fixed specimen plane for the relative stopping rule. Report centred
midpoint RMS, centroid offset and direction mismatch separately.

## Diagnosing the angular structure of the midpoint

For each fully transmitted fixed-momentum fan, `energy_pairs.py` writes
`midpoint_modes` inside the corresponding energy group in `main.json`.
Take the complex midpoint x + i y in pm, subtract the mean over the
whole fan and use exp(−i m φ) to extract the even vector harmonics.
Rings and directions receive equal weight in this diagnostic. The 16
distinct azimuths per half-turn give one period of indices −16 to +14
in steps of two. Higher harmonics can alias into this range.
Normalizing the sum of squares uses all these indices. The power and
fraction for a harmonic are repeated on each of its ten radial rows.

The −2 and +4 components become −3 and +3 in the frame rotating with
the emission azimuth. To check how the two components vary with initial
transverse momentum, omit one ring at a time. Fit the other nine with
even powers of q/q_max starting at |m| and predict the omitted ring.
`loo_rms_pm` includes the other, unmodelled components. This measures
prediction error on a centred fan. It does not give the probe size
after tuning or identify an individual winding or aberration coefficient.

## Signed threefold response and held-out validation

Run this from the project root in the project Python environment. Always
choose a new output folder. This command uses only Hard-Edge Lens FEM.

```text
python tools/nanoprobe_total_field/threefold_response.py NEW_SCAN configs/operating_modes/hard_edge_fem/nanoprobe/threefold-P1.json --count 4096 --seed 12132302
```

The two example files `threefold-P1.json` and `threefold-S.json` are
non-default current sets in A. Both require per-winding signed half-turn
composition. The response driver enables this internally. For separate
checks with `precision_beam.py` or `energy_pairs.py`, specify
`--winding-half-turn` explicitly.

The scan launches a new 0.30 eV apex fan for the reference and for both
signs of each individual current step. It fits the signed A2 and D4
components in the specimen mechanical slope basis. The four entries of
`signed_pm_A` are the two A2 components followed by the two D4 components,
in pm/A at the 30 mrad reference slope. Each row also reports the
midpoint response on the five inner and five outer emission rings in
pm/A. These are vector response magnitudes. Their signs cannot be used
to decide current polarity. The singular values refer to the six
unit-normalized hexapole response columns only.

The bounded fit uses all controls to penalize the paired midpoint,
spot radius, changes in half separation, centroid and slope. The current
bounds are numerical search scales. Each proposed setting and any trim
is retraced. The held-out check rebuilds the two fields independently,
changes the radii from 3, 7, …, 39 to 2, 6, …, 38 in units of 10⁻⁶ mc
and doubles the direction count per ring from 16 to 32. There is no
physical current assigned to these calibration fans.

With `--count`, the driver also emits two finite-tip beams at one quarter
of the original deviations from 0.30 eV. It checks common launch states,
weights, C2 transmission, specimen masks and the fixed specimen plane
before comparing the current-weighted D95. An improvement below 10%
ends size optimization. An improved midpoint alone does not promote the
candidate to a new default. The calculation never writes installed controls.

## Reference and weighting

The first fan defines the current search's fixed reference. The solver
measures the radius containing 95% of the area-weighted fan about its
centroid. A smooth penalty on the excess radius uses a transition width of
5% of that radius. Both values are frozen while taking derivatives, making
trial steps and applying physical focus trims. `reference.json` records the
scale. The `outside` statistic is an area fraction beyond the initial radius.
The fan is a numerical pupil sample. Use a separately emitted, current-weighted
population to report probe sizes and currents.

For each opposite pair with endpoints p and q, the midpoint (p+q)/2
measures departure from inversion about the axis. Subtracting the beam
centroid isolates the spread of these midpoints. The mean squared
centroid-relative radius is the sum of the mean squared centred midpoint
and mean squared half-difference for equal-current partners. Measure
direction symmetry independently by rotating one unit direction through
180 degrees around the optical axis and comparing it to its partner.
The optimisation uses the smooth chord vector times 1000. Use the angle
between the vectors for a reported angular error.

## Energy and diffraction at a fixed winding setting

Use the following with currents calibrated on the signed half-turn basis.
Give each command a fresh output directory.

```text
python tools/nanoprobe_total_field/energy_pairs.py NEW_PAIRS CURRENTS.json --winding-half-turn
python tools/nanoprobe_total_field/precision_beam.py NEW_BEAM CURRENTS.json --winding-half-turn --count 4096 --seed 12132233 --tip-spread .25 --separate-strata --wave-bins 3 --wave-check
```

The apex scan compares opposite rays at fixed transverse momentum and
separately at fixed polar angle. It uses the same axial specimen plane.
The projected equivalent axial offset measures the component of the pair
half-difference change parallel to the reference half-slope. It never moves
the sample. Each energy compares complete pairs present in every energy band.

For the finite tip use `--tip-spread 0 --wave-bins 1` for the fixed emission
energy and `--tip-spread 1 --wave-bins 3` for the full emitter distribution.
The emission law is E = E0 + f (E_native - E0), with E0 = 0.30 eV by default.
Changing f can shift the weighted mean as well as the width. With
`--separate-strata`, angular sampling is tailored to each energy law.
Compare the current-weighted statistics across different f. Within the
same f and seed, check that emission, weights and transmitted IDs are
identical before comparing two settings ray by ray.

`--wave-bins` also reconstructs a statistical specimen probe from the newly
accepted rays. The code passes the local axial induction sampled by the
column integrator to the symmetric-gauge model. It fits a sixth-order
scalar phase per group, averages the translated intensities and adds the
groups by absolute current. `wave.npz` contains the total intensity and
angular power in microamperes per cell. Its x and y coordinates are relative
to the transmitted geometric centroid in `wave.json`. The inversion metric
is half the L1 distance between the normalized intensity and its rotation
by 180 degrees about the wave centroid. This is distinct from a pairwise
trajectory error. The main grid has 1024 samples per side at 4 pm.
`--wave-check` varies pitch at fixed extent and extent at fixed pitch. For
multiple energy groups it also varies the number of groups. These checks
operate on the same fresh specimen crossing. Inspect the per-mode sample
counts, weighted effective counts, phase diagnostics, boundary power and
warnings. The angular edge is inferred from the directions accepted by
the physical stops. Treat the reconstructed widths as model estimates.

## Optional solver controls

| JSON key | Role |
| --- | --- |
| `protect` | Terms whose vector norms may not exceed their initial fan values. Each step is checked again after retracing with all trims. |
| `normalize_terms` | Scale each requested coefficient vector by initial fan RMS radius divided by its initial vector norm. |
| `direction` | Weight of the pair direction chord in nm per mrad. |
| `mid`, `center` | Independent weights on centred pair midpoints and the absolute centroid. |
| `floor` | Soft lower fraction of the initial angle for each fan ray. |
| `min_alpha_ratio` | Optional minimum fraction of the initial fan's centred alpha95 for step selection. Use either this key or an explicit `min_alpha` in mrad. |
| `outer_mrad` | Select opposite pairs by their initial mean mechanical half-angle in mrad. Their membership and area weights stay fixed over all subsequent trials. |
| `outer_half`, `outer_mid` | Weights on the RMS half-separation and centred midpoint in that band. Both use the global centroid and the original area weights renormalized inside the band. |

All angular and coefficient constraints here govern the numerical search.
The FEM [illumination check](illumination_and_projection.md) uses only
explicitly requested experimental limits. A relative improvement alone
does not establish physical imaging resolution.

When an outer band is selected, `protect` may also include `pair_mid`
(the centred midpoint RMS of the entire pupil), `outer_mid` or
`outer_half`. These are lengths, reported separately from the fitted
aberration amplitudes in `pair_rms_nm`. The pair indices in `outer.json`
refer to the training grid only. Choose pairs afresh on the independent
reference grid and on each current-weighted reference beam. Match the
candidate to the reference by emission coordinates, momenta, absolute
weights and transmitted IDs before comparing those groups.

## Checking the outer pupil

Use `outer_validation.outer_pairs` with the reference apex fan's N by 4
array of specimen x, y, dx/dz and dy/dz. Omit the axial reference row.
Positions are in metres. Supply the same Boolean pair selection to
`outer_validation.outer_validation` for both settings. The azimuth
test fits on three quarters of the azimuths and scores the held-out
outer pairs, keeping opposite partners together. A second test fits on
the inner rings and scores the two outermost complete rings. The reported
increase in prediction error when a term is omitted measures its value
for predicting landings. Only new physical traces can measure the effect
of changing winding currents.

`half_difference_change` splits the observed change in the outer pairs'
mean squared half-separation into signed contributions in pm². For each
term the change in the fitted position is the mean of the two gradient
matrices times the coefficient change, plus the change in the gradient
matrix times the mean coefficient. This separates the effect of changing
measured slopes from the coefficient change within this fit. The signed
sum includes rotation, offsets and unexplained residuals. Check it against
the measured difference. The split is basis dependent. A single fitted
term can partially cancel another.

## Measuring midpoint variations with azimuth

Keep the centroid of the complete fan as the origin and calculate the
midpoint of each pair. In a given emission ring, subtract the weighted
mean of the midpoints. The RMS squared of the original midpoints equals
the sum of the within-ring variance and the weighted mean squared length
of the ring means. This identity also holds for a fixed outer selection
if its group means and weights are recomputed within the selection.

With `outer_mrad` present, the residual and `protect` controls also accept
`azimuth` (variation within rings), `ring_mean` (ring mean displacement),
`outer_azimuth` and `outer_ring_mean`. The latter two use the same fixed
outer pair selection as `outer_half`. These numerical controls compare
to the initial fan of the same search. They do not change microscope
defaults. Use `mid` for the total centred midpoint penalty.

Use `paired_midpoints.py` on the separately emitted 32-azimuth grid.

- `ring_spectrum` takes one midpoint per pair and the first partner's
  launch azimuth in radians. The two components form x + i y. Signed
  harmonics describe measured periodic variation in the emission angle.
  They do not uniquely specify optical aberrations.
- `midpoint_prediction` refits both raw landing coordinates with paired
  azimuths or the two largest launch rings held out, then scores the
  midpoint of each held-out pair. Compare individual and joint omission
  of A2 and D4. The fit constant absorbs the global offset.
- `angular_components` uses the actual specimen slopes and the full fit
  to split the observed within-ring mean square into signed projections.
  Keep the A2–D4 cross term when checking their joint squared norm.
  A negative cross term indicates cancellation in this basis.

Use transverse momenta from a single energy and apex for the controlled
ring calculation. In a current-weighted finite-tip beam, grouping by
reference semi-angle mixes energies, source positions and directions.
Report that spread separately and compare the actual centred midpoints,
tail, convergence and transmission at the specimen.

## Independent checks

1. Run `edge_alignment.py OUTPUT CURRENTS SETTINGS` in a new directory.
   Use the selected currents as the physical input for fresh verification.
2. Run `pair_alignment.py DIR --currents CURRENTS --fan-grid 8 4` separately
   at each setting. Inspect the held-out rings as well as term norms.
3. Run `precision_beam.py DIR CURRENTS --gun 8 --column 4 --count N --seed S`
   for each setting, with the same requested energy law and seed. Omit the
   spread switches for the original tip energy distribution. For the
   monoenergetic diagnostic use `--tip-spread 0 --separate-strata`.
4. Check launch identity, absolute current, C2 and specimen masks and
   one-sided losses. Report any changes before comparing matched rays.
   Inspect the fresh ray diagram and all current-weighted specimen landings.
   Compare position, direction, diameter, RMS radius and convergence
   independently. A change of centroid can obscure the change of shape.

## Resolving the HP2–HP1 interval

Run `relay_validation.py OUTPUT CURRENTS --standard` and then
`relay_validation.py FINER_OUTPUT CURRENTS` in two unused directories.
Each run generates 20 rings at the tip apex, with 32 directions per ring
and an axial reference. Use a newly launched `pair_alignment.py` fan on
the 8/4 grid at the same settings to check the standard block trace on
all common planes. Match the emitted phase coordinates, field identifier,
aperture masks and physical plane positions before comparing results.

The relay selector adds existing integration nodes around the field
windows and magnetic gaps. Read the actual z values in the output. The
gap-centre sample label does not specify a field boundary. The block
recorder keeps the gun kinetic energy and the original entrance potential
as references, transports the current ensemble in consecutive axial
blocks and rejects clipped apex rays. Use the ordinary full beam path
for finite-tip populations and transmission statistics.

For paired diagnostic functions, remove the last, axial ray. Supply
states in metres and slopes, and one nonnegative weight per pair.
`section_metrics` compares inversion about the axis with inversion
about the current centroid. `relay_similarity` fits one complex scale
and rotation to half-differences at HP2 and HP1. This fit does not test
whether midpoints return to the axis.

Use the baseline's raw mean semi-angle to select both members of
each outer pair, and hold membership fixed for each comparison.
`half_components` reports equal-pair-weight RMS lengths and signed
projections, including the interaction of C3 with C5 and their combined
vector with C1. `half_validation` refits all remaining terms after
omission. It scores held-out half-differences on outer azimuths and on
the two largest full emission rings. Neither score is a current-weighted
finite-source probe size. Test sensitivity to the fitted radial extent
before interpreting a change as a physical aberration correction.

## Stopping a local A5 adjustment

The A5 pass uses a freshly traced, monoenergetic finite tip at the
physical specimen. Keep other energy laws as separate diagnostics.
The optional `core_weight` in `edge_alignment.py` penalises current
outside the initial training median using a smooth transition. The
reported D50 is the actual diameter containing half of the current.
Keep the training score and the independently measured D95 separate.

Use `paired_convergence.compare_fresh` on the two freshly emitted
populations of the current comparison. Supply the same launch seed,
physical source, integration settings and observation planes for both
settings. Check that each run used its own prescribed currents and field.
The helper checks the matching launch arrays, C2 and sample masks and
recomputes current-weighted diameters from all transmitted rays.

For the 10% rule, continue only if a feasible candidate has a D95 at or
below 0.9 times the baseline D95 before display rounding. A smaller gain
ends this local adjustment. Report any change to D50, convergence angle,
midpoints and current separately. This test does not certify numerical
mesh convergence or the absence of aberrations.

## Tracing the origin of an inversion error

Use a new output directory and the physical winding currents for each
investigation. Run `relay_validation.py` with and without `--standard`
for the full apex pupil. To isolate which magnetic field components
change the pair midpoints, run the following on the same physical inputs.

```text
python tools/nanoprobe_total_field/inversion_study.py OUTPUT CURRENTS.json all pi rotated hp2 hp1 main hex no_tl22 no_adl no_m2 no_hp1_m2 no_qpol_m2
```

Each case emits six complete rings of 32 directions and an axial ray.
Half-turn rotation acts on both position and vector components of the
Cartesian field. The half-sum of a field and its rotated copy is
equivariant. The half-difference breaks that symmetry.

- `all` traces the full reference. `pi` retains the half-sum only.
  `rotated` applies the rotation to the complete column field. Its
  endpoints should be the negatives of the opposite reference partners.
- `hp2`, `hp1`, `main` and `hex` retain the half-difference only from
  the named sources, both main hexapoles or all hexapoles, respectively.
  `no_tl22` and `no_adl` omit that component of one winding group.
- The `m2` cases remove the second angular harmonic of the cylindrical
  magnetic components from all or selected windings. That harmonic
  preserves half-turn symmetry by itself. It can change the midpoint
  response in combination with hexapole fields.

These field projections only exist in memory during tracing. The report
stores the original field identifier and a separate projected array hash.
Compare matching launches, transmitted IDs, axial reference, direction,
centred midpoint RMS and half-difference RMS. Always check the beam
width. A vanishing midpoint alone can accompany a large loss of focus.
