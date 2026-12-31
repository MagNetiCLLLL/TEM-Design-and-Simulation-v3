# Nanoprobe Normal B at the specimen entrance

The primary [table](aberrations-mg.csv) and [record](aberrations-mg.json) use the regulated Cold FEG and matched B relay. The [comparison table](aberrations-standard.csv) and [record](aberrations-standard.json) use the standard angular quadrature and its own B relay. Both use Hard-Edge Lens FEM and the 100 µm C2 aperture. No projection or detector data enter these fits.

## What the fit measures

- `population` uses the incident current weights at physical z = 1599.1999975 mm. The regulated launch contributed 80,582 of 100,000 rays, equivalent to 13,133 equally weighted rays. The fresh default GUI comparison used 76,584 of 100,000, equivalent to 12,345. The source and the excitation change together between these cases.
- `axial_tip` launches a monoenergetic pencil on axis at the source matching surface, at the incident population's mean kinetic energy after acceleration. The pencil includes transport through the gun.
- `axial_exit` starts a 300 keV monoenergetic pencil at the gun exit. Its directions extrapolate to the measured effective source on axis. Its coefficients characterize the column for that object position and aperture. Both diagnostic pencils use 24 Gaussian nodes in squared input radius and 64 azimuths. Each contributed 1,536 rays at the specimen. Quadrature weights are diagnostic area weights. These rays contribute zero counts to any exposure.

In the laboratory X,Y frame, fit the gradient of the scalar wave aberration
`W = sum C_nm a^(n+1) cos(m(phi-theta_nm))/(n+1)` to the measured positions.
Here `a, phi` are the magnitude and azimuth of the canonical transverse momentum divided by kinetic momentum. The symmetric gauge uses the on-axis field at the specimen. Azimuth increases from +X toward +Y, modulo 360°/m. The axial coefficients carry a sign. A positive C10 means the paraxial focus is upstream of the fixed plane. C10 and the minimum RMS waist can differ because of other orders.

The 34 allowed terms include every harmonic from order 1 to 9. C910 denotes n = 9, m = 10. The JSON contains cosine and sine amplitudes in nm. The CSV rescales units by order. The radial column gives the individual signed axial or maximum anisotropic radial displacement at a direction cosine of 0.030. Terms can cancel strongly. The measured angular support appears separately in the JSON.

## How to interpret the terms

The physical-source fit estimates an effective phase in the presence of source correlations. It includes translation and linear energy dependence through third order. For each coefficient, compare the eight-group delete-one jackknife and the change after extending the polynomial to order 11. The sensitivity flag compares the radial amplitude to both changes. This test does not establish a confidence interval or mesh convergence.

The following values in pm are the additional RMS displacement explained by each order after fitting translation, chromatic terms and lower geometric orders. These increments are orthogonal for each input distribution. They depend on its sampling weights and on the order in which terms enter.

| Order | Regulated source | Axial tip | Axial exit | GUI default |
|---|---:|---:|---:|---:|
| 1 | 11.19 | 18.27 | 194.23 | 24.19 |
| 2 | 37.36 | 36.33 | 34.44 | 40.42 |
| 3 | 21.15 | 21.13 | 66.79 | 33.64 |
| 4 | 31.43 | 30.60 | 30.16 | 12.72 |
| 5 | 48.71 | 48.73 | 40.03 | 41.44 |
| 6 | 0.905 | 1.217 | 0.585 | 0.714 |
| 7 | 11.28 | 7.30 | 0.075 | 1.826 |
| 8 | 0.498 | 0.478 | 0.013 | 0.141 |
| 9 | 15.53 | 0.181 | 0.000071 | 1.417 |
| Unexplained RMS | 73.93 | 85.60 | 1.425 | 19.09 |

The default GUI beam gives a fifth-order increment of 41.44 pm. The axial-tip and fixed-exit controls yield 39.74 and 39.09 pm respectively. For the fixed-exit control at the default drives, C30 is −6.745 µm, C50 is +9.718 mm and C56 is 3.826 mm at 5.58°. The full-beam C50 changes substantially with model order. Use the separate control measurements when diagnosing the post-gun column.

The fifth-order contribution persists under both regulated controls. In particular, the fixed-exit C50 and C56 are +10.036 mm and 3.915 mm at 6.55°, respectively. The fitted ninth-order contribution changes substantially with the input population. The regulated population fit cannot isolate a column C90. The residual includes any non-gradient displacement, source dependence, omitted orders and numerical errors.

The regulated effective chromatic shift `-E dC10/dE` is +15.854 mm, with 0.159 mm jackknife sensitivity. The fixed-exit paraxial derivative `E dz*/dE` is +2.771 mm using energy steps of 0.25 and 0.125 eV and shrinking transverse radii. The corresponding standard values are +5.743 mm and +2.769 mm. These two definitions use different illumination constraints. A positive shift moves the focus downstream with increasing energy.

## Reproduction

Run the following from the project root in the project environment, with fresh destination paths. Existing verified illumination directories can be passed directly to the second command in each pair. The tool checks the installed mesh and excitation identities before running the pencils.

```text
python -m tools.nanoprobe_total_field.illumination tmp/order-mg --mode nano_probe --split-return --mg-feg --count 100000 --seed 82671
python -m tools.nanoprobe_total_field.object_aberrations tmp/order-mg/nano_probe tmp/order-mg/aberrations.json

python -m tools.nanoprobe_total_field.illumination tmp/order-standard --mode nano_probe --split-return --count 100000 --seed 1249
python -m tools.nanoprobe_total_field.object_aberrations tmp/order-standard/nano_probe tmp/order-standard/aberrations.json
```

Run `python -m unittest tests.fem.test_object_aberrations` for analytic phase-gradient, chromatic and magnetic-gauge checks.
