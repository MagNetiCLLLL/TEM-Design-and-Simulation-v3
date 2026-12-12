# Diffraction from a Hard-Edge FEM specimen trace

[The CPU calculation](../../src/temsim/fem/diffraction.py) starts at the physical upper specimen surface. Reuse the transmitted rays to evaluate probes without propagating a coherent field from the gun. Keep the working point, field identity, source sampling and specimen plane with the results. Positions and directions alone cannot identify the mutual coherence of the source. This calculation tests **one explicit model** for that missing information.

## Inputs and current

`calculate_probe(end, current_uA, energy_eV, ...)` takes one row `[x_m, y_m, dx/dz, dy/dz]` per arrival, absolute positive currents in µA and kinetic energy in eV. Supply unique `ray_ids` for the validation split. The position origin is the current centroid of **all** the rays at that plane. No mode is separately recentered in real space and there is no automatic refocus.

Use `mode_ids` for independently illuminated source or energy groups with adequate angular coverage. Alternatively `energy_bins` forms approximately equal-current bands without splitting ties. Each group uses a single current-weighted mean energy and a relativistic wavelength. With one group the residual offsets absorb unresolved chromatic spread. Compare several groupings to quantify that approximation.

## From a landing to a wave

For a mechanical slope vector $\mathbf t$ the transverse spatial frequency in cycles/nm is

$$
\mathbf q=\frac{\mathbf t}{\lambda_{\rm nm}\sqrt{1+|\mathbf t|^2}}
          -10^{-9}\frac{e}{h}\mathbf A_\perp .
$$

Here $e$ is positive, $\mathbf A$ is in T m, and the electron has charge $-e$. Supply the additive second term as `canonical_shift_inv_nm` in a consistent gauge. For a locally uniform axial field `axial_field_T` uses $\mathbf A=B_z(-y,x)/2$ about the instrument axis with positions in metres. Omitting both selects a field-free approximation and issues a warning. In a magnetic field the Fourier spectrum is gauge-dependent. Use a common gauge and propagate through the remaining objective field to predict a field-free detector pattern.

1. Deposit the accepted angular current by bilinear interpolation. Smooth it with a Gaussian and divide by the smoothed circular mask to compensate for missing neighbours at the edge. The default bandwidth is half the support radius times $N_{\rm eff}^{-1/6}$ with a lower bound of 0.8 grid cells. $N_{\rm eff}=1/\sum_i w_i^2$ uses each group's fractional weights. Take the square root of the density after matching the group's transmitted current.
2. Fit one real polynomial $S$ in cycles. With $\mathbf u=(\mathbf q-\mathbf q_0)/R$, use $S=R\sum_{ij}c_{ij}u_x^i u_y^j$ with $c_{ij}$ in nm and no piston. Minimise $\sum_i w_i|\mathbf x_i-\nabla_{\mathbf q}S(\mathbf q_i)|^2$. This integrates the two components of the measured intercept field subject to a single scalar phase.
3. Form $P=\sqrt{I_q}\exp(-2\pi i S)$ and $\psi=\mathrm{IFFT}(P)$ with a unitary, centered transform. The positive inverse Fourier exponent gives the stationary point $\mathbf x=\nabla_{\mathbf q}S$. This convention uses signed transverse momentum. An incident pupil coordinate pointing opposite to the momentum has the opposite derivative sign. The negative pupil phase follows the convention used by `abtem.transfer.Aberrations` in abTEM 1.0.10.
4. By default, average translated copies of $|\psi|^2$ using the weighted residuals $\mathbf x_i-\nabla_{\mathbf q} S(\mathbf q_i)$ in that group. This counts the fitted aberrations once. The residual translation is independent of angle by assumption. No extra Gaussian source size or chromatic envelope is applied. `include_residuals=False` isolates the fitted coherent component.
5. Sum the channel intensities and their angular powers incoherently. All arrays use `[y,x]` indexing. `intensity` and `far_field` sum to the same accepted µA, with `x_nm` and `q_inv_nm` as axes. `representative_amplitude` and `representative_pupil` refer to the strongest channel before residual averaging. Only the intensity mixture represents the overall prediction.

## Interpretation and convergence

- **Probe width.** FWHM is the median of 48 first half-height chords through the brightest peak, with a subpixel peak estimate and cubic interpolation. Check the minimum and maximum widths and the half-height lobe warning. D50, D80 and D95 are diameters about the intensity centroid enclosing those fractions of total current. Boundary pixels are integrated on an 8 × 8 subgrid. A narrow peak can coexist with a broad halo.
- **Convergence.** Each occupied Fourier bin gives a direction $(\lambda q_x,\lambda q_y,\sqrt{1-\lambda^2|\mathbf q|^2})$ at its own group's energy. Alpha50, alpha95 and alpha99 are power percentiles of the angle to the normalised mean direction. `pupil_edge_mrad` is an independently supplied circular support about the optical axis. It must contain all accepted rays. Without it each channel uses the largest sampled angular radius about its weighted centre. This empirical support is provisional. The measured angular percentile cannot calibrate an aperture.
- **Model checks.** Compare the fitted gradient against an unconstrained vector polynomial on the same 20% held-out IDs. A marked advantage for the vector fit suggests non-integrable displacements. Investigate the gauge, source grouping, clipping and phase order. The split checks prediction on the same sample. Repeat with independent angular scrambles and field refinements. Circular smoothing may fill narrow obstructions. Use `coherent_probe` with an explicit complex pupil to test known annular or patterned supports.
- **Numerical checks.** Double pixels at fixed pitch to test field size, then halve pitch at fixed physical width. Compare phase orders 4 and 6, smoothing scales 0.5 and 1, and one versus several energy groups. Report FWHM, encircled diameters and angular quantiles together. The `reliable` flag only records absence of local warnings. It cannot establish calibration or Si [110] contrast. The [tests](../../tests/fem/test_diffraction.py) cover phase sign, current, translation, energy grouping and gauge conversion.

At 300 kV a uniform flat-phase disk with a 30 mrad edge has an analytical FWHM of 0.03377 nm and D95 of 0.25702 nm. The [circular pupil reference](../../tools/nanoprobe_total_field/probe_diffraction_reference.py) uses the Bessel encircled-energy integral. The geometric 0.136 nm D95 criterion therefore belongs to the particle screening step. Evaluating the silicon doublet requires a specimen calculation and a detector-dependent contrast measure.
