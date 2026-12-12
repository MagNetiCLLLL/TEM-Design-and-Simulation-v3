# Independent abTEM diffraction and Si [110] checks

The [CPU check](../../tools/nanoprobe_total_field/abtem_probe_check.py) tests the complex Fourier transform in both directions. The optional Si calculation shows how a reconstructed probe interacts with an explicit atomic model. These checks do not independently determine the phase of an electron from its landing coordinates.

![Full probe intensity, angular spectrum and two Si 110 line profiles](Si-110-probe.png)

The angular image uses the current-weighted mean wavelength to label transverse spatial frequencies. The dashed circle shows 95% angular containment computed from the individual energy channels. In the line profiles, dots show the 17 calculated positions and straight segments connect the samples.

## Reproduction

Run from the repository root in PowerShell. The first invocation needs only the installed simulation dependencies. The second reads a snapshot written by [hybrid_probe.py](../../tools/nanoprobe_total_field/hybrid_probe.py). Replace the path if testing another design. Each output must be new.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:TEMSIM_CPU_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$tool = 'tools/nanoprobe_total_field/abtem_probe_check.py'
$dir = Join-Path 'tmp' ('abtem-' + [guid]::NewGuid().ToString('N'))
& $py $tool "$dir/reference.json"
$probe = 'configs/operating_modes/hard_edge_fem/nanoprobe/probe.npz'
& $py $tool "$dir/scan.json" --probe $probe --si110
& $py tools/nanoprobe_total_field/abtem_probe_figure.py $probe "$dir/scan.json" "$dir/Si-110-probe.png"
```

For an imported mode alone, omit `--si110`. The script uses abTEM on CPU with the NumPy FFT backend. Its settings apply only inside the reference check. The interactive wave solver keeps its own hardware requirements.

## What the Fourier test measures

The six reference runs use abTEM 1.0.10 at 300 keV with a hard 30 mrad circular aperture. Each grid is evaluated twice. One pupil has flat phase. The other uses C10 = −8 Å, C12 = 5 Å, φ12 = 0.33 rad and C30 = 7000 Å. The twofold term tests axis order. An incorrect complex sign can alter phase even when intensity looks similar.

Both programs use the paraxial abTEM convention α = λ|q| to construct this reference aperture. For polar angle φ, the independently constructed pupil has phase

\[
-\frac{2\pi}{\lambda}\left(
\frac{\alpha^2}{2}[C_{10}+C_{12}\cos(2(\varphi-\varphi_{12}))]
+\frac{\alpha^4}{4}C_{30}\right).
\]

The real-space modes are normalized to unit integrated intensity. The comparison transposes abTEM's [x,y] data into [y,x] and removes only a single global phase. The reverse test uses the saved representative complex amplitude, performs the forward transform in abTEM and compares the complex result with the saved pupil. A separate intensity check measures agreement with a unitary NumPy transform. The JSON records the input file hash and retains the reconstruction warnings.

| Grid and pitch | Flat abTEM FWHM along X (nm) | Flat abTEM D95 (nm) | Flat α95 (mrad) | Largest complex L2 error across both pupils |
| --- | ---: | ---: | ---: | ---: |
| 512² at 4 pm | 0.033809 | 0.257123 | 29.2411 | 0.00000277 |
| 1024² at 4 pm | 0.033790 | 0.256500 | 29.2648 | 0.00000542 |
| 1024² at 3 pm | 0.033818 | 0.257721 | 29.2323 | 0.00000401 |

The [continuous circular-pupil calculation](../../tools/nanoprobe_total_field/probe_diffraction_reference.py) uses sin(α) for the aperture radius and yields 0.033769 nm FWHM and 0.257017 nm D95. The coherent Airy tails extend well beyond the central peak. Keep the 0.136 nm particle criterion separate from encircled wave power. A uniform disc has approximately 29.24 mrad at 95% containment for a 30 mrad edge.

The independent measurement uses linear interpolation across the central X and Y cuts, exact pixel-centre radii for encircled power and arcsin(λ|q|) for angular containment around the origin. The TEMsim reconstruction uses subpixel integration, the intensity centroid for diameters and the beam axis for angular containment. Imported modes with tilt or an off-centre peak can therefore differ. Widths around a noncentral maximum are left undefined by the abTEM check.

Numerical limits for the reference runs are 0.0002 for both the normalized complex L2 and intensity L1 errors, 0.00002 for flux error, 0.005 mrad for α95 disagreement, one third of a pixel for each axial FWHM and two pixels for diameter differences. The flat reference also requires FWHM within 2% and D95 within 0.012 nm of the continuous model and α95 within 0.3 mrad of the uniform-disc prediction. The imported mode requires both reverse-transform errors below 0.00002. These limits concern the grid and transform only.

## Two Si diagnostics

The [project CIF](../../configs/specimens/Si.cif) gives a cubic lattice constant of 5.44370237 Å. The unstrained basis has X along [001], Y along [1 −1 0] and Z along [110]. One repeat along the beam is 0.76986 nm thick. The central projected columns are 0.136093 nm apart. Atoms within 3 Å of a lateral box edge are omitted. The 17 scan positions span −0.136093 to +0.136093 nm at fixed Y. Column and midpoint values use the known coordinates without a peak search.

- **Elastic multislice.** Fourier translation moves one representative coherent mode across four static Si planes. abTEM projects the Lobato atomic potentials into four slices using its infinite projection model. The signal is the fraction of incident mode power in the 60–120 mrad annulus. The script checks the antialias cutoff, records the vacuum signal and reports the integrated outgoing flux. At 300 keV, choose a box of at least 1.6 nm and a pitch of 0.004 nm or finer.
- **Projected full ensemble.** The second line samples the total incident intensity at every projected atom and sums equal scattering weights. The density integrates to one over area before sampling. Values have units of inverse square nanometres and omit a cross section. This approximation captures source broadening but omits channeling, coherent interatomic scattering and the detector response.

For each line, the relative midpoint dip is one minus the midpoint signal divided by the weaker nominal column signal. A negative dip means the centre is brighter. The two local-maximum checks compare each nominal column with its two neighbouring samples. A positive dip alone does not establish imaging resolution. A final imaging qualification would need all modes with their current weights and source shifts, thickness and sampling convergence, thermal displacements, a calibrated detector, realistic dose and noise. The report leaves imaging status unresolved.

## Result for the energy slit and C2 phase plate

The [numerical record](data/abtem_plate_probe.json) corresponds to the independent 100,000-launch population starting at seed 711. The imported probe uses 1024² pixels at 4 pm pitch. Both the 0.20 eV energy passband and the ideal scalar plate are additional design elements. The mechanical model has no independently calibrated aperture edge for this wave calculation.

The representative channel at 300000.4625 eV gives a normalized complex pupil L2 error of 1.53 × 10⁻⁷ and diffraction intensity L1 error of 1.01 × 10⁻⁷. This checks consistency of the saved phase and amplitude under Fourier propagation. The representative channel omits the other two energies and the residual translation average. Its central widths along X and Y are 0.03393 and 0.03340 nm. The complete incident intensity gives a median width of 0.03579 nm.

| Calculation | Left column at −68.046 pm | Midpoint | Right column at +68.046 pm | Relative dip |
| --- | ---: | ---: | ---: | ---: |
| Single-mode multislice, fraction of incident power | 0.0037331 | 0.0000620 | 0.0038606 | 98.34% |
| Projected ensemble, summed density in nm⁻² | 1153.75 | 17.01 | 1153.77 | 98.53% |

Both columns are local maxima on both lines. The detector lies inside the simulated antialias cutoff of 163.90 mrad. The numerical vacuum signal in that annulus is below 4 × 10⁻¹⁵ of incident power. The two calculations have different physical assumptions and units. The close dips describe this thin, static test case only.

## References

- [abTEM Probe API](https://abtem.github.io/doc/reference/api/_autosummary/abtem.waves.Probe.html) and [aberration conventions](https://abtem.github.io/doc/user_guide/walkthrough/contrast_transfer_function.html)
- [abTEM multislice](https://abtem.github.io/doc/user_guide/walkthrough/multislice.html), [scan and detect](https://abtem.github.io/doc/user_guide/walkthrough/scan_and_detect.html) and [sampling and antialiasing](https://abtem.github.io/doc/user_guide/appendix/antialiasing.html)
