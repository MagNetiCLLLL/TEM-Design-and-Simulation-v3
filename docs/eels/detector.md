# Indirect EELS strip response

The [sensor implementation](../../src/temsim/fem/eels_sensor.py) starts with the physical endpoint of each tracked electron. It rejects a stored spectrum unless the channel IDs and integer counts agree with those endpoints. Only the active strip registers arrivals. An electron intercepted in the column, spectrometer or slit contributes zero. An off-strip electron also contributes zero.

## What each array measures

| Array | Units | Interpretation |
|---|---|---|
| `counts` | integer arrivals per channel | Geometric impacts on the strip. Its sum equals the detector hit count. |
| `psf_e` | primary-electron equivalents per channel | Mean signal from those same impacts after spatial spreading and edge loss. |
| `noise_e` | primary-electron equivalents per channel | One independent, zero-mean Gaussian electronic read per channel for this exposure. |
| `readout_e` | primary-electron equivalents per channel | Signed sum of `psf_e` and `noise_e`. Dark-subtracted channels can be negative. |
| `weighted_counts`, if provided | sum of supplied weights | Separate histogram for current or importance sampling. Its units follow the upstream weights. |

The same sampled particle histories determine all channels. A second Poisson draw of the primary flux would add shot noise twice. When the source uses importance sampling, the unweighted channel shape describes the simulated histories and the weighted histogram estimates the beam distribution. The read noise applies to a single read of the simulated histories.

## Reference and model choices

The [Thermo Fisher Iliad Ultra datasheet, page 2](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/iliad-ultra-datasheet-ds0510.pdf) describes an indirect five-strip detector with 2,048 channels at 14 µm pitch. The physical simulation reads the selected central strip with 0.8 mm active height. That height, the response and the noise parameters are engineering assumptions.

[Hart et al., Scientific Reports 7, 8243 (2017), Table 1 and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC5557959/) characterize an indirect 14 µm CCD spectrometer. At 0.5 eV/channel, their 0.6 eV source gives 1.5 eV full width at half maximum (FWHM) and 4.5 eV full width at tenth maximum (FWTM). Their high-binning blank-frame measurement motivates **0.437 primary-electron equivalents RMS per channel**. These values provide a reference for an indirect detector. The instrument and readout electronics in that experiment differ from those of the Iliad.

The point spread function (PSF) is the sum of two normalized circular Gaussians. The narrow component carries 55.5% of the integrated response with FWHM 2.245 pixels. The broad component carries 44.5% with FWHM 10 pixels. The projected, continuous line spread has FWHM 2.5193 pixels before pixel integration. This parameterization is one possible fit to the two reported widths. Fixing the broad component at 10 pixels, the narrow width and broad fraction were chosen to match the half- and tenth-height crossings of the reference Gaussian source after pixel integration. Preserving the broad tails matters for the measured valley between nearby peaks.

For each actual impact, the model integrates each Gaussian between the pixel boundaries in X and the two physical strip boundaries in Y using normal cumulative probabilities. The integration keeps the impact's subpixel position, truncates the numerical kernel beyond eight standard deviations and discards response outside the active region. Edge loss remains visible in `lost_response_e`. No lost response is reassigned to other pixels.

The [detector tests](../../tests/fem/test_eels_sensor.py) use deterministic source quantiles and interpolate widths between measured channel centres. With the 0.6 eV Gaussian source centred on a pixel, the 0.5 eV/channel case gives 1.558 eV FWHM and 4.522 eV FWTM. As a separate check, the 0.125 eV/channel case gives 0.789 and 1.744 eV, compared with 0.75 and 1.75 eV in Table 1. Channel alignment affects these discrete measurements.

## Measurement and limits

Peak searches operate on the unsmoothed raw and signed readout spectra separately. They require a height of at least five electron equivalents and five read-noise standard deviations. Prominence must also exceed three times the square root of the local nonnegative signal plus read variance. This heuristic suppresses small fluctuations. It does not establish the chemical identity of a feature. The widths use linear interpolation at half and tenth of the absolute peak height above a zero baseline. An interval cut off by a calibration boundary has no reported width. Closely overlapping peaks can share an envelope.

Zero-loss metrics use the highest significant calibrated maximum within the larger of 1 eV and two channel intervals of zero, and remain empty if the requested slit excludes zero. A width of fewer than two channels is sampling-limited. For a known calibration comb, a successful separation requires a distinct maximum close to each requested line, at least three channels of separation and valley heights at most 20% of the lower adjacent peak. Specimen data do not require a fixed number of features.

The optional selection check consumes true loss labels only after the detector readout. Purity is the fraction of hits whose true loss is inside the requested energy interval. Transmission and leakage use in-band and out-of-band electrons reaching the slit front as respective denominators, or the input rows if no front record is available. These quantities evaluate the physical selector. The detector PSF can spread the intensity of an accepted electron across energy channels without changing its physical identity. Weight-adjusted ratios are separate. Ratios with zero denominators are undefined.

The simulation assumes uniform linear gain. It omits conversion statistics, gain drift, fixed-pattern noise, saturation, dark-current buildup and exposure-dependent electronics. A measured strip line-spread curve and blank frames would be required for a particular instrument.

Run `.venv/Scripts/python.exe -m unittest tests.fem.test_eels_sensor` from the project root with `src` on the Python path.
