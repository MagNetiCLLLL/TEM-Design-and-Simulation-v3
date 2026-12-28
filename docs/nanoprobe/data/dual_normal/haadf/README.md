# Si [110] HAADF at the two dual-gap Normal settings

The [Normal study](../../../dual_normal.md) compares the large-population vacuum probes in 128 energy groups. This is the separate detector check at the GUI launch count. Each scan starts from a fresh 100,000-launch field trace at seed 1249. It preserves the full accepted spectrum in three current-weighted energy groups. Every group uses the same vacuum-peak displacement determined before scattering, with no fitting to the resulting image.

[Initial scan](before/si110.png) · [Retuned scan](after/si110.png) · [Initial measurements](before/resolution.json) · [Retuned measurements](after/resolution.json)

![Raw counts on a common linear scale and the central line](after/comparison.png)

| Measured quantity | Initial B | Retuned B |
| --- | ---: | ---: |
| Specimen arrivals | 76,534 | 76,566 |
| Specimen current (pA) | 768.0399 | 769.2028 |
| Common vacuum shift in x, y (pm) | +15.484, +11.769 | +15.153, +11.423 |
| Sampled Si positions including source offsets | 7,644 | 7,722 |
| Incident electrons across 289 dwells | 1,385,315,317 | 1,387,478,537 |
| Detected electrons | 1,047,318 | 1,019,048 |
| Mean detected current (pA) | 0.58062 | 0.56495 |
| Left column / midpoint / right column counts | 10,275 / 4,842 / 9,646 | 10,035 / 4,568 / 9,580 |
| Midpoint dip relative to weaker column | 49.803% | 52.317% |
| Peak spacing (pm) | 136.093 | 136.093 |
| 2D displacement of either peak (scan steps) | 0 | 0 |
| Independent channel recount | 289/289 | 289/289 |

Both scans resolve the 136.093 pm Si pair at its nominal sites. At the retuned setting, the single recorded midpoint dip is 2.514 percentage points deeper and the detector collected 2.70% fewer electrons across the same area. The specimen current rose by 1.163 pA. No count image was rescaled, shifted or smoothed.

## What the counts represent

The scan step is 17.0116 pm. The two nominal projected Si columns are at ±68.0463 pm on the central row. Each must be brighter than both adjacent samples on that row. The independent two-dimensional check also compares each nominal pixel with all eight surrounding pixels. The dip is one minus the midpoint count divided by the weaker nominal-column count. A deeper dip alone does not establish a change in resolution. These measurements test the specified pair at this sampling, with no estimate of the minimum resolvable spacing.

The 17 × 17 scan uses 1,000 µs per dwell, Poisson seed 4721, a 0.769856 nm static elastic Si slab, four equal abTEM slices and a 50 mm calibrated camera length. One dwell draws its dose from the absolute specimen current. A launch represents a weighted contribution to that current. Each dwell therefore has its own integer electron population. The projector propagates every occupied radial channel in the rotationally symmetric model at that group's energy. Only annular front-face hits count. The archives keep the blocked, missed and unresolved counts separately. The model assumes unit detector efficiency and omits phonons, readout noise and the detector transfer function.

At fixed 4 pm pitch the dual-gap default grid is 768 × 768. The initial setting's third source group had a maximum residual offset of 0.6954 nm. The 512 × 512 grid failed the specimen-edge check. A wider field retains all nonzero translations, including weak tails. The measured pupil boundary is inferred from transmitted directions. The 100 µm physical C2 foil is applied during transport.

Both archived scans used FP64 CuPy FFTs, abTEM 1.0.10 and the same slice and propagation operators as the CPU implementation. Three complete patterns per energy group (first, middle and last used positions in padded raster order) were compared pixel by pixel to native CPU abTEM. The maximum summed absolute probability error over all 18 patterns was 2.11 × 10⁻¹⁵. The reconstructed incident-wave diameters in each scan report belong to the three-group multislice input. The large-population probe measurement has its own wave grid and energy grouping.

## Reproduction

From the repository root, first generate the two 100,000-launch illumination folders as described in the [Normal study](../../../dual_normal.md). The examples below use `tmp/dual-normal-1228` and new output folders. The initial scan was generated from the separate B replay of the same 100,000 launches. Its field digest, ray and parent IDs, final states, energies, individual currents and axial field were exactly equal to the `before/1249` trace. The two containers have different archive digests and source metadata.

```powershell
$root = "tmp/dual-normal-1228"
$tools = "tools/nanoprobe_total_field"
$python = ".venv/Scripts/python.exe"
foreach ($case in "before", "after") {
    $beam = "$root/$case/1249"
    $scan = "$root/$case/scan"
    & $python "$tools/si110_image.py" $scan --illumination $beam --register-peak --samples 17 --bins 3 --pixels 768 --multislice cpu-fp64
    $extra = @()
    if ($case -eq "after") { $extra = @("--compare", "$root/before/recount") }
    & $python "$tools/haadf_resolution.py" "$root/$case/recount" --illumination $beam --scan $scan @extra
}
```

The dual-gap GUI and CLI use `cpu-fp64` by default. With CuPy and cuFFT available, use `--multislice cuda-fp64` for the accelerated path used here (CuPy 13.6.0). Other condensers retain their CPU single-precision default. The program checks FP64 against the native CPU calculation on either path. Floating-point libraries can change the last digits and a Poisson draw, so compare the physical quantities and repeat the channel audit.

To recount both archived scans directly from the raw mode files without rerunning FEM or multislice, use

```powershell
.venv/Scripts/python.exe -c "from pathlib import Path; from temsim.fem.detector_counts import audit_channels; root = Path('docs/nanoprobe/data/dual_normal/haadf'); print({case: audit_channels(root / case) for case in ('before', 'after')})"
```
