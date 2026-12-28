# Run from any directory after installing the pinned CPU environment in .venv.
[CmdletBinding()]
param([switch]$BeamOnly)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$worker = Join-Path $PSScriptRoot 'nanoprobe_total_field'
$out = Join-Path $root ('tmp\normal-' + [guid]::NewGuid().ToString('N'))
$beam = Join-Path $out 'beam'
$scan = Join-Path $out 'haadf'
$settings = @{
    TEMSIM_V3_ROOT = $root
    PYTHONPATH = Join-Path $root 'src'
    PYTHONNOUSERSITE = '1'
    PYTHONIOENCODING = 'utf-8'
    OPENBLAS_NUM_THREADS = '1'
    MKL_NUM_THREADS = '1'
    CUDA_VISIBLE_DEVICES = '-1'
}
$previous = @{}
foreach ($key in $settings.Keys) {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    foreach ($key in $settings.Keys) {
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Install the CPU environment described in docs/hard_edge_lens_fem.md first.'
    }
    $constraints = Join-Path $root 'requirements\normal-win-py312.txt'
    $check = @'
from importlib.metadata import version
from pathlib import Path
import sys
if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
    raise SystemExit("The reference CPU environment uses 64-bit CPython 3.12.")
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if line and not line.startswith("#"):
        package, expected = line.split("==")
        installed = version(package)
        if installed != expected:
            raise SystemExit(f"Expected {line}, found {installed}. Install the pinned CPU environment first.")
'@
    $check | & $python - $constraints
    if ($LASTEXITCODE -ne 0) { throw 'CPU environment check failed.' }
    Write-Output "New run in $out"
    & $python -u (Join-Path $worker 'replay.py') $beam
    if ($LASTEXITCODE -ne 0) { throw 'Normal emission or field validation failed.' }
    if (-not $BeamOnly) {
        & $python -u (Join-Path $worker 'si110_image.py') $scan --illumination $beam
        if ($LASTEXITCODE -ne 0) { throw 'Si [110] HAADF scan failed.' }
        $verify = @'
from pathlib import Path
import sys
from temsim.fem import normal_default
from temsim.fem.profiles import load_profile
beam, scan = map(Path, sys.argv[1:])
normal_default.check_scan_source(beam, scan, load_profile(scan / "si110.json"))
if load_profile(scan / "audit.json")["status"] != "PASS":
    raise SystemExit("Detector channel recount failed.")
print("The detector scan and the fresh specimen arrivals match.")
'@
        $verify | & $python - $beam $scan
        if ($LASTEXITCODE -ne 0) { throw 'Specimen-to-detector verification failed.' }
    }
    Write-Output "Completed $out"
}
finally {
    foreach ($key in $settings.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
}
