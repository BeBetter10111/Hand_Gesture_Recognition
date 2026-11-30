# Create the two CPU-only virtual environments on Windows (Python 3.12).
#
# Usage (from the repo root, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_envs.ps1            # both
#   powershell -ExecutionPolicy Bypass -File scripts\setup_envs.ps1 -Only torch
#   powershell -ExecutionPolicy Bypass -File scripts\setup_envs.ps1 -Only tf
#
# Requires Python 3.12 from python.org (the "py" launcher must find it: `py -3.12 --version`).

param(
    [ValidateSet("both", "torch", "tf")]
    [string]$Only = "both"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

& py -3.12 --version
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 not found. Install it from python.org first." }

$envs = @{ torch = @(".venv-torch", "requirements\torch-cpu.txt"); tf = @(".venv-tf", "requirements\tf-cpu.txt") }
$names = if ($Only -eq "both") { @("torch", "tf") } else { @($Only) }

foreach ($n in $names) {
    $dir, $req = $envs[$n]
    Write-Host "`n=== $dir  <-  $req ===" -ForegroundColor Cyan
    if (-not (Test-Path $dir)) { & py -3.12 -m venv $dir }
    $py = Join-Path $dir "Scripts\python.exe"
    & $py -m pip install --upgrade pip
    & $py -m pip install -r $req
    if ($LASTEXITCODE -ne 0) { throw "pip install failed for $dir" }
    & $py -m pip install -e . --no-deps
    & $py -m ipykernel install --user --name "asl-$n" --display-name "ASL ($n-cpu)"
    & $py scripts\check_env.py
}

Write-Host "`nDone. Activate with:  .\.venv-torch\Scripts\Activate.ps1   or   .\.venv-tf\Scripts\Activate.ps1" -ForegroundColor Green
