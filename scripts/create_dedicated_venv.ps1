<#
.SYNOPSIS
  Helper script for manually creating a dedicated virtual environment for
  crowdsourced_map_demo (NOT auto-executed by scaffolding).

.USAGE
  pwsh -NoProfile -File scripts\create_dedicated_venv.ps1
  pwsh -NoProfile -File scripts\create_dedicated_venv.ps1 -Tool conda -EnvName crowdsourced_map
#>
param(
    [ValidateSet("uv", "conda", "venv")]
    [string]$Tool = "uv",
    [string]$EnvName = "crowdsourced_map",
    [string]$PythonVersion = "3.12"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "Project root: $ProjectRoot" -ForegroundColor Cyan

switch ($Tool) {
    "uv" {
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw "uv not found in PATH. Install uv or re-run with -Tool conda / -Tool venv."
        }
        uv venv --python $PythonVersion .venv
        uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
        uv pip install --python .\.venv\Scripts\python.exe -e . --no-deps
        Write-Host "`nDone! Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
    }
    "conda" {
        if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
            throw "conda not found in PATH."
        }
        conda create -n $EnvName "python=$PythonVersion" -y
        conda run -n $EnvName pip install -r requirements.txt
        conda run -n $EnvName pip install -e . --no-deps
        Write-Host "`nDone! Activate with: conda activate $EnvName" -ForegroundColor Green
    }
    "venv" {
        py "-$PythonVersion" -m venv .venv
        .\.venv\Scripts\python.exe -m pip install --upgrade pip
        .\.venv\Scripts\python.exe -m pip install -r requirements.txt
        .\.venv\Scripts\python.exe -m pip install -e . --no-deps
        Write-Host "`nDone! Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
    }
}
