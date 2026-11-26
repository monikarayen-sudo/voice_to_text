# Create the venv, install the package, and set up the PDF renderer.
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Cyan
python -m venv .venv
$py = Join-Path $root ".venv\Scripts\python.exe"

Write-Host "Upgrading pip..." -ForegroundColor Cyan
& $py -m pip install --upgrade pip

Write-Host "Installing package with pdf + ui + dev extras..." -ForegroundColor Cyan
& $py -m pip install -e ".[pdf,ui,convert,dev]"

Write-Host "Installing Playwright Chromium (for PDF)..." -ForegroundColor Cyan
& $py -m playwright install chromium

Write-Host "Checking environment..." -ForegroundColor Cyan
& $py -m vtt.cli doctor

Write-Host "Done. Activate with: .venv\Scripts\Activate.ps1" -ForegroundColor Green
