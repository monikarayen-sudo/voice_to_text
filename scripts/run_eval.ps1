# Run the accuracy harness.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/run_eval.ps1

param(
  [string]$Manifest = "eval/manifest_callcentre.jsonl",
  [string]$Out = "results"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"

& $py -m vtt.cli eval --manifest $Manifest --out $Out
