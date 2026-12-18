$ErrorActionPreference = "Stop"
$AppDir = Join-Path $PSScriptRoot "Program\Network_Calculator"
$Script = Join-Path $AppDir "stage13_main_controller.py"
if (-not (Test-Path -LiteralPath $Script)) {
    Write-Host "Cannot find Stage 13 launcher: $Script"
    Read-Host "Press Enter to close"
    exit 1
}
Set-Location -LiteralPath $AppDir
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B $Script
$code = $LASTEXITCODE
Write-Host ""
Write-Host "OffGridGen V6.1 exited with code $code."
if ($code -ne 0) {
    Read-Host "Press Enter to close"
}
exit $code

