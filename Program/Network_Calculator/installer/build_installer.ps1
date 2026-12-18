param(
    [string]$PythonExe = "python",
    [string]$OutputDir = (Join-Path $PSScriptRoot "dist")
)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$specPath = Join-Path $PSScriptRoot "OffGridGen.spec"
$nsisPath = Join-Path $PSScriptRoot "OffGridGen.nsi"
$pyinstallerDist = Join-Path $OutputDir "pyinstaller"
$pyinstallerWork = Join-Path $OutputDir "build"
$installerOutDir = Join-Path $OutputDir "installer"
$pyprojectPath = Join-Path $projectRoot "pyproject.toml"

function Get-AppVersion {
    $content = Get-Content $pyprojectPath -Raw
    $match = [regex]::Match($content, 'version\s*=\s*"([^"]+)"')
    if (-not $match.Success) {
        throw "Could not read version from $pyprojectPath"
    }
    return $match.Groups[1].Value
}

function Get-Makensis {
    $cmd = Get-Command makensis -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $commonPaths = @(
        "C:\Program Files (x86)\NSIS\makensis.exe",
        "C:\Program Files\NSIS\makensis.exe"
    )
    foreach ($candidate in $commonPaths) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }
    throw "NSIS was not found. Install NSIS, then rerun this script."
}

Write-Host "Checking Python packaging prerequisites..."
& $PythonExe -c "import PySide6, geopandas, pyogrio, pyproj, shapely, pandas, scipy, folium" | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Python packaging prerequisite check failed."
}

Write-Host "Installing PyInstaller build dependencies..."
& $PythonExe -m pip install --upgrade pyinstaller pyinstaller-hooks-contrib
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install PyInstaller build dependencies."
}

Write-Host "Building PyInstaller bundle..."
New-Item -ItemType Directory -Force -Path $OutputDir, $installerOutDir | Out-Null
Push-Location $projectRoot
& $PythonExe -m PyInstaller `
    --noconfirm `
    --clean `
    --distpath $pyinstallerDist `
    --workpath $pyinstallerWork `
    $specPath
if ($LASTEXITCODE -ne 0) {
    Pop-Location
    throw "PyInstaller build failed."
}
Pop-Location

$makensis = Get-Makensis
$appVersion = Get-AppVersion
$installerExe = Join-Path $installerOutDir ("OffGridGen_Setup_{0}.exe" -f $appVersion)

Write-Host "Building NSIS installer..."
& $makensis `
    "/DAPP_VERSION=$appVersion" `
    "/DDIST_DIR=$pyinstallerDist" `
    "/DOUTPUT_FILE=$installerExe" `
    $nsisPath
if ($LASTEXITCODE -ne 0) {
    throw "NSIS installer build failed."
}

Write-Host ""
Write-Host "Installer created:"
Write-Host $installerExe
