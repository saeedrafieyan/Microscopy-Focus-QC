# Build the Windows installer: Microscopy-Focus-QC-<version>-Setup.exe
#
# Requirements: uv (https://docs.astral.sh/uv/) and Inno Setup 6
#   winget install astral-sh.uv
#   winget install JRSoftware.InnoSetup --scope user
#
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 [-BuildDir E:\Projects\masha-build]
#
# Everything generated (virtual env, PyInstaller work files, installer) goes to BuildDir,
# outside the repository, so the code folder stays clean.

param([string]$BuildDir = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "masha-build"))

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $BuildDir "venv"
$Py = Join-Path $Venv "Scripts\python.exe"
New-Item -ItemType Directory -Force $BuildDir | Out-Null

$Version = (Select-String -Path (Join-Path $Repo "pyproject.toml") -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
Write-Host "Building Microscopy-Focus-QC $Version into $BuildDir"

# Clean CPU-only environment (a venv from Anaconda picks up conflicting Qt DLLs).
if (-not (Test-Path $Py)) { uv venv --python 3.13 $Venv }
$env:VIRTUAL_ENV = $Venv
uv pip install numpy pandas "nd2>=0.10" "dask[array]" resource-backed-dask-array PyYAML tqdm matplotlib `
    Pillow pyarrow psutil tifffile "PySide6-Essentials>=6.5" scipy scikit-image openpyxl pyinstaller
if ($LASTEXITCODE -ne 0) { throw "dependency install failed" }

Push-Location $Repo
try {
    & $Py -m PyInstaller packaging\microscopy_focus_qc.spec --noconfirm `
        --distpath (Join-Path $BuildDir "dist") --workpath (Join-Path $BuildDir "work")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
} finally { Pop-Location }

$App = Join-Path $BuildDir "dist\Microscopy-Focus-QC"
$SelfTest = Join-Path $BuildDir "selftest"
$p = Start-Process (Join-Path $App "Microscopy-Focus-QC.exe") -ArgumentList "--selftest", $SelfTest -Wait -PassThru
Get-Content (Join-Path $SelfTest "selftest.txt")
if ($p.ExitCode -ne 0) { throw "packaged app self-test failed" }

$Iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "C:\Program Files (x86)\Inno Setup 6\ISCC.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) { throw "Inno Setup 6 (ISCC.exe) not found" }
& $Iscc /Q "/DAppVersion=$Version" "/DSourceDir=$App" "/DOutputDir=$BuildDir" (Join-Path $PSScriptRoot "installer.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Get-Item (Join-Path $BuildDir "Microscopy-Focus-QC-$Version-Setup.exe") | Select-Object FullName, Length
