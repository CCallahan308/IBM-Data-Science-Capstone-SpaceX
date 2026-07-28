# Full pipeline on Windows: raw data -> figures -> PDF. Safe to re-run.
#
# KEEP THIS FILE PURE ASCII. Windows PowerShell 5.1 reads BOM-less files as cp1252,
# so a UTF-8 em dash (E2 80 94) decodes with a trailing 0x94 = U+201D curly quote,
# which the parser treats as a string delimiter and which breaks every quote after it.
#
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1
#
# Optional: -SkipInstall to reuse an already-populated .venv.

param([switch]$SkipInstall)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# --- Python check ---------------------------------------------------------
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $py = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $py) {
    Write-Host "Python not found. Install 3.10+ from https://python.org/downloads" -ForegroundColor Red
    Write-Host "and tick 'Add python.exe to PATH' during setup." -ForegroundColor Red
    exit 1
}
$ver = & $py.Source -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$ver -lt [version]"3.10") {
    Write-Host "Python $ver found, but 3.10+ is required." -ForegroundColor Red
    exit 1
}
Write-Host "Python $ver" -ForegroundColor Green

# --- Virtual environment --------------------------------------------------
if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv ..." -ForegroundColor Cyan
    & $py.Source -m venv .venv
}
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not $SkipInstall) {
    Write-Host "Installing dependencies (a few minutes on first run) ..." -ForegroundColor Cyan
    & $venvPy -m pip install --upgrade pip --quiet
    & $venvPy -m pip install -r requirements.txt --quiet
}

$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
# Tee-Object pipes stdout, so Python switches from console encoding to the locale
# code page (cp1252 here). Stage banners contain non-ASCII, which would raise
# UnicodeEncodeError. Force UTF-8 on both ends.
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# --- Pipeline -------------------------------------------------------------
# Stages are independent enough that one network hiccup should not kill the run;
# each failure is recorded and reported at the end instead of aborting.
$stages = @(
    "01_data_collection_api", "02_webscraping", "03_data_wrangling",
    "04_eda_visualization",   "05_eda_sql",     "06_folium_map",
    "08_predictive_modeling"
)
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$failed = @()

function Invoke-Stage($name, $scriptArgs) {
    Write-Host "`n=== $name ===" -ForegroundColor Yellow
    $log = "logs\$name.log"
    # In PS 5.1, `2>&1` on a native command turns each stderr line into an ErrorRecord.
    # Under $ErrorActionPreference='Stop' that is a *terminating* error, so a single
    # library warning on stderr would abort the whole pipeline. Relax it for the call
    # and rely on $LASTEXITCODE, which is the real success signal.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $venvPy @scriptArgs 2>&1 | Tee-Object -FilePath $log
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($LASTEXITCODE -ne 0) {
        $script:failed += $name
        Write-Host "  FAILED - see $log" -ForegroundColor Red
    }
}

foreach ($s in $stages) { Invoke-Stage $s @("src\$s.py") }
Invoke-Stage "07_dash_app" @("src\07_dash_app.py", "--export")
Invoke-Stage "build_report" @("build_report.py")

# --- Summary --------------------------------------------------------------
Write-Host ""
if ($failed.Count) {
    Write-Host "Stages that failed: $($failed -join ', ')" -ForegroundColor Red
    Write-Host "The PDF was still built; slides fed by those stages show placeholders." -ForegroundColor Yellow
    Write-Host "Per-stage output is in logs\. For a full report run: python diagnose.py" -ForegroundColor Yellow
} else {
    Write-Host "All stages completed." -ForegroundColor Green
}
if (Test-Path "Data Science Capstone Project Report.pdf") {
    Write-Host "Report: $(Join-Path $PSScriptRoot 'Data Science Capstone Project Report.pdf')" -ForegroundColor Green
}
Write-Host "Serve the dashboard with: .\.venv\Scripts\python.exe src\07_dash_app.py"
