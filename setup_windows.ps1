# Windows setup for AI Video Factory. Safe to re-run. Writes no secrets.
# Usage:  setup_windows.bat          (recommended; bypasses execution policy for this run only)
#         powershell -ExecutionPolicy Bypass -File setup_windows.ps1 [-SkipTests]
param([switch]$SkipTests)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Projects = @("voiceover-factory", "ai-video-factory", "video-factory-app")
# Projects that read a .env file. ai-video-factory authenticates with `modal token new` (see its .env.example).
$EnvProjects = @("voiceover-factory", "video-factory-app")
# Launcher arguments tried in order. Python 3.11 is the tested version.
$PythonCandidates = @(@("py", "-3.11"), @("py", "-3.12"), @("py", "-3.10"), @("python"))

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

function Find-Python {
    foreach ($c in $PythonCandidates) {
        $exe = $c[0]
        $extra = @()
        if ($c.Count -gt 1) { $extra = $c[1..($c.Count - 1)] }
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $ver = & $exe @extra -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        } catch { continue }
        if ($LASTEXITCODE -ne 0 -or -not $ver) { continue }
        $parts = $ver.Trim().Split(".")
        if ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 10) {
            return @{ Exe = $exe; Args = $extra; Version = $ver.Trim() }
        }
    }
    return $null
}

Write-Step "Looking for Python 3.10+"
$py = Find-Python
if (-not $py) { Fail "Python 3.10 or newer not found. Install Python 3.11 from python.org (tick 'Add to PATH' and the py launcher), then re-run." }
if ($py.Version -ne "3.11") { Write-Host "Warning: Python $($py.Version) found; 3.11 is the tested version." -ForegroundColor Yellow }
Write-Host "Using Python $($py.Version)"

foreach ($p in $Projects) {
    $dir = Join-Path $Root $p
    if (-not (Test-Path $dir)) { Fail "Missing folder: $dir" }
    Write-Step "Setting up $p"
    Push-Location $dir
    try {
        $venvPy = Join-Path $dir ".venv\Scripts\python.exe"
        if (-not (Test-Path $venvPy)) {
            & $py.Exe @($py.Args) -m venv .venv
            if ($LASTEXITCODE -ne 0) { Fail "Could not create the virtual environment for $p" }
        }
        & $venvPy -m pip install --upgrade pip --quiet
        if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed for $p" }
        & $venvPy -m pip install -r requirements-dev.txt --quiet
        if ($LASTEXITCODE -ne 0) { Fail "Dependency install failed for $p" }

        if (($EnvProjects -contains $p) -and (Test-Path ".env.example") -and -not (Test-Path ".env")) {
            Copy-Item ".env.example" ".env"
            Write-Host "Created $p\.env from .env.example. Fill in your keys." -ForegroundColor Yellow
        }
        if (-not $SkipTests) {
            Write-Host "Running tests for $p (no network calls, Modal and HeyGen are mocked)"
            & $venvPy -m pytest -q
            if ($LASTEXITCODE -ne 0) { Fail "Tests failed for $p. See output above." }
        }
    }
    finally { Pop-Location }
}

Write-Step "Done"
Write-Host @"

Next steps:
  1. Edit voiceover-factory\.env   (configure only the providers you intend to use)
  2. Modal (only when you run GPU benchmarks): .\ai-video-factory\.venv\Scripts\modal.exe token new
  3. cd voiceover-factory ; .\.venv\Scripts\Activate.ps1 ; python -m vf check
  4. Long-form pipeline: cd video-factory-app ; .\.venv\Scripts\python.exe -m factory demo   (see video-factory-app\README.md)
  5. Read README.md and docs/GETTING_STARTED.md for the available workflows.
"@
