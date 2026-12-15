# Why? Isolated Installer for Windows (PowerShell)
# Installs strictly into $env:USERPROFILE\.why without modifying system Python.
$ErrorActionPreference = "Stop"

$WhyHome = if ($env:WHY_HOME) { $env:WHY_HOME } else { Join-Path $env:USERPROFILE ".why" }
$WhyRepo = if ($env:WHY_REPO) { $env:WHY_REPO } else { "https://github.com/Miyamoto-Renya/Why.git" }
$WhyRef  = if ($env:WHY_REF)  { $env:WHY_REF }  else { "main" }

Write-Host "[Why?] Installing into isolated directory: $WhyHome"
New-Item -ItemType Directory -Force -Path $WhyHome | Out-Null

$VenvDir = Join-Path $WhyHome "venv"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"
$WhyExe  = Join-Path $VenvDir "Scripts\why.exe"

if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "[Why?] Using uv for fast isolated environment setup..."
    uv venv $VenvDir --quiet
    uv pip install --python $VenvPy --quiet "git+$WhyRepo@$WhyRef"
} else {
    $PyCmd = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } elseif (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { $null }
    if (-not $PyCmd) {
        Write-Error "[Why?] Error: Python 3.11+ or uv is required."
        exit 1
    }
    Write-Host "[Why?] Using $PyCmd -m venv..."
    & $PyCmd -m venv $VenvDir
    & $VenvPy -m pip install --quiet --upgrade pip
    & $VenvPy -m pip install --quiet "git+$WhyRepo@$WhyRef"
}

Write-Host ""
Write-Host "[Why?] Installation complete!"
Write-Host "  Run:       $WhyExe join"
Write-Host "  Dry-run:   $WhyExe join --dry-run"
Write-Host "  Uninstall: Remove-Item -Recurse -Force `"$WhyHome`""
