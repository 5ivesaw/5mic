# =============================================================================
# install.ps1 — Zero-Setup One-Command Installer for 5mic v2.0 (Windows PowerShell)
# =============================================================================
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "[5mic] Installing Python dependencies..." -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -r "$RootDir\requirements.txt"
python -m pip install -e "$RootDir"

Write-Host "[5mic] Installed! Run '5mic' in any terminal to launch." -ForegroundColor Green
