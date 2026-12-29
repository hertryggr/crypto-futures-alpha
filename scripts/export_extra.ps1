$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv312\Scripts\python.exe scripts/export_extra.py
if ($LASTEXITCODE -ne 0) { throw "export_extra.py failed" }
Get-FileHash .\data\additional\additional.zip -Algorithm SHA256
