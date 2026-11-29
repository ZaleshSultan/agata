# Run in PowerShell with .\agata.ps1 status, login or telegram run.
$ErrorActionPreference = 'Stop'
$localPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$sharedPython = Join-Path (Split-Path -Parent $PSScriptRoot) '.venv/Scripts/python.exe'
$pythonForAgata = @($localPython, $sharedPython) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (!$pythonForAgata) { throw 'Create a Python 3.12 venv and install requirements-telegram.txt first.' }
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    & $pythonForAgata -m telegram_agata @args
    $agataExitCode = $LASTEXITCODE
}
finally { Pop-Location }
exit $agataExitCode
