$ErrorActionPreference = "Stop"

$frontendDir = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $frontendDir
$pythonPath = Join-Path $projectRoot ".python312pkg\tools\python.exe"

if (-not (Test-Path $pythonPath)) {
  $pythonPath = "python"
}

$job = Start-Job -Name "bone-age-api" -ScriptBlock {
  param($projectRootArg, $pythonPathArg)
  Set-Location $projectRootArg
  & $pythonPathArg main.py serve --host 127.0.0.1 --port 8000
} -ArgumentList $projectRoot, $pythonPath

try {
  Set-Location $frontendDir
  npm run dev:ui
}
finally {
  if ($job) {
    Stop-Job $job -ErrorAction SilentlyContinue | Out-Null
    Remove-Job $job -Force -ErrorAction SilentlyContinue | Out-Null
  }
}
