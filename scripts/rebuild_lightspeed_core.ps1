param(
  [string]$Config = "Release"
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot ".."))
$buildDir = Join-Path $repo "sim_build\build"

$cmakeCmd = (Get-Command cmake -ErrorAction SilentlyContinue)
if ($cmakeCmd) {
  $cmake = $cmakeCmd.Source
} else {
  $cmake = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
}
if (-not (Test-Path $cmake)) {
  throw "cmake not found. Install CMake or add it to PATH."
}

$binDir = Join-Path $buildDir $Config
$pyd = Get-ChildItem -Path $binDir -Filter "lightspeed_core*.pyd" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($pyd) {
  $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  $dst = Join-Path $pyd.Directory.FullName ($pyd.Name + ".old." + $stamp)
  try {
    Rename-Item -Force $pyd.FullName $dst
  } catch {
    Write-Host "Could not rename $($pyd.FullName). Close python processes that imported lightspeed_core." -ForegroundColor Red
    throw
  }
}

& $cmake --build $buildDir --config $Config
if ($LASTEXITCODE -ne 0) {
  throw "build failed"
}

$pyd2 = Get-ChildItem -Path $binDir -Filter "lightspeed_core*.pyd" -ErrorAction Stop | Select-Object -First 1
Write-Host "built: $($pyd2.FullName)" -ForegroundColor Green
