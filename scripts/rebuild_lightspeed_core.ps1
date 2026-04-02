param(
  [string]$Config = "Release"
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$simDir = Join-Path $repo "sim_build"
$buildDir = Join-Path $simDir "build"

$cmake = Join-Path $repo "venv\Scripts\cmake.exe"
if (-not (Test-Path $cmake)) {
  $cmakeCmd = (Get-Command cmake -ErrorAction SilentlyContinue)
  if ($cmakeCmd) {
    $cmake = $cmakeCmd.Source
  }
}
if (-not (Test-Path $cmake)) {
  throw "cmake not found. Use the project venv or install CMake." 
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

New-Item -ItemType Directory -Force $buildDir | Out-Null

$pybind11Dir = (Join-Path $repo "venv\Lib\site-packages\pybind11\share\cmake\pybind11") -replace '\\','/'
$pyExe = (Join-Path $repo "venv\Scripts\python.exe") -replace '\\','/'

& $cmake -S $simDir -B $buildDir -G "Visual Studio 17 2022" -A x64 `
  ("-Dpybind11_DIR:PATH=$pybind11Dir") -DPYBIND11_FINDPYTHON=ON ("-DPython_EXECUTABLE:FILEPATH=$pyExe")
if ($LASTEXITCODE -ne 0) {
  throw "configure failed"
}

& $cmake --build $buildDir --config $Config
if ($LASTEXITCODE -ne 0) {
  throw "build failed"
}

$pyd2 = Get-ChildItem -Path $binDir -Filter "lightspeed_core*.pyd" -ErrorAction Stop | Select-Object -First 1
Write-Host "built: $($pyd2.FullName)" -ForegroundColor Green
