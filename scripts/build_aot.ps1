[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$RepoRoot  = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildDir  = if ($Config -eq "Debug") { Join-Path $RepoRoot "build-debug" } else { Join-Path $RepoRoot "build" }
$VcvarsBat = "E:\VS2022BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$CudaBin   = "E:\CUDA\v13.3\bin"
$CmakeBin  = "C:\Program Files\CMake\bin"
$CmakeExe  = Join-Path $CmakeBin "cmake.exe"
$CtestExe  = Join-Path $CmakeBin "ctest.exe"
$NvccExe   = Join-Path $CudaBin "nvcc.exe"

if (-not (Test-Path $VcvarsBat)) { throw "Missing vcvars64.bat at $VcvarsBat" }
if (-not (Test-Path $NvccExe))   { throw "Missing nvcc.exe at $NvccExe" }
if (-not (Test-Path $CmakeExe))  { throw "Missing cmake.exe at $CmakeExe" }

# Import MSVC x64 developer environment into current PowerShell process
Write-Host "[ULT AOT] Importing MSVC x64 environment from $VcvarsBat ..."
$envDump = & cmd.exe /d /c "`"$VcvarsBat`" >nul && set"
if ($LASTEXITCODE -ne 0) {
    throw "vcvars64.bat failed with exit code $LASTEXITCODE"
}
foreach ($line in $envDump) {
    $eqIdx = $line.IndexOf("=")
    if ($eqIdx -gt 0) {
        $name  = $line.Substring(0, $eqIdx)
        $value = $line.Substring($eqIdx + 1)
        Set-Item -Path "Env:$name" -Value $value
    }
}

# Prepend CUDA 13.3 and CMake directories to PATH
$env:PATH = "$CudaBin;$CmakeBin;$env:PATH"
$env:CUDA_PATH = "E:\CUDA\v13.3"

$ninjaCmd = Get-Command ninja.exe -ErrorAction SilentlyContinue
if (-not $ninjaCmd) {
    throw "ninja.exe not found on PATH"
}

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "[ULT AOT] Cleaning $BuildDir ..."
    Remove-Item -Recurse -Force $BuildDir
}

Write-Host "[ULT AOT] Configuring CMake ($Config) in $BuildDir ..."
& $CmakeExe `
    -S $RepoRoot `
    -B $BuildDir `
    -G Ninja `
    "-DCMAKE_BUILD_TYPE=$Config" `
    "-DCMAKE_CUDA_COMPILER=$NvccExe" `
    "-DCMAKE_CUDA_ARCHITECTURES=86"
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE"
}

Write-Host "[ULT AOT] Building ult_kernels and ult_tests ..."
& $CmakeExe --build $BuildDir --target ult_kernels ult_tests
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE"
}

Write-Host "[ULT AOT] Running CTest ..."
& $CtestExe --test-dir $BuildDir --output-on-failure -V
if ($LASTEXITCODE -ne 0) {
    throw "CTest failed with exit code $LASTEXITCODE"
}

Write-Host "[ULT AOT] Build and tests succeeded!"
