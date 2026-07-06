param(
    [string]$OpenCV_DIR = "",
    [string]$CudaRoot = "",
    [string]$BuildDir = "build"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ($CudaRoot -eq "") {
    if ($env:CUDA_PATH_V12_6) {
        $CudaRoot = $env:CUDA_PATH_V12_6
    } else {
        $CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
    }
}

if ($OpenCV_DIR -eq "") {
    $workspace = Split-Path -Parent $Root
    $candidates = @(
        (Join-Path $workspace "third_party\opencv_cuda\install\x64\vc17\lib"),
        (Join-Path $workspace "third_party\opencv_cuda\install\x64\vc16\lib"),
        "C:\opencv-cuda\x64\vc17\lib",
        "C:\opencv-cuda\x64\vc16\lib"
    )
    foreach ($candidate in $candidates) {
        if ((Test-Path (Join-Path $candidate "OpenCVConfig.cmake")) -or
            (Get-ChildItem -Path $candidate -Filter "opencv_cudawarping*.lib" -ErrorAction SilentlyContinue)) {
            $OpenCV_DIR = $candidate
            break
        }
    }
}

if ($OpenCV_DIR -eq "") {
    throw "OpenCV CUDA library directory was not found. Run scripts\build_opencv_cuda.ps1 first or pass -OpenCV_DIR."
}

$OpenCVLibDir = (Resolve-Path $OpenCV_DIR).Path
$OpenCVBuild = $OpenCVLibDir
if ($OpenCVBuild -like "*\x64\vc*\lib") {
    $OpenCVBuild = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $OpenCVBuild))
}
$OpenCVInclude = Join-Path $OpenCVBuild "include"
$OpenCVBin = Join-Path $OpenCVBuild "x64\vc17\bin"
if (-not (Test-Path $OpenCVBin)) {
    $OpenCVBin = Join-Path $OpenCVBuild "x64\vc16\bin"
}

if (-not (Test-Path (Join-Path $OpenCVInclude "opencv2"))) {
    throw "OpenCV include directory was not found: $OpenCVInclude"
}
if (-not (Get-ChildItem -Path $OpenCVLibDir -Filter "opencv_cudawarping*.lib" -ErrorAction SilentlyContinue)) {
    throw "OpenCV CUDA cudawarping library was not found in $OpenCVLibDir"
}

$vcvarsCandidates = @(
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
)
$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) {
    throw "Visual Studio vcvars64.bat was not found."
}

$nvcc = Join-Path $CudaRoot "bin\nvcc.exe"
if (-not (Test-Path $nvcc)) {
    throw "CUDA nvcc was not found: $nvcc"
}

$manualDir = Join-Path $Root "$BuildDir\manual"
$releaseDir = Join-Path $Root "$BuildDir\Release"
New-Item -ItemType Directory -Force -Path $manualDir | Out-Null
New-Item -ItemType Directory -Force -Path $releaseDir | Out-Null

$requiredLibPatterns = @(
    "opencv_core*.lib",
    "opencv_imgproc*.lib",
    "opencv_imgcodecs*.lib",
    "opencv_videoio*.lib",
    "opencv_cudaarithm*.lib",
    "opencv_cudawarping*.lib"
)
$opencvLibs = @()
foreach ($pattern in $requiredLibPatterns) {
    $lib = Get-ChildItem -Path $OpenCVLibDir -Filter $pattern -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch "d\.lib$" } |
        Sort-Object Name |
        Select-Object -First 1
    if (-not $lib) {
        throw "Required OpenCV library was not found: $pattern"
    }
    $opencvLibs += $lib.FullName
}

$rsp = Join-Path $manualDir "opencv_cuda_link.rsp"
$rspLines = @(
    "/LIBPATH:`"$OpenCVLibDir`"",
    "/LIBPATH:`"$(Join-Path $CudaRoot "lib\x64")`"",
    "cudart.lib",
    "nppig.lib",
    "nppc.lib"
) + ($opencvLibs | ForEach-Object { "`"$_`"" })
Set-Content -Path $rsp -Value $rspLines -Encoding ASCII
$linkArgs = $rspLines -join " "

$cmd = Join-Path $manualDir "build_opencv_cuda.cmd"
$commands = @(
    "@echo off",
    "setlocal",
    "cd /d `"$Root`"",
    "call `"$vcvars`"",
    "cl /nologo /O2 /Ob2 /Oi /Ot /arch:AVX2 /EHsc /std:c++17 /openmp /DHPSC_HAVE_CUDA=1 /DHPSC_HAVE_OPENMP=1 /DHPSC_HAVE_OPENCV=1 /DHPSC_HAVE_OPENCV_CUDA=1 /DHPSC_HAVE_NPP=1 /Isrc /I`"$OpenCVInclude`" /I`"$(Join-Path $CudaRoot "include")`" /c src\main.cpp /Fo:`"$BuildDir\manual\main.obj`"",
    "if errorlevel 1 exit /b %errorlevel%",
    "`"$nvcc`" -std=c++17 -O3 -arch=sm_89 -Xcompiler `"/EHsc /O2`" -DHPSC_HAVE_NPP=1 -Isrc -c src\cuda_resize.cu -o `"$BuildDir\manual\cuda_resize.obj`"",
    "if errorlevel 1 exit /b %errorlevel%",
    "cl /nologo /EHsc `"$BuildDir\manual\main.obj`" `"$BuildDir\manual\cuda_resize.obj`" /Fe:`"$BuildDir\Release\resize_benchmark.exe`" /link $linkArgs",
    "if errorlevel 1 exit /b %errorlevel%",
    "endlocal"
)
Set-Content -Path $cmd -Value $commands -Encoding ASCII

Write-Host "Using OpenCV CUDA lib dir: $OpenCVLibDir"
Write-Host "Using OpenCV CUDA bin dir: $OpenCVBin"
cmd /c "`"$cmd`""
if ($LASTEXITCODE -ne 0) {
    throw "OpenCV CUDA build failed with exit code $LASTEXITCODE"
}

Write-Host "Built $BuildDir\Release\resize_benchmark.exe with OpenCV CUDA."
