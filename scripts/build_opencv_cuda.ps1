param(
    [string]$WorkDir = "",
    [string]$InstallPrefix = "",
    [string]$CudaRoot = "",
    [string]$CudaArchBin = "8.9",
    [string]$OpenCVTag = "4.10.0",
    [string]$OpenCVSource = "",
    [string]$ContribSource = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Workspace = Split-Path -Parent $Root

if ($WorkDir -eq "") {
    $WorkDir = Join-Path $Workspace "third_party\opencv_cuda"
}
if ($InstallPrefix -eq "") {
    $InstallPrefix = Join-Path $WorkDir "install"
}
if ($CudaRoot -eq "") {
    if ($env:CUDA_PATH_V12_6) {
        $CudaRoot = $env:CUDA_PATH_V12_6
    } else {
        $CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
    }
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
$generator = if ($vcvars -like "*2022*") { "Visual Studio 17 2022" } else { "Visual Studio 16 2019" }

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$opencvSrc = if ($OpenCVSource -ne "") { $OpenCVSource } else { Join-Path $WorkDir "opencv" }
$contribSrc = if ($ContribSource -ne "") { $ContribSource } else { Join-Path $WorkDir "opencv_contrib" }
$buildDir = Join-Path $WorkDir "build"

if (-not (Test-Path (Join-Path $opencvSrc "CMakeLists.txt"))) {
    $localOpenCvCandidates = @(
        (Join-Path $Workspace "opencv-$OpenCVTag\opencv-$OpenCVTag"),
        (Join-Path $Workspace "opencv-$OpenCVTag"),
        (Join-Path $Workspace "opencv")
    )
    foreach ($candidate in $localOpenCvCandidates) {
        if (Test-Path (Join-Path $candidate "CMakeLists.txt")) {
            $opencvSrc = $candidate
            break
        }
    }
}
if (-not (Test-Path (Join-Path $contribSrc "modules\cudev"))) {
    $localContribCandidates = @(
        (Join-Path $Workspace "opencv_contrib-$OpenCVTag"),
        (Join-Path $Workspace "opencv_contrib")
    )
    foreach ($candidate in $localContribCandidates) {
        if (Test-Path (Join-Path $candidate "modules\cudev")) {
            $contribSrc = $candidate
            break
        }
    }
}

if (-not (Test-Path (Join-Path $opencvSrc "CMakeLists.txt"))) {
    git clone --depth 1 --branch $OpenCVTag https://github.com/opencv/opencv.git $opencvSrc
}
if (-not (Test-Path (Join-Path $contribSrc "modules\cudev"))) {
    git clone --depth 1 --branch $OpenCVTag https://github.com/opencv/opencv_contrib.git $contribSrc
}

if (-not (Test-Path (Join-Path $opencvSrc "CMakeLists.txt"))) {
    throw "OpenCV source directory is invalid: $opencvSrc"
}
if (-not (Test-Path (Join-Path $contribSrc "modules\cudev"))) {
    throw "OpenCV contrib source directory is invalid: $contribSrc"
}

$env:CUDA_PATH = $CudaRoot
$env:Path = "$(Join-Path $CudaRoot "bin");$env:Path"

Write-Host "Using OpenCV source: $opencvSrc"
Write-Host "Using OpenCV contrib source: $contribSrc"
Write-Host "Using OpenCV CUDA build dir: $buildDir"
Write-Host "Using OpenCV CUDA install prefix: $InstallPrefix"

cmd /c "call `"$vcvars`" && cmake -S `"$opencvSrc`" -B `"$buildDir`" -G `"$generator`" -A x64 -DCMAKE_INSTALL_PREFIX=`"$InstallPrefix`" -DOPENCV_EXTRA_MODULES_PATH=`"$(Join-Path $contribSrc "modules")`" -DBUILD_LIST=core,imgproc,imgcodecs,videoio,cudev,cudaarithm,cudawarping -DWITH_CUDA=ON -DCUDA_ARCH_BIN=$CudaArchBin -DENABLE_FAST_MATH=ON -DCUDA_FAST_MATH=ON -DWITH_CUBLAS=ON -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_FFMPEG=OFF -DBUILD_opencv_gapi=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_python3=OFF -DBUILD_opencv_java=OFF -DBUILD_SHARED_LIBS=ON"
if ($LASTEXITCODE -ne 0) {
    throw "OpenCV CUDA configure failed with exit code $LASTEXITCODE"
}

if (-not $SkipBuild) {
    cmd /c "call `"$vcvars`" && cmake --build `"$buildDir`" --config Release --target INSTALL --parallel"
    if ($LASTEXITCODE -ne 0) {
        throw "OpenCV CUDA build failed with exit code $LASTEXITCODE"
    }
}

$config = Get-ChildItem -Path $InstallPrefix -Recurse -Filter OpenCVConfig.cmake -ErrorAction SilentlyContinue |
    Select-Object -First 1
if ($config) {
    Write-Host "OpenCV CUDA OpenCV_DIR=$($config.DirectoryName)"
} else {
    Write-Host "OpenCV CUDA configure completed. OpenCVConfig.cmake will appear after INSTALL."
}
