param(
    [string]$OpenCV_DIR = "",
    [string]$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
    [string]$BuildDir = "build",
    [switch]$StrictOpenCV,
    [switch]$DisableCuda
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$BuildPath = Join-Path $Root $BuildDir
$nvcc = Join-Path $CudaRoot "bin\nvcc.exe"

$cache = Join-Path $BuildPath "CMakeCache.txt"
if (Test-Path $cache) {
    $homeLine = Get-Content $cache | Where-Object { $_ -like "CMAKE_HOME_DIRECTORY:INTERNAL=*" } | Select-Object -First 1
    if ($homeLine) {
        $cachedSource = $homeLine.Substring($homeLine.IndexOf("=") + 1)
        $cacheMatches = $false
        try {
            $normalizedCached = [System.IO.Path]::GetFullPath($cachedSource).TrimEnd('\', '/')
            $normalizedRoot = [System.IO.Path]::GetFullPath($Root).TrimEnd('\', '/')
            $cacheMatches = ($normalizedCached -eq $normalizedRoot)
        } catch {
            $cacheMatches = $false
        }
        if (-not $cacheMatches) {
            $resolvedBuild = [System.IO.Path]::GetFullPath($BuildPath)
            $resolvedRoot = [System.IO.Path]::GetFullPath($Root)
            if (-not $resolvedBuild.StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing to clean build directory outside project root: $resolvedBuild"
            }
            Write-Host "CMake cache points to $cachedSource; cleaning stale build directory $BuildPath"
            Remove-Item -LiteralPath $BuildPath -Recurse -Force
        }
    }

    if ((Test-Path $cache) -and $DisableCuda) {
        $toolsetLine = Get-Content $cache | Where-Object { $_ -like "CMAKE_GENERATOR_TOOLSET:INTERNAL=*" } | Select-Object -First 1
        if ($toolsetLine) {
            $cachedToolset = $toolsetLine.Substring($toolsetLine.IndexOf("=") + 1)
            if ($cachedToolset -ne "") {
                $resolvedBuild = [System.IO.Path]::GetFullPath($BuildPath)
                $resolvedRoot = [System.IO.Path]::GetFullPath($Root)
                if (-not $resolvedBuild.StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "Refusing to clean build directory outside project root: $resolvedBuild"
                }
                Write-Host "CMake generator toolset cache points to '$cachedToolset'; cleaning stale build directory $BuildPath"
                Remove-Item -LiteralPath $BuildPath -Recurse -Force
            }
        }
    }

    if ((Test-Path $cache) -and (-not $DisableCuda)) {
        $toolsetLine = Get-Content $cache | Where-Object { $_ -like "CMAKE_GENERATOR_TOOLSET:INTERNAL=*" } | Select-Object -First 1
        $expectedToolset = "cuda=$CudaRoot"
        $cachedToolset = ""
        if ($toolsetLine) {
            $cachedToolset = $toolsetLine.Substring($toolsetLine.IndexOf("=") + 1)
        }
        if ($cachedToolset -ne $expectedToolset) {
            $resolvedBuild = [System.IO.Path]::GetFullPath($BuildPath)
            $resolvedRoot = [System.IO.Path]::GetFullPath($Root)
            if (-not $resolvedBuild.StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing to clean build directory outside project root: $resolvedBuild"
            }
            Write-Host "CMake generator toolset cache points to '$cachedToolset'; cleaning stale build directory $BuildPath"
            Remove-Item -LiteralPath $BuildPath -Recurse -Force
        }
    }

    if ((Test-Path $cache) -and (-not $DisableCuda)) {
        $cudaLine = Get-Content $cache | Where-Object { $_ -like "CMAKE_CUDA_COMPILER:FILEPATH=*" } | Select-Object -First 1
        if ($cudaLine) {
            $cachedCuda = $cudaLine.Substring($cudaLine.IndexOf("=") + 1)
            $normalizedCachedCuda = [System.IO.Path]::GetFullPath($cachedCuda).TrimEnd('\', '/')
            $normalizedRequestedCuda = [System.IO.Path]::GetFullPath($nvcc).TrimEnd('\', '/')
            if ($normalizedCachedCuda -ne $normalizedRequestedCuda) {
                $resolvedBuild = [System.IO.Path]::GetFullPath($BuildPath)
                $resolvedRoot = [System.IO.Path]::GetFullPath($Root)
                if (-not $resolvedBuild.StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "Refusing to clean build directory outside project root: $resolvedBuild"
                }
                Write-Host "CMake CUDA compiler cache points to $cachedCuda; cleaning stale build directory $BuildPath"
                Remove-Item -LiteralPath $BuildPath -Recurse -Force
            }
        }
    }
}

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmake) {
    $candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            $cmake = @{ Source = $candidate }
            break
        }
    }
}

if (-not $cmake) {
    throw "CMake was not found. Install CMake or Visual Studio C++ CMake tools."
}

function Invoke-ManualBuild {
    param(
        [string]$Root,
        [string]$BuildPath,
        [string]$CudaRoot,
        [string]$OpenCV_DIR = ""
    )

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

    $manualDir = Join-Path $BuildPath "manual"
    $releaseDir = Join-Path $BuildPath "Release"
    New-Item -ItemType Directory -Force -Path $manualDir | Out-Null
    New-Item -ItemType Directory -Force -Path $releaseDir | Out-Null

    $nvcc = Join-Path $CudaRoot "bin\nvcc.exe"
    $cudaLib = Join-Path $CudaRoot "lib\x64"
    $mainObj = Join-Path $manualDir "main.obj"
    $cudaObj = Join-Path $manualDir "cuda_resize.obj"
    $exe = Join-Path $releaseDir "resize_benchmark.exe"
    $mainLog = Join-Path $manualDir "cl_main.log"
    $cudaLog = Join-Path $manualDir "nvcc_cuda.log"
    $linkLog = Join-Path $manualDir "link.log"
    $opencvDefines = "/DHPSC_HAVE_OPENCV=0 /DHPSC_HAVE_OPENCV_CUDA=0"
    $opencvIncludes = ""
    $opencvLink = ""

    if ($OpenCV_DIR -ne "") {
        $opencvConfigDir = (Resolve-Path $OpenCV_DIR).Path
        $opencvBuild = $opencvConfigDir
        if ($opencvBuild -like "*\x64\vc16\lib") {
            $opencvBuild = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $opencvBuild))
        }
        $opencvInclude = Join-Path $opencvBuild "include"
        $opencvLibDir = Join-Path $opencvBuild "x64\vc16\lib"
        $opencvWorld = Get-ChildItem -Path $opencvLibDir -Filter "opencv_world*.lib" -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -notmatch "d\.lib$" } |
            Select-Object -First 1
        if ((Test-Path (Join-Path $opencvInclude "opencv2")) -and $opencvWorld) {
            $opencvDefines = "/DHPSC_HAVE_OPENCV=1 /DHPSC_HAVE_OPENCV_CUDA=0"
            $opencvIncludes = "/I`"$opencvInclude`""
            $opencvLink = "/LIBPATH:`"$opencvLibDir`" `"$($opencvWorld.FullName)`""
            Write-Host "Manual build OpenCV enabled: $opencvWorld"
        } else {
            throw "OpenCV manual build files were not found under $opencvBuild"
        }
    }

    $cmdFile = Join-Path $manualDir "build_manual.cmd"
    $mainObjRel = "build\manual\main.obj"
    $cudaObjRel = "build\manual\cuda_resize.obj"
    $exeRel = "build\Release\resize_benchmark.exe"
    $commands = @(
        "@echo off",
        "cd /d `"$Root`"",
        "call `"$vcvars`"",
        "cl /nologo /O2 /Ob2 /Oi /Ot /arch:AVX2 /EHsc /std:c++17 /openmp /DHPSC_HAVE_CUDA=1 /DHPSC_HAVE_OPENMP=1 $opencvDefines /Isrc $opencvIncludes /c src\main.cpp /Fo:`"$mainObjRel`"",
        "`"$nvcc`" -std=c++17 -O3 -arch=sm_89 -Xcompiler `"/EHsc /O2`" -Isrc -c src\cuda_resize.cu -o `"$cudaObjRel`"",
        "cl /nologo /EHsc `"$mainObjRel`" `"$cudaObjRel`" /Fe:`"$exeRel`" /link /LIBPATH:`"$cudaLib`" cudart.lib $opencvLink"
    )
    Set-Content -Path $cmdFile -Value $commands -Encoding ASCII
    Write-Host "Manual build fallback: $vcvars"
    Push-Location $Root
    try {
        cmd.exe /c "call build\manual\build_manual.cmd"
    } finally {
        Pop-Location
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Manual build failed with exit code $LASTEXITCODE"
    }
}

if (($OpenCV_DIR -ne "") -and (-not $DisableCuda)) {
    if (-not (Test-Path $nvcc)) {
        throw "CUDA 12.6 nvcc was not found at $nvcc. Pass -CudaRoot or use -DisableCuda."
    }
    Write-Host "Using CUDA toolkit: $CudaRoot"
    & $nvcc --version
    Write-Host "OpenCV_DIR was provided; using manual cl/nvcc/OpenCV build path."
    Invoke-ManualBuild -Root $Root -BuildPath $BuildPath -CudaRoot $CudaRoot -OpenCV_DIR $OpenCV_DIR
    exit 0
}

$args = @(
    "-S", $Root,
    "-B", $BuildPath,
    "-A", "x64"
)

$generator = "Visual Studio 17 2022"
$cmakeHelp = & $cmake.Source --help
if ($cmakeHelp -match "Visual Studio 17 2022") {
    $generator = "Visual Studio 17 2022"
} elseif ($cmakeHelp -match "Visual Studio 16 2019") {
    $generator = "Visual Studio 16 2019"
} else {
    throw "No supported Visual Studio CMake generator was found."
}
$args += @("-G", $generator)

if (Test-Path $cache) {
    $generatorLine = Get-Content $cache | Where-Object { $_ -like "CMAKE_GENERATOR:INTERNAL=*" } | Select-Object -First 1
    if ($generatorLine) {
        $cachedGenerator = $generatorLine.Substring($generatorLine.IndexOf("=") + 1)
        if ($cachedGenerator -ne $generator) {
            $resolvedBuild = [System.IO.Path]::GetFullPath($BuildPath)
            $resolvedRoot = [System.IO.Path]::GetFullPath($Root)
            if (-not $resolvedBuild.StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing to clean build directory outside project root: $resolvedBuild"
            }
            Write-Host "CMake generator cache points to '$cachedGenerator'; cleaning stale build directory $BuildPath"
            Remove-Item -LiteralPath $BuildPath -Recurse -Force
        }
    }
}

if (-not $DisableCuda) {
    $args += @("-T", "cuda=$CudaRoot")
    $env:CUDA_PATH = $CudaRoot
    $env:CUDA_PATH_V12_6 = $CudaRoot
}

if ($OpenCV_DIR -ne "") {
    $args += "-DOpenCV_DIR=$OpenCV_DIR"
}

if ($StrictOpenCV) {
    $args += "-DHPSC_STRICT_OPENCV=ON"
}

if ($DisableCuda) {
    $args += "-DHPSC_ENABLE_CUDA=OFF"
} else {
    if (-not (Test-Path $nvcc)) {
        throw "CUDA 12.6 nvcc was not found at $nvcc. Pass -CudaRoot or use -DisableCuda."
    }
    Write-Host "Using CUDA toolkit: $CudaRoot"
    & $nvcc --version
    $args += @(
        "-DHPSC_ENABLE_CUDA=ON",
        "-DCMAKE_CUDA_COMPILER=$nvcc",
        "-DCUDAToolkit_ROOT=$CudaRoot",
        "-DCMAKE_CUDA_ARCHITECTURES=89"
    )
}

& $cmake.Source @args
$configureExit = $LASTEXITCODE
if ($configureExit -eq 0) {
    & $cmake.Source --build $BuildPath --config Release
    $buildExit = $LASTEXITCODE
    if ($buildExit -eq 0) {
        exit 0
    }
    Write-Warning "CMake build failed with exit code $buildExit. Falling back to manual cl/nvcc build."
} else {
    Write-Warning "CMake configure failed with exit code $configureExit. Falling back to manual cl/nvcc build."
}

Invoke-ManualBuild -Root $Root -BuildPath $BuildPath -CudaRoot $CudaRoot -OpenCV_DIR $OpenCV_DIR
