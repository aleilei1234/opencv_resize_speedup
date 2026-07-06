param(
    [string]$BuildDir = "build",
    [string]$Out = "results\benchmark.csv",
    [string]$CudaRoot = "",
    [string]$OpenCV_DIR = "",
    [switch]$Quick,
    [int]$Frames = 1000,
    [int]$Warmup = 100
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $Root "$BuildDir\Release\resize_benchmark.exe"
function Convert-ToProjectRelativePath {
    param([string]$PathText)
    if ($PathText -eq "") {
        return ""
    }
    try {
        $baseFull = [System.IO.Path]::GetFullPath($Root).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
        $targetFull = [System.IO.Path]::GetFullPath($PathText)
        $baseUri = New-Object System.Uri($baseFull)
        $targetUri = New-Object System.Uri($targetFull)
        return [System.Uri]::UnescapeDataString($baseUri.MakeRelativeUri($targetUri).ToString()).Replace('/', '\')
    } catch {
        return $PathText
    }
}
if ($CudaRoot -eq "") {
    if ($env:CUDA_PATH_V12_6) {
        $CudaRoot = $env:CUDA_PATH_V12_6
    } else {
        $CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
    }
}

if (-not (Test-Path $exe)) {
    throw "Benchmark executable not found: $exe. Run scripts\configure_vs.ps1 first."
}

$cudaBin = Join-Path $CudaRoot "bin"
if (Test-Path $cudaBin) {
    $env:PATH = "$cudaBin;$env:PATH"
}

$WorkspaceRoot = Split-Path -Parent $Root
if ($OpenCV_DIR -eq "") {
    $candidateOpenCV = Join-Path $WorkspaceRoot "third_party\opencv\extract\opencv\build\x64\vc16\lib"
    if (Test-Path (Join-Path $candidateOpenCV "OpenCVConfig.cmake")) {
        $OpenCV_DIR = $candidateOpenCV
    }
}
if ($OpenCV_DIR -ne "") {
    $opencvConfigDir = (Resolve-Path $OpenCV_DIR).Path
    $opencvBuild = $opencvConfigDir
    if ($opencvBuild -like "*\x64\vc16\lib") {
        $opencvBuild = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $opencvBuild))
    }
    $opencvBin = Join-Path $opencvBuild "x64\vc16\bin"
    if (Test-Path $opencvBin) {
        $env:PATH = "$opencvBin;$env:PATH"
    }
}

New-Item -ItemType Directory -Force -Path (Join-Path $Root "results") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "reports") | Out-Null

$envPath = Join-Path $Root "results\environment.txt"
"Timestamp: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')" | Set-Content -Path $envPath -Encoding UTF8
"Executable: $(Convert-ToProjectRelativePath $exe)" | Add-Content -Path $envPath -Encoding UTF8
try {
    "GPU: $((nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | Select-Object -First 1))" |
        Add-Content -Path $envPath -Encoding UTF8
} catch {
    "GPU: nvidia-smi unavailable ($($_.Exception.Message))" | Add-Content -Path $envPath -Encoding UTF8
}
try {
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors
    "CPU: $($cpu.Name), cores=$($cpu.NumberOfCores), logical=$($cpu.NumberOfLogicalProcessors)" |
        Add-Content -Path $envPath -Encoding UTF8
} catch {
    "CPU: unavailable ($($_.Exception.Message))" | Add-Content -Path $envPath -Encoding UTF8
}
try {
    $cuda126 = Join-Path $CudaRoot "bin\nvcc.exe"
    if (Test-Path $cuda126) {
        "CUDA 12.6 nvcc:" | Add-Content -Path $envPath -Encoding UTF8
        (& $cuda126 --version) | Add-Content -Path $envPath -Encoding UTF8
    }
} catch {
    "CUDA 12.6 nvcc: unavailable ($($_.Exception.Message))" | Add-Content -Path $envPath -Encoding UTF8
}
if ($OpenCV_DIR -ne "") {
    "OpenCV_DIR: $(Convert-ToProjectRelativePath $OpenCV_DIR)" | Add-Content -Path $envPath -Encoding UTF8
    if ($opencvBin -and (Test-Path $opencvBin)) {
        "OpenCV bin: $(Convert-ToProjectRelativePath $opencvBin)" | Add-Content -Path $envPath -Encoding UTF8
    }
}

$args = @("--out", (Join-Path $Root $Out))
if ($Quick) {
    $args += "--quick"
} else {
    $args += @("--frames", "$Frames", "--warmup", "$Warmup")
}

$consoleLog = Join-Path $Root "results\benchmark_console.txt"
& $exe @args 2>&1 | Tee-Object -FilePath $consoleLog
if ($LASTEXITCODE -ne 0) {
    throw "Benchmark failed with exit code $LASTEXITCODE"
}

$pythonCandidates = @(
    (Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe")
)
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if ($pythonCmd) {
    $pythonCandidates += $pythonCmd.Source
}
$pyCmd = Get-Command py -ErrorAction SilentlyContinue
if ($pyCmd) {
    $pythonCandidates += $pyCmd.Source
}
$python = $null
foreach ($candidate in $pythonCandidates) {
    if (Test-Path $candidate) {
        & $candidate -c "import docx, PIL" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $python = $candidate
            break
        }
    }
}
if ($python) {
    if (-not $Quick) {
        & $python (Join-Path $Root "scripts\make_word_report.py")
    }
} else {
    Write-Warning "No Python with python-docx/Pillow was found; skipped report generation."
}
