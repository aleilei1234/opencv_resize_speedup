# OpenCV Resize Speedup

This repository contains a C++ / OpenMP / CUDA benchmark project for accelerating
`resize` on 3840x1920 RGB images. It was built for an HPSC course experiment and
focuses on reproducible implementation and measurement rather than packaging a
prebuilt binary.

## Features

- OpenCV CPU baseline with single-thread and default-thread measurements.
- Custom OpenMP CPU resize implementation for nearest and bilinear interpolation.
- Custom CUDA RGB resize kernels with integer-ratio fast paths and pinned-memory
  total-latency measurement.
- CUDA Toolkit NPP resize benchmark paths.
- Optional OpenCV CUDA benchmark paths using `cudawarping`.
- MJPEG decode + resize benchmark through OpenCV `VideoCapture`.
- CSV outputs for latency, FPS, speedup, correctness error, transfer overhead,
  and pipeline throughput.

## Repository Layout

```text
.
|-- CMakeLists.txt
|-- src/
|   |-- main.cpp
|   |-- cuda_resize.cu
|   `-- cuda_resize.h
|-- scripts/
|   |-- build_opencv_cuda.ps1
|   |-- configure_opencv_cuda_vs.ps1
|   |-- configure_opencv_vs.cmd
|   |-- configure_vs.ps1
|   `-- run_benchmark.ps1
`-- results/
    |-- benchmark.csv
    |-- mjpeg_benchmark.csv
    |-- overhead_breakdown.csv
    |-- pipeline_breakdown.csv
    |-- environment.txt
    |-- opencv_cuda_environment.txt
    `-- benchmark_console.txt
```

The course report, generated figures, prebuilt executable, third-party OpenCV
packages, OpenCV source trees, and 4K MJPEG video are intentionally not included
in this GitHub repository.

## Environment

The tested environment was:

- Windows
- Visual Studio C++ toolchain
- CUDA Toolkit 12.6
- NVIDIA GeForce RTX 4060 Laptop GPU
- OpenCV 4.10.0
- Optional OpenCV CUDA build with `cudawarping`
- CUDA Toolkit NPP

The project does not vendor OpenCV or CUDA. Configure those dependencies locally
before building.

## Build

For a Visual Studio + CUDA + OpenCV build, run from the repository root:

```powershell
cmd /c scripts\configure_opencv_vs.cmd
```

If OpenCV CUDA has been built locally, configure with its `OpenCVConfig.cmake`
directory. Example:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\configure_opencv_cuda_vs.ps1 `
  -OpenCV_DIR ..\third_party\opencv_cuda\install\x64\vc16\lib
```

The executable is generated under:

```text
build\Release\resize_benchmark.exe
```

## Run Benchmarks

Quick validation:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_benchmark.ps1 -Quick
```

Full RGB benchmark:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_benchmark.ps1 `
  -OpenCV_DIR ..\third_party\opencv_cuda\install\x64\vc16\lib
```

Generate a local MJPEG test video and run decode + resize benchmark:

```powershell
build\Release\resize_benchmark.exe --make-mjpeg results\mjpeg_4k.avi --video-frames 120
build\Release\resize_benchmark.exe --mjpeg results\mjpeg_4k.avi --frames 1000 --warmup 100 --out results\mjpeg_benchmark.csv
```

`results/mjpeg_4k.avi` is not tracked because it is a generated 4K test asset.

## Result Files

- `results/benchmark.csv`: RGB resize benchmark over three output sizes and two
  interpolation modes.
- `results/mjpeg_benchmark.csv`: MJPEG decode + resize benchmark results.
- `results/overhead_breakdown.csv`: representative H2D / kernel / D2H / sync
  timing breakdown.
- `results/pipeline_breakdown.csv`: representative serial total vs pipeline
  throughput data.
- `results/environment.txt`: hardware and software environment record.
- `results/opencv_cuda_environment.txt`: OpenCV CUDA validation record.
- `results/benchmark_console.txt`: cleaned benchmark console log.

## Notes

OpenCV CUDA bilinear resize may use a coordinate convention that differs from
OpenCV CPU `cv::resize`. In this project, the OpenCV CUDA linear path uses
`cv::cuda::remap` with explicit half-pixel coordinate maps to align correctness
with the CPU baseline. The nearest path uses `cv::cuda::resize`.

## License

This repository is released under the MIT License.
