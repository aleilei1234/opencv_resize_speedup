# OpenCV Resize Speedup

本仓库是一个面向 3840x1920 RGB 图像 `resize` 加速的 C++ / OpenMP / CUDA 实验工程。项目围绕 OpenCV CPU baseline、自定义 OpenMP 实现、自定义 CUDA kernel、CUDA Toolkit NPP 以及可选 OpenCV CUDA 路径展开，重点关注不同实现方式在延迟、FPS、加速比和正确性误差上的差异。

仓库只保留实验工程和轻量实验结果，不包含课程报告、预编译可执行文件、第三方 OpenCV 依赖、OpenCV 源码树和 4K MJPEG 测试视频。

## 功能概述

- **OpenCV CPU baseline**：包含单线程 baseline 和 OpenCV 默认线程实现。
- **OpenMP CPU 实现**：自实现 nearest / bilinear resize，并使用 OpenMP 进行输出行并行。
- **自定义 CUDA kernel**：面向 RGB interleaved `uint8` 输入实现 nearest / bilinear resize，包含整数缩放 fast path、专用缩放路径和 pinned memory 端到端计时。
- **NPP 路径**：接入 CUDA Toolkit NPP，作为库级 CUDA 图像处理路径。
- **OpenCV CUDA 路径**：可选启用 OpenCV `cudawarping` 模块，输出 `opencv_cuda_total` 与 `opencv_cuda_kernel_only`。
- **MJPEG 实验**：通过 OpenCV `VideoCapture` 统计 MJPEG decode + resize 的端到端性能。
- **结果记录**：输出 avg、p50、p95、FPS、speedup、max error、mean error，以及代表场景的传输/同步开销。

## 仓库结构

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

## 实验环境

本项目的测试环境如下：

- Windows
- Visual Studio C++ 工具链
- CUDA Toolkit 12.6
- NVIDIA GeForce RTX 4060 Laptop GPU
- OpenCV 4.10.0
- 可选 OpenCV CUDA 构建，需包含 `cudawarping` 模块
- CUDA Toolkit NPP

仓库不内置 OpenCV、CUDA 或其他大型第三方依赖。复现实验前，需要在本机配置好 CUDA Toolkit、Visual Studio C++ 工具链，并提供可用的 OpenCV 安装目录。

## 构建方法

在仓库根目录执行：

```powershell
cmd /c scripts\configure_opencv_vs.cmd
```

如果本机已经构建了带 CUDA 模块的 OpenCV，可使用 OpenCV CUDA 配置脚本，例如：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\configure_opencv_cuda_vs.ps1 `
  -OpenCV_DIR ..\third_party\opencv_cuda\install\x64\vc16\lib
```

构建成功后，可执行文件位于：

```text
build\Release\resize_benchmark.exe
```

程序启动时会输出当前构建特性，例如：

```text
Build features: OpenCV=1 OpenCV_CUDA=1 OpenMP=1 Custom_CUDA=1 NPP=1
```

## 运行实验

快速验证：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_benchmark.ps1 -Quick
```

完整 RGB benchmark：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_benchmark.ps1 `
  -OpenCV_DIR ..\third_party\opencv_cuda\install\x64\vc16\lib
```

生成本地 4K MJPEG 测试视频并运行 decode + resize benchmark：

```powershell
build\Release\resize_benchmark.exe --make-mjpeg results\mjpeg_4k.avi --video-frames 120
build\Release\resize_benchmark.exe --mjpeg results\mjpeg_4k.avi --frames 1000 --warmup 100 --out results\mjpeg_benchmark.csv
```

`results/mjpeg_4k.avi` 是可再生成的大型测试数据，因此没有纳入 Git 仓库。

## 结果文件说明

- `results/benchmark.csv`：RGB resize 完整 benchmark，覆盖 3 个输出尺寸、2 种插值方式和多种实现路径。
- `results/mjpeg_benchmark.csv`：MJPEG decode + resize 性能结果。
- `results/overhead_breakdown.csv`：代表场景下 H2D、kernel、D2H 和 sync 分项耗时。
- `results/pipeline_breakdown.csv`：代表场景下 serial total 与 pipeline throughput 统计。
- `results/environment.txt`：硬件、CUDA、OpenCV 等环境记录。
- `results/opencv_cuda_environment.txt`：OpenCV CUDA 构建与 corrected path 验证记录。
- `results/benchmark_console.txt`：清理后的 benchmark 控制台记录。

## 正确性说明

所有优化实现均与 OpenCV CPU baseline 进行误差比较。Nearest 路径要求最大误差为 0；bilinear / OpenCV CUDA / NPP 路径允许不超过 1 个灰度级的舍入差异。

需要注意的是，OpenCV CUDA 的 bilinear resize 坐标规则可能与 OpenCV CPU `cv::resize` 不完全一致。因此本项目中 OpenCV CUDA linear 路径使用 `cv::cuda::remap` 显式构造 half-pixel 坐标表，以对齐 CPU baseline；nearest 路径继续使用 `cv::cuda::resize`。

## 不纳入仓库的内容

以下内容不适合放入 GitHub 仓库，因此已通过 `.gitignore` 排除：

- 课程报告、Word / PDF 文件和报告图片
- `build/` 目录与预编译可执行文件
- OpenCV / OpenCV CUDA 第三方依赖目录
- OpenCV 主源码和 contrib 源码
- 4K MJPEG 测试视频 `results/mjpeg_4k.avi`

## License

本项目使用 MIT License。
