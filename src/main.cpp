#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef HPSC_HAVE_OPENCV
#define HPSC_HAVE_OPENCV 0
#endif

#ifndef HPSC_HAVE_OPENCV_CUDA
#define HPSC_HAVE_OPENCV_CUDA 0
#endif

#ifndef HPSC_HAVE_OPENMP
#define HPSC_HAVE_OPENMP 0
#endif

#ifndef HPSC_HAVE_CUDA
#define HPSC_HAVE_CUDA 0
#endif

#ifndef HPSC_HAVE_NPP
#define HPSC_HAVE_NPP 0
#endif

#if HPSC_HAVE_OPENMP
#include <omp.h>
#endif

#if HPSC_HAVE_CUDA
#include "cuda_resize.h"
#endif

#if HPSC_HAVE_OPENCV
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#if HPSC_HAVE_OPENCV_CUDA
#include <cuda_runtime.h>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudawarping.hpp>
#endif
#endif

namespace {

using Clock = std::chrono::steady_clock;

enum class Interp { Nearest, Linear };

struct Size {
    int width = 0;
    int height = 0;
};

struct Image {
    int width = 0;
    int height = 0;
    int channels = 3;
    std::vector<std::uint8_t> data;

    Image() = default;
    Image(int w, int h, int c = 3) : width(w), height(h), channels(c), data(static_cast<std::size_t>(w) * h * c) {}
};

struct Options {
    int width = 3840;
    int height = 1920;
    int frames = 1000;
    int warmup = 100;
    std::vector<Size> sizes{{1920, 960}, {1280, 640}, {960, 480}};
    std::vector<Interp> interps{Interp::Linear, Interp::Nearest};
    std::string out = "results/benchmark.csv";
    std::string mjpeg_path;
    std::string make_mjpeg_path;
    int video_frames = 120;
    bool quick = false;
    bool skip_extra_kernels = false;
};

struct ErrorStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
};

struct TimeStats {
    double avg_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double fps = 0.0;
};

struct Row {
    std::string scenario;
    std::string interp;
    std::string implementation;
    int src_width = 0;
    int src_height = 0;
    int dst_width = 0;
    int dst_height = 0;
    double avg_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double fps = 0.0;
    double speedup = 1.0;
    double max_abs_error = 0.0;
    double mean_abs_error = 0.0;
};

struct OverheadRow {
    std::string interp;
    int src_width = 0;
    int src_height = 0;
    int dst_width = 0;
    int dst_height = 0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double sync_ms = 0.0;
    double total_ms = 0.0;
};

struct PipelineRow {
    std::string interp;
    int src_width = 0;
    int src_height = 0;
    int dst_width = 0;
    int dst_height = 0;
    double serial_total_ms = 0.0;
    double pipeline_total_ms = 0.0;
    double serial_fps = 0.0;
    double pipeline_fps = 0.0;
    double throughput_gain = 0.0;
};

std::string interp_name(Interp interp) {
    return interp == Interp::Linear ? "linear" : "nearest";
}

int opencv_interp(Interp interp) {
#if HPSC_HAVE_OPENCV
    return interp == Interp::Linear ? cv::INTER_LINEAR : cv::INTER_NEAREST;
#else
    (void)interp;
    return 0;
#endif
}

Size parse_size(const std::string& value) {
    const auto pos = value.find('x');
    if (pos == std::string::npos) {
        throw std::runtime_error("invalid size: " + value);
    }
    return {std::stoi(value.substr(0, pos)), std::stoi(value.substr(pos + 1))};
}

std::vector<std::string> split_csv(const std::string& value) {
    std::vector<std::string> out;
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };

        if (arg == "--width") opt.width = std::stoi(need_value("--width"));
        else if (arg == "--height") opt.height = std::stoi(need_value("--height"));
        else if (arg == "--frames") opt.frames = std::stoi(need_value("--frames"));
        else if (arg == "--warmup") opt.warmup = std::stoi(need_value("--warmup"));
        else if (arg == "--out") opt.out = need_value("--out");
        else if (arg == "--mjpeg") opt.mjpeg_path = need_value("--mjpeg");
        else if (arg == "--make-mjpeg") opt.make_mjpeg_path = need_value("--make-mjpeg");
        else if (arg == "--video-frames") opt.video_frames = std::stoi(need_value("--video-frames"));
        else if (arg == "--quick") opt.quick = true;
        else if (arg == "--skip-extra-kernels") opt.skip_extra_kernels = true;
        else if (arg == "--sizes") {
            opt.sizes.clear();
            for (const auto& s : split_csv(need_value("--sizes"))) opt.sizes.push_back(parse_size(s));
        } else if (arg == "--interps") {
            opt.interps.clear();
            for (const auto& s : split_csv(need_value("--interps"))) {
                if (s == "linear") opt.interps.push_back(Interp::Linear);
                else if (s == "nearest") opt.interps.push_back(Interp::Nearest);
                else throw std::runtime_error("unknown interpolation: " + s);
            }
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "resize_benchmark [--quick] [--width 3840] [--height 1920]\n"
                << "                 [--frames 1000] [--warmup 100]\n"
                << "                 [--sizes 1920x960,1280x640,960x480]\n"
                << "                 [--interps linear,nearest] [--out results/benchmark.csv]\n"
                << "                 [--skip-extra-kernels]\n"
                << "                 [--make-mjpeg results/mjpeg_4k.avi --video-frames 120]\n"
                << "                 [--mjpeg results/mjpeg_4k.avi]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    if (opt.quick) {
        opt.frames = 30;
        opt.warmup = 5;
        opt.sizes = {{1920, 960}};
        opt.interps = {Interp::Linear, Interp::Nearest};
    }
    if (opt.frames <= 0 || opt.warmup < 0 || opt.width <= 0 || opt.height <= 0 || opt.video_frames <= 0) {
        throw std::runtime_error("invalid numeric option");
    }
    return opt;
}

Image make_synthetic_rgb(int width, int height) {
    Image img(width, height, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto idx = static_cast<std::size_t>((y * width + x) * 3);
            img.data[idx + 0] = static_cast<std::uint8_t>((x * 255) / std::max(1, width - 1));
            img.data[idx + 1] = static_cast<std::uint8_t>((y * 255) / std::max(1, height - 1));
            img.data[idx + 2] = static_cast<std::uint8_t>((x * 13 + y * 7 + (x ^ y)) & 255);
        }
    }
    return img;
}

void resize_nearest_portable(const Image& src, Image& dst, bool parallel) {
    const double scale_x = static_cast<double>(src.width) / dst.width;
    const double scale_y = static_cast<double>(src.height) / dst.height;

#if HPSC_HAVE_OPENMP
#pragma omp parallel for schedule(static) if(parallel)
#endif
    for (int y = 0; y < dst.height; ++y) {
        const int sy = std::min(src.height - 1, static_cast<int>(y * scale_y));
        for (int x = 0; x < dst.width; ++x) {
            const int sx = std::min(src.width - 1, static_cast<int>(x * scale_x));
            const auto sidx = static_cast<std::size_t>((sy * src.width + sx) * src.channels);
            const auto didx = static_cast<std::size_t>((y * dst.width + x) * dst.channels);
            for (int c = 0; c < src.channels; ++c) dst.data[didx + c] = src.data[sidx + c];
        }
    }
}

void resize_linear_portable(const Image& src, Image& dst, bool parallel) {
    const double scale_x = static_cast<double>(src.width) / dst.width;
    const double scale_y = static_cast<double>(src.height) / dst.height;

#if HPSC_HAVE_OPENMP
#pragma omp parallel for schedule(static) if(parallel)
#endif
    for (int y = 0; y < dst.height; ++y) {
        const double fy = (y + 0.5) * scale_y - 0.5;
        const int y0 = std::max(0, std::min(src.height - 1, static_cast<int>(std::floor(fy))));
        const int y1 = std::min(src.height - 1, y0 + 1);
        const double wy = std::max(0.0, fy - y0);

        for (int x = 0; x < dst.width; ++x) {
            const double fx = (x + 0.5) * scale_x - 0.5;
            const int x0 = std::max(0, std::min(src.width - 1, static_cast<int>(std::floor(fx))));
            const int x1 = std::min(src.width - 1, x0 + 1);
            const double wx = std::max(0.0, fx - x0);
            const auto didx = static_cast<std::size_t>((y * dst.width + x) * dst.channels);

            for (int c = 0; c < src.channels; ++c) {
                const double v00 = src.data[static_cast<std::size_t>((y0 * src.width + x0) * src.channels + c)];
                const double v01 = src.data[static_cast<std::size_t>((y0 * src.width + x1) * src.channels + c)];
                const double v10 = src.data[static_cast<std::size_t>((y1 * src.width + x0) * src.channels + c)];
                const double v11 = src.data[static_cast<std::size_t>((y1 * src.width + x1) * src.channels + c)];
                const double top = v00 + (v01 - v00) * wx;
                const double bot = v10 + (v11 - v10) * wx;
                const int rounded = static_cast<int>(std::lround(top + (bot - top) * wy));
                dst.data[didx + c] = static_cast<std::uint8_t>(std::clamp(rounded, 0, 255));
            }
        }
    }
}

void resize_portable(const Image& src, Image& dst, Interp interp, bool parallel) {
    if (interp == Interp::Nearest) resize_nearest_portable(src, dst, parallel);
    else resize_linear_portable(src, dst, parallel);
}

ErrorStats compare_images(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels || a.data.size() != b.data.size()) {
        throw std::runtime_error("image sizes do not match for comparison");
    }
    double sum = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        const double diff = std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
        sum += diff;
        max_abs = std::max(max_abs, diff);
    }
    return {max_abs, sum / static_cast<double>(a.data.size())};
}

TimeStats summarize(std::vector<double> samples_ms) {
    if (samples_ms.empty()) return {};
    std::sort(samples_ms.begin(), samples_ms.end());
    const double sum = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
    const double avg = sum / samples_ms.size();
    const auto pct = [&](double p) {
        const std::size_t idx = std::min(samples_ms.size() - 1, static_cast<std::size_t>(std::floor(p * (samples_ms.size() - 1))));
        return samples_ms[idx];
    };
    return {avg, pct(0.50), pct(0.95), 1000.0 / avg};
}

#if HPSC_HAVE_CUDA
TimeStats from_cuda_total(const HpscCudaResizeTimings& timings) {
    return {timings.avg_total_ms, timings.p50_total_ms, timings.p95_total_ms,
            timings.avg_total_ms > 0.0 ? 1000.0 / timings.avg_total_ms : 0.0};
}

TimeStats from_cuda_kernel(const HpscCudaResizeTimings& timings) {
    return {timings.avg_kernel_ms, timings.p50_kernel_ms, timings.p95_kernel_ms,
            timings.avg_kernel_ms > 0.0 ? 1000.0 / timings.avg_kernel_ms : 0.0};
}
#endif

template <class Fn>
TimeStats benchmark(int frames, int warmup, Fn&& fn) {
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(frames));
    for (int i = 0; i < warmup + frames; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        if (i >= warmup) {
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    return summarize(std::move(samples));
}

void print_row(const Row& r);

#if HPSC_HAVE_OPENCV_CUDA
void check_cuda_status(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <class Fn>
TimeStats benchmark_opencv_cuda_kernel_event(int frames, int warmup, cv::cuda::Stream& stream, Fn&& fn) {
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(frames));

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda_status(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda_status(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    try {
        cudaStream_t raw_stream = cv::cuda::StreamAccessor::getStream(stream);
        for (int i = 0; i < warmup + frames; ++i) {
            check_cuda_status(cudaEventRecord(start, raw_stream), "cudaEventRecord(start)");
            fn();
            check_cuda_status(cudaEventRecord(stop, raw_stream), "cudaEventRecord(stop)");
            check_cuda_status(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
            if (i >= warmup) {
                float elapsed_ms = 0.0f;
                check_cuda_status(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
                samples.push_back(static_cast<double>(elapsed_ms));
            }
        }
    } catch (...) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        throw;
    }

    check_cuda_status(cudaEventDestroy(start), "cudaEventDestroy(start)");
    check_cuda_status(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
    return summarize(std::move(samples));
}

struct OpenCvCudaResizePlan {
    cv::cuda::GpuMat xmap;
    cv::cuda::GpuMat ymap;
};

OpenCvCudaResizePlan make_opencv_cuda_resize_plan(const Size& src_size, const Size& dst_size) {
    OpenCvCudaResizePlan plan;
    cv::Mat xmap(dst_size.height, dst_size.width, CV_32FC1);
    cv::Mat ymap(dst_size.height, dst_size.width, CV_32FC1);
    const float scale_x = static_cast<float>(src_size.width) / static_cast<float>(dst_size.width);
    const float scale_y = static_cast<float>(src_size.height) / static_cast<float>(dst_size.height);
    for (int y = 0; y < dst_size.height; ++y) {
        float* xrow = xmap.ptr<float>(y);
        float* yrow = ymap.ptr<float>(y);
        const float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        for (int x = 0; x < dst_size.width; ++x) {
            xrow[x] = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            yrow[x] = sy;
        }
    }
    plan.xmap.upload(xmap);
    plan.ymap.upload(ymap);
    return plan;
}

void opencv_cuda_resize_corrected(
    const cv::cuda::GpuMat& src,
    cv::cuda::GpuMat& dst,
    const Size& dst_size,
    Interp interp,
    const OpenCvCudaResizePlan& plan,
    cv::cuda::Stream& stream) {
    if (interp == Interp::Linear) {
        cv::cuda::remap(src, dst, plan.xmap, plan.ymap, cv::INTER_LINEAR, cv::BORDER_REPLICATE, cv::Scalar(), stream);
    } else {
        cv::cuda::resize(src, dst, cv::Size(dst_size.width, dst_size.height), 0.0, 0.0, cv::INTER_NEAREST, stream);
    }
}
#endif

#if HPSC_HAVE_OPENCV
Image mat_to_image(const cv::Mat& mat) {
    if (mat.type() != CV_8UC3 || !mat.isContinuous()) {
        throw std::runtime_error("expected continuous CV_8UC3 Mat");
    }
    Image img(mat.cols, mat.rows, 3);
    std::copy(mat.data, mat.data + img.data.size(), img.data.begin());
    return img;
}

cv::Mat image_to_mat(const Image& img) {
    return cv::Mat(img.height, img.width, CV_8UC3, const_cast<std::uint8_t*>(img.data.data()));
}

void write_synthetic_mjpeg(const Options& opt) {
    const int fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    cv::VideoWriter writer(opt.make_mjpeg_path, fourcc, 60.0, cv::Size(opt.width, opt.height), true);
    if (!writer.isOpened()) {
        throw std::runtime_error("could not open MJPEG writer: " + opt.make_mjpeg_path);
    }

    Image img = make_synthetic_rgb(opt.width, opt.height);
    cv::Mat frame = image_to_mat(img);
    for (int i = 0; i < opt.video_frames; ++i) {
        for (int y = 0; y < img.height; y += 32) {
            for (int x = 0; x < img.width; x += 32) {
                const auto idx = static_cast<std::size_t>((y * img.width + x) * 3 + 2);
                img.data[idx] = static_cast<std::uint8_t>((img.data[idx] + i * 3) & 255);
            }
        }
        writer.write(frame);
    }
    std::cout << "Wrote MJPEG video: " << opt.make_mjpeg_path
              << " (" << opt.video_frames << " frames, " << opt.width << "x" << opt.height << ")\n";
}

std::vector<Row> run_mjpeg_suite(const Options& opt) {
    std::vector<Row> rows;
    if (opt.mjpeg_path.empty()) return rows;

    for (const auto& dst_size : opt.sizes) {
        for (const auto interp : opt.interps) {
            cv::Mat frame;
            cv::Mat resized(dst_size.height, dst_size.width, CV_8UC3);
            cv::VideoCapture cap(opt.mjpeg_path);
            if (!cap.isOpened()) {
                throw std::runtime_error("could not open MJPEG input: " + opt.mjpeg_path);
            }

            auto read_next = [&] {
                if (!cap.read(frame)) {
                    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                    if (!cap.read(frame)) throw std::runtime_error("could not read frame from MJPEG input");
                }
            };

            const auto cpu_decode_resize = benchmark(opt.frames, opt.warmup, [&] {
                read_next();
                cv::resize(frame, resized, cv::Size(dst_size.width, dst_size.height), 0.0, 0.0, opencv_interp(interp));
            });

            Row cpu_row{"mjpeg_decode_resize", interp_name(interp), "opencv_cpu_decode_resize",
                        opt.width, opt.height, dst_size.width, dst_size.height,
                        cpu_decode_resize.avg_ms, cpu_decode_resize.p50_ms, cpu_decode_resize.p95_ms,
                        cpu_decode_resize.fps, 1.0, 0.0, 0.0};
            rows.push_back(cpu_row);
            print_row(cpu_row);

#if HPSC_HAVE_OPENCV_CUDA
            try {
                cv::VideoCapture gpu_cap(opt.mjpeg_path);
                if (!gpu_cap.isOpened()) throw std::runtime_error("could not open MJPEG input for GPU pass");
                cv::cuda::GpuMat d_src;
                cv::cuda::GpuMat d_dst;
                cv::cuda::Stream stream;
                cv::Mat gpu_out(dst_size.height, dst_size.width, CV_8UC3);

                auto gpu_read_next = [&] {
                    if (!gpu_cap.read(frame)) {
                        gpu_cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                        if (!gpu_cap.read(frame)) throw std::runtime_error("could not read frame from MJPEG input");
                    }
                };

                const auto gpu_decode_resize = benchmark(opt.frames, opt.warmup, [&] {
                    gpu_read_next();
                    d_src.upload(frame, stream);
                    cv::cuda::resize(d_src, d_dst, cv::Size(dst_size.width, dst_size.height), 0.0, 0.0, opencv_interp(interp), stream);
                    d_dst.download(gpu_out, stream);
                    stream.waitForCompletion();
                });

                Row gpu_row{"mjpeg_decode_resize", interp_name(interp), "opencv_cuda_decode_resize",
                            opt.width, opt.height, dst_size.width, dst_size.height,
                            gpu_decode_resize.avg_ms, gpu_decode_resize.p50_ms, gpu_decode_resize.p95_ms,
                            gpu_decode_resize.fps, cpu_decode_resize.avg_ms / gpu_decode_resize.avg_ms, 0.0, 0.0};
                rows.push_back(gpu_row);
                print_row(gpu_row);
            } catch (const std::exception& e) {
                std::cerr << "OpenCV CUDA MJPEG pass skipped: " << e.what() << '\n';
            }
#endif
            std::cout << '\n';
        }
    }

    return rows;
}
#endif

void write_csv(const std::string& path, const std::vector<Row>& rows) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("could not open output CSV: " + path);
    f << "scenario,interpolation,implementation,src_width,src_height,dst_width,dst_height,"
      << "avg_ms,p50_ms,p95_ms,fps,speedup,max_abs_error,mean_abs_error\n";
    f << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        f << r.scenario << ','
          << r.interp << ','
          << r.implementation << ','
          << r.src_width << ','
          << r.src_height << ','
          << r.dst_width << ','
          << r.dst_height << ','
          << r.avg_ms << ','
          << r.p50_ms << ','
          << r.p95_ms << ','
          << r.fps << ','
          << r.speedup << ','
          << r.max_abs_error << ','
          << r.mean_abs_error << '\n';
    }
}

void write_overhead_csv(const std::string& path, const std::vector<OverheadRow>& rows) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("could not open overhead CSV: " + path);
    f << "interpolation,src_width,src_height,dst_width,dst_height,h2d_ms,kernel_ms,d2h_ms,sync_ms,total_ms,transfer_sync_pct,kernel_pct\n";
    f << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        const double transfer_sync = r.h2d_ms + r.d2h_ms + r.sync_ms;
        const double transfer_sync_pct = r.total_ms > 0.0 ? transfer_sync / r.total_ms * 100.0 : 0.0;
        const double kernel_pct = r.total_ms > 0.0 ? r.kernel_ms / r.total_ms * 100.0 : 0.0;
        f << r.interp << ','
          << r.src_width << ','
          << r.src_height << ','
          << r.dst_width << ','
          << r.dst_height << ','
          << r.h2d_ms << ','
          << r.kernel_ms << ','
          << r.d2h_ms << ','
          << r.sync_ms << ','
          << r.total_ms << ','
          << transfer_sync_pct << ','
          << kernel_pct << '\n';
    }
}

void write_pipeline_csv(const std::string& path, const std::vector<PipelineRow>& rows) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("could not open pipeline CSV: " + path);
    f << "interpolation,src_width,src_height,dst_width,dst_height,"
      << "serial_total_ms,pipeline_total_ms,serial_fps,pipeline_fps,throughput_gain\n";
    f << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        f << r.interp << ','
          << r.src_width << ','
          << r.src_height << ','
          << r.dst_width << ','
          << r.dst_height << ','
          << r.serial_total_ms << ','
          << r.pipeline_total_ms << ','
          << r.serial_fps << ','
          << r.pipeline_fps << ','
          << r.throughput_gain << '\n';
    }
}

void print_row(const Row& r) {
    std::cout << std::left << std::setw(38) << r.implementation
              << std::setw(10) << r.interp
              << std::setw(12) << (std::to_string(r.dst_width) + "x" + std::to_string(r.dst_height))
              << "avg=" << std::setw(9) << std::fixed << std::setprecision(3) << r.avg_ms
              << "fps=" << std::setw(9) << std::setprecision(1) << r.fps
              << "speedup=" << std::setw(7) << std::setprecision(2) << r.speedup
              << "err(max/mean)=" << std::setprecision(3) << r.max_abs_error << "/" << r.mean_abs_error
              << '\n';
}

std::vector<Row> run_benchmark_suite(const Options& opt) {
    const Image src = make_synthetic_rgb(opt.width, opt.height);
    std::vector<Row> rows;
    std::vector<OverheadRow> overhead_rows;
    std::vector<PipelineRow> pipeline_rows;

    std::cout << "Build features: OpenCV=" << HPSC_HAVE_OPENCV
              << " OpenCV_CUDA=" << HPSC_HAVE_OPENCV_CUDA
              << " OpenMP=" << HPSC_HAVE_OPENMP
              << " Custom_CUDA=" << HPSC_HAVE_CUDA
              << " NPP=" << HPSC_HAVE_NPP << '\n';
#if HPSC_HAVE_CUDA
    HpscCudaDeviceInfo cuda_info{};
    char cuda_err[512] = {};
    const bool cuda_available = hpsc_cuda_get_device_info(&cuda_info, cuda_err, sizeof(cuda_err));
    if (cuda_available) {
        std::cout << "CUDA device: " << cuda_info.name
                  << " sm_" << cuda_info.compute_major << cuda_info.compute_minor
                  << " global_mem=" << (cuda_info.total_global_mem / (1024 * 1024)) << " MiB"
                  << " runtime=" << cuda_info.runtime_version
                  << " driver=" << cuda_info.driver_version << '\n';
    } else {
        std::cerr << "Custom CUDA benchmark disabled at runtime: " << cuda_err << '\n';
    }
#else
    const bool cuda_available = false;
#endif
    std::cout << "Input: " << opt.width << "x" << opt.height
              << " RGB, frames=" << opt.frames << ", warmup=" << opt.warmup << "\n\n";

    for (const auto& dst_size : opt.sizes) {
        for (const auto interp : opt.interps) {
            Image baseline(dst_size.width, dst_size.height, 3);
            double baseline_avg = 0.0;

#if HPSC_HAVE_OPENCV
            cv::Mat cv_src = image_to_mat(src);
            cv::Mat cv_dst(dst_size.height, dst_size.width, CV_8UC3);
            const int old_threads = cv::getNumThreads();
            cv::setNumThreads(1);
            const auto cv_single = benchmark(opt.frames, opt.warmup, [&] {
                cv::resize(cv_src, cv_dst, cv::Size(dst_size.width, dst_size.height), 0.0, 0.0, opencv_interp(interp));
            });
            baseline = mat_to_image(cv_dst);
            baseline_avg = cv_single.avg_ms;
            cv::setNumThreads(old_threads);
            Row cv_single_row{"synthetic_rgb", interp_name(interp), "opencv_cpu_1thread",
                              opt.width, opt.height, dst_size.width, dst_size.height,
                              cv_single.avg_ms, cv_single.p50_ms, cv_single.p95_ms, cv_single.fps,
                              1.0, 0.0, 0.0};
            rows.push_back(cv_single_row);
            print_row(cv_single_row);

            const auto cv_default = benchmark(opt.frames, opt.warmup, [&] {
                cv::resize(cv_src, cv_dst, cv::Size(dst_size.width, dst_size.height), 0.0, 0.0, opencv_interp(interp));
            });
            const auto cv_default_img = mat_to_image(cv_dst);
            const auto cv_default_err = compare_images(baseline, cv_default_img);
            Row cv_default_row{"synthetic_rgb", interp_name(interp), "opencv_cpu_default",
                               opt.width, opt.height, dst_size.width, dst_size.height,
                               cv_default.avg_ms, cv_default.p50_ms, cv_default.p95_ms, cv_default.fps,
                               baseline_avg / cv_default.avg_ms, cv_default_err.max_abs, cv_default_err.mean_abs};
            rows.push_back(cv_default_row);
            print_row(cv_default_row);
#else
            const auto portable_scalar = benchmark(opt.frames, opt.warmup, [&] {
                resize_portable(src, baseline, interp, false);
            });
            baseline_avg = portable_scalar.avg_ms;
            Row scalar_row{"synthetic_rgb", interp_name(interp), "portable_cpu_baseline",
                           opt.width, opt.height, dst_size.width, dst_size.height,
                           portable_scalar.avg_ms, portable_scalar.p50_ms, portable_scalar.p95_ms, portable_scalar.fps,
                           1.0, 0.0, 0.0};
            rows.push_back(scalar_row);
            print_row(scalar_row);
#endif

            Image optimized(dst_size.width, dst_size.height, 3);
            const auto opt_cpu = benchmark(opt.frames, opt.warmup, [&] {
                resize_portable(src, optimized, interp, true);
            });
            const auto opt_err = compare_images(baseline, optimized);
            Row opt_row{"synthetic_rgb", interp_name(interp), "openmp_cpu_custom",
                        opt.width, opt.height, dst_size.width, dst_size.height,
                        opt_cpu.avg_ms, opt_cpu.p50_ms, opt_cpu.p95_ms, opt_cpu.fps,
                        baseline_avg / opt_cpu.avg_ms, opt_err.max_abs, opt_err.mean_abs};
            rows.push_back(opt_row);
            print_row(opt_row);

#if HPSC_HAVE_CUDA
            if (cuda_available) {
                Image cuda_out(dst_size.width, dst_size.height, 3);
                HpscCudaResizeTimings cuda_timings{};
                char cuda_run_err[512] = {};
                const HpscCudaInterp cuda_interp =
                    interp == Interp::Nearest ? HPSC_CUDA_INTERP_NEAREST : HPSC_CUDA_INTERP_LINEAR;

                if (hpsc_cuda_resize_u8_rgb(src.data.data(), src.width, src.height,
                                            cuda_out.data.data(), cuda_out.width, cuda_out.height,
                                            cuda_interp, opt.frames, opt.warmup,
                                            &cuda_timings, cuda_run_err, sizeof(cuda_run_err))) {
                    const auto cuda_err_stats = compare_images(baseline, cuda_out);
                    const auto cuda_total = from_cuda_total(cuda_timings);
                    Row cuda_total_row{"synthetic_rgb", interp_name(interp), "cuda_custom_total",
                                        opt.width, opt.height, dst_size.width, dst_size.height,
                                        cuda_total.avg_ms, cuda_total.p50_ms, cuda_total.p95_ms, cuda_total.fps,
                                        baseline_avg / cuda_total.avg_ms,
                                        cuda_err_stats.max_abs, cuda_err_stats.mean_abs};
                    rows.push_back(cuda_total_row);
                    print_row(cuda_total_row);

                    const auto cuda_kernel = from_cuda_kernel(cuda_timings);
                    Row cuda_kernel_row{"synthetic_rgb", interp_name(interp), "cuda_custom_kernel_only",
                                         opt.width, opt.height, dst_size.width, dst_size.height,
                                         cuda_kernel.avg_ms, cuda_kernel.p50_ms, cuda_kernel.p95_ms, cuda_kernel.fps,
                                         baseline_avg / cuda_kernel.avg_ms,
                                         cuda_err_stats.max_abs, cuda_err_stats.mean_abs};
                    rows.push_back(cuda_kernel_row);
                    print_row(cuda_kernel_row);

                    const int batched_batches = std::max(10, std::min(opt.frames, 40));
                    const int batched_warmup = std::max(3, std::min(opt.warmup, 20));
                    constexpr int kLaunchesPerBatch = 64;

                    if (!opt.skip_extra_kernels) {
                        Image cuda_batched_out(dst_size.width, dst_size.height, 3);
                        HpscCudaResizeTimings batched_timings{};
                        std::fill(std::begin(cuda_run_err), std::end(cuda_run_err), '\0');
                        if (hpsc_cuda_resize_batched_kernel_u8_rgb(
                                src.data.data(), src.width, src.height,
                                cuda_batched_out.data.data(), cuda_batched_out.width, cuda_batched_out.height,
                                cuda_interp, batched_batches, batched_warmup, kLaunchesPerBatch,
                                &batched_timings, cuda_run_err, sizeof(cuda_run_err))) {
                            const auto batched_err = compare_images(baseline, cuda_batched_out);
                            const auto batched_kernel = from_cuda_kernel(batched_timings);
                            Row batched_row{"synthetic_rgb", interp_name(interp), "cuda_custom_kernel_batched",
                                             opt.width, opt.height, dst_size.width, dst_size.height,
                                             batched_kernel.avg_ms, batched_kernel.p50_ms, batched_kernel.p95_ms,
                                             batched_kernel.fps,
                                             baseline_avg / batched_kernel.avg_ms,
                                             batched_err.max_abs, batched_err.mean_abs};
                            rows.push_back(batched_row);
                            print_row(batched_row);
                        } else {
                            std::cerr << "Custom CUDA batched resize skipped: " << cuda_run_err << '\n';
                        }
                    }

                    if (!opt.skip_extra_kernels) {
                        Image cuda_texture_out(dst_size.width, dst_size.height, 3);
                        HpscCudaResizeTimings texture_timings{};
                        std::fill(std::begin(cuda_run_err), std::end(cuda_run_err), '\0');
                        if (hpsc_cuda_resize_texture_kernel_u8_rgb(
                                src.data.data(), src.width, src.height,
                                cuda_texture_out.data.data(), cuda_texture_out.width, cuda_texture_out.height,
                                cuda_interp, opt.frames, opt.warmup,
                                &texture_timings, cuda_run_err, sizeof(cuda_run_err))) {
                            const auto texture_err = compare_images(baseline, cuda_texture_out);
                            const auto texture_kernel = from_cuda_kernel(texture_timings);
                            Row texture_row{"synthetic_rgb", interp_name(interp), "cuda_texture_kernel_only",
                                            opt.width, opt.height, dst_size.width, dst_size.height,
                                            texture_kernel.avg_ms, texture_kernel.p50_ms, texture_kernel.p95_ms,
                                            texture_kernel.fps,
                                            baseline_avg / texture_kernel.avg_ms,
                                            texture_err.max_abs, texture_err.mean_abs};
                            rows.push_back(texture_row);
                            print_row(texture_row);
                        } else {
                            std::cerr << "CUDA texture resize skipped: " << cuda_run_err << '\n';
                        }

                        Image cuda_texture_batched_out(dst_size.width, dst_size.height, 3);
                        HpscCudaResizeTimings texture_batched_timings{};
                        std::fill(std::begin(cuda_run_err), std::end(cuda_run_err), '\0');
                        if (hpsc_cuda_resize_texture_batched_kernel_u8_rgb(
                                src.data.data(), src.width, src.height,
                                cuda_texture_batched_out.data.data(), cuda_texture_batched_out.width, cuda_texture_batched_out.height,
                                cuda_interp, batched_batches, batched_warmup, kLaunchesPerBatch,
                                &texture_batched_timings, cuda_run_err, sizeof(cuda_run_err))) {
                            const auto texture_batched_err = compare_images(baseline, cuda_texture_batched_out);
                            const auto texture_batched_kernel = from_cuda_kernel(texture_batched_timings);
                            Row texture_batched_row{"synthetic_rgb", interp_name(interp), "cuda_texture_kernel_batched",
                                                    opt.width, opt.height, dst_size.width, dst_size.height,
                                                    texture_batched_kernel.avg_ms,
                                                    texture_batched_kernel.p50_ms,
                                                    texture_batched_kernel.p95_ms,
                                                    texture_batched_kernel.fps,
                                                    baseline_avg / texture_batched_kernel.avg_ms,
                                                    texture_batched_err.max_abs,
                                                    texture_batched_err.mean_abs};
                            rows.push_back(texture_batched_row);
                            print_row(texture_batched_row);
                        } else {
                            std::cerr << "CUDA texture batched resize skipped: " << cuda_run_err << '\n';
                        }
                    }
                    overhead_rows.push_back({
                        interp_name(interp),
                        opt.width,
                        opt.height,
                        dst_size.width,
                        dst_size.height,
                        cuda_timings.avg_h2d_ms,
                        cuda_timings.avg_kernel_ms,
                        cuda_timings.avg_d2h_ms,
                        cuda_timings.avg_sync_ms,
                        cuda_timings.avg_total_ms,
                    });

                    Image cuda_pipeline_out(dst_size.width, dst_size.height, 3);
                    HpscCudaResizeTimings pipeline_timings{};
                    const int pipeline_frames = std::max(60, std::min(opt.frames, 120));
                    const int pipeline_warmup = std::max(10, std::min(opt.warmup, 20));
                    if (hpsc_cuda_resize_pipeline_u8_rgb(src.data.data(), src.width, src.height,
                                                         cuda_pipeline_out.data.data(),
                                                         cuda_pipeline_out.width,
                                                         cuda_pipeline_out.height,
                                                         cuda_interp, pipeline_frames, pipeline_warmup,
                                                         &pipeline_timings,
                                                         cuda_run_err, sizeof(cuda_run_err))) {
                        const auto pipeline_err = compare_images(baseline, cuda_pipeline_out);
                        const auto pipeline_total = from_cuda_total(pipeline_timings);
                        Row pipeline_row{"synthetic_rgb", interp_name(interp), "cuda_custom_pipeline_total",
                                         opt.width, opt.height, dst_size.width, dst_size.height,
                                         pipeline_total.avg_ms, pipeline_total.p50_ms, pipeline_total.p95_ms,
                                         pipeline_total.fps,
                                         baseline_avg / pipeline_total.avg_ms,
                                         pipeline_err.max_abs, pipeline_err.mean_abs};
                        rows.push_back(pipeline_row);
                        print_row(pipeline_row);
                        pipeline_rows.push_back({
                            interp_name(interp),
                            opt.width,
                            opt.height,
                            dst_size.width,
                            dst_size.height,
                            cuda_total.avg_ms,
                            pipeline_total.avg_ms,
                            cuda_total.fps,
                            pipeline_total.fps,
                            pipeline_total.avg_ms > 0.0 ? cuda_total.avg_ms / pipeline_total.avg_ms : 0.0,
                        });
                    } else {
                        std::cerr << "Custom CUDA pipeline resize skipped: " << cuda_run_err << '\n';
                    }
                } else {
                    std::cerr << "Custom CUDA resize skipped: " << cuda_run_err << '\n';
                }

#if HPSC_HAVE_NPP
                Image npp_out(dst_size.width, dst_size.height, 3);
                HpscCudaResizeTimings npp_timings{};
                std::fill(std::begin(cuda_run_err), std::end(cuda_run_err), '\0');
                if (hpsc_npp_resize_u8_rgb(src.data.data(), src.width, src.height,
                                           npp_out.data.data(), npp_out.width, npp_out.height,
                                           cuda_interp, opt.frames, opt.warmup,
                                           &npp_timings, cuda_run_err, sizeof(cuda_run_err))) {
                    const auto npp_err_stats = compare_images(baseline, npp_out);
                    const auto npp_total = from_cuda_total(npp_timings);
                    Row npp_total_row{"synthetic_rgb", interp_name(interp), "npp_cuda_total",
                                      opt.width, opt.height, dst_size.width, dst_size.height,
                                      npp_total.avg_ms, npp_total.p50_ms, npp_total.p95_ms, npp_total.fps,
                                      baseline_avg / npp_total.avg_ms,
                                      npp_err_stats.max_abs, npp_err_stats.mean_abs};
                    rows.push_back(npp_total_row);
                    print_row(npp_total_row);

                    const auto npp_kernel = from_cuda_kernel(npp_timings);
                    Row npp_kernel_row{"synthetic_rgb", interp_name(interp), "npp_cuda_kernel_only",
                                       opt.width, opt.height, dst_size.width, dst_size.height,
                                       npp_kernel.avg_ms, npp_kernel.p50_ms, npp_kernel.p95_ms, npp_kernel.fps,
                                       baseline_avg / npp_kernel.avg_ms,
                                       npp_err_stats.max_abs, npp_err_stats.mean_abs};
                    rows.push_back(npp_kernel_row);
                    print_row(npp_kernel_row);
                } else {
                    std::cerr << "NPP CUDA resize skipped: " << cuda_run_err << '\n';
                }
#endif
            }
#endif

#if HPSC_HAVE_OPENCV && HPSC_HAVE_OPENCV_CUDA
            try {
                cv::Mat cv_gpu_out(dst_size.height, dst_size.width, CV_8UC3);
                cv::cuda::GpuMat d_src;
                cv::cuda::GpuMat d_dst(dst_size.height, dst_size.width, CV_8UC3);
                cv::cuda::Stream stream;
                const OpenCvCudaResizePlan cuda_resize_plan = make_opencv_cuda_resize_plan({opt.width, opt.height}, dst_size);
                const auto gpu_total = benchmark(opt.frames, opt.warmup, [&] {
                    d_src.upload(cv_src, stream);
                    opencv_cuda_resize_corrected(d_src, d_dst, dst_size, interp, cuda_resize_plan, stream);
                    d_dst.download(cv_gpu_out, stream);
                    stream.waitForCompletion();
                });
                const auto gpu_img = mat_to_image(cv_gpu_out);
                const auto gpu_err = compare_images(baseline, gpu_img);
                Row gpu_row{"synthetic_rgb", interp_name(interp), "opencv_cuda_total",
                            opt.width, opt.height, dst_size.width, dst_size.height,
                            gpu_total.avg_ms, gpu_total.p50_ms, gpu_total.p95_ms, gpu_total.fps,
                            baseline_avg / gpu_total.avg_ms, gpu_err.max_abs, gpu_err.mean_abs};
                rows.push_back(gpu_row);
                print_row(gpu_row);

                d_src.upload(cv_src);
                const auto gpu_kernel = benchmark_opencv_cuda_kernel_event(opt.frames, opt.warmup, stream, [&] {
                    opencv_cuda_resize_corrected(d_src, d_dst, dst_size, interp, cuda_resize_plan, stream);
                });
                Row gpu_kernel_row{"synthetic_rgb", interp_name(interp), "opencv_cuda_kernel_only",
                                   opt.width, opt.height, dst_size.width, dst_size.height,
                                   gpu_kernel.avg_ms, gpu_kernel.p50_ms, gpu_kernel.p95_ms, gpu_kernel.fps,
                                   baseline_avg / gpu_kernel.avg_ms, gpu_err.max_abs, gpu_err.mean_abs};
                rows.push_back(gpu_kernel_row);
                print_row(gpu_kernel_row);
            } catch (const cv::Exception& e) {
                std::cerr << "OpenCV CUDA skipped: " << e.what() << '\n';
            }
#endif
            std::cout << '\n';
        }
    }

#if HPSC_HAVE_OPENCV
    if (!opt.mjpeg_path.empty()) {
        std::cout << "MJPEG input: " << opt.mjpeg_path << "\n\n";
        auto video_rows = run_mjpeg_suite(opt);
        rows.insert(rows.end(), video_rows.begin(), video_rows.end());
    }
#else
    if (!opt.mjpeg_path.empty()) {
        std::cerr << "MJPEG benchmark skipped because this build does not include OpenCV.\n";
    }
#endif

    if (!overhead_rows.empty()) {
        write_overhead_csv("results/overhead_breakdown.csv", overhead_rows);
    }
    if (!pipeline_rows.empty()) {
        write_pipeline_csv("results/pipeline_breakdown.csv", pipeline_rows);
    }
    return rows;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_args(argc, argv);
#if HPSC_HAVE_OPENCV
        if (!opt.make_mjpeg_path.empty()) {
            write_synthetic_mjpeg(opt);
            if (opt.mjpeg_path.empty()) return 0;
        }
#else
        if (!opt.make_mjpeg_path.empty()) {
            throw std::runtime_error("--make-mjpeg requires an OpenCV build");
        }
#endif
        const auto rows = run_benchmark_suite(opt);
        write_csv(opt.out, rows);
        std::cout << "Wrote CSV: " << opt.out << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
