#include "cuda_resize.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>

#ifndef HPSC_HAVE_NPP
#define HPSC_HAVE_NPP 0
#endif

#if HPSC_HAVE_NPP
#include <nppcore.h>
#include <nppi.h>
#include <nppi_geometry_transforms.h>
#endif

namespace {

void set_error(char* err, std::size_t err_len, const char* prefix, cudaError_t code) {
    if (!err || err_len == 0) return;
    std::snprintf(err, err_len, "%s: %s (%d)", prefix, cudaGetErrorString(code), static_cast<int>(code));
}

void set_error_text(char* err, std::size_t err_len, const char* text) {
    if (!err || err_len == 0) return;
    std::snprintf(err, err_len, "%s", text);
}

#if HPSC_HAVE_NPP
void set_npp_error(char* err, std::size_t err_len, const char* prefix, NppStatus status) {
    if (!err || err_len == 0) return;
    std::snprintf(err, err_len, "%s: NppStatus=%d", prefix, static_cast<int>(status));
}
#endif

struct EventPair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    bool create(char* err, std::size_t err_len) {
        cudaError_t code = cudaEventCreate(&start);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventCreate(start) failed", code);
            return false;
        }
        code = cudaEventCreate(&stop);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventCreate(stop) failed", code);
            return false;
        }
        return true;
    }

    ~EventPair() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
};

struct CudaBuffer {
    std::uint8_t* ptr = nullptr;

    bool allocate(std::size_t bytes, char* err, std::size_t err_len, const char* name) {
        cudaError_t code = cudaMalloc(&ptr, bytes);
        if (code != cudaSuccess) {
            char prefix[128] = {};
            std::snprintf(prefix, sizeof(prefix), "cudaMalloc(%s) failed", name);
            set_error(err, err_len, prefix, code);
            return false;
        }
        return true;
    }

    ~CudaBuffer() {
        if (ptr) cudaFree(ptr);
    }
};

struct HostPinnedBuffer {
    std::uint8_t* ptr = nullptr;

    bool allocate(std::size_t bytes, char* err, std::size_t err_len, const char* name) {
        cudaError_t code = cudaMallocHost(&ptr, bytes);
        if (code != cudaSuccess) {
            char prefix[128] = {};
            std::snprintf(prefix, sizeof(prefix), "cudaMallocHost(%s) failed", name);
            set_error(err, err_len, prefix, code);
            return false;
        }
        return true;
    }

    ~HostPinnedBuffer() {
        if (ptr) cudaFreeHost(ptr);
    }
};

void summarize_one(std::vector<float>& samples, double& avg, double& p50, double& p95) {
    if (samples.empty()) return;
    std::sort(samples.begin(), samples.end());
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    avg = sum / static_cast<double>(samples.size());
    const auto pct = [&](double p) {
        const std::size_t idx = std::min(samples.size() - 1, static_cast<std::size_t>(p * (samples.size() - 1)));
        return static_cast<double>(samples[idx]);
    };
    p50 = pct(0.50);
    p95 = pct(0.95);
}

HpscCudaResizeTimings summarize_timings(
    std::vector<float> total_ms,
    std::vector<float> kernel_ms,
    std::vector<float> h2d_ms,
    std::vector<float> d2h_ms,
    std::vector<float> sync_ms) {
    HpscCudaResizeTimings out;
    summarize_one(total_ms, out.avg_total_ms, out.p50_total_ms, out.p95_total_ms);
    summarize_one(kernel_ms, out.avg_kernel_ms, out.p50_kernel_ms, out.p95_kernel_ms);
    summarize_one(h2d_ms, out.avg_h2d_ms, out.p50_h2d_ms, out.p95_h2d_ms);
    summarize_one(d2h_ms, out.avg_d2h_ms, out.p50_d2h_ms, out.p95_d2h_ms);
    summarize_one(sync_ms, out.avg_sync_ms, out.p50_sync_ms, out.p95_sync_ms);
    return out;
}

/*
HpscCudaResizeTimings summarize_timings(std::vector<float> total_ms, std::vector<float> kernel_ms) {
    auto summarize_one = [](std::vector<float>& samples, double& avg, double& p50, double& p95) {
        if (samples.empty()) return;
        std::sort(samples.begin(), samples.end());
        const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
        avg = sum / static_cast<double>(samples.size());
        const auto pct = [&](double p) {
            const std::size_t idx = std::min(samples.size() - 1, static_cast<std::size_t>(p * (samples.size() - 1)));
            return static_cast<double>(samples[idx]);
        };
        p50 = pct(0.50);
        p95 = pct(0.95);
    };

    HpscCudaResizeTimings out;
    summarize_one(total_ms, out.avg_total_ms, out.p50_total_ms, out.p95_total_ms);
    summarize_one(kernel_ms, out.avg_kernel_ms, out.p50_kernel_ms, out.p95_kernel_ms);
    return out;
}
*/

__global__ void resize_nearest_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    int src_height,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height,
    float scale_x,
    float scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    const int sx = min(src_width - 1, static_cast<int>(static_cast<float>(x) * scale_x));
    const int sy = min(src_height - 1, static_cast<int>(static_cast<float>(y) * scale_y));

    const int sidx = (sy * src_width + sx) * 3;
    const int didx = (y * dst_width + x) * 3;
    dst[didx + 0] = src[sidx + 0];
    dst[didx + 1] = src[sidx + 1];
    dst[didx + 2] = src[sidx + 2];
}

__global__ void resize_linear_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    int src_height,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height,
    float scale_x,
    float scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    const float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
    const float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;

    const int x0 = max(0, min(src_width - 1, static_cast<int>(floorf(fx))));
    const int y0 = max(0, min(src_height - 1, static_cast<int>(floorf(fy))));
    const int x1 = min(src_width - 1, x0 + 1);
    const int y1 = min(src_height - 1, y0 + 1);
    const float wx = fmaxf(0.0f, fx - static_cast<float>(x0));
    const float wy = fmaxf(0.0f, fy - static_cast<float>(y0));

    const int didx = (y * dst_width + x) * 3;
    for (int c = 0; c < 3; ++c) {
        const float v00 = static_cast<float>(src[(y0 * src_width + x0) * 3 + c]);
        const float v01 = static_cast<float>(src[(y0 * src_width + x1) * 3 + c]);
        const float v10 = static_cast<float>(src[(y1 * src_width + x0) * 3 + c]);
        const float v11 = static_cast<float>(src[(y1 * src_width + x1) * 3 + c]);
        const float top = fmaf(v01 - v00, wx, v00);
        const float bot = fmaf(v11 - v10, wx, v10);
        const int rounded = __float2int_rn(fmaf(bot - top, wy, top));
        dst[didx + c] = static_cast<std::uint8_t>(min(255, max(0, rounded)));
    }
}

__global__ void resize_nearest_int_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height,
    int scale_x,
    int scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    const int sx = x * scale_x;
    const int sy = y * scale_y;
    reinterpret_cast<uchar3*>(dst)[y * dst_width + x] =
        reinterpret_cast<const uchar3*>(src)[sy * src_width + sx];
}

template <int SCALE>
__global__ void resize_nearest_scale_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    reinterpret_cast<uchar3*>(dst)[y * dst_width + x] =
        reinterpret_cast<const uchar3*>(src)[(y * SCALE) * src_width + x * SCALE];
}

__global__ void resize_linear_int_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    int src_height,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height,
    int scale_x,
    int scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    const int sx0 = min(src_width - 1, x * scale_x + (scale_x - 1) / 2);
    const int sy0 = min(src_height - 1, y * scale_y + (scale_y - 1) / 2);
    if ((scale_x & 1) && (scale_y & 1)) {
        reinterpret_cast<uchar3*>(dst)[y * dst_width + x] =
            reinterpret_cast<const uchar3*>(src)[sy0 * src_width + sx0];
        return;
    }
    const int sx1 = min(src_width - 1, sx0 + 1);
    const int sy1 = min(src_height - 1, sy0 + 1);

    const uchar3 v00 = reinterpret_cast<const uchar3*>(src)[sy0 * src_width + sx0];
    const uchar3 v01 = reinterpret_cast<const uchar3*>(src)[sy0 * src_width + sx1];
    const uchar3 v10 = reinterpret_cast<const uchar3*>(src)[sy1 * src_width + sx0];
    const uchar3 v11 = reinterpret_cast<const uchar3*>(src)[sy1 * src_width + sx1];
    uchar3 out;
    out.x = static_cast<unsigned char>((static_cast<int>(v00.x) + static_cast<int>(v01.x) +
                                        static_cast<int>(v10.x) + static_cast<int>(v11.x) + 2) >> 2);
    out.y = static_cast<unsigned char>((static_cast<int>(v00.y) + static_cast<int>(v01.y) +
                                        static_cast<int>(v10.y) + static_cast<int>(v11.y) + 2) >> 2);
    out.z = static_cast<unsigned char>((static_cast<int>(v00.z) + static_cast<int>(v01.z) +
                                        static_cast<int>(v10.z) + static_cast<int>(v11.z) + 2) >> 2);
    reinterpret_cast<uchar3*>(dst)[y * dst_width + x] = out;
}

__device__ __forceinline__ void write_linear_2x_pixel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int x,
    int y) {
    const int sx = x << 1;
    const int sy = y << 1;
    const int src_stride = src_width * 3;
    const int s00 = sy * src_stride + sx * 3;
    const int s10 = s00 + src_stride;
    const int didx = (y * dst_width + x) * 3;

    dst[didx + 0] = static_cast<std::uint8_t>(
        (static_cast<int>(src[s00 + 0]) + static_cast<int>(src[s00 + 3]) +
         static_cast<int>(src[s10 + 0]) + static_cast<int>(src[s10 + 3]) + 2) >> 2);
    dst[didx + 1] = static_cast<std::uint8_t>(
        (static_cast<int>(src[s00 + 1]) + static_cast<int>(src[s00 + 4]) +
         static_cast<int>(src[s10 + 1]) + static_cast<int>(src[s10 + 4]) + 2) >> 2);
    dst[didx + 2] = static_cast<std::uint8_t>(
        (static_cast<int>(src[s00 + 2]) + static_cast<int>(src[s00 + 5]) +
         static_cast<int>(src[s10 + 2]) + static_cast<int>(src[s10 + 5]) + 2) >> 2);
}

__global__ void resize_linear_2x_pair_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height) {
    const int pair_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int x = pair_x << 1;
    if (x >= dst_width || y >= dst_height) return;

    write_linear_2x_pixel(src, src_width, dst, dst_width, x, y);
    if (x + 1 < dst_width) {
        write_linear_2x_pixel(src, src_width, dst, dst_width, x + 1, y);
    }
}

template <int SCALE>
__global__ void resize_linear_odd_scale_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    constexpr int offset = SCALE / 2;
    reinterpret_cast<uchar3*>(dst)[y * dst_width + x] =
        reinterpret_cast<const uchar3*>(src)[(y * SCALE + offset) * src_width + x * SCALE + offset];
}

template <int SCALE>
__global__ void resize_linear_even_scale_kernel(
    const std::uint8_t* __restrict__ src,
    int src_width,
    std::uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    constexpr int offset = (SCALE - 2) / 2;
    const int sx0 = x * SCALE + offset;
    const int sy0 = y * SCALE + offset;
    const uchar3 v00 = reinterpret_cast<const uchar3*>(src)[sy0 * src_width + sx0];
    const uchar3 v01 = reinterpret_cast<const uchar3*>(src)[sy0 * src_width + sx0 + 1];
    const uchar3 v10 = reinterpret_cast<const uchar3*>(src)[(sy0 + 1) * src_width + sx0];
    const uchar3 v11 = reinterpret_cast<const uchar3*>(src)[(sy0 + 1) * src_width + sx0 + 1];
    uchar3 out;
    out.x = static_cast<unsigned char>((static_cast<int>(v00.x) + static_cast<int>(v01.x) +
                                        static_cast<int>(v10.x) + static_cast<int>(v11.x) + 2) >> 2);
    out.y = static_cast<unsigned char>((static_cast<int>(v00.y) + static_cast<int>(v01.y) +
                                        static_cast<int>(v10.y) + static_cast<int>(v11.y) + 2) >> 2);
    out.z = static_cast<unsigned char>((static_cast<int>(v00.z) + static_cast<int>(v01.z) +
                                        static_cast<int>(v10.z) + static_cast<int>(v11.z) + 2) >> 2);
    reinterpret_cast<uchar3*>(dst)[y * dst_width + x] = out;
}

void launch_resize(
    const std::uint8_t* d_src,
    int src_width,
    int src_height,
    std::uint8_t* d_dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    cudaStream_t stream) {
    const dim3 block(64, 4);
    const dim3 grid((dst_width + block.x - 1) / block.x, (dst_height + block.y - 1) / block.y);
    const float scale_x = static_cast<float>(src_width) / static_cast<float>(dst_width);
    const float scale_y = static_cast<float>(src_height) / static_cast<float>(dst_height);
    const bool int_scale = src_width % dst_width == 0 && src_height % dst_height == 0;
    const int iscale_x = int_scale ? src_width / dst_width : 0;
    const int iscale_y = int_scale ? src_height / dst_height : 0;
    if (int_scale && iscale_x >= 2 && iscale_y >= 2) {
        if (interp == HPSC_CUDA_INTERP_NEAREST) {
            if (iscale_x == 2 && iscale_y == 2) {
                resize_nearest_scale_kernel<2><<<grid, block, 0, stream>>>(
                    d_src, src_width, d_dst, dst_width, dst_height);
            } else if (iscale_x == 3 && iscale_y == 3) {
                resize_nearest_scale_kernel<3><<<grid, block, 0, stream>>>(
                    d_src, src_width, d_dst, dst_width, dst_height);
            } else if (iscale_x == 4 && iscale_y == 4) {
                resize_nearest_scale_kernel<4><<<grid, block, 0, stream>>>(
                    d_src, src_width, d_dst, dst_width, dst_height);
            } else {
                resize_nearest_int_kernel<<<grid, block, 0, stream>>>(
                    d_src, src_width, d_dst, dst_width, dst_height, iscale_x, iscale_y);
            }
        } else if (iscale_x == 2 && iscale_y == 2) {
            const dim3 pair_grid(((dst_width + 1) / 2 + block.x - 1) / block.x,
                                 (dst_height + block.y - 1) / block.y);
            resize_linear_2x_pair_kernel<<<pair_grid, block, 0, stream>>>(
                d_src, src_width, d_dst, dst_width, dst_height);
        } else if (iscale_x == 3 && iscale_y == 3) {
            resize_linear_odd_scale_kernel<3><<<grid, block, 0, stream>>>(
                d_src, src_width, d_dst, dst_width, dst_height);
        } else if (iscale_x == 4 && iscale_y == 4) {
            resize_linear_even_scale_kernel<4><<<grid, block, 0, stream>>>(
                d_src, src_width, d_dst, dst_width, dst_height);
        } else {
            resize_linear_int_kernel<<<grid, block, 0, stream>>>(
                d_src, src_width, src_height, d_dst, dst_width, dst_height, iscale_x, iscale_y);
        }
        return;
    }
    if (interp == HPSC_CUDA_INTERP_NEAREST) {
        resize_nearest_kernel<<<grid, block, 0, stream>>>(
            d_src, src_width, src_height, d_dst, dst_width, dst_height, scale_x, scale_y);
    } else {
        resize_linear_kernel<<<grid, block, 0, stream>>>(
            d_src, src_width, src_height, d_dst, dst_width, dst_height, scale_x, scale_y);
    }
}

__global__ void rgb_to_rgba_kernel(
    const std::uint8_t* __restrict__ src,
    uchar4* __restrict__ dst,
    int width,
    int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = y * width + x;
    const int sidx = idx * 3;
    dst[idx] = make_uchar4(src[sidx + 0], src[sidx + 1], src[sidx + 2], 255);
}

__global__ void rgba_to_rgb_kernel(
    const uchar4* __restrict__ src,
    std::uint8_t* __restrict__ dst,
    int width,
    int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = y * width + x;
    const uchar4 v = src[idx];
    const int didx = idx * 3;
    dst[didx + 0] = v.x;
    dst[didx + 1] = v.y;
    dst[didx + 2] = v.z;
}

template <int SCALE>
__global__ void resize_rgba_nearest_scale_kernel(
    const uchar4* __restrict__ src,
    int src_width,
    uchar4* __restrict__ dst,
    int dst_width,
    int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;
    dst[y * dst_width + x] = src[(y * SCALE) * src_width + x * SCALE];
}

template <int SCALE>
__global__ void resize_rgba_linear_odd_scale_kernel(
    const uchar4* __restrict__ src,
    int src_width,
    uchar4* __restrict__ dst,
    int dst_width,
    int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;
    constexpr int offset = SCALE / 2;
    dst[y * dst_width + x] = src[(y * SCALE + offset) * src_width + x * SCALE + offset];
}

template <int SCALE>
__global__ void resize_rgba_linear_even_scale_kernel(
    const uchar4* __restrict__ src,
    int src_width,
    uchar4* __restrict__ dst,
    int dst_width,
    int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    constexpr int offset = (SCALE - 2) / 2;
    const int sx0 = x * SCALE + offset;
    const int sy0 = y * SCALE + offset;
    const uchar4 v00 = src[sy0 * src_width + sx0];
    const uchar4 v01 = src[sy0 * src_width + sx0 + 1];
    const uchar4 v10 = src[(sy0 + 1) * src_width + sx0];
    const uchar4 v11 = src[(sy0 + 1) * src_width + sx0 + 1];
    dst[y * dst_width + x] = make_uchar4(
        static_cast<unsigned char>((static_cast<int>(v00.x) + static_cast<int>(v01.x) +
                                    static_cast<int>(v10.x) + static_cast<int>(v11.x) + 2) >> 2),
        static_cast<unsigned char>((static_cast<int>(v00.y) + static_cast<int>(v01.y) +
                                    static_cast<int>(v10.y) + static_cast<int>(v11.y) + 2) >> 2),
        static_cast<unsigned char>((static_cast<int>(v00.z) + static_cast<int>(v01.z) +
                                    static_cast<int>(v10.z) + static_cast<int>(v11.z) + 2) >> 2),
        255);
}

void launch_rgba_resize(
    const uchar4* d_src,
    int src_width,
    int src_height,
    uchar4* d_dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    cudaStream_t stream) {
    const dim3 block(128, 2);
    const dim3 grid((dst_width + block.x - 1) / block.x, (dst_height + block.y - 1) / block.y);
    const bool int_scale = src_width % dst_width == 0 && src_height % dst_height == 0;
    const int iscale_x = int_scale ? src_width / dst_width : 0;
    const int iscale_y = int_scale ? src_height / dst_height : 0;
    if (!int_scale || iscale_x != iscale_y || iscale_x < 2) {
        launch_resize(reinterpret_cast<const std::uint8_t*>(d_src), src_width, src_height,
                      reinterpret_cast<std::uint8_t*>(d_dst), dst_width, dst_height, interp, stream);
        return;
    }
    if (interp == HPSC_CUDA_INTERP_NEAREST) {
        if (iscale_x == 2) resize_rgba_nearest_scale_kernel<2><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
        else if (iscale_x == 3) resize_rgba_nearest_scale_kernel<3><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
        else if (iscale_x == 4) resize_rgba_nearest_scale_kernel<4><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
        else resize_rgba_nearest_scale_kernel<2><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
    } else {
        if (iscale_x == 2) resize_rgba_linear_even_scale_kernel<2><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
        else if (iscale_x == 3) resize_rgba_linear_odd_scale_kernel<3><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
        else if (iscale_x == 4) resize_rgba_linear_even_scale_kernel<4><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
        else resize_rgba_linear_even_scale_kernel<2><<<grid, block, 0, stream>>>(d_src, src_width, d_dst, dst_width, dst_height);
    }
}

__global__ void resize_texture_kernel(
    cudaTextureObject_t tex,
    uchar4* __restrict__ dst,
    int dst_width,
    int dst_height,
    float scale_x,
    float scale_y,
    int nearest) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_width || y >= dst_height) return;

    float tx;
    float ty;
    if (nearest) {
        tx = floorf(static_cast<float>(x) * scale_x) + 0.5f;
        ty = floorf(static_cast<float>(y) * scale_y) + 0.5f;
    } else {
        // Unnormalized CUDA texture coordinates address texel centers at i + 0.5.
        // This matches OpenCV's half-pixel linear resize mapping.
        tx = (static_cast<float>(x) + 0.5f) * scale_x;
        ty = (static_cast<float>(y) + 0.5f) * scale_y;
    }
    const float4 v = tex2D<float4>(tex, tx, ty);
    dst[y * dst_width + x] = make_uchar4(
        static_cast<unsigned char>(min(255, max(0, __float2int_rn(v.x * 255.0f)))),
        static_cast<unsigned char>(min(255, max(0, __float2int_rn(v.y * 255.0f)))),
        static_cast<unsigned char>(min(255, max(0, __float2int_rn(v.z * 255.0f)))),
        255);
}

bool create_rgba_texture(
    const CudaBuffer& d_src_rgba,
    int src_width,
    int src_height,
    HpscCudaInterp interp,
    cudaTextureObject_t* tex,
    char* err,
    std::size_t err_len) {
    cudaResourceDesc res{};
    res.resType = cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr = d_src_rgba.ptr;
    res.res.pitch2D.desc = cudaCreateChannelDesc<uchar4>();
    res.res.pitch2D.width = static_cast<std::size_t>(src_width);
    res.res.pitch2D.height = static_cast<std::size_t>(src_height);
    res.res.pitch2D.pitchInBytes = static_cast<std::size_t>(src_width) * sizeof(uchar4);

    cudaTextureDesc desc{};
    desc.addressMode[0] = cudaAddressModeClamp;
    desc.addressMode[1] = cudaAddressModeClamp;
    desc.filterMode = interp == HPSC_CUDA_INTERP_NEAREST ? cudaFilterModePoint : cudaFilterModeLinear;
    desc.readMode = cudaReadModeNormalizedFloat;
    desc.normalizedCoords = 0;

    const cudaError_t code = cudaCreateTextureObject(tex, &res, &desc, nullptr);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaCreateTextureObject failed", code);
        return false;
    }
    return true;
}

void launch_texture_resize(
    cudaTextureObject_t tex,
    uchar4* d_dst,
    int src_width,
    int src_height,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    cudaStream_t stream) {
    const dim3 block(64, 4);
    const dim3 grid((dst_width + block.x - 1) / block.x, (dst_height + block.y - 1) / block.y);
    const float scale_x = static_cast<float>(src_width) / static_cast<float>(dst_width);
    const float scale_y = static_cast<float>(src_height) / static_cast<float>(dst_height);
    resize_texture_kernel<<<grid, block, 0, stream>>>(
        tex, d_dst, dst_width, dst_height, scale_x, scale_y,
        interp == HPSC_CUDA_INTERP_NEAREST ? 1 : 0);
}

bool texture_resize_batched_impl(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int batches,
    int warmup_batches,
    int launches_per_batch,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
    if (!src || !dst || !timings) {
        set_error_text(err, err_len, "null pointer passed to CUDA texture resize");
        return false;
    }
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 ||
        batches <= 0 || warmup_batches < 0 || launches_per_batch <= 0) {
        set_error_text(err, err_len, "invalid CUDA texture resize dimensions or counts");
        return false;
    }

    cudaError_t code = cudaSetDevice(0);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaSetDevice failed", code);
        return false;
    }

    const std::size_t src_bytes = static_cast<std::size_t>(src_width) * src_height * 3;
    const std::size_t dst_bytes = static_cast<std::size_t>(dst_width) * dst_height * 3;
    CudaBuffer d_src_rgb;
    CudaBuffer d_dst_rgb;
    CudaBuffer d_src_rgba;
    CudaBuffer d_dst_rgba;
    if (!d_src_rgb.allocate(src_bytes, err, err_len, "texture_src_rgb")) return false;
    if (!d_dst_rgb.allocate(dst_bytes, err, err_len, "texture_dst_rgb")) return false;
    if (!d_src_rgba.allocate(static_cast<std::size_t>(src_width) * src_height * sizeof(uchar4), err, err_len, "texture_src_rgba")) return false;
    if (!d_dst_rgba.allocate(static_cast<std::size_t>(dst_width) * dst_height * sizeof(uchar4), err, err_len, "texture_dst_rgba")) return false;

    cudaStream_t stream = nullptr;
    code = cudaStreamCreate(&stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaStreamCreate failed", code);
        return false;
    }

    code = cudaMemcpyAsync(d_src_rgb.ptr, src, src_bytes, cudaMemcpyHostToDevice, stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "texture cudaMemcpyAsync(H2D) failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    const dim3 convert_block(32, 8);
    const dim3 src_grid((src_width + convert_block.x - 1) / convert_block.x,
                        (src_height + convert_block.y - 1) / convert_block.y);
    const dim3 dst_grid((dst_width + convert_block.x - 1) / convert_block.x,
                        (dst_height + convert_block.y - 1) / convert_block.y);
    rgb_to_rgba_kernel<<<src_grid, convert_block, 0, stream>>>(
        d_src_rgb.ptr, reinterpret_cast<uchar4*>(d_src_rgba.ptr), src_width, src_height);
    code = cudaGetLastError();
    if (code != cudaSuccess) {
        set_error(err, err_len, "texture RGB to RGBA kernel launch failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaStreamSynchronize(stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "texture initial synchronize failed", code);
        cudaStreamDestroy(stream);
        return false;
    }

    cudaTextureObject_t tex = 0;
    if (!create_rgba_texture(d_src_rgba, src_width, src_height, interp, &tex, err, err_len)) {
        cudaStreamDestroy(stream);
        return false;
    }

    EventPair batch_events;
    if (!batch_events.create(err, err_len)) {
        cudaDestroyTextureObject(tex);
        cudaStreamDestroy(stream);
        return false;
    }
    std::vector<float> kernel_samples;
    kernel_samples.reserve(static_cast<std::size_t>(batches));

    for (int i = 0; i < warmup_batches + batches; ++i) {
        code = cudaEventRecord(batch_events.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(texture.start) failed", code);
            cudaDestroyTextureObject(tex);
            cudaStreamDestroy(stream);
            return false;
        }
        for (int launch = 0; launch < launches_per_batch; ++launch) {
            launch_texture_resize(tex, reinterpret_cast<uchar4*>(d_dst_rgba.ptr),
                                  src_width, src_height, dst_width, dst_height, interp, stream);
        }
        code = cudaGetLastError();
        if (code != cudaSuccess) {
            set_error(err, err_len, "CUDA texture resize kernel launch failed", code);
            cudaDestroyTextureObject(tex);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(batch_events.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(texture.stop) failed", code);
            cudaDestroyTextureObject(tex);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventSynchronize(batch_events.stop);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventSynchronize(texture.stop) failed", code);
            cudaDestroyTextureObject(tex);
            cudaStreamDestroy(stream);
            return false;
        }
        if (i >= warmup_batches) {
            float batch_ms = 0.0f;
            cudaEventElapsedTime(&batch_ms, batch_events.start, batch_events.stop);
            kernel_samples.push_back(batch_ms / static_cast<float>(launches_per_batch));
        }
    }

    rgba_to_rgb_kernel<<<dst_grid, convert_block, 0, stream>>>(
        reinterpret_cast<const uchar4*>(d_dst_rgba.ptr), d_dst_rgb.ptr, dst_width, dst_height);
    code = cudaGetLastError();
    if (code != cudaSuccess) {
        set_error(err, err_len, "texture RGBA to RGB kernel launch failed", code);
        cudaDestroyTextureObject(tex);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaMemcpyAsync(dst, d_dst_rgb.ptr, dst_bytes, cudaMemcpyDeviceToHost, stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "texture cudaMemcpyAsync(D2H) failed", code);
        cudaDestroyTextureObject(tex);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaStreamSynchronize(stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "texture final synchronize failed", code);
        cudaDestroyTextureObject(tex);
        cudaStreamDestroy(stream);
        return false;
    }

    auto total_samples = kernel_samples;
    std::vector<float> zero_samples(static_cast<std::size_t>(batches), 0.0f);
    *timings = summarize_timings(
        std::move(total_samples),
        std::move(kernel_samples),
        std::move(zero_samples),
        std::vector<float>(static_cast<std::size_t>(batches), 0.0f),
        std::vector<float>(static_cast<std::size_t>(batches), 0.0f));
    cudaDestroyTextureObject(tex);
    cudaStreamDestroy(stream);
    return true;
}

#if HPSC_HAVE_NPP
bool npp_resize_once(
    const std::uint8_t* d_src,
    int src_width,
    int src_height,
    std::uint8_t* d_dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    const NppStreamContext& ctx,
    char* err,
    std::size_t err_len) {
    NppStatus status = NPP_SUCCESS;
    const NppiSize src_size{src_width, src_height};
    const NppiRect src_roi{0, 0, src_width, src_height};
    const NppiRect dst_roi{0, 0, dst_width, dst_height};
    const int src_step = src_width * 3;
    const int dst_step = dst_width * 3;
    const int npp_interp = interp == HPSC_CUDA_INTERP_NEAREST ? NPPI_INTER_NN : NPPI_INTER_LINEAR;

    if (interp == HPSC_CUDA_INTERP_NEAREST) {
        const NppiSize dst_size{dst_width, dst_height};
        status = nppiResize_8u_C3R_Ctx(
            reinterpret_cast<const Npp8u*>(d_src),
            src_step,
            src_size,
            src_roi,
            reinterpret_cast<Npp8u*>(d_dst),
            dst_step,
            dst_size,
            dst_roi,
            npp_interp,
            ctx);
    } else {
        const double x_factor = static_cast<double>(dst_width) / static_cast<double>(src_width);
        const double y_factor = static_cast<double>(dst_height) / static_cast<double>(src_height);
        status = nppiResizeSqrPixel_8u_C3R_Ctx(
            reinterpret_cast<const Npp8u*>(d_src),
            src_size,
            src_step,
            src_roi,
            reinterpret_cast<Npp8u*>(d_dst),
            dst_step,
            dst_roi,
            x_factor,
            y_factor,
            0.0,
            0.0,
            npp_interp,
            ctx);
    }
    if (status != NPP_SUCCESS) {
        set_npp_error(err, err_len, "NPP resize failed", status);
        return false;
    }
    return true;
}
#endif

}  // namespace

bool hpsc_cuda_get_device_info(HpscCudaDeviceInfo* info, char* err, std::size_t err_len) {
    if (!info) {
        set_error_text(err, err_len, "device info output pointer is null");
        return false;
    }

    int count = 0;
    cudaError_t code = cudaGetDeviceCount(&count);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaGetDeviceCount failed", code);
        return false;
    }
    if (count <= 0) {
        set_error_text(err, err_len, "no CUDA device found");
        return false;
    }

    cudaDeviceProp prop{};
    code = cudaGetDeviceProperties(&prop, 0);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaGetDeviceProperties failed", code);
        return false;
    }

    info->device_count = count;
    info->device_id = 0;
    std::strncpy(info->name, prop.name, sizeof(info->name) - 1);
    info->compute_major = prop.major;
    info->compute_minor = prop.minor;
    info->total_global_mem = prop.totalGlobalMem;
    cudaRuntimeGetVersion(&info->runtime_version);
    cudaDriverGetVersion(&info->driver_version);
    return true;
}

bool hpsc_cuda_resize_u8_rgb(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int frames,
    int warmup,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
    if (!src || !dst || !timings) {
        set_error_text(err, err_len, "null pointer passed to CUDA resize");
        return false;
    }
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 || frames <= 0 || warmup < 0) {
        set_error_text(err, err_len, "invalid CUDA resize dimensions or frame counts");
        return false;
    }

    cudaError_t code = cudaSetDevice(0);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaSetDevice failed", code);
        return false;
    }

    const std::size_t src_bytes = static_cast<std::size_t>(src_width) * src_height * 3;
    const std::size_t dst_bytes = static_cast<std::size_t>(dst_width) * dst_height * 3;

    HostPinnedBuffer h_src;
    HostPinnedBuffer h_dst;
    const std::uint8_t* copy_src = src;
    std::uint8_t* copy_dst = dst;
    if (h_src.allocate(src_bytes, err, err_len, "src") && h_dst.allocate(dst_bytes, err, err_len, "dst")) {
        std::memcpy(h_src.ptr, src, src_bytes);
        copy_src = h_src.ptr;
        copy_dst = h_dst.ptr;
    } else {
        return false;
    }

    CudaBuffer d_src;
    CudaBuffer d_dst;
    if (!d_src.allocate(src_bytes, err, err_len, "src")) return false;
    if (!d_dst.allocate(dst_bytes, err, err_len, "dst")) return false;

    cudaStream_t stream = nullptr;
    code = cudaStreamCreate(&stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaStreamCreate failed", code);
        return false;
    }

    EventPair total;
    EventPair kernel;
    EventPair h2d;
    EventPair d2h;
    if (!total.create(err, err_len) || !kernel.create(err, err_len) ||
        !h2d.create(err, err_len) || !d2h.create(err, err_len)) {
        cudaStreamDestroy(stream);
        return false;
    }

    std::vector<float> total_samples;
    std::vector<float> kernel_samples;
    std::vector<float> h2d_samples;
    std::vector<float> d2h_samples;
    std::vector<float> sync_samples;
    total_samples.reserve(static_cast<std::size_t>(frames));
    kernel_samples.reserve(static_cast<std::size_t>(frames));
    h2d_samples.reserve(static_cast<std::size_t>(frames));
    d2h_samples.reserve(static_cast<std::size_t>(frames));
    sync_samples.reserve(static_cast<std::size_t>(frames));

    for (int i = 0; i < warmup + frames; ++i) {
        code = cudaEventRecord(total.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(total.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventRecord(h2d.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(h2d.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaMemcpyAsync(d_src.ptr, copy_src, src_bytes, cudaMemcpyHostToDevice, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaMemcpyAsync(H2D) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(h2d.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(h2d.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventRecord(kernel.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(kernel.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        launch_resize(d_src.ptr, src_width, src_height, d_dst.ptr, dst_width, dst_height, interp, stream);
        code = cudaGetLastError();
        if (code != cudaSuccess) {
            set_error(err, err_len, "CUDA resize kernel launch failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(kernel.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(kernel.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventRecord(d2h.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(d2h.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaMemcpyAsync(copy_dst, d_dst.ptr, dst_bytes, cudaMemcpyDeviceToHost, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaMemcpyAsync(D2H) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(d2h.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(d2h.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(total.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(total.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventSynchronize(total.stop);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventSynchronize(total.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        if (i >= warmup) {
            float total_ms = 0.0f;
            float kernel_ms = 0.0f;
            float h2d_ms = 0.0f;
            float d2h_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, total.start, total.stop);
            cudaEventElapsedTime(&kernel_ms, kernel.start, kernel.stop);
            cudaEventElapsedTime(&h2d_ms, h2d.start, h2d.stop);
            cudaEventElapsedTime(&d2h_ms, d2h.start, d2h.stop);
            total_samples.push_back(total_ms);
            kernel_samples.push_back(kernel_ms);
            h2d_samples.push_back(h2d_ms);
            d2h_samples.push_back(d2h_ms);
            sync_samples.push_back(std::max(0.0f, total_ms - h2d_ms - kernel_ms - d2h_ms));
        }
    }

    std::memcpy(dst, copy_dst, dst_bytes);
    *timings = summarize_timings(
        std::move(total_samples),
        std::move(kernel_samples),
        std::move(h2d_samples),
        std::move(d2h_samples),
        std::move(sync_samples));
    cudaStreamDestroy(stream);
    return true;
}

bool hpsc_cuda_resize_pipeline_u8_rgb(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int frames,
    int warmup,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
    if (!src || !dst || !timings) {
        set_error_text(err, err_len, "null pointer passed to CUDA pipeline resize");
        return false;
    }
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 || frames <= 0 || warmup < 0) {
        set_error_text(err, err_len, "invalid CUDA pipeline dimensions or frame counts");
        return false;
    }

    cudaError_t code = cudaSetDevice(0);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaSetDevice failed", code);
        return false;
    }

    constexpr int kSlots = 3;
    const std::size_t src_bytes = static_cast<std::size_t>(src_width) * src_height * 3;
    const std::size_t dst_bytes = static_cast<std::size_t>(dst_width) * dst_height * 3;

    HostPinnedBuffer h_src;
    if (!h_src.allocate(src_bytes, err, err_len, "pipeline_src")) return false;
    std::memcpy(h_src.ptr, src, src_bytes);

    HostPinnedBuffer h_dst[kSlots];
    CudaBuffer d_src[kSlots];
    CudaBuffer d_dst[kSlots];
    cudaStream_t streams[kSlots] = {};

    for (int i = 0; i < kSlots; ++i) {
        if (!h_dst[i].allocate(dst_bytes, err, err_len, "pipeline_dst")) return false;
        if (!d_src[i].allocate(src_bytes, err, err_len, "pipeline_src")) return false;
        if (!d_dst[i].allocate(dst_bytes, err, err_len, "pipeline_dst")) return false;
        code = cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaStreamCreateWithFlags failed", code);
            for (int j = 0; j < i; ++j) cudaStreamDestroy(streams[j]);
            return false;
        }
    }

    auto cleanup_streams = [&]() {
        for (auto& stream : streams) {
            if (stream) cudaStreamDestroy(stream);
        }
    };

    auto enqueue = [&](int frame) -> bool {
        const int slot = frame % kSlots;
        code = cudaMemcpyAsync(d_src[slot].ptr, h_src.ptr, src_bytes, cudaMemcpyHostToDevice, streams[slot]);
        if (code != cudaSuccess) {
            set_error(err, err_len, "pipeline cudaMemcpyAsync(H2D) failed", code);
            return false;
        }
        launch_resize(d_src[slot].ptr, src_width, src_height, d_dst[slot].ptr,
                      dst_width, dst_height, interp, streams[slot]);
        code = cudaGetLastError();
        if (code != cudaSuccess) {
            set_error(err, err_len, "pipeline CUDA resize kernel launch failed", code);
            return false;
        }
        code = cudaMemcpyAsync(h_dst[slot].ptr, d_dst[slot].ptr, dst_bytes, cudaMemcpyDeviceToHost, streams[slot]);
        if (code != cudaSuccess) {
            set_error(err, err_len, "pipeline cudaMemcpyAsync(D2H) failed", code);
            return false;
        }
        return true;
    };

    for (int i = 0; i < warmup; ++i) {
        if (!enqueue(i)) {
            cleanup_streams();
            return false;
        }
    }
    for (auto& stream : streams) {
        code = cudaStreamSynchronize(stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "pipeline warmup synchronize failed", code);
            cleanup_streams();
            return false;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < frames; ++i) {
        if (!enqueue(i)) {
            cleanup_streams();
            return false;
        }
    }
    for (auto& stream : streams) {
        code = cudaStreamSynchronize(stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "pipeline measured synchronize failed", code);
            cleanup_streams();
            return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    const int final_slot = (frames - 1) % kSlots;
    std::memcpy(dst, h_dst[final_slot].ptr, dst_bytes);

    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const float avg_ms = static_cast<float>(elapsed_ms / static_cast<double>(frames));
    std::vector<float> total_samples(static_cast<std::size_t>(frames), avg_ms);
    std::vector<float> empty_samples(static_cast<std::size_t>(frames), 0.0f);
    *timings = summarize_timings(
        std::move(total_samples),
        std::move(empty_samples),
        std::vector<float>(static_cast<std::size_t>(frames), 0.0f),
        std::vector<float>(static_cast<std::size_t>(frames), 0.0f),
        std::vector<float>(static_cast<std::size_t>(frames), 0.0f));
    cleanup_streams();
    return true;
}

bool hpsc_cuda_resize_batched_kernel_u8_rgb(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int batches,
    int warmup_batches,
    int launches_per_batch,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
    if (!src || !dst || !timings) {
        set_error_text(err, err_len, "null pointer passed to CUDA batched resize");
        return false;
    }
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 ||
        batches <= 0 || warmup_batches < 0 || launches_per_batch <= 0) {
        set_error_text(err, err_len, "invalid CUDA batched resize dimensions or counts");
        return false;
    }

    cudaError_t code = cudaSetDevice(0);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaSetDevice failed", code);
        return false;
    }

    const std::size_t src_bytes = static_cast<std::size_t>(src_width) * src_height * 3;
    const std::size_t dst_bytes = static_cast<std::size_t>(dst_width) * dst_height * 3;
    CudaBuffer d_src;
    CudaBuffer d_dst;
    if (!d_src.allocate(src_bytes, err, err_len, "batched_src")) return false;
    if (!d_dst.allocate(dst_bytes, err, err_len, "batched_dst")) return false;

    cudaStream_t stream = nullptr;
    code = cudaStreamCreate(&stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaStreamCreate failed", code);
        return false;
    }
    code = cudaMemcpyAsync(d_src.ptr, src, src_bytes, cudaMemcpyHostToDevice, stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "batched cudaMemcpyAsync(H2D) failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaStreamSynchronize(stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "batched initial synchronize failed", code);
        cudaStreamDestroy(stream);
        return false;
    }

    EventPair batch_events;
    if (!batch_events.create(err, err_len)) {
        cudaStreamDestroy(stream);
        return false;
    }
    std::vector<float> kernel_samples;
    kernel_samples.reserve(static_cast<std::size_t>(batches));

    for (int i = 0; i < warmup_batches + batches; ++i) {
        code = cudaEventRecord(batch_events.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(batched.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        for (int launch = 0; launch < launches_per_batch; ++launch) {
            launch_resize(d_src.ptr, src_width, src_height, d_dst.ptr, dst_width, dst_height, interp, stream);
        }
        code = cudaGetLastError();
        if (code != cudaSuccess) {
            set_error(err, err_len, "CUDA batched resize kernel launch failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(batch_events.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(batched.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventSynchronize(batch_events.stop);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventSynchronize(batched.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        if (i >= warmup_batches) {
            float batch_ms = 0.0f;
            cudaEventElapsedTime(&batch_ms, batch_events.start, batch_events.stop);
            kernel_samples.push_back(batch_ms / static_cast<float>(launches_per_batch));
        }
    }

    code = cudaMemcpyAsync(dst, d_dst.ptr, dst_bytes, cudaMemcpyDeviceToHost, stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "batched cudaMemcpyAsync(D2H) failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaStreamSynchronize(stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "batched final synchronize failed", code);
        cudaStreamDestroy(stream);
        return false;
    }

    auto total_samples = kernel_samples;
    std::vector<float> zero_samples(static_cast<std::size_t>(batches), 0.0f);
    *timings = summarize_timings(
        std::move(total_samples),
        std::move(kernel_samples),
        std::move(zero_samples),
        std::vector<float>(static_cast<std::size_t>(batches), 0.0f),
        std::vector<float>(static_cast<std::size_t>(batches), 0.0f));
    cudaStreamDestroy(stream);
    return true;
}

bool hpsc_cuda_resize_rgba_batched_kernel_u8_rgb(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int batches,
    int warmup_batches,
    int launches_per_batch,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
    if (!src || !dst || !timings) {
        set_error_text(err, err_len, "null pointer passed to CUDA RGBA batched resize");
        return false;
    }
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 ||
        batches <= 0 || warmup_batches < 0 || launches_per_batch <= 0) {
        set_error_text(err, err_len, "invalid CUDA RGBA batched resize dimensions or counts");
        return false;
    }
    if (src_width % dst_width != 0 || src_height % dst_height != 0 ||
        src_width / dst_width != src_height / dst_height) {
        set_error_text(err, err_len, "RGBA batched path requires equal integer scaling");
        return false;
    }

    cudaError_t code = cudaSetDevice(0);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaSetDevice failed", code);
        return false;
    }

    const std::size_t src_bytes = static_cast<std::size_t>(src_width) * src_height * 3;
    const std::size_t dst_bytes = static_cast<std::size_t>(dst_width) * dst_height * 3;
    CudaBuffer d_src_rgb;
    CudaBuffer d_dst_rgb;
    CudaBuffer d_src_rgba;
    CudaBuffer d_dst_rgba;
    if (!d_src_rgb.allocate(src_bytes, err, err_len, "rgba_src_rgb")) return false;
    if (!d_dst_rgb.allocate(dst_bytes, err, err_len, "rgba_dst_rgb")) return false;
    if (!d_src_rgba.allocate(static_cast<std::size_t>(src_width) * src_height * sizeof(uchar4), err, err_len, "rgba_src")) return false;
    if (!d_dst_rgba.allocate(static_cast<std::size_t>(dst_width) * dst_height * sizeof(uchar4), err, err_len, "rgba_dst")) return false;

    cudaStream_t stream = nullptr;
    code = cudaStreamCreate(&stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaStreamCreate failed", code);
        return false;
    }
    code = cudaMemcpyAsync(d_src_rgb.ptr, src, src_bytes, cudaMemcpyHostToDevice, stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "RGBA cudaMemcpyAsync(H2D) failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    const dim3 convert_block(32, 8);
    const dim3 src_grid((src_width + convert_block.x - 1) / convert_block.x,
                        (src_height + convert_block.y - 1) / convert_block.y);
    const dim3 dst_grid((dst_width + convert_block.x - 1) / convert_block.x,
                        (dst_height + convert_block.y - 1) / convert_block.y);
    rgb_to_rgba_kernel<<<src_grid, convert_block, 0, stream>>>(
        d_src_rgb.ptr, reinterpret_cast<uchar4*>(d_src_rgba.ptr), src_width, src_height);
    code = cudaGetLastError();
    if (code != cudaSuccess) {
        set_error(err, err_len, "RGB to RGBA kernel launch failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaStreamSynchronize(stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "RGBA initial synchronize failed", code);
        cudaStreamDestroy(stream);
        return false;
    }

    EventPair batch_events;
    if (!batch_events.create(err, err_len)) {
        cudaStreamDestroy(stream);
        return false;
    }
    std::vector<float> kernel_samples;
    kernel_samples.reserve(static_cast<std::size_t>(batches));

    for (int i = 0; i < warmup_batches + batches; ++i) {
        code = cudaEventRecord(batch_events.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(rgba.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        for (int launch = 0; launch < launches_per_batch; ++launch) {
            launch_rgba_resize(reinterpret_cast<const uchar4*>(d_src_rgba.ptr), src_width, src_height,
                               reinterpret_cast<uchar4*>(d_dst_rgba.ptr), dst_width, dst_height, interp, stream);
        }
        code = cudaGetLastError();
        if (code != cudaSuccess) {
            set_error(err, err_len, "CUDA RGBA batched resize kernel launch failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(batch_events.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(rgba.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventSynchronize(batch_events.stop);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventSynchronize(rgba.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        if (i >= warmup_batches) {
            float batch_ms = 0.0f;
            cudaEventElapsedTime(&batch_ms, batch_events.start, batch_events.stop);
            kernel_samples.push_back(batch_ms / static_cast<float>(launches_per_batch));
        }
    }

    rgba_to_rgb_kernel<<<dst_grid, convert_block, 0, stream>>>(
        reinterpret_cast<const uchar4*>(d_dst_rgba.ptr), d_dst_rgb.ptr, dst_width, dst_height);
    code = cudaGetLastError();
    if (code != cudaSuccess) {
        set_error(err, err_len, "RGBA to RGB kernel launch failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaMemcpyAsync(dst, d_dst_rgb.ptr, dst_bytes, cudaMemcpyDeviceToHost, stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "RGBA cudaMemcpyAsync(D2H) failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaStreamSynchronize(stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "RGBA final synchronize failed", code);
        cudaStreamDestroy(stream);
        return false;
    }

    auto total_samples = kernel_samples;
    std::vector<float> zero_samples(static_cast<std::size_t>(batches), 0.0f);
    *timings = summarize_timings(
        std::move(total_samples),
        std::move(kernel_samples),
        std::move(zero_samples),
        std::vector<float>(static_cast<std::size_t>(batches), 0.0f),
        std::vector<float>(static_cast<std::size_t>(batches), 0.0f));
    cudaStreamDestroy(stream);
    return true;
}

bool hpsc_cuda_resize_texture_kernel_u8_rgb(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int frames,
    int warmup,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
    return texture_resize_batched_impl(
        src, src_width, src_height, dst, dst_width, dst_height, interp,
        frames, warmup, 1, timings, err, err_len);
}

bool hpsc_cuda_resize_texture_batched_kernel_u8_rgb(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int batches,
    int warmup_batches,
    int launches_per_batch,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
    return texture_resize_batched_impl(
        src, src_width, src_height, dst, dst_width, dst_height, interp,
        batches, warmup_batches, launches_per_batch, timings, err, err_len);
}

bool hpsc_npp_resize_u8_rgb(
    const std::uint8_t* src,
    int src_width,
    int src_height,
    std::uint8_t* dst,
    int dst_width,
    int dst_height,
    HpscCudaInterp interp,
    int frames,
    int warmup,
    HpscCudaResizeTimings* timings,
    char* err,
    std::size_t err_len) {
#if HPSC_HAVE_NPP
    if (!src || !dst || !timings) {
        set_error_text(err, err_len, "null pointer passed to NPP resize");
        return false;
    }
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 || frames <= 0 || warmup < 0) {
        set_error_text(err, err_len, "invalid NPP resize dimensions or frame counts");
        return false;
    }

    cudaError_t code = cudaSetDevice(0);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaSetDevice failed", code);
        return false;
    }

    const std::size_t src_bytes = static_cast<std::size_t>(src_width) * src_height * 3;
    const std::size_t dst_bytes = static_cast<std::size_t>(dst_width) * dst_height * 3;

    HostPinnedBuffer h_src;
    HostPinnedBuffer h_dst;
    if (!h_src.allocate(src_bytes, err, err_len, "npp_src")) return false;
    if (!h_dst.allocate(dst_bytes, err, err_len, "npp_dst")) return false;
    std::memcpy(h_src.ptr, src, src_bytes);

    CudaBuffer d_src;
    CudaBuffer d_dst;
    if (!d_src.allocate(src_bytes, err, err_len, "npp_src")) return false;
    if (!d_dst.allocate(dst_bytes, err, err_len, "npp_dst")) return false;

    cudaStream_t stream = nullptr;
    code = cudaStreamCreate(&stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "cudaStreamCreate failed", code);
        return false;
    }

    NppStatus npp_status = nppSetStream(stream);
    if (npp_status != NPP_SUCCESS) {
        set_npp_error(err, err_len, "nppSetStream failed", npp_status);
        cudaStreamDestroy(stream);
        return false;
    }
    NppStreamContext npp_ctx{};
    npp_status = nppGetStreamContext(&npp_ctx);
    if (npp_status != NPP_SUCCESS) {
        set_npp_error(err, err_len, "nppGetStreamContext failed", npp_status);
        cudaStreamDestroy(stream);
        return false;
    }

    EventPair total;
    EventPair kernel;
    EventPair h2d;
    EventPair d2h;
    if (!total.create(err, err_len) || !kernel.create(err, err_len) ||
        !h2d.create(err, err_len) || !d2h.create(err, err_len)) {
        cudaStreamDestroy(stream);
        return false;
    }

    std::vector<float> total_samples;
    std::vector<float> kernel_samples;
    std::vector<float> h2d_samples;
    std::vector<float> d2h_samples;
    std::vector<float> sync_samples;
    total_samples.reserve(static_cast<std::size_t>(frames));
    kernel_samples.reserve(static_cast<std::size_t>(frames));
    h2d_samples.reserve(static_cast<std::size_t>(frames));
    d2h_samples.reserve(static_cast<std::size_t>(frames));
    sync_samples.reserve(static_cast<std::size_t>(frames));

    code = cudaMemcpyAsync(d_src.ptr, h_src.ptr, src_bytes, cudaMemcpyHostToDevice, stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "initial NPP cudaMemcpyAsync(H2D) failed", code);
        cudaStreamDestroy(stream);
        return false;
    }
    code = cudaStreamSynchronize(stream);
    if (code != cudaSuccess) {
        set_error(err, err_len, "initial NPP cudaStreamSynchronize failed", code);
        cudaStreamDestroy(stream);
        return false;
    }

    for (int i = 0; i < warmup + frames; ++i) {
        code = cudaEventRecord(total.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(total.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventRecord(h2d.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(h2d.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaMemcpyAsync(d_src.ptr, h_src.ptr, src_bytes, cudaMemcpyHostToDevice, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "NPP cudaMemcpyAsync(H2D) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(h2d.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(h2d.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventRecord(kernel.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(kernel.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        if (!npp_resize_once(d_src.ptr, src_width, src_height, d_dst.ptr, dst_width, dst_height,
                             interp, npp_ctx, err, err_len)) {
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(kernel.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(kernel.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventRecord(d2h.start, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(d2h.start) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaMemcpyAsync(h_dst.ptr, d_dst.ptr, dst_bytes, cudaMemcpyDeviceToHost, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "NPP cudaMemcpyAsync(D2H) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(d2h.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(d2h.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }
        code = cudaEventRecord(total.stop, stream);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventRecord(total.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        code = cudaEventSynchronize(total.stop);
        if (code != cudaSuccess) {
            set_error(err, err_len, "cudaEventSynchronize(total.stop) failed", code);
            cudaStreamDestroy(stream);
            return false;
        }

        if (i >= warmup) {
            float total_ms = 0.0f;
            float kernel_ms = 0.0f;
            float h2d_ms = 0.0f;
            float d2h_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, total.start, total.stop);
            cudaEventElapsedTime(&kernel_ms, kernel.start, kernel.stop);
            cudaEventElapsedTime(&h2d_ms, h2d.start, h2d.stop);
            cudaEventElapsedTime(&d2h_ms, d2h.start, d2h.stop);
            total_samples.push_back(total_ms);
            kernel_samples.push_back(kernel_ms);
            h2d_samples.push_back(h2d_ms);
            d2h_samples.push_back(d2h_ms);
            sync_samples.push_back(std::max(0.0f, total_ms - h2d_ms - kernel_ms - d2h_ms));
        }
    }

    std::memcpy(dst, h_dst.ptr, dst_bytes);
    *timings = summarize_timings(
        std::move(total_samples),
        std::move(kernel_samples),
        std::move(h2d_samples),
        std::move(d2h_samples),
        std::move(sync_samples));
    cudaStreamDestroy(stream);
    return true;
#else
    (void)src;
    (void)src_width;
    (void)src_height;
    (void)dst;
    (void)dst_width;
    (void)dst_height;
    (void)interp;
    (void)frames;
    (void)warmup;
    (void)timings;
    set_error_text(err, err_len, "NPP support was not compiled into this build");
    return false;
#endif
}
