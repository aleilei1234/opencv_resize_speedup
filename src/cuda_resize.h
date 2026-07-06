#pragma once

#include <cstddef>
#include <cstdint>

struct HpscCudaDeviceInfo {
    int device_count = 0;
    int device_id = 0;
    char name[256] = {};
    int compute_major = 0;
    int compute_minor = 0;
    std::size_t total_global_mem = 0;
    int runtime_version = 0;
    int driver_version = 0;
};

struct HpscCudaResizeTimings {
    double avg_total_ms = 0.0;
    double p50_total_ms = 0.0;
    double p95_total_ms = 0.0;
    double avg_kernel_ms = 0.0;
    double p50_kernel_ms = 0.0;
    double p95_kernel_ms = 0.0;
    double avg_h2d_ms = 0.0;
    double p50_h2d_ms = 0.0;
    double p95_h2d_ms = 0.0;
    double avg_d2h_ms = 0.0;
    double p50_d2h_ms = 0.0;
    double p95_d2h_ms = 0.0;
    double avg_sync_ms = 0.0;
    double p50_sync_ms = 0.0;
    double p95_sync_ms = 0.0;
};

enum HpscCudaInterp {
    HPSC_CUDA_INTERP_NEAREST = 0,
    HPSC_CUDA_INTERP_LINEAR = 1,
};

bool hpsc_cuda_get_device_info(HpscCudaDeviceInfo* info, char* err, std::size_t err_len);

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
    std::size_t err_len);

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
    std::size_t err_len);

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
    std::size_t err_len);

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
    std::size_t err_len);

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
    std::size_t err_len);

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
    std::size_t err_len);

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
    std::size_t err_len);
