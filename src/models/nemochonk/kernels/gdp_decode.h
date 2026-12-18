#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace gdp_lane {

void launch_gdp_conv_step(
    const std::uint16_t* raw_qkv,
    const std::uint16_t* conv_w,
    std::uint16_t* conv_state,
    std::uint16_t* conv_out,
    cudaStream_t stream);

void launch_gdp_recur_step(
    const std::uint16_t* conv_qkv,
    const std::uint16_t* decay_logits,
    const std::uint16_t* beta_logits,
    const float* A_log,
    const float* dt_bias,
    float* state,
    std::uint16_t* out,
    float* out_debug,
    cudaStream_t stream);

void launch_gdp_decode_step_fused(
    const std::uint16_t* raw_qkv,
    const std::uint16_t* decay_logits,
    const std::uint16_t* beta_logits,
    const float* A_log,
    const float* dt_bias,
    const std::uint16_t* conv_w,
    std::uint16_t* conv_state,
    std::uint16_t* conv_trace,
    float* state,
    std::uint16_t* out,
    float* out_debug,
    cudaStream_t stream);

void launch_gdp_output_norm_step(
    const std::uint16_t* rec_out,
    const std::uint16_t* gate,
    const std::uint16_t* o_norm_w,
    std::uint16_t* norm_out,
    float* norm_debug,
    cudaStream_t stream,
    void* out_q8_1 = nullptr);

/// Register-resident B-token fused conv + recurrence: loads state & conv_state ONCE, loops t = 0..B-1,
/// writes state & conv_state ONCE.  Bit-identical to B serial calls to launch_gdp_decode_step_fused.
void launch_gdp_prefill_fused(
    const std::uint16_t* raw_qkv,
    const std::uint16_t* decay_logits,
    const std::uint16_t* beta_logits,
    const float* A_log,
    const float* dt_bias,
    const std::uint16_t* conv_w,
    std::uint16_t* conv_state,
    float* state,
    std::uint16_t* out,
    int B,
    cudaStream_t stream);

/// Batched B-token GDP output gate + per-head RMS norm in one launch.
void launch_gdp_output_norm_batch(
    const std::uint16_t* rec_out,
    const std::uint16_t* gate,
    const std::uint16_t* o_norm_w,
    std::uint16_t* norm_out,
    int B,
    cudaStream_t stream);

}  // namespace gdp_lane
