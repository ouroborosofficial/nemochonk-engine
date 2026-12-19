// src/vision/pixtral_kernels.cuh - the Pixtral encoder's device kernels (launchers on a stream).
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::vision {

/// y[i] = bf16(x[i]).
void pix_to_bf16(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s);
/// x[row] = rmsnorm(x[row]) * w in fp32, in place; rows of 2048.
void pix_rmsnorm_f32(float* x, const __nv_bfloat16* w, int n, float eps, cudaStream_t s);
/// y[row] = bf16(rmsnorm(x[row]) * w); rows of 2048.
void pix_rmsnorm_bf16(const float* x, const __nv_bfloat16* w, __nv_bfloat16* y, int n, float eps, cudaStream_t s);
/// The q/k/v product rows r0..r0+count.  The three cublas outputs are contiguous row-major pieces of `count * 2048`
/// floats each in g; q and k receive Pixtral's adjacent-pair 2D rotary positions from their raster grid (gx patches
/// across), then all three go to fp16 head-major [16][n][128].
void pix_qkv_epilogue(const float* g, const float* freq, __half* q, __half* k, __half* v, int n, int r0, int count,
                      int gx, cudaStream_t s);
/// One key-tile softmax update.  scores [16][n][kt_stride] fp32 become probabilities p in fp16; m/l are the running
/// fp32 state [16][n], and o [16][n][128] the unnormalised accumulation.  `first` means the tile starts the sequence.
void pix_attention_softmax(float* scores, __half* p, float* o, float* m, float* l, int n, int kt, int kt_stride,
                           bool first, float scale, cudaStream_t s);
/// out[row][head * 128 + d] = bf16(o[head][row][d] / l[head][row]).
void pix_attention_finish(const float* o, const float* l, __nv_bfloat16* out, int n, cudaStream_t s);
/// hidden[row][c] = bf16(silu(gate[row][c]) * up[row][c]); gate and up are two contiguous [rows][f] pieces in g.
void pix_silu_gate(const float* g, __nv_bfloat16* hidden, int rows, int f, cudaStream_t s);
/// y[i] = bf16(gelu_tanh(x[i])), the adapter activation NemoChonk's projector_gelu_tanh_approximate selects.
void pix_gelu_tanh(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s);
/// Gather the raster-order rows of x [n][2048] into 2x2 merge rows [m][4 * 2048].
void pix_merge_input(const __nv_bfloat16* x, __nv_bfloat16* y, int gx, int m, cudaStream_t s);

}  // namespace basalt::vision
