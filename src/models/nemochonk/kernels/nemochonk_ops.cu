// src/models/nemochonk/kernels/nemochonk_ops.cu - correctness-first width-one CUDA operations for
// the NemoChonk integration.  These kernels implement the graph contracts the isolated lanes leave
// outside their boundary; none is a performance final form.
#include "models/nemochonk/kernels/nemochonk_ops.hpp"

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstddef>

namespace basalt::models::nemochonk::nk {
namespace {

constexpr int kThreads = 256;
constexpr float kFp8Max = 448.0f;
constexpr float kIndexWeightsScale = 0.04419417382415922f;  // fp32 1/sqrt(512)

__device__ __forceinline__ float bf16_to_float(uint16_t x) {
    return __uint_as_float((uint32_t) x << 16);
}

__device__ __forceinline__ uint16_t float_to_bf16(float x) {
    return (uint16_t) __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float bf16_round(float x) {
    return bf16_to_float(float_to_bf16(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void q8_1_store_val(float xi, block_q8_1* __restrict__ y, int i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = basalt::kernels::q8_1_quant(xi, d, amax);
    const int ib = i >> 5;
    const int iqs = i & 31;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = basalt::kernels::q8_1_ds(d, sum);
}

// The SPEC-DSA upward power-of-two scale: exponent ceil by integer bit arithmetic.  Zero stays zero.
__device__ __forceinline__ float ceil_pow2(float x) {
    const uint32_t bits = __float_as_uint(x);
    return __uint_as_float((bits + 0x007fffffu) & 0x7f800000u);
}

__device__ __forceinline__ uint8_t fp8_e4m3(float x) {
    x = fminf(fmaxf(x, -kFp8Max), kFp8Max);
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__global__ void replicate_embedding_kernel(const uint16_t* __restrict__ embd,
                                           uint16_t* __restrict__ streams,
                                           int hidden) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const uint16_t v = embd[i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) streams[(size_t) s * hidden + i] = v;
    }
}

__global__ void wide_read_kernel(const uint16_t* __restrict__ streams,
                                 ReadCoefs coefs,
                                 const uint16_t* __restrict__ norm_weight,
                                 float* __restrict__ out_mix,
                                 float* __restrict__ out_norm_pre,
                                 uint16_t* __restrict__ out_normed,
                                 block_q8_1* __restrict__ out_q8_1,
                                 int hidden,
                                 float eps) {
    extern __shared__ float smix[];
    __shared__ float red[kThreads / 32];
    __shared__ float inv_shared;
    const int tid = threadIdx.x;

    // The reference fused kernel's read: alpha is the BF16-rounded sigmoid (rounded on the host into
    // coefs), the fp32 mix accumulates exact products, and the mix is rounded once to BF16 before the
    // RMSNorm consumes it (`mix.to(weight.dtype)` in the reference), variance included.
    for (int i = tid; i < hidden; i += blockDim.x) {
        float mix = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float x = bf16_to_float(streams[(size_t) s * hidden + i]);
            mix = fmaf(coefs.alpha[s], x, mix);
        }
        if (out_mix != nullptr) out_mix[i] = mix;
        smix[i] = bf16_round(mix);
    }
    __syncthreads();

    float part = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        // The reference forms x*x as a rounded fp32 product before the reduction; do not fuse it
        // into the accumulation.
        part = __fadd_rn(part, __fmul_rn(smix[i], smix[i]));
    }
    part = warp_sum(part);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total = __fadd_rn(total, red[w]);
        inv_shared = rsqrtf(total / (float) hidden + eps);
    }
    __syncthreads();
    const float inv = inv_shared;

    for (int i = tid; i < hidden; i += blockDim.x) {
        const float y = smix[i] * inv * bf16_to_float(norm_weight[i]);
        if (out_norm_pre != nullptr) out_norm_pre[i] = y;
        const uint16_t yb = float_to_bf16(y);
        if (out_normed != nullptr) out_normed[i] = yb;
        if (out_q8_1 != nullptr) q8_1_store_val(bf16_to_float(yb), out_q8_1, i);
    }
}

__global__ void wide_write_kernel(uint16_t* __restrict__ streams,
                                  const uint16_t* __restrict__ update,
                                  const uint16_t* __restrict__ extra_update,
                                  WriteCoefs coefs,
                                  int hidden) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float u = bf16_to_float(update[i]);
        if (extra_update != nullptr) {
            // The reference kernel's EXTRA_UPDATE: widened exactly and added in fp32 ahead of the
            // write; the sum is never BF16-rounded (the MoE shared+routed join).
            u = __fadd_rn(u, bf16_to_float(extra_update[i]));
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const size_t off = (size_t) s * hidden + i;
            const float x = bf16_to_float(streams[off]);
            // The reference kernel's contraction: the retention product is rounded once and the
            // write product is the fused multiplier of the final FMA.
            const float y = fmaf(u, coefs.w[s], x * coefs.r[s]);
            streams[off] = float_to_bf16(y);
        }
    }
}

__global__ void accumulate_fp32_kernel(float* __restrict__ dst,
                                       const float* __restrict__ src,
                                       float weight,
                                       int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __fadd_rn(dst[i], __fmul_rn(weight, src[i]));
}

__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ add_x,
                                   const uint16_t* __restrict__ weight,
                                   float* __restrict__ out_fp32,
                                   uint16_t* __restrict__ out_bf16,
                                   block_q8_1* __restrict__ out_q8_1,
                                   int n,
                                   float eps) {
    extern __shared__ float sx[];
    __shared__ float red[kThreads / 32];
    __shared__ float inv_shared;
    const int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) {
        sx[i] = add_x != nullptr ? __fadd_rn(x[i], add_x[i]) : x[i];
    }
    __syncthreads();

    float part = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) part = fmaf(sx[i], sx[i], part);
    part = warp_sum(part);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total = __fadd_rn(total, red[w]);
        inv_shared = rsqrtf(total / (float) n + eps);
    }
    __syncthreads();
    const float inv = inv_shared;
    for (int i = tid; i < n; i += blockDim.x) {
        const float y = sx[i] * inv * bf16_to_float(weight[i]);
        if (out_fp32 != nullptr) out_fp32[i] = y;
        if (out_bf16 != nullptr) out_bf16[i] = float_to_bf16(y);
        if (out_q8_1 != nullptr) q8_1_store_val(y, out_q8_1, i);
    }
}

// One warp per row, the same four-way accumulation split as the K6 lane's BF16 GEMV, with an fp32 input.
__global__ void gemv_f32input_kernel(const uint16_t* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ pre,
                                     uint16_t* __restrict__ out,
                                     int rows,
                                     int cols) {
    constexpr int warps_per_block = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows) return;
    const uint16_t* wrow = W + (size_t) row * cols;
    const int nb = cols >> 5;
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b0 = 0; b0 < nb; b0 += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b0 + u;
            if (b < nb) {
                const int c = b * 32 + lane;
                acc4[u] = fmaf(bf16_to_float(wrow[c]), x[c], acc4[u]);
            }
        }
    }
    float acc = __fadd_rn(__fadd_rn(acc4[0], acc4[2]), __fadd_rn(acc4[1], acc4[3]));
    acc = warp_sum(acc);
    if (lane == 0) {
        if (pre != nullptr) pre[row] = acc;
        if (out != nullptr) out[row] = float_to_bf16(acc);
    }
}

__global__ void layernorm_biased_kernel(const uint16_t* __restrict__ x,
                                        const uint16_t* __restrict__ weight,
                                        const uint16_t* __restrict__ bias,
                                        uint16_t* __restrict__ out,
                                        int n,
                                        float eps) {
    extern __shared__ float sx[];
    __shared__ float red[kThreads / 32];
    __shared__ float mean_shared, rstd_shared;
    const int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) sx[i] = bf16_to_float(x[i]);
    __syncthreads();

    float part = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) part = __fadd_rn(part, sx[i]);
    part = warp_sum(part);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total = __fadd_rn(total, red[w]);
        mean_shared = total / (float) n;
    }
    __syncthreads();
    const float mean = mean_shared;

    part = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float d = sx[i] - mean;
        part = fmaf(d, d, part);
    }
    part = warp_sum(part);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total = __fadd_rn(total, red[w]);
        rstd_shared = rsqrtf(total / (float) n + eps);
    }
    __syncthreads();
    const float rstd = rstd_shared;

    for (int i = tid; i < n; i += blockDim.x) {
        const float diff = sx[i] - mean;
        const float y = __fadd_rn(__fmul_rn(__fmul_rn(diff, rstd), bf16_to_float(weight[i])),
                                  bf16_to_float(bias[i]));
        out[i] = float_to_bf16(y);
    }
}

// Quantize the four values owned by one lane of a 32-lane/128-value row, after the row amax has
// been reduced.  The values are already exactly the values to quantize (BF16-rounded where required).
__device__ __forceinline__ void quantize4(float v[4], uint8_t* dst, float* scale_out) {
    float amax = fabsf(v[0]);
#pragma unroll
    for (int i = 1; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = ceil_pow2(amax / kFp8Max);
    const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = fp8_e4m3(v[i] * inv);
    if ((threadIdx.x & 31) == 0 && scale_out != nullptr) *scale_out = scale;
}

__global__ void indexer_q_quant_kernel(const uint16_t* __restrict__ qi,
                                       const uint16_t* __restrict__ head_w,
                                       uint8_t* __restrict__ q8,
                                       float* __restrict__ wfold) {
    const int warp = threadIdx.x >> 5;   // one warp per padded head; warps 0..3 are real
    const int lane = threadIdx.x & 31;
    if (warp >= 32) return;
    uint8_t* out = q8 + (size_t) warp * 128;
    if (warp >= 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[lane * 4 + i] = 0;
        if (lane == 0) wfold[warp] = 0.0f;
        return;
    }
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bf16_to_float(qi[warp * 128 + lane * 4 + i]);
    float scale = 0.0f;
    quantize4(v, out + lane * 4, &scale);
    if (lane == 0) {
        const float hw = bf16_to_float(head_w[warp]);
        wfold[warp] = __fmul_rn(__fmul_rn(hw, scale), kIndexWeightsScale);
    }
}

__global__ void indexer_k_write_kernel(const uint16_t* __restrict__ ki,
                                       const uint16_t* __restrict__ norm_weight,
                                       const uint16_t* __restrict__ norm_bias,
                                       uint8_t* __restrict__ layer_cache,
                                       int64_t pos) {
    const int lane = threadIdx.x & 31;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = bf16_to_float(ki[lane * 4 + i]);

    float part = __fadd_rn(__fadd_rn(x[0], x[1]), __fadd_rn(x[2], x[3]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, off));
    const float mean = part / 128.0f;

    float varpart = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float d = x[i] - mean;
        varpart = fmaf(d, d, varpart);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) varpart = __fadd_rn(varpart, __shfl_xor_sync(0xffffffffu, varpart, off));
    const float rstd = rsqrtf(varpart / 128.0f + 1e-6f);

    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float diff = x[i] - mean;
        const float y = __fadd_rn(__fmul_rn(__fmul_rn(diff, rstd), bf16_to_float(norm_weight[lane * 4 + i])),
                                  bf16_to_float(norm_bias[lane * 4 + i]));
        qv[i] = bf16_round(y);   // the deliberate pre-quantization BF16 rounding of SPEC-DSA
    }

    const int64_t page = pos / 64;
    const int slot = (int) (pos - page * 64);
    uint8_t* pagep = layer_cache + (size_t) page * (64 * 132);
    quantize4(qv, pagep + slot * 128 + lane * 4, nullptr);
    // quantize4 computed the scale in every lane; recompute the same scalar here rather than adding
    // shared memory to a one-warp kernel.
    float amax = fabsf(qv[0]);
#pragma unroll
    for (int i = 1; i < 4; ++i) amax = fmaxf(amax, fabsf(qv[i]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) *reinterpret_cast<float*>(pagep + 64 * 128 + slot * 4) = ceil_pow2(amax / kFp8Max);
}

__global__ void main_kv_write_fp8_kernel(const uint16_t* __restrict__ k,
                                         const uint16_t* __restrict__ v,
                                         uint8_t* __restrict__ row) {
    const int warp = threadIdx.x >> 5;   // K0, K1, V0, V1
    const int lane = threadIdx.x & 31;
    if (warp >= 4) return;
    const uint16_t* src = warp < 2 ? k + (warp * 128) : v + ((warp - 2) * 128);
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = bf16_to_float(src[lane * 4 + i]);
    quantize4(qv, row + warp * 128 + lane * 4, nullptr);
    float amax = fabsf(qv[0]);
#pragma unroll
    for (int i = 1; i < 4; ++i) amax = fmaxf(amax, fabsf(qv[i]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) *reinterpret_cast<float*>(row + 512 + warp * 4) = ceil_pow2(amax / kFp8Max);
}

__global__ void main_kv_write_q4_kernel(const uint16_t* __restrict__ k,
                                        const uint16_t* __restrict__ v,
                                        uint8_t* __restrict__ row) {
    const int warp = threadIdx.x >> 5;   // K0, K1, V0, V1
    const int lane = threadIdx.x & 31;
    if (warp >= 4) return;
    const uint16_t* src = warp < 2 ? k + (warp * 128) : v + ((warp - 2) * 128);
    float qv[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = bf16_to_float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(qv[i]));
    }
    // 4 consecutive lanes = 16 consecutive elements per fp16 scale group.
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const __half sc_h = __float2half(amax > 0.0f ? (amax / 7.0f) : 0.0f);
    const float sc_f = __half2float(sc_h);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    uint16_t packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = (int) rintf(qv[i] * inv);
        q = q < -7 ? -7 : (q > 7 ? 7 : q);
        packed |= (uint16_t) ((q + 8) & 0xFu) << (4 * i);
    }
    *reinterpret_cast<uint16_t*>(row + warp * 64 + lane * 2) = packed;
    if ((lane & 3) == 0) {
        reinterpret_cast<__half*>(row + 256)[warp * 8 + (lane >> 2)] = sc_h;
    }
}

__global__ void convert_scaled_bf16_kernel(uint16_t* __restrict__ W,
                                           const float* __restrict__ qscale,
                                           int rows,
                                           int cols) {
    const int64_t total = (int64_t) rows * cols;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = (int) (i / cols);
    const int col = (int) (i - (int64_t) row * cols);
    const float scale = qscale[(size_t) row * (cols / 32) + col / 32];
    const float x = bf16_to_float(W[i]);
    const float divided = x / scale;
    const uint8_t q = fp8_e4m3(divided);
    const float qf = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) q, __NV_E4M3)));
    W[i] = float_to_bf16(qf * scale);
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_float(in[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = float_to_bf16(in[i]);
}

__global__ void bf16_to_q8_1_kernel(const uint16_t* __restrict__ in, block_q8_1* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    q8_1_store_val(bf16_to_float(in[i]), out, i);
}

__global__ void relu2_quantize_q8_1_kernel(const float* __restrict__ in, block_q8_1* __restrict__ out, int n, float clamp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = in[i];
    const float c = bf16_round(clamp * tanhf(x / clamp));
    const float r = c > 0.0f ? c : 0.0f;
    const float h = __fmul_rn(r, r);
    q8_1_store_val(h, out, i);
}

__global__ void set_i32_kernel(int32_t* __restrict__ p, int32_t v) { *p = v; }

// ---- Fused Q8_0 x Q8_1 __dp4a GEMV (1 warp/row, 8 warps/CTA, shared-memory x_q8_1) ----
__device__ __forceinline__ int load_i32_align2(const int8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (int) ((uint32_t) __ldg(h) | ((uint32_t) __ldg(h + 1) << 16));
}

__device__ __forceinline__ float q8_0_row_dot_smem(const block_q8_0* __restrict__ wrow,
                                                   const block_q8_1* __restrict__ sx,
                                                   int nb, int lane) {
    const int g = lane >> 2;   // 0..7 blocks per warp iter
    const int q = lane & 3;    // 0..3 -> 8 int8s per lane
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + g;
        if (b < nb) {
            const block_q8_0* wb = wrow + b;
            const block_q8_1& xb = sx[b];
            const int w0 = load_i32_align2(wb->qs + q * 8);
            const int w1 = load_i32_align2(wb->qs + q * 8 + 4);
            const int* xp = reinterpret_cast<const int*>(xb.qs + q * 8);
            int s = __dp4a(w0, xp[0], 0);
            s = __dp4a(w1, xp[1], s);
            const float dw = __half2float(__ldg(&wb->d));
            const float dx = __half2float(__low2half(xb.ds));
            acc = fmaf((float) s, dw * dx, acc);
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ void load_x_smem(const block_q8_1* __restrict__ x,
                                            block_q8_1* __restrict__ sx,
                                            int nb, int tid) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x);
    uint32_t* dst = reinterpret_cast<uint32_t*>(sx);
    const int n_words = nb * (int) (sizeof(block_q8_1) / sizeof(uint32_t));
    for (int i = tid; i < n_words; i += kThreads) {
        dst[i] = __ldg(src + i);
    }
}

__global__ void __launch_bounds__(kThreads) q8_0_gemv_kernel(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ x,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int rows, int nb) {
    extern __shared__ block_q8_1 sq8[];
    const int tid = threadIdx.x;
    load_x_smem(x, sq8, nb, tid);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (kThreads >> 5) + warp;
    if (row >= rows) return;

    const float v = q8_0_row_dot_smem(W + (size_t) row * nb, sq8, nb, lane);
    if (lane == 0) {
        if (out_f32 != nullptr) out_f32[row] = v;
        if (out_bf16 != nullptr) out_bf16[row] = float_to_bf16(v);
    }
}

// 4-warp (128-thread) CTA computes 32 rows (8 rows/warp, 8x SMEM x_q8_1 reuse!) -> clamped ReLU^2 -> 1 block_q8_1.
__global__ void __launch_bounds__(128) q8_0_gemv_relu2_q8_1_kernel(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ x,
    block_q8_1* __restrict__ out_q8_1,
    int rows, int nb, float clamp) {
    extern __shared__ block_q8_1 sq8[];
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x);
    uint32_t* dst = reinterpret_cast<uint32_t*>(sq8);
    const int n_words = nb * (int) (sizeof(block_q8_1) / sizeof(uint32_t));
    for (int i = tid; i < n_words; i += 128) dst[i] = __ldg(src + i);
    __syncthreads();

    const int blk = blockIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_clamp = 1.0f / clamp;
#pragma unroll
    for (int r = warp; r < 32; r += 4) {
        const int row = blk * 32 + r;
        const float s = q8_0_row_dot_smem(W + (size_t) row * nb, sq8, nb, lane);
        if (lane == 0) {
            const float c = bf16_round(clamp * tanhf(s * inv_clamp));
            sh[r] = c > 0.0f ? __fmul_rn(c, c) : 0.0f;
        }
    }
    __syncthreads();
    if (warp == 0) {
        q8_1_store_val(sh[lane], out_q8_1, blk * 32 + lane);
    }
}

// 4-warp (128-thread) CTA computes 32 rows -> writes fp32 out_f32 + block_q8_1 out_q8_1 + optionally zeroes zero_buf.
__global__ void __launch_bounds__(128) q8_0_gemv_f32_q8_1_zero_kernel(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ x,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8_1,
    float* __restrict__ zero_buf,
    int rows, int nb) {
    extern __shared__ block_q8_1 sq8[];
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x);
    uint32_t* dst = reinterpret_cast<uint32_t*>(sq8);
    const int n_words = nb * (int) (sizeof(block_q8_1) / sizeof(uint32_t));
    for (int i = tid; i < n_words; i += 128) dst[i] = __ldg(src + i);
    __syncthreads();

    const int blk = blockIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int r = warp; r < 32; r += 4) {
        const int row = blk * 32 + r;
        const float s = q8_0_row_dot_smem(W + (size_t) row * nb, sq8, nb, lane);
        if (lane == 0) {
            sh[r] = s;
            out_f32[row] = s;
            if (zero_buf != nullptr) zero_buf[row] = 0.0f;
        }
    }
    __syncthreads();
    if (warp == 0 && out_q8_1 != nullptr) {
        q8_1_store_val(sh[lane], out_q8_1, blk * 32 + lane);
    }
}

// Vectorized uint4 (8 BF16s/load) + SMEM BF16 GEMV -> fp32 (4 warps/CTA = 128 CTAs for 512 rows).
__global__ void __launch_bounds__(128) bf16_gemv_f32_fast_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ x,
    float* __restrict__ out_f32,
    int rows, int cols) {
    extern __shared__ uint16_t sx_bf16[];
    const int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* s4 = reinterpret_cast<uint4*>(sx_bf16);
    const int n4 = cols >> 3;
    for (int i = tid; i < n4; i += 128) s4[i] = __ldg(x4 + i);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t) row * cols);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = lane; c < n4; c += 32) {
        const uint4 wv = __ldg(w4 + c);
        const uint4 xv = s4[c];
        acc0 = fmaf(bf16_to_float((uint16_t) (wv.x & 0xffffu)), bf16_to_float((uint16_t) (xv.x & 0xffffu)), acc0);
        acc1 = fmaf(bf16_to_float((uint16_t) (wv.x >> 16)),     bf16_to_float((uint16_t) (xv.x >> 16)),     acc1);
        acc0 = fmaf(bf16_to_float((uint16_t) (wv.y & 0xffffu)), bf16_to_float((uint16_t) (xv.y & 0xffffu)), acc0);
        acc1 = fmaf(bf16_to_float((uint16_t) (wv.y >> 16)),     bf16_to_float((uint16_t) (xv.y >> 16)),     acc1);
        acc0 = fmaf(bf16_to_float((uint16_t) (wv.z & 0xffffu)), bf16_to_float((uint16_t) (xv.z & 0xffffu)), acc0);
        acc1 = fmaf(bf16_to_float((uint16_t) (wv.z >> 16)),     bf16_to_float((uint16_t) (xv.z >> 16)),     acc1);
        acc0 = fmaf(bf16_to_float((uint16_t) (wv.w & 0xffffu)), bf16_to_float((uint16_t) (xv.w & 0xffffu)), acc0);
        acc1 = fmaf(bf16_to_float((uint16_t) (wv.w >> 16)),     bf16_to_float((uint16_t) (xv.w >> 16)),     acc1);
    }
    const float acc = warp_sum(__fadd_rn(acc0, acc1));
    if (lane == 0) out_f32[row] = acc;
}

__global__ void __launch_bounds__(kThreads) q8_0_gemv_multi3_bf16_kernel(
    const block_q8_0* __restrict__ W0, uint16_t* __restrict__ O0, int r0,
    const block_q8_0* __restrict__ W1, uint16_t* __restrict__ O1, int r1,
    const block_q8_0* __restrict__ W2, uint16_t* __restrict__ O2, int r2,
    const block_q8_1* __restrict__ x, int nb) {
    extern __shared__ block_q8_1 sq8[];
    const int tid = threadIdx.x;
    load_x_smem(x, sq8, nb, tid);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (kThreads >> 5) + warp;

    const block_q8_0* W = nullptr;
    uint16_t* O = nullptr;
    int lrow = 0;
    if (row < r0) {
        W = W0; O = O0; lrow = row;
    } else if (row < r0 + r1) {
        W = W1; O = O1; lrow = row - r0;
    } else if (row < r0 + r1 + r2) {
        W = W2; O = O2; lrow = row - r0 - r1;
    } else {
        return;
    }
    const float v = q8_0_row_dot_smem(W + (size_t) lrow * nb, sq8, nb, lane);
    if (lane == 0) O[lrow] = float_to_bf16(v);
}

__global__ void __launch_bounds__(kThreads) q8_0_gemv_multi4_bf16_kernel(
    const block_q8_0* __restrict__ W0, uint16_t* __restrict__ O0, int r0,
    const block_q8_0* __restrict__ W1, uint16_t* __restrict__ O1, int r1,
    const block_q8_0* __restrict__ W2, uint16_t* __restrict__ O2, int r2,
    const block_q8_0* __restrict__ W3, uint16_t* __restrict__ O3, int r3,
    const block_q8_1* __restrict__ x, int nb) {
    extern __shared__ block_q8_1 sq8[];
    const int tid = threadIdx.x;
    load_x_smem(x, sq8, nb, tid);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (kThreads >> 5) + warp;

    const block_q8_0* W = nullptr;
    uint16_t* O = nullptr;
    int lrow = 0;
    if (row < r0) {
        W = W0; O = O0; lrow = row;
    } else if (row < r0 + r1) {
        W = W1; O = O1; lrow = row - r0;
    } else if (row < r0 + r1 + r2) {
        W = W2; O = O2; lrow = row - r0 - r1;
    } else if (row < r0 + r1 + r2 + r3) {
        W = W3; O = O3; lrow = row - r0 - r1 - r2;
    } else {
        return;
    }
    const float v = q8_0_row_dot_smem(W + (size_t) lrow * nb, sq8, nb, lane);
    if (lane == 0) O[lrow] = float_to_bf16(v);
}

__global__ void __launch_bounds__(kThreads) bf16_gemv_pair_kernel(
    const uint16_t* __restrict__ W0, uint16_t* __restrict__ O0, int r0,
    const uint16_t* __restrict__ W1, uint16_t* __restrict__ O1, int r1,
    const uint16_t* __restrict__ x, int cols) {
    constexpr int warps_per_cta = kThreads >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_cta + warp;

    const uint16_t* W = nullptr;
    uint16_t* O = nullptr;
    int lrow = 0;
    if (row < r0) {
        W = W0; O = O0; lrow = row;
    } else if (row < r0 + r1) {
        W = W1; O = O1; lrow = row - r0;
    } else {
        return;
    }
    const uint16_t* wrow = W + (size_t) lrow * cols;
    float acc = 0.0f;
    for (int c = lane * 4; c < cols; c += 128) {
        const uint2 wv = *reinterpret_cast<const uint2*>(wrow + c);
        const uint2 xv = *reinterpret_cast<const uint2*>(x + c);
        acc = fmaf(bf16_to_float((uint16_t) (wv.x & 0xffffu)), bf16_to_float((uint16_t) (xv.x & 0xffffu)), acc);
        acc = fmaf(bf16_to_float((uint16_t) (wv.x >> 16)),     bf16_to_float((uint16_t) (xv.x >> 16)),     acc);
        acc = fmaf(bf16_to_float((uint16_t) (wv.y & 0xffffu)), bf16_to_float((uint16_t) (xv.y & 0xffffu)), acc);
        acc = fmaf(bf16_to_float((uint16_t) (wv.y >> 16)),     bf16_to_float((uint16_t) (xv.y >> 16)),     acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) O[lrow] = float_to_bf16(acc);
}

// ---- Batched multi-token (B >= 2) prefill / decode_batch kernels ----

__global__ void replicate_embedding_batch_kernel(const uint16_t* __restrict__ embd,
                                                 uint16_t* __restrict__ streams,
                                                 int hidden) {
    const int t = blockIdx.x;
    const uint16_t* e = embd + (size_t) t * hidden;
    uint16_t* st = streams + (size_t) t * kStreams * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const uint16_t v = e[i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) st[(size_t) s * hidden + i] = v;
    }
}

__global__ void wide_read_batch_kernel(const uint16_t* __restrict__ streams,
                                       ReadCoefs coefs,
                                       const uint16_t* __restrict__ norm_weight,
                                       uint16_t* __restrict__ out_normed,
                                       block_q8_1* __restrict__ out_q8_1,
                                       int hidden,
                                       float eps) {
    extern __shared__ float smix[];
    __shared__ float red[kThreads / 32];
    __shared__ float inv_shared;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t* st = streams + (size_t) t * kStreams * hidden;
    uint16_t* ob = out_normed != nullptr ? (out_normed + (size_t) t * hidden) : nullptr;
    block_q8_1* oq = out_q8_1 != nullptr ? (out_q8_1 + (size_t) t * (hidden >> 5)) : nullptr;

    for (int i = tid; i < hidden; i += blockDim.x) {
        float mix = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            mix = fmaf(coefs.alpha[s], bf16_to_float(st[(size_t) s * hidden + i]), mix);
        }
        smix[i] = bf16_round(mix);
    }
    __syncthreads();

    float part = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        part = __fadd_rn(part, __fmul_rn(smix[i], smix[i]));
    }
    part = warp_sum(part);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total = __fadd_rn(total, red[w]);
        inv_shared = rsqrtf(total / (float) hidden + eps);
    }
    __syncthreads();
    const float inv = inv_shared;

    for (int i = tid; i < hidden; i += blockDim.x) {
        const float y = smix[i] * inv * bf16_to_float(norm_weight[i]);
        const uint16_t yb = float_to_bf16(y);
        if (ob != nullptr) ob[i] = yb;
        if (oq != nullptr) q8_1_store_val(bf16_to_float(yb), oq, i);
    }
}

__global__ void wide_write_batch_kernel(uint16_t* __restrict__ streams,
                                        const uint16_t* __restrict__ update,
                                        const uint16_t* __restrict__ extra_update,
                                        WriteCoefs coefs,
                                        int hidden) {
    const int t = blockIdx.x;
    uint16_t* st = streams + (size_t) t * kStreams * hidden;
    const uint16_t* up = update + (size_t) t * hidden;
    const uint16_t* ex = extra_update != nullptr ? (extra_update + (size_t) t * hidden) : nullptr;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float u = bf16_to_float(up[i]);
        if (ex != nullptr) u = __fadd_rn(u, bf16_to_float(ex[i]));
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const size_t off = (size_t) s * hidden + i;
            const float x = bf16_to_float(st[off]);
            st[off] = float_to_bf16(fmaf(u, coefs.w[s], x * coefs.r[s]));
        }
    }
}

__global__ void rmsnorm_f32_batch_kernel(const float* __restrict__ x,
                                         const uint16_t* __restrict__ weight,
                                         block_q8_1* __restrict__ out_q8_1,
                                         int n,
                                         float eps) {
    extern __shared__ float sx[];
    __shared__ float red[kThreads / 32];
    __shared__ float inv_shared;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xt = x + (size_t) t * n;
    block_q8_1* oq = out_q8_1 + (size_t) t * (n >> 5);
    for (int i = tid; i < n; i += blockDim.x) sx[i] = xt[i];
    __syncthreads();

    float part = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) part = fmaf(sx[i], sx[i], part);
    part = warp_sum(part);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total = __fadd_rn(total, red[w]);
        inv_shared = rsqrtf(total / (float) n + eps);
    }
    __syncthreads();
    const float inv = inv_shared;
    for (int i = tid; i < n; i += blockDim.x) {
        const float y = sx[i] * inv * bf16_to_float(weight[i]);
        q8_1_store_val(y, oq, i);
    }
}

__global__ void layernorm_biased_batch_kernel(const uint16_t* __restrict__ x,
                                              const uint16_t* __restrict__ weight,
                                              const uint16_t* __restrict__ bias,
                                              uint16_t* __restrict__ out_bf16,
                                              block_q8_1* __restrict__ out_q8_1,
                                              int n,
                                              float eps) {
    extern __shared__ float sx[];
    __shared__ float red[kThreads / 32];
    __shared__ float mean_s;
    __shared__ float inv_s;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t* xt = x + (size_t) t * n;
    uint16_t* ob = out_bf16 != nullptr ? (out_bf16 + (size_t) t * n) : nullptr;
    block_q8_1* oq = out_q8_1 != nullptr ? (out_q8_1 + (size_t) t * (n >> 5)) : nullptr;

    float part = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = bf16_to_float(xt[i]);
        sx[i] = v;
        part += v;
    }
    part = warp_sum(part);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total += red[w];
        mean_s = total / (float) n;
    }
    __syncthreads();
    const float mean = mean_s;

    float vpart = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float d = sx[i] - mean;
        sx[i] = d;
        vpart = fmaf(d, d, vpart);
    }
    vpart = warp_sum(vpart);
    if ((tid & 31) == 0) red[tid >> 5] = vpart;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) total += red[w];
        inv_s = rsqrtf(total / (float) n + eps);
    }
    __syncthreads();
    const float inv = inv_s;

    for (int i = tid; i < n; i += blockDim.x) {
        const float y = fmaf(sx[i] * inv, bf16_to_float(weight[i]), bf16_to_float(bias[i]));
        const uint16_t yb = float_to_bf16(y);
        if (ob != nullptr) ob[i] = yb;
        if (oq != nullptr) q8_1_store_val(bf16_to_float(yb), oq, i);
    }
}

// K-tiled BN-templated Q8_0 x Q8_1 __dp4a GEMM (reads each Q8_0 weight ONCE per up to BN tokens!).
// Templating on BN in {2,3,4,5,6,8,16} keeps acc[BN] 100% in registers (zero local-memory spills)
// and shrinks shared memory proportionally for small speculative/concurrent batches (B=2..8).
constexpr int kGemmBN = 16;
constexpr int kGemmKT = 32;

template <int BN>
__device__ __forceinline__ void q8_0_row_dot_tile_bn(
    const block_q8_0* __restrict__ wrow,
    const block_q8_1* __restrict__ X,
    block_q8_1 (*__restrict__ tile_x)[kGemmKT],
    int nb, int col0, int tn, int tid, int lane,
    float acc[BN]) {
#pragma unroll
    for (int t = 0; t < BN; ++t) acc[t] = 0.0f;

    const int g = lane >> 2;   // 0..7
    const int q = lane & 3;    // 0..3
    const int words_per_blk = (int) (sizeof(block_q8_1) / sizeof(uint32_t));  // 9

    for (int kb0 = 0; kb0 < nb; kb0 += kGemmKT) {
        const int klen = (nb - kb0 < kGemmKT) ? (nb - kb0) : kGemmKT;
        const int total_words = tn * klen * words_per_blk;
        for (int idx = tid; idx < total_words; idx += kThreads) {
            const int blk_idx = idx / words_per_blk;
            const int w_off = idx - blk_idx * words_per_blk;
            const int t_idx = blk_idx / klen;
            const int k_idx = blk_idx - t_idx * klen;
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(X + (size_t) (col0 + t_idx) * nb + kb0 + k_idx);
            uint32_t* dp = reinterpret_cast<uint32_t*>(&tile_x[t_idx][k_idx]);
            dp[w_off] = __ldg(sp + w_off);
        }
        __syncthreads();

        if (wrow != nullptr) {
            for (int kb = 0; kb < klen; kb += 8) {
                const int b = kb + g;
                if (b < klen) {
                    const block_q8_0* wb = wrow + kb0 + b;
                    const int w0 = load_i32_align2(wb->qs + q * 8);
                    const int w1 = load_i32_align2(wb->qs + q * 8 + 4);
                    const float dw = __half2float(__ldg(&wb->d));
                    if (tn == BN) {
#pragma unroll
                        for (int t = 0; t < BN; ++t) {
                            const block_q8_1& xb = tile_x[t][b];
                            const int* xp = reinterpret_cast<const int*>(xb.qs + q * 8);
                            int s = __dp4a(w0, xp[0], 0);
                            s = __dp4a(w1, xp[1], s);
                            acc[t] = fmaf((float) s, dw * __half2float(__low2half(xb.ds)), acc[t]);
                        }
                    } else {
                        for (int t = 0; t < tn; ++t) {
                            const block_q8_1& xb = tile_x[t][b];
                            const int* xp = reinterpret_cast<const int*>(xb.qs + q * 8);
                            int s = __dp4a(w0, xp[0], 0);
                            s = __dp4a(w1, xp[1], s);
                            acc[t] = fmaf((float) s, dw * __half2float(__low2half(xb.ds)), acc[t]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BN>
__global__ void __launch_bounds__(kThreads) q8_0_gemm_batch_kernel(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int B, int rows, int nb, int ld_out) {
    __shared__ block_q8_1 tile_x[BN][kGemmKT];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (kThreads >> 5) + warp;
    const int col0 = blockIdx.y * BN;
    const int tn = (B - col0 < BN) ? (B - col0) : BN;
    const block_q8_0* wrow = (row < rows) ? (W + (size_t) row * nb) : nullptr;

    float acc[BN];
    q8_0_row_dot_tile_bn<BN>(wrow, X, tile_x, nb, col0, tn, tid, lane, acc);
    if (row >= rows) return;

    if (tn == BN) {
#pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) {
                const size_t idx = (size_t) (col0 + t) * ld_out + row;
                if (out_f32 != nullptr) out_f32[idx] = v;
                if (out_bf16 != nullptr) out_bf16[idx] = float_to_bf16(v);
            }
        }
    } else {
        for (int t = 0; t < tn; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) {
                const size_t idx = (size_t) (col0 + t) * ld_out + row;
                if (out_f32 != nullptr) out_f32[idx] = v;
                if (out_bf16 != nullptr) out_bf16[idx] = float_to_bf16(v);
            }
        }
    }
}

template <int BN>
__global__ void __launch_bounds__(kThreads) q8_0_gemm_multi3_bf16_batch_kernel(
    const block_q8_0* __restrict__ W0, int r0,
    const block_q8_0* __restrict__ W1, int r1,
    const block_q8_0* __restrict__ W2, int r2,
    const block_q8_1* __restrict__ X,
    uint16_t* __restrict__ out0,
    uint16_t* __restrict__ out1,
    uint16_t* __restrict__ out2,
    int B, int nb) {
    __shared__ block_q8_1 tile_x[BN][kGemmKT];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (kThreads >> 5) + warp;
    const int col0 = blockIdx.y * BN;
    const int tn = (B - col0 < BN) ? (B - col0) : BN;
    const int total = r0 + r1 + r2;

    const block_q8_0* wrow = nullptr;
    uint16_t* dst = nullptr;
    int lrow = 0;
    int ld = 0;
    if (row < r0) {
        wrow = W0 + (size_t) row * nb;
        dst = out0; lrow = row; ld = r0;
    } else if (row < r0 + r1) {
        wrow = W1 + (size_t) (row - r0) * nb;
        dst = out1; lrow = row - r0; ld = r1;
    } else if (row < total) {
        wrow = W2 + (size_t) (row - r0 - r1) * nb;
        dst = out2; lrow = row - r0 - r1; ld = r2;
    }

    float acc[BN];
    q8_0_row_dot_tile_bn<BN>(wrow, X, tile_x, nb, col0, tn, tid, lane, acc);
    if (row >= total) return;

    if (tn == BN) {
#pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) dst[(size_t) (col0 + t) * ld + lrow] = float_to_bf16(v);
        }
    } else {
        for (int t = 0; t < tn; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) dst[(size_t) (col0 + t) * ld + lrow] = float_to_bf16(v);
        }
    }
}

__global__ void __launch_bounds__(256) dsa_prefill_prep_batch_kernel(
    const uint16_t* __restrict__ k_main,
    const uint16_t* __restrict__ v_main,
    const uint16_t* __restrict__ qi,
    const uint16_t* __restrict__ ki,
    const uint16_t* __restrict__ head_w,
    const uint16_t* __restrict__ kn_w,
    const uint16_t* __restrict__ kn_b,
    uint8_t* __restrict__ layer_indexer,
    uint8_t* __restrict__ layer_kv,
    uint64_t kv_row_bytes,
    bool kv_q4,
    uint8_t* __restrict__ out_q8,
    float* __restrict__ out_wfold,
    int32_t* __restrict__ out_end_lengths,
    int32_t* __restrict__ out_tok_to_req,
    int64_t pos0) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t cur_pos = pos0 + t;

    // 1. Indexer Q quant: warps 0..3 quantize real heads 0..3; zero padded heads 4..31.
    uint8_t* q8_t = out_q8 + (size_t) t * (32 * 128);
    float* wf_t = out_wfold + (size_t) t * 32;
    if (warp < 4) {
        float v[4];
        const uint16_t* qi_t = qi + (size_t) t * 512 + warp * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = bf16_to_float(qi_t[lane * 4 + i]);
        float scale = 0.0f;
        quantize4(v, q8_t + warp * 128 + lane * 4, &scale);
        if (lane == 0) {
            const float hw = bf16_to_float(head_w[(size_t) t * 4 + warp]);
            wf_t[warp] = __fmul_rn(__fmul_rn(hw, scale), kIndexWeightsScale);
        }
    } else {
        // Warps 4..7 zero padded heads 4..31 (28 * 128 = 3584 bytes = 896 uint32s) in parallel.
        uint32_t* z = reinterpret_cast<uint32_t*>(q8_t + 4 * 128);
        const int local = (warp - 4) * 32 + lane;
        for (int i = local; i < (28 * 128) / 4; i += 128) z[i] = 0u;
        if (local < 28) wf_t[4 + local] = 0.0f;
    }

    // 2. Indexer K write: warp 4 runs 128-wide biased LayerNorm + FP8 write into page slot.
    if (warp == 4) {
        const uint16_t* ki_t = ki + (size_t) t * 128;
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = bf16_to_float(ki_t[lane * 4 + i]);
        float part = __fadd_rn(__fadd_rn(x[0], x[1]), __fadd_rn(x[2], x[3]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, off));
        const float mean = part / 128.0f;
        float varpart = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float d = x[i] - mean;
            varpart = fmaf(d, d, varpart);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) varpart = __fadd_rn(varpart, __shfl_xor_sync(0xffffffffu, varpart, off));
        const float rstd = rsqrtf(varpart / 128.0f + 1e-6f);
        float qv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float diff = x[i] - mean;
            const float y = __fadd_rn(__fmul_rn(__fmul_rn(diff, rstd), bf16_to_float(kn_w[lane * 4 + i])),
                                      bf16_to_float(kn_b[lane * 4 + i]));
            qv[i] = bf16_round(y);
        }
        const int64_t page = cur_pos / 64;
        const int slot = (int) (cur_pos - page * 64);
        uint8_t* pagep = layer_indexer + (size_t) page * (64 * 132);
        quantize4(qv, pagep + slot * 128 + lane * 4, nullptr);
        float amax = fabsf(qv[0]);
#pragma unroll
        for (int i = 1; i < 4; ++i) amax = fmaxf(amax, fabsf(qv[i]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) *reinterpret_cast<float*>(pagep + 64 * 128 + slot * 4) = ceil_pow2(amax / kFp8Max);
    }

    // 3. Main KV write: warps 0..3 (K0, K1, V0, V1).
    if (warp < 4) {
        const uint16_t* km = k_main + (size_t) t * 256;
        const uint16_t* vm = v_main + (size_t) t * 256;
        const uint16_t* src = (warp < 2) ? (km + warp * 128) : (vm + (warp - 2) * 128);
        uint8_t* row = layer_kv + (size_t) cur_pos * kv_row_bytes;
        float qv[4];
        if (kv_q4) {
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf16_to_float(src[lane * 4 + i]);
                amax = fmaxf(amax, fabsf(qv[i]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const __half sc_h = __float2half(amax > 0.0f ? (amax / 7.0f) : 0.0f);
            const float sc_f = __half2float(sc_h);
            const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            uint16_t packed = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int q = (int) rintf(qv[i] * inv);
                q = q < -7 ? -7 : (q > 7 ? 7 : q);
                packed |= (uint16_t) ((q + 8) & 0xFu) << (4 * i);
            }
            *reinterpret_cast<uint16_t*>(row + warp * 64 + lane * 2) = packed;
            if ((lane & 3) == 0) reinterpret_cast<__half*>(row + 256)[warp * 8 + (lane >> 2)] = sc_h;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[i] = bf16_to_float(src[lane * 4 + i]);
            quantize4(qv, row + warp * 128 + lane * 4, nullptr);
            float amax = fabsf(qv[0]);
#pragma unroll
            for (int i = 1; i < 4; ++i) amax = fmaxf(amax, fabsf(qv[i]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            if (lane == 0) *reinterpret_cast<float*>(row + 512 + warp * 4) = ceil_pow2(amax / kFp8Max);
        }
    }

    if (tid == 0) {
        out_end_lengths[t] = (int32_t) (cur_pos + 1);
        out_tok_to_req[t] = 0;
    }
}

template <int BN>
__global__ void __launch_bounds__(kThreads) q8_0_gemm_multi4_bf16_batch_kernel(
    const block_q8_0* __restrict__ W0, int r0,
    const block_q8_0* __restrict__ W1, int r1,
    const block_q8_0* __restrict__ W2, int r2,
    const block_q8_0* __restrict__ W3, int r3,
    const block_q8_1* __restrict__ X,
    uint16_t* __restrict__ out_qkv,
    uint16_t* __restrict__ out_gate,
    int B, int nb) {
    __shared__ block_q8_1 tile_x[BN][kGemmKT];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (kThreads >> 5) + warp;
    const int col0 = blockIdx.y * BN;
    const int tn = (B - col0 < BN) ? (B - col0) : BN;
    const int qkv_rows = r0 + r1 + r2;
    const int total = qkv_rows + r3;

    const block_q8_0* wrow = nullptr;
    if (row < r0) wrow = W0 + (size_t) row * nb;
    else if (row < r0 + r1) wrow = W1 + (size_t) (row - r0) * nb;
    else if (row < qkv_rows) wrow = W2 + (size_t) (row - r0 - r1) * nb;
    else if (row < total) wrow = W3 + (size_t) (row - qkv_rows) * nb;

    float acc[BN];
    q8_0_row_dot_tile_bn<BN>(wrow, X, tile_x, nb, col0, tn, tid, lane, acc);
    if (row >= total) return;

    const bool is_gate = (row >= qkv_rows);
    const int lrow = is_gate ? (row - qkv_rows) : row;
    const int ld = is_gate ? r3 : qkv_rows;
    uint16_t* dst = is_gate ? out_gate : out_qkv;
    if (tn == BN) {
#pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) dst[(size_t) (col0 + t) * ld + lrow] = float_to_bf16(v);
        }
    } else {
        for (int t = 0; t < tn; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) dst[(size_t) (col0 + t) * ld + lrow] = float_to_bf16(v);
        }
    }
}

__global__ void __launch_bounds__(kThreads) bf16_gemm_batch_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int B, int rows, int cols, int ld_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (kThreads >> 5) + warp;
    const int t = blockIdx.y;
    if (row >= rows || t >= B) return;
    const uint16_t* wrow = W + (size_t) row * cols;
    const uint16_t* xrow = X + (size_t) t * cols;
    float acc = 0.0f;
    for (int c = lane * 4; c < cols; c += 128) {
        const uint2 wv = *reinterpret_cast<const uint2*>(wrow + c);
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + c);
        acc = fmaf(bf16_to_float((uint16_t) (wv.x & 0xffffu)), bf16_to_float((uint16_t) (xv.x & 0xffffu)), acc);
        acc = fmaf(bf16_to_float((uint16_t) (wv.x >> 16)),     bf16_to_float((uint16_t) (xv.x >> 16)),     acc);
        acc = fmaf(bf16_to_float((uint16_t) (wv.y & 0xffffu)), bf16_to_float((uint16_t) (xv.y & 0xffffu)), acc);
        acc = fmaf(bf16_to_float((uint16_t) (wv.y >> 16)),     bf16_to_float((uint16_t) (xv.y >> 16)),     acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const size_t idx = (size_t) t * ld_out + row;
        if (out_f32 != nullptr) out_f32[idx] = acc;
        if (out_bf16 != nullptr) out_bf16[idx] = float_to_bf16(acc);
    }
}

__global__ void gather_q8_1_rows_kernel(const uint32_t* __restrict__ src,
                                        const int32_t* __restrict__ ids,
                                        uint32_t* __restrict__ dst,
                                        int m, int words_per_row) {
    const int k = blockIdx.x;
    if (k >= m) return;
    const int tok = ids[k];
    const uint32_t* sp = src + (size_t) tok * words_per_row;
    uint32_t* dp = dst + (size_t) k * words_per_row;
    for (int i = threadIdx.x; i < words_per_row; i += blockDim.x) dp[i] = sp[i];
}

__global__ void scatter_accumulate_fp32_kernel(float* __restrict__ dst,
                                               const float* __restrict__ src,
                                               const int32_t* __restrict__ ids,
                                               const float* __restrict__ weights,
                                               int m, int n) {
    const int k = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m || j >= n) return;
    const int tok = ids[k];
    dst[(size_t) tok * n + j] = __fadd_rn(dst[(size_t) tok * n + j], __fmul_rn(weights[k], src[(size_t) k * n + j]));
}

__global__ void scatter_accumulate_fp32_atomic_kernel(float* __restrict__ dst,
                                                      const float* __restrict__ src,
                                                      const int32_t* __restrict__ ids,
                                                      const float* __restrict__ weights,
                                                      int m, int n) {
    const int k = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m || j >= n) return;
    const int tok = ids[k];
    atomicAdd(dst + (size_t) tok * n + j, __fmul_rn(weights[k], src[(size_t) k * n + j]));
}

__global__ void relu2_f32_inplace_kernel(float* __restrict__ x, int n, float clamp, float inv_clamp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    if (v <= 0.0f) {
        x[i] = 0.0f;
    } else {
        const float c = bf16_round(clamp * tanhf(v * inv_clamp));
        x[i] = c * c;
    }
}

__global__ void f32_to_bf16_strided_kernel(const float* __restrict__ src,
                                           uint16_t* __restrict__ dst,
                                           int B, int rows, int dst_ld, int dst_col0) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || j >= rows) return;
    dst[(size_t) t * dst_ld + dst_col0 + j] = float_to_bf16(src[(size_t) t * rows + j]);
}

}  // namespace

void replicate_embedding(const uint16_t* embd, uint16_t* streams, int hidden, cudaStream_t stream) {
    replicate_embedding_kernel<<<1, kThreads, 0, stream>>>(embd, streams, hidden);
}

void wide_read(const uint16_t* streams, const ReadCoefs& coefs, const uint16_t* norm_weight,
               float* out_mix, float* out_norm_pre, uint16_t* out_normed, int hidden, float eps,
               cudaStream_t stream, void* out_q8_1) {
    wide_read_kernel<<<1, kThreads, (size_t) hidden * sizeof(float), stream>>>(
        streams, coefs, norm_weight, out_mix, out_norm_pre, out_normed, (block_q8_1*) out_q8_1, hidden, eps);
}

void wide_write(uint16_t* streams, const uint16_t* update, const uint16_t* extra_update,
                const WriteCoefs& coefs, int hidden, cudaStream_t stream) {
    wide_write_kernel<<<1, kThreads, 0, stream>>>(streams, update, extra_update, coefs, hidden);
}

void accumulate_fp32(float* dst, const float* src, float weight, int n, cudaStream_t stream) {
    accumulate_fp32_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, stream>>>(
        dst, src, weight, n);
}

void rmsnorm_f32(const float* x, const uint16_t* weight, float* out_fp32, uint16_t* out_bf16, int n,
                 float eps, cudaStream_t stream, void* out_q8_1, const float* add_x) {
    rmsnorm_f32_kernel<<<1, kThreads, (size_t) n * sizeof(float), stream>>>(
        x, add_x, weight, out_fp32, out_bf16, (block_q8_1*) out_q8_1, n, eps);
}

void bf16_gemv_pair(const uint16_t* W0, uint16_t* O0, int r0,
                    const uint16_t* W1, uint16_t* O1, int r1,
                    const uint16_t* x_bf16, int cols, cudaStream_t stream) {
    constexpr int warps_per_cta = kThreads >> 5;
    const int total = r0 + r1;
    const dim3 grid((unsigned) ((total + warps_per_cta - 1) / warps_per_cta));
    bf16_gemv_pair_kernel<<<grid, dim3(kThreads), 0, stream>>>(W0, O0, r0, W1, O1, r1, x_bf16, cols);
}

void bf16_gemv_f32_fast(const uint16_t* W, const uint16_t* x_bf16, float* out_f32,
                        int rows, int cols, cudaStream_t stream) {
    const dim3 grid((unsigned) ((rows + 3) / 4));
    const size_t smem = (size_t) cols * sizeof(uint16_t);
    bf16_gemv_f32_fast_kernel<<<grid, dim3(128), smem, stream>>>(W, x_bf16, out_f32, rows, cols);
}

void gemv_f32input(const uint16_t* W, const float* x, float* pre, uint16_t* out_bf16, int rows,
                   int cols, cudaStream_t stream) {
    const dim3 grid((unsigned) ((rows + 7) / 8));
    gemv_f32input_kernel<<<grid, dim3(kThreads), 0, stream>>>(W, x, pre, out_bf16, rows, cols);
}

void layernorm_biased(const uint16_t* x, const uint16_t* weight, const uint16_t* bias,
                      uint16_t* out_bf16, int n, float eps, cudaStream_t stream) {
    layernorm_biased_kernel<<<1, kThreads, (size_t) n * sizeof(float), stream>>>(
        x, weight, bias, out_bf16, n, eps);
}

void indexer_q_quant(const uint16_t* qi_bf16, const uint16_t* head_w_bf16, uint8_t* q8,
                     float* wfold, cudaStream_t stream) {
    indexer_q_quant_kernel<<<1, dim3(32 * 32), 0, stream>>>(qi_bf16, head_w_bf16, q8, wfold);
}

void indexer_k_write(const uint16_t* ki_bf16, const uint16_t* norm_weight, const uint16_t* norm_bias,
                     uint8_t* layer_cache, int64_t pos, cudaStream_t stream) {
    indexer_k_write_kernel<<<1, dim3(32), 0, stream>>>(ki_bf16, norm_weight, norm_bias, layer_cache, pos);
}

void main_kv_write_fp8(const uint16_t* k_bf16, const uint16_t* v_bf16, uint8_t* row,
                       cudaStream_t stream) {
    main_kv_write_fp8_kernel<<<1, dim3(4 * 32), 0, stream>>>(k_bf16, v_bf16, row);
}

void main_kv_write_q4(const uint16_t* k_bf16, const uint16_t* v_bf16, uint8_t* row,
                      cudaStream_t stream) {
    main_kv_write_q4_kernel<<<1, dim3(4 * 32), 0, stream>>>(k_bf16, v_bf16, row);
}

void convert_scaled_bf16(uint16_t* W, const float* qscale, int rows, int cols, cudaStream_t stream) {
    const int64_t total = (int64_t) rows * cols;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    convert_scaled_bf16_kernel<<<dim3((unsigned) blocks), dim3(kThreads), 0, stream>>>(W, qscale, rows, cols);
}

void bf16_to_f32(const uint16_t* in, float* out, int n, cudaStream_t stream) {
    bf16_to_f32_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, stream>>>(in, out, n);
}

void f32_to_bf16(const float* in, uint16_t* out, int n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, stream>>>(in, out, n);
}

void bf16_to_q8_1(const uint16_t* in, void* out_q8_1, int n, cudaStream_t stream) {
    bf16_to_q8_1_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, stream>>>(
        in, (block_q8_1*) out_q8_1, n);
}

void relu2_quantize_q8_1(const float* in, void* out_q8_1, int n, float clamp, cudaStream_t stream) {
    relu2_quantize_q8_1_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, stream>>>(
        in, (block_q8_1*) out_q8_1, n, clamp);
}

void q8_0_gemv(const void* W_q8_0, const void* x_q8_1, float* out_f32, uint16_t* out_bf16,
               int rows, int cols, cudaStream_t stream) {
    const int nb = cols >> 5;
    constexpr int warps_per_cta = kThreads >> 5;
    const dim3 grid((unsigned) ((rows + warps_per_cta - 1) / warps_per_cta));
    const size_t smem = (size_t) nb * sizeof(block_q8_1);
    q8_0_gemv_kernel<<<grid, dim3(kThreads), smem, stream>>>(
        (const block_q8_0*) W_q8_0, (const block_q8_1*) x_q8_1, out_f32, out_bf16, rows, nb);
}

void q8_0_gemv_relu2_q8_1(const void* W_q8_0, const void* x_q8_1, void* out_q8_1,
                          int rows, int cols, float clamp, cudaStream_t stream) {
    const int nb = cols >> 5;
    const dim3 grid((unsigned) (rows >> 5));
    const size_t smem = (size_t) nb * sizeof(block_q8_1);
    q8_0_gemv_relu2_q8_1_kernel<<<grid, dim3(128), smem, stream>>>(
        (const block_q8_0*) W_q8_0, (const block_q8_1*) x_q8_1, (block_q8_1*) out_q8_1, rows, nb, clamp);
}

void q8_0_gemv_f32_q8_1_zero(const void* W_q8_0, const void* x_q8_1, float* out_f32, void* out_q8_1,
                             float* zero_buf, int rows, int cols, cudaStream_t stream) {
    const int nb = cols >> 5;
    const dim3 grid((unsigned) (rows >> 5));
    const size_t smem = (size_t) nb * sizeof(block_q8_1);
    q8_0_gemv_f32_q8_1_zero_kernel<<<grid, dim3(128), smem, stream>>>(
        (const block_q8_0*) W_q8_0, (const block_q8_1*) x_q8_1, out_f32, (block_q8_1*) out_q8_1, zero_buf, rows, nb);
}

void q8_0_gemv_multi3_bf16(const void* W0, uint16_t* O0, int r0,
                           const void* W1, uint16_t* O1, int r1,
                           const void* W2, uint16_t* O2, int r2,
                           const void* x_q8_1, int cols, cudaStream_t stream) {
    const int nb = cols >> 5;
    constexpr int warps_per_cta = kThreads >> 5;
    const int total = r0 + r1 + r2;
    const dim3 grid((unsigned) ((total + warps_per_cta - 1) / warps_per_cta));
    const size_t smem = (size_t) nb * sizeof(block_q8_1);
    q8_0_gemv_multi3_bf16_kernel<<<grid, dim3(kThreads), smem, stream>>>(
        (const block_q8_0*) W0, O0, r0,
        (const block_q8_0*) W1, O1, r1,
        (const block_q8_0*) W2, O2, r2,
        (const block_q8_1*) x_q8_1, nb);
}

void q8_0_gemv_multi4_bf16(const void* W0, uint16_t* O0, int r0,
                           const void* W1, uint16_t* O1, int r1,
                           const void* W2, uint16_t* O2, int r2,
                           const void* W3, uint16_t* O3, int r3,
                           const void* x_q8_1, int cols, cudaStream_t stream) {
    const int nb = cols >> 5;
    constexpr int warps_per_cta = kThreads >> 5;
    const int total = r0 + r1 + r2 + r3;
    const dim3 grid((unsigned) ((total + warps_per_cta - 1) / warps_per_cta));
    const size_t smem = (size_t) nb * sizeof(block_q8_1);
    q8_0_gemv_multi4_bf16_kernel<<<grid, dim3(kThreads), smem, stream>>>(
        (const block_q8_0*) W0, O0, r0,
        (const block_q8_0*) W1, O1, r1,
        (const block_q8_0*) W2, O2, r2,
        (const block_q8_0*) W3, O3, r3,
        (const block_q8_1*) x_q8_1, nb);
}

void set_i32(int32_t* p, int32_t v, cudaStream_t stream) {
    set_i32_kernel<<<dim3(1), dim3(1), 0, stream>>>(p, v);
}

void replicate_embedding_batch(const uint16_t* embd, uint16_t* streams, int B, int hidden, cudaStream_t stream) {
    replicate_embedding_batch_kernel<<<dim3((unsigned) B), dim3(kThreads), 0, stream>>>(embd, streams, hidden);
}

void wide_read_batch(const uint16_t* streams, const ReadCoefs& coefs, const uint16_t* norm_weight,
                     uint16_t* out_normed, void* out_q8_1, int B, int hidden, float eps, cudaStream_t stream) {
    wide_read_batch_kernel<<<dim3((unsigned) B), dim3(kThreads), (size_t) hidden * sizeof(float), stream>>>(
        streams, coefs, norm_weight, out_normed, (block_q8_1*) out_q8_1, hidden, eps);
}

void wide_write_batch(uint16_t* streams, const uint16_t* update, const uint16_t* extra_update,
                      const WriteCoefs& coefs, int B, int hidden, cudaStream_t stream) {
    wide_write_batch_kernel<<<dim3((unsigned) B), dim3(kThreads), 0, stream>>>(
        streams, update, extra_update, coefs, hidden);
}

void rmsnorm_f32_batch(const float* x, const uint16_t* weight, void* out_q8_1, int B, int n,
                       float eps, cudaStream_t stream) {
    rmsnorm_f32_batch_kernel<<<dim3((unsigned) B), dim3(kThreads), (size_t) n * sizeof(float), stream>>>(
        x, weight, (block_q8_1*) out_q8_1, n, eps);
}

void layernorm_biased_batch(const uint16_t* x, const uint16_t* weight, const uint16_t* bias,
                            uint16_t* out_bf16, void* out_q8_1, int B, int n, float eps, cudaStream_t stream) {
    layernorm_biased_batch_kernel<<<dim3((unsigned) B), dim3(kThreads), (size_t) n * sizeof(float), stream>>>(
        x, weight, bias, out_bf16, (block_q8_1*) out_q8_1, n, eps);
}

void q8_0_gemm_batch(const void* W_q8_0, const void* X_q8_1, float* out_f32, uint16_t* out_bf16,
                     int B, int rows, int cols, int ld_out, cudaStream_t stream) {
    const int nb = cols >> 5;
    constexpr int warps_per_cta = kThreads >> 5;
    const int ld = ld_out > 0 ? ld_out : rows;
    auto launch = [&]<int BN>() {
        const dim3 grid((unsigned) ((rows + warps_per_cta - 1) / warps_per_cta),
                        (unsigned) ((B + BN - 1) / BN));
        q8_0_gemm_batch_kernel<BN><<<grid, dim3(kThreads), 0, stream>>>(
            (const block_q8_0*) W_q8_0, (const block_q8_1*) X_q8_1, out_f32, out_bf16, B, rows, nb, ld);
    };
    if (B == 2) launch.template operator()<2>();
    else if (B == 3) launch.template operator()<3>();
    else if (B == 4) launch.template operator()<4>();
    else if (B == 5) launch.template operator()<5>();
    else if (B == 6) launch.template operator()<6>();
    else if (B <= 8) launch.template operator()<8>();
    else launch.template operator()<kGemmBN>();
}

void q8_0_gemm_multi3_bf16_batch(const void* W0, int r0,
                                 const void* W1, int r1,
                                 const void* W2, int r2,
                                 const void* X_q8_1,
                                 uint16_t* out0, uint16_t* out1, uint16_t* out2,
                                 int B, int cols, cudaStream_t stream) {
    const int nb = cols >> 5;
    constexpr int warps_per_cta = kThreads >> 5;
    const int total = r0 + r1 + r2;
    auto launch = [&]<int BN>() {
        const dim3 grid((unsigned) ((total + warps_per_cta - 1) / warps_per_cta),
                        (unsigned) ((B + BN - 1) / BN));
        q8_0_gemm_multi3_bf16_batch_kernel<BN><<<grid, dim3(kThreads), 0, stream>>>(
            (const block_q8_0*) W0, r0, (const block_q8_0*) W1, r1, (const block_q8_0*) W2, r2,
            (const block_q8_1*) X_q8_1, out0, out1, out2, B, nb);
    };
    if (B == 2) launch.template operator()<2>();
    else if (B == 3) launch.template operator()<3>();
    else if (B == 4) launch.template operator()<4>();
    else if (B == 5) launch.template operator()<5>();
    else if (B == 6) launch.template operator()<6>();
    else if (B <= 8) launch.template operator()<8>();
    else launch.template operator()<kGemmBN>();
}

void dsa_prefill_prep_batch(const uint16_t* k_main, const uint16_t* v_main,
                            const uint16_t* qi, const uint16_t* ki, const uint16_t* head_w,
                            const uint16_t* kn_w, const uint16_t* kn_b,
                            uint8_t* layer_indexer, uint8_t* layer_kv, uint64_t kv_row_bytes, bool kv_q4,
                            uint8_t* out_q8, float* out_wfold,
                            int32_t* out_end_lengths, int32_t* out_tok_to_req,
                            int64_t pos0, int B, cudaStream_t stream) {
    if (B <= 0) return;
    dsa_prefill_prep_batch_kernel<<<dim3((unsigned) B), dim3(256), 0, stream>>>(
        k_main, v_main, qi, ki, head_w, kn_w, kn_b, layer_indexer, layer_kv, kv_row_bytes, kv_q4,
        out_q8, out_wfold, out_end_lengths, out_tok_to_req, pos0);
}

void q8_0_gemm_multi4_bf16_batch(const void* W0, int r0,
                                 const void* W1, int r1,
                                 const void* W2, int r2,
                                 const void* W3, int r3,
                                 const void* X_q8_1, uint16_t* out_qkv, uint16_t* out_gate,
                                 int B, int cols, cudaStream_t stream) {
    const int nb = cols >> 5;
    constexpr int warps_per_cta = kThreads >> 5;
    const int total = r0 + r1 + r2 + r3;
    auto launch = [&]<int BN>() {
        const dim3 grid((unsigned) ((total + warps_per_cta - 1) / warps_per_cta),
                        (unsigned) ((B + BN - 1) / BN));
        q8_0_gemm_multi4_bf16_batch_kernel<BN><<<grid, dim3(kThreads), 0, stream>>>(
            (const block_q8_0*) W0, r0, (const block_q8_0*) W1, r1, (const block_q8_0*) W2, r2, (const block_q8_0*) W3, r3,
            (const block_q8_1*) X_q8_1, out_qkv, out_gate, B, nb);
    };
    if (B == 2) launch.template operator()<2>();
    else if (B == 3) launch.template operator()<3>();
    else if (B == 4) launch.template operator()<4>();
    else if (B == 5) launch.template operator()<5>();
    else if (B == 6) launch.template operator()<6>();
    else if (B <= 8) launch.template operator()<8>();
    else launch.template operator()<kGemmBN>();
}

void bf16_gemm_batch(const uint16_t* W, const uint16_t* X, float* out_f32, uint16_t* out_bf16,
                     int B, int rows, int cols, int ld_out, cudaStream_t stream) {
    constexpr int warps_per_cta = kThreads >> 5;
    const dim3 grid((unsigned) ((rows + warps_per_cta - 1) / warps_per_cta), (unsigned) B);
    bf16_gemm_batch_kernel<<<grid, dim3(kThreads), 0, stream>>>(
        W, X, out_f32, out_bf16, B, rows, cols, ld_out > 0 ? ld_out : rows);
}

void gather_q8_1_rows(const void* src_q8_1, const int32_t* ids, void* dst_q8_1,
                      int m, int nb, cudaStream_t stream) {
    const int words_per_row = nb * (int) (sizeof(block_q8_1) / sizeof(uint32_t));
    gather_q8_1_rows_kernel<<<dim3((unsigned) m), dim3(kThreads), 0, stream>>>(
        (const uint32_t*) src_q8_1, ids, (uint32_t*) dst_q8_1, m, words_per_row);
}

void scatter_accumulate_fp32(float* dst, const float* src, const int32_t* ids, const float* weights,
                             int m, int n, cudaStream_t stream) {
    scatter_accumulate_fp32_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads), (unsigned) m),
                                     dim3(kThreads), 0, stream>>>(dst, src, ids, weights, m, n);
}

void scatter_accumulate_fp32_atomic(float* dst, const float* src, const int32_t* ids, const float* weights,
                                    int m, int n, cudaStream_t stream) {
    if (m <= 0) return;
    scatter_accumulate_fp32_atomic_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads), (unsigned) m),
                                            dim3(kThreads), 0, stream>>>(dst, src, ids, weights, m, n);
}

void relu2_f32_inplace(float* x, int n, float clamp, cudaStream_t stream) {
    if (n <= 0) return;
    relu2_f32_inplace_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, stream>>>(
        x, n, clamp, 1.0f / clamp);
}

void f32_to_bf16_strided(const float* src, uint16_t* dst, int B, int rows, int dst_ld, int dst_col0,
                         cudaStream_t stream) {
    if (B <= 0 || rows <= 0) return;
    f32_to_bf16_strided_kernel<<<dim3((unsigned) ((rows + kThreads - 1) / kThreads), (unsigned) B),
                                 dim3(kThreads), 0, stream>>>(src, dst, B, rows, dst_ld, dst_col0);
}

namespace {

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float red[kThreads / 32];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = threadIdx.x < (kThreads / 32) ? red[threadIdx.x] : 0.0f;
        s = warp_sum(s);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    return red[0];
}

__global__ void rmsnorm_bf16_batch_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                          uint16_t* __restrict__ out_bf16, block_q8_1* __restrict__ out_q8_1,
                                          int n, float eps, int out_ld, int out_col0) {
    const int b = (int) blockIdx.x;
    const uint16_t* xb = x + (size_t) b * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = bf16_to_float(xb[i]);
        s += v * v;
    }
    const float ss = block_sum_256(s);
    const float inv = rsqrtf(ss / (float) n + eps);
    uint16_t* ob = out_bf16 != nullptr ? (out_bf16 + (size_t) b * out_ld + out_col0) : nullptr;
    if (out_q8_1 != nullptr) {
        const int nb = n >> 5;
        block_q8_1* qb = out_q8_1 + (size_t) b * nb;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int nwarps = blockDim.x >> 5;
        for (int blk = warp; blk < nb; blk += nwarps) {
            const int idx = (blk << 5) + lane;
            const float y = bf16_to_float(xb[idx]) * inv * bf16_to_float(w[idx]);
            const uint16_t yb = float_to_bf16(y);
            if (ob != nullptr) ob[idx] = yb;
            const float yf = bf16_to_float(yb);
            float amax = fabsf(yf);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float d = amax / 127.0f;
            const int q = amax > 0.0f ? max(-127, min(127, __float2int_rn(yf / d))) : 0;
            float sum = (float) q * d;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            qb[blk].qs[lane] = (int8_t) q;
            if (lane == 0) qb[blk].ds = __halves2half2(__float2half_rn(d), __float2half_rn(sum));
        }
    } else if (ob != nullptr) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float y = bf16_to_float(xb[i]) * inv * bf16_to_float(w[i]);
            ob[i] = float_to_bf16(y);
        }
    }
}

__global__ void bf16_add_rmsnorm_batch_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b_in,
                                              const uint16_t* __restrict__ c_in, const uint16_t* __restrict__ w,
                                              uint16_t* __restrict__ out_res, uint16_t* __restrict__ out_norm,
                                              block_q8_1* __restrict__ out_q8_1, int n, float eps) {
    const int b = (int) blockIdx.x;
    const size_t base = (size_t) b * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = bf16_to_float(a[base + i]) + bf16_to_float(b_in[base + i]);
        if (c_in != nullptr) v += bf16_to_float(c_in[base + i]);
        const uint16_t vb = float_to_bf16(v);
        if (out_res != nullptr) out_res[base + i] = vb;
        const float vf = bf16_to_float(vb);
        s += vf * vf;
    }
    const float ss = block_sum_256(s);
    const float inv = rsqrtf(ss / (float) n + eps);
    if (out_q8_1 != nullptr) {
        const int nb = n >> 5;
        block_q8_1* qb = out_q8_1 + (size_t) b * nb;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int nwarps = blockDim.x >> 5;
        for (int blk = warp; blk < nb; blk += nwarps) {
            const int idx = (blk << 5) + lane;
            float v = bf16_to_float(a[base + idx]) + bf16_to_float(b_in[base + idx]);
            if (c_in != nullptr) v += bf16_to_float(c_in[base + idx]);
            const float vf = bf16_to_float(float_to_bf16(v));
            const uint16_t yb = float_to_bf16(vf * inv * bf16_to_float(w[idx]));
            if (out_norm != nullptr) out_norm[base + idx] = yb;
            const float yf = bf16_to_float(yb);
            float amax = fabsf(yf);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float d = amax / 127.0f;
            const int q = amax > 0.0f ? max(-127, min(127, __float2int_rn(yf / d))) : 0;
            float sum = (float) q * d;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            qb[blk].qs[lane] = (int8_t) q;
            if (lane == 0) qb[blk].ds = __halves2half2(__float2half_rn(d), __float2half_rn(sum));
        }
    } else if (out_norm != nullptr) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            float v = bf16_to_float(a[base + i]) + bf16_to_float(b_in[base + i]);
            if (c_in != nullptr) v += bf16_to_float(c_in[base + i]);
            const float vf = bf16_to_float(float_to_bf16(v));
            out_norm[base + i] = float_to_bf16(vf * inv * bf16_to_float(w[i]));
        }
    }
}

__global__ void add_f32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void argmax_prob_f32_kernel(const float* __restrict__ logits, int n_vocab,
                                       int32_t* __restrict__ out_id, float* __restrict__ out_prob) {
    __shared__ float s_max[32];
    __shared__ int32_t s_idx[32];
    __shared__ float s_sum[32];
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_max[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? s_max[lane] : -1e38f;
        best_i = (lane < nwarps) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_max[0] = best_v; s_idx[0] = best_i; }
    }
    __syncthreads();
    const float gmax = s_max[0];
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        local_sum += __expf(logits[i] - gmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    if (lane == 0) s_sum[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        float tot = (lane < nwarps) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) {
            *out_id = s_idx[0];
            *out_prob = tot > 0.0f ? (1.0f / tot) : 0.0f;
        }
    }
}

__global__ void quantize_bf16_to_q8_0_kernel(const uint16_t* __restrict__ src, block_q8_0* __restrict__ dst, int64_t n_blocks) {
    const int64_t blk = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = bf16_to_float(src[blk * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    const int q = amax > 0.0f ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    dst[blk].qs[lane] = (int8_t) q;
    if (lane == 0) dst[blk].d = __float2half_rn(d);
}

__global__ void gemm_f32input_batch_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                           uint16_t* __restrict__ out_bf16, int B, int rows, int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * (blockDim.x >> 5) + warp;
    const int b = (int) blockIdx.y;
    if (row >= rows || b >= B) return;
    const uint16_t* wr = W + (size_t) row * cols;
    const float* xb = X + (size_t) b * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc = fmaf(bf16_to_float(wr[c]), xb[c], acc);
    acc = warp_sum(acc);
    if (lane == 0) out_bf16[(size_t) b * rows + row] = float_to_bf16(acc);
}

}  // namespace

void rmsnorm_bf16_batch(const uint16_t* x, const uint16_t* weight, uint16_t* out_bf16,
                        void* out_q8_1, int B, int n, float eps, cudaStream_t stream,
                        int out_ld, int out_col0) {
    if (B <= 0 || n <= 0) return;
    rmsnorm_bf16_batch_kernel<<<dim3((unsigned) B), dim3(kThreads), 0, stream>>>(
        x, weight, out_bf16, (block_q8_1*) out_q8_1, n, eps, out_ld > 0 ? out_ld : n, out_col0);
}

void bf16_add_rmsnorm_batch(const uint16_t* a, const uint16_t* b_in, const uint16_t* c_in,
                            const uint16_t* weight, uint16_t* out_res, uint16_t* out_norm,
                            void* out_q8_1, int B, int n, float eps, cudaStream_t stream) {
    if (B <= 0 || n <= 0) return;
    bf16_add_rmsnorm_batch_kernel<<<dim3((unsigned) B), dim3(kThreads), 0, stream>>>(
        a, b_in, c_in, weight, out_res, out_norm, (block_q8_1*) out_q8_1, n, eps);
}

void add_f32_inplace(float* dst, const float* src, int n, cudaStream_t stream) {
    if (n <= 0) return;
    add_f32_inplace_kernel<<<dim3((unsigned) ((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, stream>>>(
        dst, src, n);
}

void argmax_prob_f32(const float* logits, int n_vocab, int32_t* out_id, float* out_prob, cudaStream_t stream) {
    if (n_vocab <= 0) return;
    argmax_prob_f32_kernel<<<dim3(1), dim3(1024), 0, stream>>>(logits, n_vocab, out_id, out_prob);
}

void quantize_bf16_to_q8_0(const uint16_t* src_bf16, void* dst_q8_0, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    const int64_t n_blocks = n >> 5;
    constexpr int warps = kThreads >> 5;
    quantize_bf16_to_q8_0_kernel<<<dim3((unsigned) ((n_blocks + warps - 1) / warps)), dim3(kThreads), 0, stream>>>(
        src_bf16, (block_q8_0*) dst_q8_0, n_blocks);
}

void gemm_f32input_batch(const uint16_t* W, const float* X_f32, uint16_t* out_bf16,
                         int B, int rows, int cols, cudaStream_t stream) {
    if (B <= 0 || rows <= 0) return;
    constexpr int warps = kThreads >> 5;
    gemm_f32input_batch_kernel<<<dim3((unsigned) ((rows + warps - 1) / warps), (unsigned) B), dim3(kThreads), 0, stream>>>(
        W, X_f32, out_bf16, B, rows, cols);
}

}  // namespace basalt::models::nemochonk::nk
