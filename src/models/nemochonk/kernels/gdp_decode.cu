// gdp_decode.cu - NemoChonk GDP decode-step kernels for sm_120, integrated verbatim from the
// validated K1 kernel lane (kernellanes/k1-gdp).
//
// Kernel boundary v1: the large x @ W projections are external.  Inputs here are
// BF16 post-projection raw q/k/v, BF16 decay/beta logits, BF16 output-gate values,
// the BF16 conv state/weights, and the FP32 recurrent state.  The file contains:
//   * gdp_conv_step: width-4 causal depthwise conv + SiLU + raw-state roll;
//   * gdp_recur_step: NVRTC-reference-shaped q/k L2 norm + 3-Householder recurrence;
//   * gdp_decode_step_fused: one-CTA-per-head fused conv + recurrence;
//   * gdp_output_norm_step: optional output gate + group RMS norm (before wo).
//
// The lane-owns-columns recurrence arithmetic follows the CUDA/NVRTC reference in
// vllm-fork/vllm/models/nemotron_shortcut/nvidia/gdp_recur.py.  Scalar IEEE fmaf
// operations are used by default rather than packed f32x2 PTX because the mandated
// portable build target is sm_120 (not sm_120a); the per-lane rounding semantics are
// the same even though the packed instruction opportunity is left for integration.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <cstdint>
#include <cstddef>

#define GDP_USE_F32X2 1

namespace gdp_lane {
namespace {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = unsigned long long;

constexpr int H = 24;
constexpr int NH = 3;
constexpr int DK = 128;
constexpr int DV = 64;
constexpr int Q_DIM = H * DK;                 // 3072
constexpr int K_DIM = H * NH * DK;            // 9216
constexpr int V_DIM = H * NH * DV;            // 4608
constexpr int MIXED_DIM = Q_DIM + K_DIM + V_DIM;  // 16896
constexpr int OUT_DIM = H * DV;               // 1536
constexpr float QSCALE = 0.0883883461356163f;  // fp32 128^-0.5, bits 0x3db504f3

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    return __uint_as_float((u32)x << 16);
}

// Round-to-nearest-even fp32 -> BF16, bit-for-bit the conversion helper in the
// Mistral NVRTC reference (including its quiet-NaN bit preservation behavior).
__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}

__device__ __forceinline__ float2 ffma2(float2 a, float2 b, float2 c) {
#ifdef GDP_USE_F32X2
#if __CUDA_ARCH__ >= 1000
    float2 r;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(*reinterpret_cast<u64*>(&r))
        : "l"(*reinterpret_cast<const u64*>(&a)),
          "l"(*reinterpret_cast<const u64*>(&b)),
          "l"(*reinterpret_cast<const u64*>(&c)));
    return r;
#endif
#endif
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
}

__device__ __forceinline__ float2 fmul2(float2 a, float2 b) {
#ifdef GDP_USE_F32X2
#if __CUDA_ARCH__ >= 1000
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*reinterpret_cast<u64*>(&r))
        : "l"(*reinterpret_cast<const u64*>(&a)),
          "l"(*reinterpret_cast<const u64*>(&b)));
    return r;
#endif
#endif
    return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
}

struct ConvResult {
    float value;
    u16 bits;
};

// One depthwise causal-conv channel.  conv_state is dim-first [channel][3],
// oldest -> newest, and contains raw BF16 pre-conv inputs.  The state bits are
// shifted exactly; only the SiLU output passes through fp32 arithmetic/BF16 rounding.
__device__ __forceinline__ ConvResult conv_channel(
    int c,
    const u16* __restrict__ raw_qkv,
    const u16* __restrict__ conv_w,
    u16* __restrict__ conv_state,
    bool write_state) {
    const u16 b0 = conv_state[c * 3 + 0];
    const u16 b1 = conv_state[c * 3 + 1];
    const u16 b2 = conv_state[c * 3 + 2];
    const u16 bx = raw_qkv[c];
    const float x0 = bf16_to_f32(b0);
    const float x1 = bf16_to_f32(b1);
    const float x2 = bf16_to_f32(b2);
    const float xx = bf16_to_f32(bx);
    const float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    float acc = x0 * w0;
    acc = fmaf(x1, w1, acc);
    acc = fmaf(x2, w2, acc);
    acc = fmaf(xx, w3, acc);
    const float y = acc / (1.0f + expf(-acc));
    const u16 out_bits = f32_to_bf16(y);

    if (write_state) {
        conv_state[c * 3 + 0] = b1;
        conv_state[c * 3 + 1] = b2;
        conv_state[c * 3 + 2] = bx;
    }
    return {bf16_to_f32(out_bits), out_bits};
}

__global__ void gdp_conv_step_kernel(
    const u16* __restrict__ raw_qkv,
    const u16* __restrict__ conv_w,
    u16* __restrict__ conv_state,
    u16* __restrict__ conv_out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= MIXED_DIM) return;
    const ConvResult r = conv_channel(c, raw_qkv, conv_w, conv_state, true);
    conv_out[c] = r.bits;
}

// Conv+norm+recurrence core.  Template geometry matches the reference configuration:
//   split recurrence: ROWS=32, RPL=1, LANES=8 -> 256 threads, 2 CTAs/head;
//   fused decode:     ROWS=64, RPL=2, LANES=8 -> 256 threads, 1 CTA/head.
// Lane u owns columns u*4 + 4*LANES*c + {0..3}; xor-shuffle order is 1,2,4.
template<int ROWS_PER_CTA, int RPL, int LANES, bool FUSED_CONV>
__global__ void __launch_bounds__((ROWS_PER_CTA / RPL) * LANES) gdp_recur_kernel(
    const u16* __restrict__ qkv_in,
    const u16* __restrict__ decay_logits,
    const u16* __restrict__ beta_logits,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const u16* __restrict__ conv_w,
    u16* __restrict__ conv_state,
    u16* __restrict__ conv_trace,
    float* __restrict__ state,
    u16* __restrict__ out,
    float* __restrict__ out_debug) {
    constexpr int NCH = DK / (4 * LANES);
    constexpr int NPR = 2 * NCH;
    constexpr int THREADS = (ROWS_PER_CTA / RPL) * LANES;
    static_assert(DK == 128 && DV == 64 && NH == 3, "checkpoint-fixed GDP geometry");
    static_assert(ROWS_PER_CTA == 32 || ROWS_PER_CTA == 64, "supported row split");
    static_assert(RPL == 1 || RPL == 2, "supported rows per lane group");
    static_assert(LANES == 8, "sm_120 GDP decode uses 8 lanes per state row");
    static_assert(THREADS == 256, "the supported geometries both use 256 threads");

    __shared__ __align__(16) float sK[NH][DK];
    __shared__ __align__(16) float sQ[DK];
    __shared__ float sV[NH][ROWS_PER_CTA];
    __shared__ float sBeta[NH];
    __shared__ float sAlpha;

    const int h = blockIdx.x;
    const int row_base = blockIdx.y * ROWS_PER_CTA;
    const int tid = threadIdx.x;
    const int g = tid / LANES;
    const int u = tid % LANES;

    // State rows are loaded before the input prologue, as in the NVRTC reference.
    float2 S[RPL][NPR];
    const float* sp = state + ((size_t)h * DV + row_base + g * RPL) * DK + u * 4;
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const float4 x = *reinterpret_cast<const float4*>(sp + i * DK + c * 4 * LANES);
            S[i][2 * c] = make_float2(x.x, x.y);
            S[i][2 * c + 1] = make_float2(x.z, x.w);
        }
    }

    // Load already-convolved q/k/v (split path) or compute the convolution in
    // registers/shared memory (fused path).  The flat channels are head-outer,
    // Householder-inner, exactly as SPEC-GDP section 1.3 requires.
    for (int local = tid; local < DK + NH * DK + NH * DV; local += THREADS) {
        int c = 0;
        int kind = 0;  // 0 q, 1 k, 2 v
        int r = 0;
        int d = 0;
        int e = 0;
        if (local < DK) {
            kind = 0;
            d = local;
            c = h * DK + d;
        } else if (local < DK + NH * DK) {
            const int x = local - DK;
            kind = 1;
            r = x / DK;
            d = x - r * DK;
            c = Q_DIM + h * (NH * DK) + r * DK + d;
        } else {
            const int x = local - DK - NH * DK;
            kind = 2;
            r = x / DV;
            e = x - r * DV;
            c = Q_DIM + K_DIM + h * (NH * DV) + r * DV + e;
        }

        float val;
        if constexpr (FUSED_CONV) {
            // One CTA covers the whole head in the fused configuration, so each
            // channel has exactly one owner and in-place state rolling is race-free.
            const ConvResult cr = conv_channel(c, qkv_in, conv_w, conv_state, true);
            val = cr.value;
            if (conv_trace != nullptr) conv_trace[c] = cr.bits;
        } else {
            val = bf16_to_f32(qkv_in[c]);
        }

        if (kind == 0) {
            sQ[d] = val;
        } else if (kind == 1) {
            sK[r][d] = val;
        } else if (e >= row_base && e < row_base + ROWS_PER_CTA) {
            sV[r][e - row_base] = val;
        }
    }

    // Gates are IEEE fp32: beta sigmoid of BF16 logits, softplus threshold x<=20,
    // no lower-bound clamp for this checkpoint.
    if (tid < NH) {
        const float xb = bf16_to_f32(beta_logits[h * NH + tid]);
        sBeta[tid] = 1.0f / (1.0f + expf(-xb));
    }
    if (tid == 0) {
        const float x = bf16_to_f32(decay_logits[h]) + dt_bias[h];
        float spx = x;
        if (x <= 20.0f) spx = log1pf(expf(x));
        sAlpha = expf((-expf(A_log[h])) * spx);
    }
    __syncthreads();

    // Warp 0..2 normalize k r=0..2 and warp 3 normalizes/scales q.  Each warp owns
    // one 128-wide vector.  The four-value partial ordering and full-warp butterfly
    // mirror the NVRTC reference; normalized values stay in fp32 registers/shared memory.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < NH + 1) {
        float* vec = (warp < NH) ? sK[warp] : sQ;
        const float x0 = vec[lane * 4 + 0];
        const float x1 = vec[lane * 4 + 1];
        const float x2 = vec[lane * 4 + 2];
        const float x3 = vec[lane * 4 + 3];
        float a0 = fmaf(x0, x0, 0.0f);
        float a1 = fmaf(x1, x1, 0.0f);
        a0 = fmaf(x2, x2, a0);
        a1 = fmaf(x3, x3, a1);
        float ss = a0 + a1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        float nrm = rsqrtf(ss + 1e-6f);
        if (warp == NH) nrm = nrm * QSCALE;
        vec[lane * 4 + 0] = x0 * nrm;
        vec[lane * 4 + 1] = x1 * nrm;
        vec[lane * 4 + 2] = x2 * nrm;
        vec[lane * 4 + 3] = x3 * nrm;
    }
    __syncthreads();

    // Decay exactly once per token, before Householder update r=0.
    const float2 alpha2 = make_float2(sAlpha, sAlpha);
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
#pragma unroll
        for (int c = 0; c < NPR; ++c) S[i][c] = fmul2(S[i][c], alpha2);
    }

    // Three strictly sequential Householder updates.  Every update uses u=S k from
    // the state at the start of that update, then applies the simultaneous outer update.
#pragma unroll
    for (int j = 0; j < NH; ++j) {
        float2 kk[NPR];
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const float4 x = *reinterpret_cast<const float4*>(&sK[j][u * 4 + 4 * LANES * c]);
            kk[2 * c] = make_float2(x.x, x.y);
            kk[2 * c + 1] = make_float2(x.z, x.w);
        }
        const float beta = sBeta[j];
        float dot[RPL];
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
            float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], kk[c], a0);
            dot[i] = a0.x + a0.y;
        }
#pragma unroll
        for (int off = 1; off < LANES; off <<= 1) {
#pragma unroll
            for (int i = 0; i < RPL; ++i) dot[i] += __shfl_xor_sync(0xffffffffu, dot[i], off);
        }
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
            const float cf = (sV[j][g * RPL + i] - dot[i]) * beta;
            const float2 cf2 = make_float2(cf, cf);
#pragma unroll
            for (int c = 0; c < NPR; ++c) S[i][c] = ffma2(kk[c], cf2, S[i][c]);
        }
    }

    // Plain decode writes the updated fp32 state back in place after update r=2.
    float* dp = state + ((size_t)h * DV + row_base + g * RPL) * DK + u * 4;
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            *reinterpret_cast<float4*>(dp + i * DK + c * 4 * LANES) =
                make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
        }
    }

    // Query read happens only after all three updates.  q in sQ already includes
    // the exact fp32 128^-0.5 scale.
    float2 qq[NPR];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(&sQ[u * 4 + 4 * LANES * c]);
        qq[2 * c] = make_float2(x.x, x.y);
        qq[2 * c + 1] = make_float2(x.z, x.w);
    }
    float o[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
        float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], qq[c], a0);
        o[i] = a0.x + a0.y;
    }
#pragma unroll
    for (int off = 1; off < LANES; off <<= 1) {
#pragma unroll
        for (int i = 0; i < RPL; ++i) o[i] += __shfl_xor_sync(0xffffffffu, o[i], off);
    }

    // Lanes 0..RPL-1 write the RPL rows owned by this lane group.  Every lane has
    // the same reduced o[] values after the xor butterfly, matching the reference's
    // lane-select store idiom.
    if (u < RPL) {
        float ov = o[0];
#pragma unroll
        for (int i = 1; i < RPL; ++i) ov = (u == i) ? o[i] : ov;
        const int row = row_base + g * RPL + u;
        out[h * DV + row] = f32_to_bf16(ov);
        if (out_debug != nullptr) out_debug[h * DV + row] = ov;
    }
}

// Gate first, then independent 64-wide RMS norm per head, optionally fusing Q8_1 quantization
// (36-byte block_q8_1: half2 ds + int8_t qs[32]) so the subsequent Q8_0 wo GEMV skips bf16_to_q8_1.
__global__ void gdp_output_norm_kernel(
    const u16* __restrict__ rec_out,
    const u16* __restrict__ gate,
    const u16* __restrict__ o_norm_w,
    u16* __restrict__ norm_out,
    float* __restrict__ norm_debug,
    std::uint8_t* __restrict__ out_q8_1) {
    const int h = blockIdx.x;
    const int e = threadIdx.x;
    if (e >= DV) return;
    const int idx = h * DV + e;
    const float x = bf16_to_f32(rec_out[idx]);
    const float z = bf16_to_f32(gate[idx]);
    const float act = z / (1.0f + expf(-z));
    const float m = x * act;

    float wsum = m * m;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
    __shared__ float wred[2];
    const int warp = e >> 5;
    const int lane = e & 31;
    if (lane == 0) wred[warp] = wsum;
    __syncthreads();
    const float rstd = rsqrtf((wred[0] + wred[1]) / (float)DV + 1e-5f);
    const float y = m * rstd * bf16_to_f32(o_norm_w[idx]);
    const u16 yb = f32_to_bf16(y);
    if (norm_out != nullptr) norm_out[idx] = yb;
    if (norm_debug != nullptr) norm_debug[idx] = y;
    if (out_q8_1 != nullptr) {
        const float xi = bf16_to_f32(yb);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d = (isfinite(amax) && amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const int qi = (d > 0.0f) ? max(-127, min(127, __float2int_rn(xi / d))) : 0;
        std::uint8_t* blk = out_q8_1 + (size_t)(h * 2 + warp) * 36;
        if (lane == 0) {
            const __half2 ds = __halves2half2(__float2half(d), __float2half(sum));
            *reinterpret_cast<__half2*>(blk) = ds;
        }
        reinterpret_cast<std::int8_t*>(blk + 4)[lane] = (std::int8_t)qi;
    }
}

__global__ void gdp_output_norm_batch_kernel(
    const u16* __restrict__ rec_out,
    const u16* __restrict__ gate,
    const u16* __restrict__ o_norm_w,
    u16* __restrict__ norm_out) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int e = threadIdx.x;
    if (e >= DV) return;
    const int idx = h * DV + e;
    const size_t off = (size_t)t * OUT_DIM + idx;
    const float x = bf16_to_f32(rec_out[off]);
    const float z = bf16_to_f32(gate[off]);
    const float act = z / (1.0f + expf(-z));
    const float m = x * act;

    __shared__ float red[DV];
    red[e] = m * m;
    __syncthreads();
#pragma unroll
    for (int off_s = DV / 2; off_s > 0; off_s >>= 1) {
        if (e < off_s) red[e] += red[e + off_s];
        __syncthreads();
    }
    const float rstd = rsqrtf(red[0] / (float)DV + 1e-5f);
    const float y = m * rstd * bf16_to_f32(o_norm_w[idx]);
    norm_out[off] = f32_to_bf16(y);
}

// Register-resident B-token fused conv + recurrence: keeps both S[64][128] and each thread's <=3 conv channels
// (state + weights) in registers across all B tokens, reading/writing global state ONCE per chunk.
__global__ void __launch_bounds__(256) gdp_prefill_fused_kernel(
    const u16* __restrict__ raw_qkv,
    const u16* __restrict__ decay_logits,
    const u16* __restrict__ beta_logits,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const u16* __restrict__ conv_w,
    u16* __restrict__ conv_state,
    float* __restrict__ state,
    u16* __restrict__ out,
    int B) {
    constexpr int ROWS_PER_CTA = 64;
    constexpr int RPL = 2;
    constexpr int LANES = 8;
    constexpr int NCH = DK / (4 * LANES);
    constexpr int NPR = 2 * NCH;
    constexpr int THREADS = 256;
    constexpr int HEAD_CH = DK + NH * DK + NH * DV;  // 704 <= 3 * 256

    __shared__ __align__(16) float sK[NH][DK];
    __shared__ __align__(16) float sQ[DK];
    __shared__ float sV[NH][ROWS_PER_CTA];
    __shared__ float sBeta[NH];
    __shared__ float sAlpha;

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int g = tid / LANES;
    const int u = tid % LANES;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Load recurrent state S[2][8] ONCE into registers.
    float2 S[RPL][NPR];
    float* sp = state + ((size_t)h * DV + g * RPL) * DK + u * 4;
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const float4 x = *reinterpret_cast<const float4*>(sp + i * DK + c * 4 * LANES);
            S[i][2 * c] = make_float2(x.x, x.y);
            S[i][2 * c + 1] = make_float2(x.z, x.w);
        }
    }

    // 2. Precompute channel mapping & load conv_state + conv_w ONCE into registers (at most 3 channels/thread).
    int ch_idx[3];
    uint8_t ch_kind[3];
    uint8_t ch_r[3];
    uint8_t ch_de[3];
    u16 cb0[3], cb1[3], cb2[3];
    float cw0[3], cw1[3], cw2[3], cw3[3];
    int n_ch = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int local = tid + k * THREADS;
        if (local < HEAD_CH) {
            int c = 0, kind = 0, r = 0, de = 0;
            if (local < DK) {
                kind = 0; de = local; c = h * DK + de;
            } else if (local < DK + NH * DK) {
                const int x = local - DK;
                kind = 1; r = x / DK; de = x - r * DK;
                c = Q_DIM + h * (NH * DK) + r * DK + de;
            } else {
                const int x = local - DK - NH * DK;
                kind = 2; r = x / DV; de = x - r * DV;
                c = Q_DIM + K_DIM + h * (NH * DV) + r * DV + de;
            }
            ch_idx[k] = c;
            ch_kind[k] = (uint8_t)kind;
            ch_r[k] = (uint8_t)r;
            ch_de[k] = (uint8_t)de;
            cb0[k] = conv_state[c * 3 + 0];
            cb1[k] = conv_state[c * 3 + 1];
            cb2[k] = conv_state[c * 3 + 2];
            cw0[k] = bf16_to_f32(conv_w[c * 4 + 0]);
            cw1[k] = bf16_to_f32(conv_w[c * 4 + 1]);
            cw2[k] = bf16_to_f32(conv_w[c * 4 + 2]);
            cw3[k] = bf16_to_f32(conv_w[c * 4 + 3]);
            n_ch = k + 1;
        }
    }

    const float neg_exp_A = (tid == 0) ? (-expf(A_log[h])) : 0.0f;
    const float dt_b = (tid == 0) ? dt_bias[h] : 0.0f;

    // 3. Process all B tokens strictly sequentially in registers.
    for (int t = 0; t < B; ++t) {
        const u16* qkv_t = raw_qkv + (size_t)t * MIXED_DIM;
        const u16* dec_t = decay_logits + (size_t)t * H;
        const u16* bet_t = beta_logits + (size_t)t * (H * NH);

#pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < n_ch) {
                const u16 bx = qkv_t[ch_idx[k]];
                float acc = bf16_to_f32(cb0[k]) * cw0[k];
                acc = fmaf(bf16_to_f32(cb1[k]), cw1[k], acc);
                acc = fmaf(bf16_to_f32(cb2[k]), cw2[k], acc);
                acc = fmaf(bf16_to_f32(bx), cw3[k], acc);
                const float y = acc / (1.0f + expf(-acc));
                const float val = bf16_to_f32(f32_to_bf16(y));
                cb0[k] = cb1[k];
                cb1[k] = cb2[k];
                cb2[k] = bx;
                if (ch_kind[k] == 0) sQ[ch_de[k]] = val;
                else if (ch_kind[k] == 1) sK[ch_r[k]][ch_de[k]] = val;
                else sV[ch_r[k]][ch_de[k]] = val;
            }
        }

        if (tid < NH) {
            const float xb = bf16_to_f32(bet_t[h * NH + tid]);
            sBeta[tid] = 1.0f / (1.0f + expf(-xb));
        }
        if (tid == 0) {
            const float x = bf16_to_f32(dec_t[h]) + dt_b;
            float spx = (x <= 20.0f) ? log1pf(expf(x)) : x;
            sAlpha = expf(neg_exp_A * spx);
        }
        __syncthreads();

        if (warp < NH + 1) {
            float* vec = (warp < NH) ? sK[warp] : sQ;
            const float x0 = vec[lane * 4 + 0];
            const float x1 = vec[lane * 4 + 1];
            const float x2 = vec[lane * 4 + 2];
            const float x3 = vec[lane * 4 + 3];
            float a0 = fmaf(x0, x0, 0.0f);
            float a1 = fmaf(x1, x1, 0.0f);
            a0 = fmaf(x2, x2, a0);
            a1 = fmaf(x3, x3, a1);
            float ss = a0 + a1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            float nrm = rsqrtf(ss + 1e-6f);
            if (warp == NH) nrm = nrm * QSCALE;
            vec[lane * 4 + 0] = x0 * nrm;
            vec[lane * 4 + 1] = x1 * nrm;
            vec[lane * 4 + 2] = x2 * nrm;
            vec[lane * 4 + 3] = x3 * nrm;
        }
        __syncthreads();

        const float2 alpha2 = make_float2(sAlpha, sAlpha);
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
#pragma unroll
            for (int c = 0; c < NPR; ++c) S[i][c] = fmul2(S[i][c], alpha2);
        }

#pragma unroll
        for (int j = 0; j < NH; ++j) {
            float2 kk[NPR];
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                const float4 x = *reinterpret_cast<const float4*>(&sK[j][u * 4 + 4 * LANES * c]);
                kk[2 * c] = make_float2(x.x, x.y);
                kk[2 * c + 1] = make_float2(x.z, x.w);
            }
            const float beta = sBeta[j];
            float dot[RPL];
#pragma unroll
            for (int i = 0; i < RPL; ++i) {
                float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], kk[c], a0);
                dot[i] = a0.x + a0.y;
            }
#pragma unroll
            for (int off = 1; off < LANES; off <<= 1) {
#pragma unroll
                for (int i = 0; i < RPL; ++i) dot[i] += __shfl_xor_sync(0xffffffffu, dot[i], off);
            }
#pragma unroll
            for (int i = 0; i < RPL; ++i) {
                const float cf = (sV[j][g * RPL + i] - dot[i]) * beta;
                const float2 cf2 = make_float2(cf, cf);
#pragma unroll
                for (int c = 0; c < NPR; ++c) S[i][c] = ffma2(kk[c], cf2, S[i][c]);
            }
        }

        float2 qq[NPR];
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const float4 x = *reinterpret_cast<const float4*>(&sQ[u * 4 + 4 * LANES * c]);
            qq[2 * c] = make_float2(x.x, x.y);
            qq[2 * c + 1] = make_float2(x.z, x.w);
        }
        float o[RPL];
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
            float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], qq[c], a0);
            o[i] = a0.x + a0.y;
        }
#pragma unroll
        for (int off = 1; off < LANES; off <<= 1) {
#pragma unroll
            for (int i = 0; i < RPL; ++i) o[i] += __shfl_xor_sync(0xffffffffu, o[i], off);
        }

        if (u < RPL) {
            float ov = (u == 0) ? o[0] : o[1];
            const int row = g * RPL + u;
            out[(size_t)t * OUT_DIM + h * DV + row] = f32_to_bf16(ov);
        }
        __syncthreads();
    }

    // 4. Write updated recurrent state S[2][8] and conv_state ONCE back to global memory.
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            *reinterpret_cast<float4*>(sp + i * DK + c * 4 * LANES) =
                make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
        }
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < n_ch) {
            const int c = ch_idx[k];
            conv_state[c * 3 + 0] = cb0[k];
            conv_state[c * 3 + 1] = cb1[k];
            conv_state[c * 3 + 2] = cb2[k];
        }
    }
}

}  // namespace

void launch_gdp_conv_step(
    const std::uint16_t* raw_qkv,
    const std::uint16_t* conv_w,
    std::uint16_t* conv_state,
    std::uint16_t* conv_out,
    cudaStream_t stream) {
    constexpr int threads = 256;
    constexpr int blocks = (MIXED_DIM + threads - 1) / threads;
    gdp_conv_step_kernel<<<blocks, threads, 0, stream>>>(raw_qkv, conv_w, conv_state, conv_out);
}

void launch_gdp_recur_step(
    const std::uint16_t* conv_qkv,
    const std::uint16_t* decay_logits,
    const std::uint16_t* beta_logits,
    const float* A_log,
    const float* dt_bias,
    float* state,
    std::uint16_t* out,
    float* out_debug,
    cudaStream_t stream) {
    const dim3 grid(H, DV / 32, 1);
    gdp_recur_kernel<32, 1, 8, false><<<grid, 256, 0, stream>>>(
        conv_qkv, decay_logits, beta_logits, A_log, dt_bias,
        nullptr, nullptr, nullptr, state, out, out_debug);
}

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
    cudaStream_t stream) {
    const dim3 grid(H, 1, 1);
    gdp_recur_kernel<64, 2, 8, true><<<grid, 256, 0, stream>>>(
        raw_qkv, decay_logits, beta_logits, A_log, dt_bias,
        conv_w, conv_state, conv_trace, state, out, out_debug);
}

void launch_gdp_output_norm_step(
    const std::uint16_t* rec_out,
    const std::uint16_t* gate,
    const std::uint16_t* o_norm_w,
    std::uint16_t* norm_out,
    float* norm_debug,
    cudaStream_t stream,
    void* out_q8_1) {
    gdp_output_norm_kernel<<<H, DV, 0, stream>>>(rec_out, gate, o_norm_w, norm_out, norm_debug,
                                                 reinterpret_cast<std::uint8_t*>(out_q8_1));
}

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
    cudaStream_t stream) {
    if (B <= 0) return;
    gdp_prefill_fused_kernel<<<H, 256, 0, stream>>>(
        raw_qkv, decay_logits, beta_logits, A_log, dt_bias, conv_w, conv_state, state, out, B);
}

void launch_gdp_output_norm_batch(
    const std::uint16_t* rec_out,
    const std::uint16_t* gate,
    const std::uint16_t* o_norm_w,
    std::uint16_t* norm_out,
    int B,
    cudaStream_t stream) {
    if (B <= 0) return;
    gdp_output_norm_batch_kernel<<<dim3(H, (unsigned)B, 1), DV, 0, stream>>>(rec_out, gate, o_norm_w, norm_out);
}

}  // namespace gdp_lane
