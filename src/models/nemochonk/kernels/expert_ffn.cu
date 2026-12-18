// expert_ffn.cu - standalone NemoChonk non-gated MXFP4 expert FFN kernels for sm_120.
//
// Geometry and byte contract (the v5 experts.layout / pack contract):
//   blob[0 .. 1671168)                  w1/up, 4096 rows x 768 logical columns, ggml MXFP4 type 39
//   blob[1671168 .. 3342336)            w2/down, 768 rows x 4096 logical columns, same format
//   one 32-column block is scale byte E8M0 then 16 bytes; byte j low nibble is value j,
//   high nibble value j+16.  Values are e2m1 and scale is 2^(byte-127).
//
// The matvec loop is fused dequantization + fp32 FMA accumulation.  Unlike deepseek41's SwiGLU
// kernels there is only an up projection; the activation is non-gated clamped squared ReLU.
// The default mode (K2_ACT_FP32) is the torch_ref fp32 oracle contract.  Two bf16 rounding
// hypotheses are also implemented so the integration numerics can be measured rather than guessed.
//
// Isolation: this file has no Basalt includes and does not modify or depend on the main build tree.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Public constants, fixed by NemoChonk's latent-MoE geometry.
constexpr int K2_LATENT = 768;
constexpr int K2_FF = 4096;
constexpr int K2_OUT = 768;
constexpr int K2_W1_ROWS = 4096;
constexpr int K2_W2_ROWS = 768;
constexpr int K2_W1_KBLOCKS = K2_LATENT / 32;   // 24
constexpr int K2_W2_KBLOCKS = K2_FF / 32;       // 128
constexpr int K2_W1_ROW_BYTES = K2_W1_KBLOCKS * 17;  // 408
constexpr int K2_W2_ROW_BYTES = K2_W2_KBLOCKS * 17;  // 2176
constexpr std::size_t K2_W1_BYTES = (std::size_t) K2_W1_ROWS * K2_W1_ROW_BYTES;      // 1,671,168
constexpr std::size_t K2_W2_BYTES = (std::size_t) K2_W2_ROWS * K2_W2_ROW_BYTES;      // 1,671,168
constexpr std::size_t K2_EXPERT_BLOB_BYTES = K2_W1_BYTES + K2_W2_BYTES;              // 3,342,336

enum K2ActivationMode {
    K2_ACT_FP32 = 0,        // oracle: no bf16 rounding inside the expert
    K2_ACT_BF16_OUT = 1,    // round once to bf16 after relu(clamp)^2, before the down GEMM
    K2_ACT_BF16_TANH = 2,   // round once to bf16 after 16*tanh(x/16), before relu+square
};

enum K2Implementation {
    K2_IMPL_DIRECT = 0,     // straight global-memory kernel (correctness baseline)
    K2_IMPL_STAGED = 1,     // contiguous vectorized shared-memory staging kernel
};

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// E8M0 scale as a float: byte e means 2^(e-127).  Byte 0 is the subnormal 2^-127;
// byte 255 is NaN by the format definition (never present in this checkpoint).
__device__ __forceinline__ float e8m0_scale(uint32_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);       // 2^-127
    if (e == 255u) return __uint_as_float(0x7fc00000u);     // canonical quiet NaN
    return __uint_as_float(e << 23);
}

// Positive e2m1 magnitude, without the sign bit.  For code c in 1..7:
// exponent field is (c >> 1) + 126 and the one mantissa bit is (c & 1) << 22.
__device__ __forceinline__ float e2m1_positive(uint32_t mag) {
    if (mag == 0u) return 0.0f;
    if (mag == 1u) return 0.5f;  // E2M1 subnormal: exp=0,mantissa=1 is 0.5, not the normal-formula 0.75
    const uint32_t bits = (((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22);
    return __uint_as_float(bits);
}

// Arithmetic reference decode used only by the probe.  For normal scale ranges the power-of-two
// scale is folded into the fp32 exponent field; this must agree bit-for-bit with the shuffle LUT
// times e8m0_scale used by the production matvec.
__device__ __forceinline__ float e2m1_scaled_arith(uint32_t nib, uint32_t e) {
    const uint32_t mag = nib & 7u;
    const uint32_t sign = (nib & 8u) << 28;
    if (mag == 0u) return __uint_as_float(sign);
    if (e >= 1u && e < 255u) {
        const int ef = int(mag >> 1) + int(e) - 1;
        if (ef > 0 && ef < 255) {
            return __uint_as_float(sign | (uint32_t(ef) << 23) | ((mag & 1u) << 22));
        }
    }
    const float v = e2m1_positive(mag) * e8m0_scale(e);
    return sign ? -v : v;
}

// The signed e2m1 LUT distributed over lanes 0..15.  A nibble lookup is then one shuffle instead
// of a chain of integer exponent/bit operations; multiplying by the power-of-two block scale is exact.
__device__ __forceinline__ float e2m1_lut_lane(int lane) {
    const uint32_t nib = (uint32_t) lane & 15u;
    const float v = e2m1_positive(nib & 7u);
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// relu(16*tanh(x/16))^2.  Mode selection is an integer kernel argument so one binary can produce
// all oracle columns.  tanhf (not a fast-math approximation) is intentional.
__device__ __forceinline__ float k2_activation(float x, int mode) {
    float c = 16.0f * tanhf(x * 0.0625f);
    if (mode == K2_ACT_BF16_TANH) c = bf16_round(c);
    const float r = c < 0.0f ? 0.0f : c;   // NaN stays NaN; fmaxf would discard it
    float a = r * r;
    if (mode == K2_ACT_BF16_OUT) a = bf16_round(a);
    return a;
}

// Correctness baseline: one warp per output row, all 32 lanes cooperating on one 32-value MXFP4
// block at a time.  Lane l owns element l of the block.  ggml's byte layout makes this especially
// simple: lanes 0..15 use the low nibbles of bytes 0..15, lanes 16..31 use the high nibbles of the
// same bytes for elements +16.  x accesses are fully coalesced within the warp.
template<int KB>
__global__ void mxfp4_matvec_direct_kernel(const uint8_t* __restrict__ W,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           float* __restrict__ pre,
                                           int apply_activation,
                                           int act_mode) {
    constexpr int ROW_BYTES = KB * 17;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const uint8_t* rowp = W + (std::size_t) row * ROW_BYTES;

    static_assert(KB % 4 == 0, "the four-way accumulation split requires a multiple of four blocks");
    const float lut = e2m1_lut_lane(lane);
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int b0 = 0; b0 < KB; b0 += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b0 + u;
            const uint8_t* bp = rowp + b * 17;
            const uint32_t e = bp[0];
            const uint32_t q = bp[1 + (lane & 15)];
            const uint32_t nib = lane < 16 ? (q & 0x0Fu) : (q >> 4);
            const float wlut = __shfl_sync(0xffffffffu, lut, nib);
            const float w = wlut * e8m0_scale(e);
            acc4[u] = __fmaf_rn(w, x[b * 32 + lane], acc4[u]);
        }
    }
    float acc = __fadd_rn(__fadd_rn(acc4[0], acc4[2]), __fadd_rn(acc4[1], acc4[3]));
    acc = warp_sum(acc);
    if (lane == 0) {
        if (pre != nullptr) pre[row] = acc;
        y[row] = apply_activation ? k2_activation(acc, act_mode) : acc;
    }
}

// Debug-only dequantizer using exactly the same lane/LUT/scale path as the matvec.  The probe uses
// it to separate "packed-byte decode is wrong" from "dot-product indexing/reduction is wrong".
template<int KB>
__global__ void mxfp4_dequant_debug_kernel(const uint8_t* __restrict__ W, float* __restrict__ out) {
    constexpr int ROW_BYTES = KB * 17;
    constexpr int COLS = KB * 32;
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const uint8_t* rowp = W + (std::size_t) row * ROW_BYTES;
    const float lut = e2m1_lut_lane(lane);
#pragma unroll
    for (int b = 0; b < KB; ++b) {
        const uint8_t* bp = rowp + b * 17;
        const uint32_t e = bp[0];
        const uint32_t q = bp[1 + (lane & 15)];
        const uint32_t nib = lane < 16 ? (q & 0x0Fu) : (q >> 4);
        const float wlut = __shfl_sync(0xffffffffu, lut, nib);
        out[(std::size_t) row * COLS + b * 32 + lane] = wlut * e8m0_scale(e);
    }
}

template<int KB>
__global__ void mxfp4_dequant_arith_debug_kernel(const uint8_t* __restrict__ W, float* __restrict__ out) {
    constexpr int ROW_BYTES = KB * 17;
    constexpr int COLS = KB * 32;
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const uint8_t* rowp = W + (std::size_t) row * ROW_BYTES;
#pragma unroll
    for (int b = 0; b < KB; ++b) {
        const uint8_t* bp = rowp + b * 17;
        const uint32_t q = bp[1 + (lane & 15)];
        const uint32_t nib = lane < 16 ? (q & 0x0Fu) : (q >> 4);
        out[(std::size_t) row * COLS + b * 32 + lane] = e2m1_scaled_arith(nib, bp[0]);
    }
}

// Optimized staging variant.  A CTA covers ROWS consecutive rows (one warp per row).  Those rows
// are one contiguous global byte range, so the weight tile is copied verbatim into shared memory
// with aligned 16-byte accesses.  The input vector is copied once per CTA and reused by every row.
// Shared-memory compute then has conflict-free x access and mostly-broadcast weight-byte access.
template<int KB, int ROWS>
__global__ void mxfp4_matvec_staged_kernel(const uint8_t* __restrict__ W,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           float* __restrict__ pre,
                                           int apply_activation,
                                           int act_mode) {
    constexpr int ROW_BYTES = KB * 17;
    constexpr int TILE_BYTES = ROWS * ROW_BYTES;
    static_assert(TILE_BYTES % 16 == 0, "the row tile must copy as aligned uint4 chunks");
    static_assert(ROWS * 32 <= 1024, "one warp per row");

    __shared__ alignas(16) uint8_t sw[TILE_BYTES];
    __shared__ alignas(16) float sx[KB * 32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * ROWS;
    const uint8_t* src = W + (std::size_t) row0 * ROW_BYTES;

    // Weight rows are contiguous across the tile.  The fixed geometry keeps both the source tile
    // and shared destination 16-byte aligned when the blob base is aligned (cudaMalloc and the pack
    // tier both provide much stronger alignment).  Keep a byte-copy fallback for correctness on a
    // misaligned test allocation.
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(sw);
#pragma unroll 4
        for (int i = tid; i < TILE_BYTES / 16; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = tid; i < TILE_BYTES; i += blockDim.x) sw[i] = src[i];
    }

    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* d4 = reinterpret_cast<float4*>(sx);
#pragma unroll 4
        for (int i = tid; i < KB * 8; i += blockDim.x) d4[i] = x4[i];   // KB*32 floats / 4
    } else {
        for (int i = tid; i < KB * 32; i += blockDim.x) sx[i] = x[i];
    }
    __syncthreads();

    const uint8_t* rowp = sw + warp * ROW_BYTES;
    static_assert(KB % 4 == 0, "the four-way accumulation split requires a multiple of four blocks");
    const float lut = e2m1_lut_lane(lane);
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int b0 = 0; b0 < KB; b0 += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b0 + u;
            const uint8_t* bp = rowp + b * 17;
            const uint32_t e = bp[0];
            const uint32_t q = bp[1 + (lane & 15)];
            const uint32_t nib = lane < 16 ? (q & 0x0Fu) : (q >> 4);
            const float wlut = __shfl_sync(0xffffffffu, lut, nib);
            const float w = wlut * e8m0_scale(e);
            acc4[u] = __fmaf_rn(w, sx[b * 32 + lane], acc4[u]);
        }
    }
    float acc = __fadd_rn(__fadd_rn(acc4[0], acc4[2]), __fadd_rn(acc4[1], acc4[3]));
    acc = warp_sum(acc);
    if (lane == 0) {
        const int row = row0 + warp;
        if (pre != nullptr) pre[row] = acc;
        y[row] = apply_activation ? k2_activation(acc, act_mode) : acc;
    }
}

inline void launch_up(const uint8_t* blob, const float* x, float* h, float* pre,
                      int mode, int impl, cudaStream_t stream) {
    constexpr int WARPS = 8;
    const dim3 grid(K2_W1_ROWS / WARPS);
    const dim3 block(WARPS * 32);
    if (impl == K2_IMPL_STAGED) {
        mxfp4_matvec_staged_kernel<K2_W1_KBLOCKS, WARPS><<<grid, block, 0, stream>>>(
            blob, x, h, pre, 1, mode);
    } else {
        mxfp4_matvec_direct_kernel<K2_W1_KBLOCKS><<<grid, block, 0, stream>>>(
            blob, x, h, pre, 1, mode);
    }
}

inline void launch_down(const uint8_t* blob, const float* h, float* y, int impl, cudaStream_t stream) {
    constexpr int WARPS = 4;
    const dim3 grid(K2_W2_ROWS / WARPS);
    const dim3 block(WARPS * 32);
    const uint8_t* down = blob + K2_W1_BYTES;
    if (impl == K2_IMPL_STAGED) {
        mxfp4_matvec_staged_kernel<K2_W2_KBLOCKS, WARPS><<<grid, block, 0, stream>>>(
            down, h, y, nullptr, 0, K2_ACT_FP32);
    } else {
        mxfp4_matvec_direct_kernel<K2_W2_KBLOCKS><<<grid, block, 0, stream>>>(
            down, h, y, nullptr, 0, K2_ACT_FP32);
    }
}

}  // namespace

extern "C" void k2_expert_up_launch(const void* blob, const float* x, float* h, float* pre,
                                    int mode, int impl, void* stream) {
    launch_up(reinterpret_cast<const uint8_t*>(blob), x, h, pre, mode, impl,
              reinterpret_cast<cudaStream_t>(stream));
}

extern "C" void k2_expert_down_launch(const void* blob, const float* h, float* y,
                                      int impl, void* stream) {
    launch_down(reinterpret_cast<const uint8_t*>(blob), h, y, impl, reinterpret_cast<cudaStream_t>(stream));
}

extern "C" void k2_expert_ffn_launch(const void* blob, const float* x, float* h, float* y,
                                     float* up_pre, int mode, int impl, void* stream) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    launch_up(reinterpret_cast<const uint8_t*>(blob), x, h, up_pre, mode, impl, s);
    launch_down(reinterpret_cast<const uint8_t*>(blob), h, y, impl, s);
}

extern "C" void k2_debug_up_dequant_launch(const void* packed_rows, int nrows, float* out, void* stream) {
    mxfp4_dequant_debug_kernel<K2_W1_KBLOCKS><<<dim3((unsigned) nrows), dim3(32), 0,
                                                reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t*>(packed_rows), out);
}

extern "C" void k2_debug_up_dequant_arith_launch(const void* packed_rows, int nrows, float* out, void* stream) {
    mxfp4_dequant_arith_debug_kernel<K2_W1_KBLOCKS><<<dim3((unsigned) nrows), dim3(32), 0,
                                                       reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t*>(packed_rows), out);
}

extern "C" void k2_debug_up_matvec_launch(const void* packed_rows, int nrows, const float* x, float* y,
                                          void* stream) {
    // One 32-thread block per row makes the direct kernel's row numbering exact for any small probe
    // row count while exercising the same decode, lane ownership, four-way accumulation and reduction.
    mxfp4_matvec_direct_kernel<K2_W1_KBLOCKS><<<dim3((unsigned) nrows), dim3(32), 0,
                                                reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t*>(packed_rows), x, y, nullptr, 0, K2_ACT_FP32);
}

extern "C" std::size_t k2_expert_blob_bytes() {
    return K2_EXPERT_BLOB_BYTES;
}
