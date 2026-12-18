// embed_head.cu - isolated NemoChonk embedding lookup, BF16 widening, and fp32 LM-head GEMV.
//
// Checkpoint contract: tok_embeddings.weight and output.weight are both [262144,3072] BF16.
// Embedding lookup copies the exact BF16 row and can also widen it exactly to fp32.  The LM head
// consumes a BF16 final-norm hidden state already widened to fp32, widens each BF16 weight exactly,
// accumulates in fp32, and emits fp32 logits (no softcap, no scale).

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int K7_WARPS_PER_BLOCK = 8;
constexpr int K7_GEMV_THREADS = K7_WARPS_PER_BLOCK * 32;

__device__ __forceinline__ float bf16_to_float(uint16_t x) {
    return __uint_as_float((uint32_t) x << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__global__ void embedding_lookup_kernel(const uint16_t* __restrict__ table,
                                        const int32_t* __restrict__ token_ids,
                                        uint16_t* __restrict__ out_bf16,
                                        float* __restrict__ out_fp32,
                                        int width) {
    const int row = blockIdx.x;
    const int32_t id = token_ids[row];
    const uint16_t* src = table + (size_t) (uint32_t) id * width;
    uint16_t* dstb = out_bf16 + (size_t) row * width;
    float* dstf = out_fp32 + (size_t) row * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const uint16_t v = src[i];
        dstb[i] = v;
        dstf[i] = bf16_to_float(v);
    }
}

__global__ void bf16_widen_kernel(const uint16_t* __restrict__ in,
                                  float* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_float(in[i]);
}

// One warp per selected output row.  row_ids may be null for the production contiguous case;
// the validation harness passes sparse vocabulary ids while the weights live at their true
// full-table offsets, exercising the same large row addressing arithmetic.
__global__ void head_gemv_kernel(const uint16_t* __restrict__ W,
                                 const float* __restrict__ x,
                                 const int32_t* __restrict__ row_ids,
                                 float* __restrict__ logits,
                                 int rows,
                                 int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * K7_WARPS_PER_BLOCK + warp;
    if (row >= rows) return;
    const int vocab_row = row_ids == nullptr ? row : row_ids[row];
    const uint16_t* wrow = W + (size_t) (uint32_t) vocab_row * cols;

    const int nb = cols >> 5;
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b0 = 0; b0 < nb; b0 += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b0 + u;
            if (b < nb) {
                const int c = b * 32 + lane;
                const float wv = bf16_to_float(wrow[c]);
                acc4[u] = fmaf(wv, x[c], acc4[u]);
            }
        }
    }
    float acc = __fadd_rn(__fadd_rn(acc4[0], acc4[2]), __fadd_rn(acc4[1], acc4[3]));
    acc = warp_sum(acc);
    if (lane == 0) logits[row] = acc;
}

}  // namespace

extern "C" void k7_embedding_lookup_launch(const void* table,
                                           const int32_t* token_ids,
                                           void* out_bf16,
                                           float* out_fp32,
                                           int n_tokens,
                                           int width,
                                           void* stream) {
    if (n_tokens <= 0) return;
    embedding_lookup_kernel<<<dim3((unsigned) n_tokens), dim3(256), 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(table), token_ids,
        reinterpret_cast<uint16_t*>(out_bf16), out_fp32, width);
}

extern "C" void k7_bf16_widen_launch(const void* in,
                                     float* out,
                                     long long n,
                                     void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    bf16_widen_kernel<<<dim3((unsigned) blocks), dim3(threads), 0,
                        reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(in), out, n);
}

extern "C" void k7_head_gemv_launch(const void* weight,
                                    const float* x,
                                    const int32_t* row_ids,
                                    float* logits,
                                    int rows,
                                    int cols,
                                    void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((rows + K7_WARPS_PER_BLOCK - 1) / K7_WARPS_PER_BLOCK));
    head_gemv_kernel<<<grid, dim3(K7_GEMV_THREADS), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(weight), x, row_ids, logits, rows, cols);
}
