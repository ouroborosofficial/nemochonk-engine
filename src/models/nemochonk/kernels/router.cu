// router.cu - isolated NemoChonk sigmoid+bias top-10 router for sm_120.
//
// Contract (SPEC-MOE-MTP section 3):
//   key[e]    = sigmoid(logit[e]) + bias[e]       (bias in score space)
//   selection = top-k descending key, exact ties won by the lower expert id
//   weight[k] = sigmoid(logit[id[k]]) / sum_j sigmoid(logit[id[j]]) * 3.16
//
// This is not ERNIE's split-feature router: there is one logit per expert and one scalar
// routed scale, not two summed logits and a per-expert scale array.  The kernel uses the
// same monotonic-IEEE integer ordering trick as the vLLM reference.  One 256-thread CTA
// routes one token row; each thread owns experts tid and tid+256.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int K5_THREADS = 256;
constexpr int K5_BLOCK_E = 512;
constexpr int K5_MAX_TOPK = 64;

__device__ __forceinline__ float sigmoid_ieee(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ unsigned long long warp_umax(unsigned long long v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, v, o);
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ unsigned long long router_packed_key(float key, int e) {
    if (key != key) key = __int_as_float(0x7f800000);  // NaN keys order as +inf in the reference
    const uint32_t bits = __float_as_uint(key);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    const uint32_t low = (uint32_t) (K5_BLOCK_E - 1 - e);
    return ((unsigned long long) ordered << 32) | (unsigned long long) low;
}

__global__ void nemo_sigmoid_router_kernel(const float* __restrict__ logits,
                                           const float* __restrict__ bias,
                                           int n_expert,
                                           int top_k,
                                           int logits_stride,
                                           float routed_scale,
                                           int32_t* __restrict__ ids,
                                           float* __restrict__ weights) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float scores[K5_BLOCK_E];
    __shared__ unsigned long long red[K5_THREADS / 32];
    __shared__ unsigned long long best_shared;
    __shared__ int picked[K5_MAX_TOPK];

    unsigned long long key0 = 0ull;
    unsigned long long key1 = 0ull;
    const float* row_logits = logits + (size_t) row * logits_stride;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int e = tid + half * K5_THREADS;
        unsigned long long packed = 0ull;
        if (e < n_expert) {
            const float x = row_logits[e];
            const float s = sigmoid_ieee(x);
            scores[e] = s;
            packed = router_packed_key(s + bias[e], e);
        }
        if (half == 0) key0 = packed;
        else key1 = packed;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        unsigned long long best = key0 > key1 ? key0 : key1;
        best = warp_umax(best);
        if (lane == 0) red[wid] = best;
        __syncthreads();
        if (tid == 0) {
            unsigned long long b = red[0];
            const int nw = (blockDim.x + 31) >> 5;
            for (int w = 1; w < nw; ++w) {
                if (red[w] > b) b = red[w];
            }
            best_shared = b;
            const uint32_t low = (uint32_t) (b & 0xffffffffull);
            picked[k] = K5_BLOCK_E - 1 - (int) low;
        }
        __syncthreads();
        const unsigned long long b = best_shared;
        if (key0 == b) key0 = 0ull;
        if (key1 == b) key1 = 0ull;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            total = __fadd_rn(total, scores[picked[k]]);
        }
        for (int k = 0; k < top_k; ++k) {
            const int id = picked[k];
            ids[(size_t) row * top_k + k] = id;
            weights[(size_t) row * top_k + k] = (scores[id] / total) * routed_scale;
        }
    }
}

}  // namespace

extern "C" void k5_router_launch(const float* logits,
                                 const float* bias,
                                 int n_tokens,
                                 int n_expert,
                                 int top_k,
                                 int logits_stride,
                                 float routed_scale,
                                 int32_t* ids,
                                 float* weights,
                                 void* stream) {
    if (n_tokens <= 0) return;
    nemo_sigmoid_router_kernel<<<dim3((unsigned) n_tokens), dim3(K5_THREADS), 0,
                                 reinterpret_cast<cudaStream_t>(stream)>>>(
        logits, bias, n_expert, top_k, logits_stride, routed_scale, ids, weights);
}
