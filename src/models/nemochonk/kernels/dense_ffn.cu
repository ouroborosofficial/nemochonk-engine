// dense_ffn.cu - isolated NemoChonk dense FFN kernels for blocks 0,1,38,39.
//
// Geometry is 3072 -> 12288 -> 3072 (checkpoint hidden_dim=12288, not 18432).
// Weights are the checkpoint BF16 matrices used directly, matching the validated torch oracle's
// DenseStep/scaled_bf16 contract.  qscale_weight is not an elementwise runtime multiplier in any
// contract; the reference loader instead uses it for a lossy MXFP8 conversion which that oracle
// deliberately skips.  Multiplication inputs are exact BF16 values, accumulation is fp32.
// Serving rounding variant T:
//   GEMM1 output rounded to BF16;
//   activation relu(16*tanh(x/16))^2 in fp32 with no rounding after the tanh clamp;
//   activation rounded once to BF16 before GEMM2;
//   GEMM2 output exposed as fp32 pre-rounding and BF16 store rounding.
//
// Isolation: no Basalt includes and no dependency on the main build tree.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int K6_WARPS_PER_BLOCK = 8;
constexpr int K6_THREADS = K6_WARPS_PER_BLOCK * 32;

__device__ __forceinline__ float bf16_to_float(uint16_t x) {
    return __uint_as_float((uint32_t) x << 16);
}

__device__ __forceinline__ uint16_t float_to_bf16_rn(float x) {
    // Exact RTNE conversion, including BF16 subnormals.
    return (uint16_t) __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// One warp per output row.  lane owns one element of each 32-column block, so both the weight-row
// and input-vector accesses are coalesced.  cols is a multiple of 128 for every dense-FFN use here.
__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ W,
                                 const uint16_t* __restrict__ x,
                                 float* __restrict__ pre,
                                 uint16_t* __restrict__ out,
                                 int rows,
                                 int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * K6_WARPS_PER_BLOCK + warp;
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
                const float xv = bf16_to_float(x[c]);
                const float wv = bf16_to_float(wrow[c]);
                acc4[u] = fmaf(wv, xv, acc4[u]);
            }
        }
    }
    float acc = __fadd_rn(__fadd_rn(acc4[0], acc4[2]), __fadd_rn(acc4[1], acc4[3]));
    acc = warp_sum(acc);
    if (lane == 0) {
        if (pre != nullptr) pre[row] = acc;
        if (out != nullptr) out[row] = float_to_bf16_rn(acc);
    }
}

__global__ void dense_activation_kernel(const uint16_t* __restrict__ in,
                                        float* __restrict__ pre,
                                        uint16_t* __restrict__ out,
                                        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = bf16_to_float(in[i]);
    const float c = 16.0f * tanhf(x * 0.0625f);
    const float r = c < 0.0f ? 0.0f : c;  // NaN remains NaN, matching relu semantics
    const float a = r * r;
    if (pre != nullptr) pre[i] = a;
    if (out != nullptr) out[i] = float_to_bf16_rn(a);
}

inline void launch_gemv(const uint16_t* W,
                        const uint16_t* x,
                        float* pre,
                        uint16_t* out,
                        int rows,
                        int cols,
                        cudaStream_t stream) {
    const dim3 grid((unsigned) ((rows + K6_WARPS_PER_BLOCK - 1) / K6_WARPS_PER_BLOCK));
    bf16_gemv_kernel<<<grid, dim3(K6_THREADS), 0, stream>>>(W, x, pre, out, rows, cols);
}

}  // namespace

extern "C" void k6_bf16_gemv_launch(const void* weight,
                                    const void* x_bf16,
                                    float* pre,
                                    void* out_bf16,
                                    int rows,
                                    int cols,
                                    void* stream) {
    launch_gemv(reinterpret_cast<const uint16_t*>(weight),
                reinterpret_cast<const uint16_t*>(x_bf16),
                pre,
                reinterpret_cast<uint16_t*>(out_bf16),
                rows,
                cols,
                reinterpret_cast<cudaStream_t>(stream));
}

extern "C" void k6_dense_activation_launch(const void* in_bf16,
                                           float* pre,
                                           void* out_bf16,
                                           int n,
                                           void* stream) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
    dense_activation_kernel<<<dim3((unsigned) blocks), dim3(256), 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(in_bf16), pre,
        reinterpret_cast<uint16_t*>(out_bf16), n);
}

extern "C" void k6_dense_ffn_launch(const void* w1,
                                    const void* w2,
                                    const void* x_bf16,
                                    float* h_pre,
                                    void* h_bf16,
                                    float* act_pre,
                                    void* act_bf16,
                                    float* y_pre,
                                    void* y_bf16,
                                    int in_dim,
                                    int ff_dim,
                                    int out_dim,
                                    void* stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const uint16_t* W1 = reinterpret_cast<const uint16_t*>(w1);
    const uint16_t* W2 = reinterpret_cast<const uint16_t*>(w2);
    const uint16_t* x = reinterpret_cast<const uint16_t*>(x_bf16);
    uint16_t* hb = reinterpret_cast<uint16_t*>(h_bf16);
    uint16_t* ab = reinterpret_cast<uint16_t*>(act_bf16);
    uint16_t* yb = reinterpret_cast<uint16_t*>(y_bf16);

    launch_gemv(W1, x, h_pre, hb, ff_dim, in_dim, st);
    const int act_blocks = (ff_dim + 255) / 256;
    dense_activation_kernel<<<dim3((unsigned) act_blocks), dim3(256), 0, st>>>(hb, act_pre, ab, ff_dim);
    launch_gemv(W2, ab, y_pre, yb, out_dim, ff_dim, st);
}
