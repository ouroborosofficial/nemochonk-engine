// src/vision/pixtral_kernels.cu - see pixtral_kernels.cuh.
#include "pixtral_kernels.cuh"

#include <algorithm>
#include <cfloat>

namespace basalt::vision {
namespace {

constexpr int kE = 2048;
constexpr int kHeads = 16;
constexpr int kD = 128;
constexpr int kBlock = 256;
constexpr int kWarps = kBlock / 32;
constexpr int kRowsPerBlock = 32;
constexpr int kMaxTileKeys = 128;

inline int blocks(size_t n) { return (int) ((n + kBlock - 1) / kBlock); }

__global__ void to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t count) {
    const size_t i = (size_t) blockIdx.x * kBlock + threadIdx.x;
    if (i < count) y[i] = __float2bfloat16_rn(x[i]);
}

template <bool OutF32>
__global__ void rmsnorm_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                               void* __restrict__ out, int n, float eps) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const float* xr = x + (size_t) row * kE;
    float vals[kE / kBlock];
    float part = 0.0f;
#pragma unroll
    for (int j = 0; j < kE / kBlock; ++j) {
        const int c = threadIdx.x + j * kBlock;
        vals[j] = xr[c];
        part = fmaf(vals[j], vals[j], part);
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    __shared__ float red[kWarps];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < kWarps ? red[threadIdx.x] : 0.0f;
#pragma unroll
        for (int off = 4; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float) kE + eps);
    if constexpr (OutF32) {
        float* yr = (float*) out + (size_t) row * kE;
#pragma unroll
        for (int j = 0; j < kE / kBlock; ++j) {
            const int c = threadIdx.x + j * kBlock;
            yr[c] = vals[j] * inv * __bfloat162float(w[c]);
        }
    } else {
        __nv_bfloat16* yr = (__nv_bfloat16*) out + (size_t) row * kE;
#pragma unroll
        for (int j = 0; j < kE / kBlock; ++j) {
            const int c = threadIdx.x + j * kBlock;
            yr[c] = __float2bfloat16_rn(vals[j] * inv * __bfloat162float(w[c]));
        }
    }
}

__global__ void qkv_epilogue_kernel(const float* __restrict__ g, const float* __restrict__ freq,
                                    __half* __restrict__ q, __half* __restrict__ k, __half* __restrict__ v,
                                    int n, int r0, int count, int gx) {
    const int lr = blockIdx.x, t = r0 + lr;
    const float* qr = g + (size_t) lr * kE;
    const float* kr = g + (size_t) (count + lr) * kE;
    const float* vr = g + (size_t) (2 * count + lr) * kE;
    const int py = t / gx, px = t % gx;
    for (int idx = threadIdx.x; idx < kHeads * (kD / 2); idx += kBlock) {
        const int hd = idx / (kD / 2), j = idx % (kD / 2);
        const float angle = j < kD / 4 ? (float) py * freq[2 * j] : (float) px * freq[2 * (j - kD / 4) + 1];
        float cs, sn;
        sincosf(angle, &sn, &cs);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const float* src = part == 0 ? qr : kr;
            const int base = hd * kD + 2 * j;
            const float a = src[base], b = src[base + 1];
            __half* dst = part == 0 ? q : k;
            __half* out = dst + ((size_t) hd * n + t) * kD + 2 * j;
            out[0] = __float2half_rn(fmaf(a, cs, -b * sn));
            out[1] = __float2half_rn(fmaf(a, sn, b * cs));
        }
    }
    for (int i = threadIdx.x; i < kE; i += kBlock) {
        const int hd = i / kD, d = i % kD;
        v[((size_t) hd * n + t) * kD + d] = __float2half_rn(vr[i]);
    }
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int off = 16; off; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int off = 16; off; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

// One warp owns one (row, head).  Each lane carries at most four keys and four output dimensions for the fixed
// tile/head widths, so no shared memory or cross-warp synchronisation is needed.
__global__ void attention_softmax_kernel(float* __restrict__ scores, __half* __restrict__ p, float* __restrict__ o,
                                         float* __restrict__ m, float* __restrict__ l, int n, int kt, int kt_stride,
                                         bool first, float scale) {
    const int hd = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int rr = warp; rr < kRowsPerBlock; rr += kWarps) {
        const int row = blockIdx.x * kRowsPerBlock + rr;
        if (row >= n) continue;
        const size_t state_i = (size_t) hd * n + row;
        float* sr = scores + ((size_t) hd * n + row) * kt_stride;
        __half* pr = p + ((size_t) hd * n + row) * kt_stride;
        float vals[kMaxTileKeys / 32];
#pragma unroll
        for (int j = 0; j < kMaxTileKeys / 32; ++j) {
            const int key = lane + 32 * j;
            vals[j] = key < kt ? sr[key] * scale : -FLT_MAX;
        }
        float tile_max = -FLT_MAX;
#pragma unroll
        for (int j = 0; j < kMaxTileKeys / 32; ++j) tile_max = fmaxf(tile_max, vals[j]);
        tile_max = warp_max(tile_max);
        const float old_m = first ? 0.0f : m[state_i];
        const float new_m = first ? tile_max : fmaxf(old_m, tile_max);
        const float alpha = first ? 0.0f : expf(old_m - new_m);
        float* orow = o + ((size_t) hd * n + row) * kD;
        if (!first) {
#pragma unroll
            for (int j = 0; j < kD / 32; ++j) orow[lane + 32 * j] *= alpha;
        }
        float tile_sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kMaxTileKeys / 32; ++j) {
            const int key = lane + 32 * j;
            if (key < kt) {
                const float pv = expf(vals[j] - new_m);
                vals[j] = pv;
                tile_sum += pv;
                pr[key] = __float2half_rn(pv);
            }
        }
        tile_sum = warp_sum(tile_sum);
        if (lane == 0) {
            m[state_i] = new_m;
            l[state_i] = first ? tile_sum : fmaf(l[state_i], alpha, tile_sum);
        }
    }
}

__global__ void attention_finish_kernel(const float* __restrict__ o, const float* __restrict__ l,
                                        __nv_bfloat16* __restrict__ out, int n) {
    const int hd = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int rr = warp; rr < kRowsPerBlock; rr += kWarps) {
        const int row = blockIdx.x * kRowsPerBlock + rr;
        if (row >= n) continue;
        const size_t state_i = (size_t) hd * n + row;
        const float inv = 1.0f / l[state_i];
        const float* orow = o + ((size_t) hd * n + row) * kD;
        __nv_bfloat16* dst = out + (size_t) row * kE + hd * kD;
#pragma unroll
        for (int j = 0; j < kD / 32; ++j) {
            const int d = lane + 32 * j;
            dst[d] = __float2bfloat16_rn(orow[d] * inv);
        }
    }
}

__global__ void silu_gate_kernel(const float* __restrict__ g, __nv_bfloat16* __restrict__ hidden, size_t count, int f) {
    const size_t i = (size_t) blockIdx.x * kBlock + threadIdx.x;
    if (i >= count) return;
    const size_t rows = count / (size_t) f;
    const size_t row = i / (size_t) f;
    const int c = (int) (i % (size_t) f);
    const float gate = g[row * (size_t) f + c];
    const float up = g[(rows + row) * (size_t) f + c];
    hidden[i] = __float2bfloat16_rn(gate / (1.0f + expf(-gate)) * up);
}

__global__ void gelu_tanh_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t count) {
    const size_t i = (size_t) blockIdx.x * kBlock + threadIdx.x;
    if (i >= count) return;
    const float v = x[i];
    const float inner = 0.79788456080286535588f * fmaf(0.044715f * v, v * v, v);
    y[i] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void merge_input_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int gx,
                                   int m) {
    const size_t count = (size_t) m * 4 * kE;
    const size_t i = (size_t) blockIdx.x * kBlock + threadIdx.x;
    if (i >= count) return;
    const int r = (int) (i / (4 * kE));
    const int rem = (int) (i % (4 * kE));
    const int c = rem / 4, j = rem % 4;   // torch.unfold's channel-major 2x2 vector order
    const int ow = gx / 2;
    const int my = r / ow, mx = r % ow;
    const int py = 2 * my + j / 2, px = 2 * mx + j % 2;
    y[i] = x[(size_t) (py * gx + px) * kE + c];
}

}  // namespace

void pix_to_bf16(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s) {
    to_bf16_kernel<<<blocks(count), kBlock, 0, s>>>(x, y, count);
}

void pix_rmsnorm_f32(float* x, const __nv_bfloat16* w, int n, float eps, cudaStream_t s) {
    rmsnorm_kernel<true><<<n, kBlock, 0, s>>>(x, w, x, n, eps);
}

void pix_rmsnorm_bf16(const float* x, const __nv_bfloat16* w, __nv_bfloat16* y, int n, float eps, cudaStream_t s) {
    rmsnorm_kernel<false><<<n, kBlock, 0, s>>>(x, w, y, n, eps);
}

void pix_qkv_epilogue(const float* g, const float* freq, __half* q, __half* k, __half* v, int n, int r0, int count,
                      int gx, cudaStream_t s) {
    qkv_epilogue_kernel<<<count, kBlock, 0, s>>>(g, freq, q, k, v, n, r0, count, gx);
}

void pix_attention_softmax(float* scores, __half* p, float* o, float* m, float* l, int n, int kt, int kt_stride,
                           bool first, float scale, cudaStream_t s) {
    const dim3 grid((unsigned) ((n + kRowsPerBlock - 1) / kRowsPerBlock), kHeads);
    attention_softmax_kernel<<<grid, kBlock, 0, s>>>(scores, p, o, m, l, n, kt, kt_stride, first, scale);
}

void pix_attention_finish(const float* o, const float* l, __nv_bfloat16* out, int n, cudaStream_t s) {
    const dim3 grid((unsigned) ((n + kRowsPerBlock - 1) / kRowsPerBlock), kHeads);
    attention_finish_kernel<<<grid, kBlock, 0, s>>>(o, l, out, n);
}

void pix_silu_gate(const float* g, __nv_bfloat16* hidden, int rows, int f, cudaStream_t s) {
    const size_t count = (size_t) rows * f;
    silu_gate_kernel<<<blocks(count), kBlock, 0, s>>>(g, hidden, count, f);
}

void pix_gelu_tanh(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s) {
    gelu_tanh_kernel<<<blocks(count), kBlock, 0, s>>>(x, y, count);
}

void pix_merge_input(const __nv_bfloat16* x, __nv_bfloat16* y, int gx, int m, cudaStream_t s) {
    merge_input_kernel<<<blocks((size_t) m * 4 * kE), kBlock, 0, s>>>(x, y, gx, m);
}

}  // namespace basalt::vision
