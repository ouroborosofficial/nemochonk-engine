// src/kernels/cuda/exl3_in_out.cuh - the activation kernels of exl3_kernels.cu: the copies, the grouped expert input,
// middle and output stages with their kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_common.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__global__ void exl3_copy_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}

__global__ void exl3_copy_f4_kernel(const float4* __restrict__ x, float4* __restrict__ y, long long n4) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) y[i] = x[i];
}

// The group whose entries [grp_start[g], grp_start[g + 1]) hold e, or -1.
__device__ __forceinline__ int group_of(const int32_t* __restrict__ grp_start, int ng, int e) {
    if (ng <= 0 || e < grp_start[0] || e >= grp_start[ng]) return -1;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// An activation as the tensor cores read it: per 128-value block a power-of-two scale s (the block's largest
// magnitude to [2^13, 2^14)), and v s = hi + lo as two fp16 values, so hi + lo carries about 22 bits of v.  Each
// 16-value tile is stored in mma B-fragment order: position 4 t + j holds input 2 t + {0, 1, 8, 9}[j].
struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;   // 1 / s per block
};

__device__ __forceinline__ int frag_pos(int i) {   // the stored position of input i of a block
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Over a block of 128 threads: thread i's value v of block `blk` of row `row` (n values a row) into the split form.
__device__ __forceinline__ void split128(float v, float* smax, const ActRef& a, size_t row, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    // amax = f 2^ex, f in [0.5, 1); the scales are powers of two built from the exponent bits.  A block below 2^-100
    // (zero, subnormal, or too small for 2^(14 - ex) to be finite) is stored as exact zeros.
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
    const float x = v * s;
    const __half h = __float2half_rn(x);
    const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos(tx);
    a.hi[p] = h;
    a.lo[p] = __float2half_rn(x - __half2float(h));
    if (tx == 0) a.inv[row * (size_t) (n / kHad) + blk] = live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
}

// x[m][e] = H (suh_m * x[tok[e]]) for the gate (m = 0) and the up (m = 1) matrix of entry e's expert, split.
// Grid (2 n_embd / 128, cap), 128 threads.
__device__ __forceinline__ void exl3_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                              const unsigned long long* __restrict__ grp_ptr,
                                              const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups,
                                              const int32_t* __restrict__ ent_tok, const float* __restrict__ x, ActRef xa,
                                              size_t vec_off, const uint32_t* __restrict__ grp_vec_off, int n_embd,
                                              int n_ff, long long cap,
                                              const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                              const int32_t* __restrict__ ent_expert_ids = nullptr,
                                              const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int nb = n_embd / kHad, m = bx / nb, b = bx % nb, i = b * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* suh = (const __half*) (grp_ptr[g] + vo) + (m ? n_embd + n_ff : 0);
    const float v = fwht128(x[(size_t) ent_tok[e] * n_embd + i] * __half2float(suh[i]), sm, tx);
    split128(v, smax, xa, (size_t) m * cap + e, n_embd, b, tx);
}

__global__ void __launch_bounds__(kHad) exl3_in_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok, const float* __restrict__ x,
                                                       ActRef xa, size_t vec_off,
                                                       const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                       long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                  vec_off, grp_vec_off, n_embd, n_ff, cap);
}

__global__ void __launch_bounds__(kHad) exl3_in_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const int32_t* __restrict__ ent_dst,
                                                              const int32_t* __restrict__ ent_expert_ids,
                                                              const Exl3ExpertDesc* __restrict__ descs,
                                                              const float* __restrict__ x, ActRef xa, int n_embd,
                                                              int n_ff, long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                  0, nullptr, n_embd, n_ff, cap, descs, ent_expert_ids, ent_dst);
}

// h[e] = H (suh_d * silu(g) * u), split,  g = H (gate inner) * svh_g,  u = H (up inner) * svh_u.
// Grid (n_ff / 128, cap).  When swiglu_limit > 0: g capped at limit, u clamped to [-limit, limit].
__device__ __forceinline__ void exl3_mid_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                               ActRef ha, size_t vec_off, const uint32_t* __restrict__ grp_vec_off,
                                               int n_embd, int n_ff, long long cap, float swiglu_limit,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr,
                                               const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* vec = (const __half*) (grp_ptr[g] + vo);
    float gv = fwht128(gu[(size_t) e * n_ff + i], sm, tx) * __half2float(vec[n_embd + i]);
    float uv = fwht128(gu[((size_t) cap + e) * n_ff + i], sm, tx) * __half2float(vec[2 * n_embd + n_ff + i]);
    if (swiglu_limit > 0.f) {
        gv = fminf(gv, swiglu_limit);
        uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
    }
    const float h = (gv / (1.f + expf(-gv))) * uv;
    split128(fwht128(h * __half2float(vec[2 * (n_embd + n_ff) + i]), sm, tx), smax, ha, (size_t) e, n_ff, bx, tx);
}

__global__ void __launch_bounds__(kHad) exl3_mid_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                                        ActRef ha, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                        long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   vec_off, grp_vec_off, n_embd, n_ff, cap, swiglu_limit);
}

__global__ void __launch_bounds__(kHad) exl3_mid_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ gu, ActRef ha, int n_embd,
                                                               int n_ff, long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   0, nullptr, n_embd, n_ff, cap, swiglu_limit, descs, ent_expert_ids, ent_dst);
}

// out[dst[e]] = H (down inner) * svh_d.  Grid (n_embd / 128, cap).
__device__ __forceinline__ void exl3_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups,
                                               const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                               float* __restrict__ out, size_t vec_off,
                                               const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr) {
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* svh = (const __half*) (grp_ptr[g] + vo) + 2 * (n_embd + n_ff) + n_ff;
    out[(size_t) ent_dst[e] * n_embd + i] = fwht128(dn[(size_t) e * n_embd + i], sm, tx) * __half2float(svh[i]);
}

__global__ void __launch_bounds__(kHad) exl3_out_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                                        float* __restrict__ out, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   vec_off, grp_vec_off, n_embd, n_ff);
}

__global__ void __launch_bounds__(kHad) exl3_out_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ dn, float* __restrict__ out,
                                                               int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   0, nullptr, n_embd, n_ff, descs, ent_expert_ids);
}


// ---- NemoChonk non-gated relu^2 experts ---------------------------------------------------------------------------
//
// The non-gated reduction of the pipeline above: one up matrix, no gate, the activation
// h = max(c, 0)^2 with c = bf16(clamp * tanh(uv / clamp)) exactly as the ggml-q8_1 production path computes it, and
// the batch shape of iq_moe_relu2_batch: entry e is expert e (one token), the batch passed by value in constant
// memory.  The vector tail of a blob is [w1.suh (ne) | w1.svh (nf) | w2.suh (nf) | w2.svh (ne)] fp16 at vec_off.

// The batch's grouped-plan arrays for the shared in/rows kernels: ptr[g] the blob, group g = entry g, token 0.
__global__ void exl3_relu2_plan_kernel(Relu2ExpertBatch batch, unsigned long long* __restrict__ ptr,
                                       int32_t* __restrict__ start, int32_t* __restrict__ ng,
                                       int32_t* __restrict__ tok) {
    const int i = (int) threadIdx.x;
    if (i < batch.count) {
        ptr[i] = (unsigned long long) batch.ptr[i];
        start[i] = i;
        tok[i] = 0;
    }
    if (i == 0) {
        start[batch.count] = batch.count;
        ng[0] = batch.count;
    }
}

// h[e] = H (w2.suh * relu2(uv)), split, uv = H (w1 inner) * w1.svh.  Grid (n_ff / 128, batch.count), 128 threads.
__global__ void __launch_bounds__(kHad) exl3_mid_relu2_kernel(Relu2ExpertBatch batch, size_t vec_off,
                                                              const float* __restrict__ up, ActRef ha, int n_embd,
                                                              int n_ff, long long cap, float clamp) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    pdl_launch_dependents();
    pdl_wait();
    const int e = (int) blockIdx.y;
    if (e >= batch.count) return;
    const int tx = (int) threadIdx.x, bx = (int) blockIdx.x;
    const int i = bx * kHad + tx;
    const __half* vec = (const __half*) (batch.ptr[e] + vec_off);
    const float uv = fwht128(up[(size_t) e * n_ff + i], sm, tx) * __half2float(vec[n_embd + i]);
    const float c = __bfloat162float(__float2bfloat16(clamp * tanhf(uv / clamp)));
    const float h = c > 0.0f ? c * c : 0.0f;
    split128(fwht128(h * __half2float(vec[n_embd + n_ff + i]), sm, tx), smax, ha, (size_t) e, n_ff, bx, tx);
}

// expert_sum[i] += weight[e] * (H (w2 inner) * w2.svh)[i].  Grid (n_embd / 128, batch.count), 128 threads.
__global__ void __launch_bounds__(kHad) exl3_out_accum_kernel(Relu2ExpertBatch batch, size_t vec_off,
                                                              const float* __restrict__ dn,
                                                              float* __restrict__ expert_sum, int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    pdl_wait();
    const int e = (int) blockIdx.y;
    if (e >= batch.count) return;
    const int tx = (int) threadIdx.x;
    const int i = (int) blockIdx.x * kHad + tx;
    const __half* vec = (const __half*) (batch.ptr[e] + vec_off);
    const float v = fwht128(dn[(size_t) e * n_embd + i], sm, tx) * __half2float(vec[n_embd + 2 * n_ff + i]);
    atomicAdd(expert_sum + i, v * batch.weight[e]);
}


// ---- NemoChonk non-gated relu^2 grouped (prefill) ------------------------------------------------------------------
//
// The multi-row shape of the above: entry e is one (token, expert) pair, entries grouped by expert in
// [grp_start[g], grp_start[g+1]) with token ent_tok[e], exactly the shared in/rows kernels' plan.  The output rows
// are written UNWEIGHTED to y[e]; the caller's scatter-accumulate applies the router weights per token.

// h[e] = split of H (w2.suh * relu2(uv)), uv = H (w1 inner) * w1.svh.  Grid (n_ff / 128, rows), 128 threads.
__global__ void __launch_bounds__(kHad) exl3_mid_relu2_grouped_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                      const int32_t* __restrict__ grp_start,
                                                                      const int32_t* __restrict__ n_groups,
                                                                      const float* __restrict__ up, ActRef ha,
                                                                      size_t vec_off, int n_embd, int n_ff,
                                                                      long long cap, float clamp) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    pdl_launch_dependents();
    pdl_wait();
    const int e = (int) blockIdx.y, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int tx = (int) threadIdx.x;
    const int i = (int) blockIdx.x * kHad + tx;
    const __half* vec = (const __half*) (grp_ptr[g] + vec_off);
    const float uv = fwht128(up[(size_t) e * n_ff + i], sm, tx) * __half2float(vec[n_embd + i]);
    const float c = __bfloat162float(__float2bfloat16(clamp * tanhf(uv / clamp)));
    const float h = c > 0.0f ? c * c : 0.0f;
    split128(fwht128(h * __half2float(vec[n_embd + n_ff + i]), sm, tx), smax, ha, (size_t) e, n_ff, (int) blockIdx.x,
             tx);
}

// y[e][i] = H (w2 inner) * w2.svh, unweighted.  Grid (n_embd / 128, rows), 128 threads.
__global__ void __launch_bounds__(kHad) exl3_out_relu2_grouped_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                      const int32_t* __restrict__ grp_start,
                                                                      const int32_t* __restrict__ n_groups,
                                                                      const float* __restrict__ dn,
                                                                      float* __restrict__ y, size_t vec_off,
                                                                      int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    pdl_wait();
    const int e = (int) blockIdx.y, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int tx = (int) threadIdx.x;
    const int i = (int) blockIdx.x * kHad + tx;
    const __half* vec = (const __half*) (grp_ptr[g] + vec_off);
    y[(size_t) e * n_embd + i] = fwht128(dn[(size_t) e * n_embd + i], sm, tx) * __half2float(vec[n_embd + 2 * n_ff + i]);
}


// ---- NemoChonk non-gated relu^2 verify shape (Relu2ExpertGroupBatch) ------------------------------------------------
//
// The speculative-verify contract of iq_moe_relu2_grouped: (token, expert) pairs grouped by expert, the output
// weight-accumulated into expert_sum rows BY TOKEN.  in/rows/mid are the grouped kernels unchanged; the output
// kernel atomically accumulates into the pair's token row.

// The batch's grouped-plan arrays: pair e of group g reads token tok[e]; ng = n_experts.
__global__ void exl3_relu2_gb_plan_kernel(Relu2ExpertGroupBatch batch, unsigned long long* __restrict__ ptr,
                                          int32_t* __restrict__ start, int32_t* __restrict__ ng,
                                          int32_t* __restrict__ tok) {
    const int i = (int) threadIdx.x;
    if (i == 0) {
        ng[0] = batch.n_experts;
        for (int g = 0; g <= batch.n_experts; ++g) start[g] = batch.start[g];
        for (int e = 0; e < batch.start[batch.n_experts]; ++e) tok[e] = batch.tok[e];
    }
    for (int g = i; g < batch.n_experts; g += 32) ptr[g] = (unsigned long long) batch.ptr[g];
}

// expert_sum[tok[e] * n_embd + i] += weight[e] * (H (w2 inner) * w2.svh)[i].  Grid (n_embd / 128, pairs), 128 threads.
__global__ void __launch_bounds__(kHad) exl3_out_relu2_gb_kernel(Relu2ExpertGroupBatch batch,
                                                                 const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const float* __restrict__ dn,
                                                                 float* __restrict__ expert_sum, size_t vec_off,
                                                                 int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    pdl_wait();
    const int e = (int) blockIdx.y, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int tx = (int) threadIdx.x;
    const int i = (int) blockIdx.x * kHad + tx;
    const __half* vec = (const __half*) (grp_ptr[g] + vec_off);
    const float v = fwht128(dn[(size_t) e * n_embd + i], sm, tx) * __half2float(vec[n_embd + 2 * n_ff + i]);
    atomicAdd(expert_sum + (size_t) batch.tok[e] * n_embd + i, v * batch.weight[e]);
}

}  // namespace
}  // namespace basalt::kernels
