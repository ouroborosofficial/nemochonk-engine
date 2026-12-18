// dsa_decode.cu - NemoChonk/ML5 decode-step DSA pipeline for sm_120, integrated verbatim from the
// validated K3 kernel lane (kernellanes/k3-dsa).
//
// Implemented contract:
//   FP8 indexer logits -> exact radix top-2048 -> physical flat-row remap ->
//   direct-FP8 sparse MQA attention (16x256, 528-byte rows, split/merge).
//
// The radix selection control flow is adapted from basalt ernie55's exact
// multi-block/single-block radix top-k, with the sliding-window logic removed.
// The cache formats and attention arithmetic are NemoChonk-specific.

#include "dsa_decode.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

constexpr float kAttnScale = 0.0625f;
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kAttnScaleLog2 = kAttnScale * kLog2E;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr float kPosInf = std::numeric_limits<float>::infinity();

// ---------------------------------------------------------------------------
// Scalar conversion helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fp8_e4m3_to_float(uint32_t v) {
    const __half_raw raw = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(v), __NV_E4M3);
    return __half2float(__half(raw));
}

__device__ __forceinline__ void fp8x4_to_float(uint32_t packed, float out[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = fp8_e4m3_to_float((packed >> (8 * i)) & 0xffu);
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t v) {
    return __uint_as_float((uint32_t) v << 16);
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint16_t float_to_bf16_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

// ---------------------------------------------------------------------------
// Indexer scoring: 4 real FP8 heads in the 32-head-padded contract.
// One warp scores one key position.  A block stages the row's q8 values in
// shared memory once, then grid-strides over causal positions.
// ---------------------------------------------------------------------------

constexpr int kScorerThreads = 512;
constexpr int kScorerWarps = kScorerThreads / 32;

__global__ void __launch_bounds__(kScorerThreads) dsa_indexer_score_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ wfold,
    const uint8_t* __restrict__ indexer_cache, const int32_t* __restrict__ indexer_block_table,
    int idx_bt_stride, const int32_t* __restrict__ end_lengths, const int32_t* __restrict__ token_to_request,
    float* __restrict__ scores, int score_stride) {
    const int t = blockIdx.y;
    const int end = end_lengths[t];
    if (end <= 0) return;
    if ((int) blockIdx.x * kScorerWarps >= end) return;

    __shared__ float qs[kDsaIndexHeadsReal][kDsaIndexDim];

    const int tid = threadIdx.x;
    // 512 threads exactly cover 4 heads x 128 dimensions.
    {
        const int h = tid >> 7;
        const int d = tid & 127;
        const uint8_t qbits = q8[((size_t) t * kDsaIndexHeadsPadded + h) * kDsaIndexDim + d];
        qs[h][d] = fp8_e4m3_to_float(qbits);
    }

    float wf[kDsaIndexHeadsReal];
#pragma unroll
    for (int h = 0; h < kDsaIndexHeadsReal; ++h) {
        wf[h] = wfold[(size_t) t * kDsaIndexHeadsPadded + h];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int req = token_to_request[t];
    float* out_row = scores + (size_t) t * score_stride;
    const int stride_keys = (int) gridDim.x * kScorerWarps;

    for (int j = (int) blockIdx.x * kScorerWarps + warp; j < end; j += stride_keys) {
        const int logical_page = j >> 6;  // indexer kernel pages are exactly 64 tokens
        const int off = j & 63;
        const int32_t page_id = indexer_block_table[(size_t) req * idx_bt_stride + logical_page];
        float score = kNegInf;
        if (page_id >= 0) {
            const uint8_t* page = indexer_cache + (size_t) page_id * kDsaIndexPageBytes;
            const uint8_t* key = page + (size_t) off * kDsaIndexDim;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(key + lane * 4);
            float kv[4];
            fp8x4_to_float(kw, kv);

            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kDsaIndexHeadsReal; ++h) {
                float part = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) part = fmaf(qs[h][lane * 4 + i], kv[i], part);
                part = warp_sum(part);
                if (part > 0.0f) total += wf[h] * part;
            }

            const float sk = *reinterpret_cast<const float*>(page + 64 * kDsaIndexDim + off * 4);
            score = total * sk;
        }
        out_row[j] = score;
    }
}

// ---------------------------------------------------------------------------
// Exact radix top-k.  Keys are the order-preserving uint32 transform of fp32.
// Strictly greater keys compact first, then equal-threshold keys in increasing
// token-index order.  Output width is exactly 2048; no sliding-window tail.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t fp32_to_ordered(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;  // normalize -0.0f -> +0.0f
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kSelMultiBlocks = 64;
constexpr int kSelMultiThreads = 256;
constexpr int kSelSingleThreads = 1024;

struct DsaSelectState {
    uint32_t prefix;
    uint32_t mask;
    int32_t gt_count;
    int32_t done;   // 0 searching, 1 exact cut found, 2 fast path emitted, 3 empty row
    int32_t end;
    int32_t keep_k;
    uint32_t hist[2048];
    int32_t blk_gt[kSelMultiBlocks];
    int32_t blk_eq[kSelMultiBlocks];
    int32_t blk_gt_off[kSelMultiBlocks];
    int32_t blk_eq_off[kSelMultiBlocks];
};

constexpr size_t kDsaSelStateStride = (sizeof(DsaSelectState) + 255u) & ~size_t(255u);

__device__ __forceinline__ DsaSelectState* sel_state_at(void* ws, int t) {
    return reinterpret_cast<DsaSelectState*>(static_cast<uint8_t*>(ws) + (size_t) t * kDsaSelStateStride);
}

__device__ __forceinline__ void sel_block_range(int end, int b, int& lo, int& hi) {
    const int chunk = (((end + kSelMultiBlocks - 1) / kSelMultiBlocks) + 3) & ~3;
    lo = min(end, b * chunk);
    hi = min(end, lo + chunk);
}

__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_init_kernel(
    const int32_t* __restrict__ end_lengths, int32_t* __restrict__ out_idx, void* __restrict__ ws) {
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    DsaSelectState* st = sel_state_at(ws, t);
    const int end = max(0, end_lengths[t]);
    const int keep_k = min(end, kDsaTopK);

    if (tid == 0) {
        st->prefix = 0u;
        st->mask = 0u;
        st->gt_count = 0;
        st->end = end;
        st->keep_k = keep_k;
        st->done = end <= 0 ? 3 : (end <= kDsaTopK ? 2 : 0);
    }

    int32_t* dst = out_idx + (size_t) t * kDsaTopK;
    if (end <= kDsaTopK) {
        for (int i = tid; i < kDsaTopK; i += kSelMultiThreads) dst[i] = i < end ? i : -1;
        return;
    }
    // Selective rows start all-invalid; the emit kernel fills exactly keep_k entries.
    for (int i = tid; i < kDsaTopK; i += kSelMultiThreads) dst[i] = -1;
    for (int i = tid; i < 2048; i += kSelMultiThreads) st->hist[i] = 0u;
}

template <int kShift, int kBins>
__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_hist_pass_kernel(
    const float* __restrict__ scores, int score_stride, void* __restrict__ ws) {
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done != 0) return;

    const int end = st->end;
    int lo, hi;
    sel_block_range(end, (int) blockIdx.x, lo, hi);
    if (lo >= hi) return;

    __shared__ uint32_t s_hist[kBins];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int i = tid; i < kBins; i += kSelMultiThreads) s_hist[i] = 0u;
    __syncthreads();

    const uint32_t cur_prefix = st->prefix;
    const uint32_t cur_mask = st->mask;
    const uint32_t bin_mask = (uint32_t) (kBins - 1);
    const float* sc_row = scores + (size_t) t * score_stride;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u) && ((lo & 3) == 0);
    const int n4 = aligned4 ? ((hi - lo) >> 2) : 0;
    const int tail0 = lo + (n4 << 2);

    auto hist_add = [&](int bin) {
        const unsigned same = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && lane == (__ffs(same) - 1)) atomicAdd(&s_hist[bin], (uint32_t) __popc(same));
    };

    if (n4 > 0) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row + lo);
        for (int base = 0; base < n4; base += kSelMultiThreads) {
            const int idx4 = base + tid;
            const bool ok = idx4 < n4;
            const float4 v = ok ? sc4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int bin = -1;
                if (ok) {
                    const uint32_t key = fp32_to_ordered(vals[q]);
                    if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> kShift) & bin_mask);
                }
                hist_add(bin);
            }
        }
    }
    for (int base = tail0; base < hi; base += kSelMultiThreads) {
        const int j = base + tid;
        int bin = -1;
        if (j < hi) {
            const uint32_t key = fp32_to_ordered(sc_row[j]);
            if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> kShift) & bin_mask);
        }
        hist_add(bin);
    }
    __syncthreads();

    for (int i = tid; i < kBins; i += kSelMultiThreads) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&st->hist[i], c);
    }
}

template <int kShift, int kBins, bool kZeroNext>
__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_pick_bin_kernel(void* __restrict__ ws) {
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done != 0) return;

    const int tid = threadIdx.x;
    if (tid < 32) {
        const int lane = tid;
        constexpr int per = kBins / 32;
        const int top = kBins - 1 - lane * per;
        int s = 0;
#pragma unroll
        for (int j = 0; j < per; ++j) s += (int) st->hist[top - j];
        int incl = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
        }
        const int need = st->keep_k - st->gt_count;
        const unsigned hit = __ballot_sync(0xffffffffu, incl >= need);
        const int first = hit ? (__ffs(hit) - 1) : 31;
        if (lane == first) {
            int c = incl - s;
            int b = top;
            while (b > top - per + 1 && c + (int) st->hist[b] < need) {
                c += (int) st->hist[b];
                --b;
            }
            const int bin_cnt = (int) st->hist[b];
            st->gt_count += c;
            st->prefix |= ((uint32_t) b << kShift);
            st->mask |= ((uint32_t) (kBins - 1) << kShift);
            if (st->gt_count + bin_cnt == st->keep_k) st->done = 1;
        }
    }
    if constexpr (kZeroNext) {
        __syncthreads();
        if (st->done == 0) {
            for (int i = tid; i < 2048; i += kSelMultiThreads) st->hist[i] = 0u;
        }
    }
}

__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_count_kernel(
    const float* __restrict__ scores, int score_stride, void* __restrict__ ws) {
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done >= 2) return;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int end = st->end;
    int lo, hi;
    sel_block_range(end, b, lo, hi);
    if (lo >= hi) {
        if (tid == 0) {
            st->blk_gt[b] = 0;
            st->blk_eq[b] = 0;
        }
        return;
    }

    const uint32_t prefix = st->prefix;
    const uint32_t prefix_hi = prefix | ~st->mask;
    const float* sc_row = scores + (size_t) t * score_stride;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u) && ((lo & 3) == 0);
    const int n4 = aligned4 ? ((hi - lo) >> 2) : 0;
    const int tail0 = lo + (n4 << 2);

    int gt = 0, eq = 0;
    if (n4 > 0) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row + lo);
        for (int idx4 = tid; idx4 < n4; idx4 += kSelMultiThreads) {
            const float4 v = sc4[idx4];
            const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t key = fp32_to_ordered(vals[q]);
                if (key > prefix_hi) ++gt;
                else if (key >= prefix) ++eq;
            }
        }
    }
    for (int j = tail0 + tid; j < hi; j += kSelMultiThreads) {
        const uint32_t key = fp32_to_ordered(sc_row[j]);
        if (key > prefix_hi) ++gt;
        else if (key >= prefix) ++eq;
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    __shared__ int s_gt[8];
    __shared__ int s_eq[8];
    if ((tid & 31) == 0) {
        s_gt[tid >> 5] = gt;
        s_eq[tid >> 5] = eq;
    }
    __syncthreads();
    if (tid == 0) {
        int tg = 0, te = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tg += s_gt[w];
            te += s_eq[w];
        }
        st->blk_gt[b] = tg;
        st->blk_eq[b] = te;
    }
}

__global__ void __launch_bounds__(64) dsa_sel_prefix_kernel(void* __restrict__ ws) {
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done >= 2) return;
    if (threadIdx.x == 0) {
        int gp = 0;
        for (int b = 0; b < kSelMultiBlocks; ++b) {
            st->blk_gt_off[b] = gp;
            gp += st->blk_gt[b];
        }
        int ep = gp;
        for (int b = 0; b < kSelMultiBlocks; ++b) {
            st->blk_eq_off[b] = ep;
            ep += st->blk_eq[b];
        }
    }
}

__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_emit_kernel(
    const float* __restrict__ scores, int score_stride, int32_t* __restrict__ out_idx, void* __restrict__ ws) {
    const int t = blockIdx.y;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done >= 2) return;

    int32_t* dst = out_idx + (size_t) t * kDsaTopK;
    const int keep_k = st->keep_k;
    const int my_gt = st->blk_gt[b];
    const int my_eq = st->blk_eq[b];
    const int eq_off0 = st->blk_eq_off[b];
    if (my_gt == 0 && (my_eq == 0 || eq_off0 >= keep_k)) return;

    int lo, hi;
    sel_block_range(st->end, b, lo, hi);
    if (lo >= hi) return;

    const uint32_t prefix = st->prefix;
    const uint32_t prefix_hi = prefix | ~st->mask;
    const float* sc_row = scores + (size_t) t * score_stride;

    __shared__ int s_warp_gt[8];
    __shared__ int s_warp_eq[8];
    __shared__ int s_gt_pos;
    __shared__ int s_eq_pos;
    if (tid == 0) {
        s_gt_pos = st->blk_gt_off[b];
        s_eq_pos = eq_off0;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt = (1u << lane) - 1u;
    for (int base = lo; base < hi; base += kSelMultiThreads) {
        const int j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < hi) {
            const uint32_t key = fp32_to_ordered(sc_row[j]);
            is_gt = key > prefix_hi;
            is_eq = !is_gt && (key >= prefix);
        }
        const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_warp_gt[warp] = __popc(gt_mask);
            s_warp_eq[warp] = __popc(eq_mask);
        }
        __syncthreads();
        if (tid == 0) {
            int gp = s_gt_pos;
            int ep = s_eq_pos;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int gc = s_warp_gt[w];
                const int ec = s_warp_eq[w];
                s_warp_gt[w] = gp;
                s_warp_eq[w] = ep;
                gp += gc;
                ep += ec;
            }
            s_gt_pos = gp;
            s_eq_pos = ep;
        }
        __syncthreads();
        if (is_gt) {
            const int slot = s_warp_gt[warp] + __popc(gt_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        } else if (is_eq) {
            const int slot = s_warp_eq[warp] + __popc(eq_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        }
        __syncthreads();
    }
}

// Single-block exact fallback/cross-check implementation.  It is intentionally
// the same radix algorithm, but all histogram and compaction state is shared-memory
// local to one block.  Useful for validating the multi-block decomposition.
__global__ void __launch_bounds__(kSelSingleThreads) dsa_select_single_kernel(
    const float* __restrict__ scores, int score_stride, const int32_t* __restrict__ end_lengths,
    int32_t* __restrict__ out_idx) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t* dst = out_idx + (size_t) t * kDsaTopK;
    const int end = max(0, end_lengths[t]);
    const int keep_k = min(end, kDsaTopK);

    if (end <= kDsaTopK) {
        for (int i = tid; i < kDsaTopK; i += kSelSingleThreads) dst[i] = i < end ? i : -1;
        return;
    }

    const float* sc_row = scores + (size_t) t * score_stride;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
    const int n4 = aligned4 ? (end >> 2) : 0;
    const int tail0 = n4 << 2;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_gt_count;
    __shared__ int s_done;
    __shared__ int s_gt_pos;
    __shared__ int s_eq_pos;
    __shared__ int s_warp_gt[32];
    __shared__ int s_warp_eq[32];

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_gt_count = 0;
        s_done = 0;
    }
    __syncthreads();

    auto hist_add = [&](int bin) {
        const unsigned same = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && lane == (__ffs(same) - 1)) atomicAdd(&s_hist[bin], (uint32_t) __popc(same));
    };

    for (int pass = 0; pass < 3; ++pass) {
        if (s_done) break;
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int nb = pass == 2 ? 1024 : 2048;
        const uint32_t bin_mask = (uint32_t) (nb - 1);
        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_mask = s_mask;
        for (int i = tid; i < nb; i += kSelSingleThreads) s_hist[i] = 0u;
        __syncthreads();

        if (n4 > 0) {
            const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
            for (int base = 0; base < n4; base += kSelSingleThreads) {
                const int idx4 = base + tid;
                const bool ok = idx4 < n4;
                const float4 v = ok ? sc4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int bin = -1;
                    if (ok) {
                        const uint32_t key = fp32_to_ordered(vals[q]);
                        if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> shift) & bin_mask);
                    }
                    hist_add(bin);
                }
            }
        }
        for (int base = tail0; base < end; base += kSelSingleThreads) {
            const int j = base + tid;
            int bin = -1;
            if (j < end) {
                const uint32_t key = fp32_to_ordered(sc_row[j]);
                if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> shift) & bin_mask);
            }
            hist_add(bin);
        }
        __syncthreads();

        if (tid < 32) {
            const int per = nb / 32;
            const int top = nb - 1 - lane * per;
            int s = 0;
            for (int j = 0; j < per; ++j) s += (int) s_hist[top - j];
            int incl = s;
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int need = keep_k - s_gt_count;
            const unsigned hit = __ballot_sync(0xffffffffu, incl >= need);
            const int first = hit ? (__ffs(hit) - 1) : 31;
            if (lane == first) {
                int c = incl - s;
                int b = top;
                while (b > top - per + 1 && c + (int) s_hist[b] < need) {
                    c += (int) s_hist[b];
                    --b;
                }
                const int bin_cnt = (int) s_hist[b];
                s_gt_count += c;
                s_prefix = cur_prefix | ((uint32_t) b << shift);
                s_mask = cur_mask | (bin_mask << shift);
                if (s_gt_count + bin_cnt == keep_k) s_done = 1;
            }
        }
        __syncthreads();
    }

    const uint32_t prefix = s_prefix;
    const uint32_t prefix_hi = prefix | ~s_mask;
    if (tid == 0) {
        s_gt_pos = 0;
        s_eq_pos = s_gt_count;
    }
    __syncthreads();

    const uint32_t lane_lt = (1u << lane) - 1u;
    for (int base = 0; base < end; base += kSelSingleThreads) {
        const int j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < end) {
            const uint32_t key = fp32_to_ordered(sc_row[j]);
            is_gt = key > prefix_hi;
            is_eq = !is_gt && (key >= prefix);
        }
        const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_warp_gt[warp] = __popc(gt_mask);
            s_warp_eq[warp] = __popc(eq_mask);
        }
        __syncthreads();
        if (tid < 32) {
            const int gc = s_warp_gt[lane];
            const int ec = s_warp_eq[lane];
            int gp = gc, ep = ec;
            for (int o = 1; o < 32; o <<= 1) {
                const int vg = __shfl_up_sync(0xffffffffu, gp, o);
                const int ve = __shfl_up_sync(0xffffffffu, ep, o);
                if (lane >= o) {
                    gp += vg;
                    ep += ve;
                }
            }
            const int base_g = s_gt_pos, base_e = s_eq_pos;
            s_warp_gt[lane] = base_g + gp - gc;
            s_warp_eq[lane] = base_e + ep - ec;
            if (lane == 31) {
                s_gt_pos = base_g + gp;
                s_eq_pos = base_e + ep;
            }
        }
        __syncthreads();
        if (is_gt) {
            const int slot = s_warp_gt[warp] + __popc(gt_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        } else if (is_eq) {
            const int slot = s_warp_eq[warp] + __popc(eq_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        }
        __syncthreads();
    }

    // In the selective path keep_k == 2048, so this normally writes nothing.  It is
    // retained as defensive tail clearing for any future width/top-k change.
    for (int i = tid; i < kDsaTopK - keep_k; i += kSelSingleThreads) dst[keep_k + i] = -1;
}

// ---------------------------------------------------------------------------
// Request-relative positions -> compacted physical flat rows.
// One warp per decode row, stable input-column order.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(32) dsa_remap_kernel(
    const int32_t* __restrict__ topk_positions, const int32_t* __restrict__ kv_block_table,
    int kv_bt_stride, int page_tokens, int block_stride_rows, const int32_t* __restrict__ token_to_request,
    int32_t* __restrict__ flat_indices, int32_t* __restrict__ valid_counts) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const int req = token_to_request[t];
    const int32_t* src = topk_positions + (size_t) t * kDsaTopK;
    int32_t* dst = flat_indices + (size_t) t * kDsaTopK;
    const uint32_t lane_lt = (1u << lane) - 1u;

    int out_pos = 0;
    for (int base = 0; base < kDsaTopK; base += 32) {
        const int col = base + lane;
        const int pos = src[col];
        bool valid = false;
        int flat = -1;
        if (pos >= 0) {
            const int block_col = pos / page_tokens;
            if (block_col < kv_bt_stride) {
                const int32_t phys_block = kv_block_table[(size_t) req * kv_bt_stride + block_col];
                if (phys_block >= 0) {
                    flat = phys_block * block_stride_rows + (pos - block_col * page_tokens);
                    valid = true;
                }
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, valid);
        if (valid) {
            const int slot = out_pos + __popc(mask & lane_lt);
            dst[slot] = flat;
        }
        out_pos += __popc(mask);
    }
    if (lane == 0) valid_counts[t] = out_pos;
    for (int i = out_pos + lane; i < kDsaTopK; i += 32) dst[i] = -1;
}

// Fast exact short-circuit when end <= kDsaTopK (2048): every position [0, end) is selected
// unconditionally in identity order, skipping indexer scoring + 10 radix-select kernels!
__global__ void __launch_bounds__(32) dsa_identity_remap_kernel(
    const int32_t* __restrict__ end_lengths, const int32_t* __restrict__ kv_block_table,
    int kv_bt_stride, int page_tokens, int block_stride_rows, const int32_t* __restrict__ token_to_request,
    int32_t* __restrict__ topk_positions, int32_t* __restrict__ flat_indices,
    int32_t* __restrict__ valid_counts) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const int req = token_to_request[t];
    const int end = min(max(0, end_lengths[t]), kDsaTopK);
    int32_t* topk_dst = topk_positions + (size_t) t * kDsaTopK;
    int32_t* flat_dst = flat_indices + (size_t) t * kDsaTopK;
    const uint32_t lane_lt = (1u << lane) - 1u;

    int out_pos = 0;
    for (int base = 0; base < end; base += 32) {
        const int pos = base + lane;
        bool valid = false;
        int flat = -1;
        if (pos < end) {
            topk_dst[pos] = pos;
            const int block_col = pos / page_tokens;
            if (block_col < kv_bt_stride) {
                const int32_t phys_block = kv_block_table[(size_t) req * kv_bt_stride + block_col];
                if (phys_block >= 0) {
                    flat = phys_block * block_stride_rows + (pos - block_col * page_tokens);
                    valid = true;
                }
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, valid);
        if (valid) {
            const int slot = out_pos + __popc(mask & lane_lt);
            flat_dst[slot] = flat;
        }
        out_pos += __popc(mask);
    }
    if (lane == 0) valid_counts[t] = out_pos;
}

// ---------------------------------------------------------------------------
// Direct-FP8 sparse MQA attention.
// 512 threads = 16 warps, one warp per query head.  All warps share a 64-row
// 528-byte tile.  Each lane owns four consecutive output/input dimensions in
// both 128-wide halves, so one uint32 loads four fp8 values exactly.
// ---------------------------------------------------------------------------

constexpr int kAttnThreads = 512;
constexpr int kAttnTileRows = 64;
constexpr int kWordsPerRow = kDsaKvRowBytes / 4;  // 132

__global__ void __launch_bounds__(kAttnThreads) dsa_attention_split_kernel(
    const uint16_t* __restrict__ q_bf16, const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ flat_indices, const int32_t* __restrict__ valid_counts, int kv_row_count,
    int n_splits, float* __restrict__ partial_out, float* __restrict__ partial_lse,
    float* __restrict__ partial_max) {
    const int t = blockIdx.y;
    const int split = blockIdx.x;
    const int valid = min(valid_counts[t], kDsaTopK);
    if (valid <= 0) {
        // Still write an empty partial for this split; the merge contract depends on it.
        const int tid = threadIdx.x;
        const int h = tid >> 5;
        const int lane = tid & 31;
        const size_t base = (((size_t) t * n_splits + split) * kDsaQHeads + h) * kDsaHeadDim;
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            partial_out[base + lane * 4 + rep] = 0.0f;
            partial_out[base + 128 + lane * 4 + rep] = 0.0f;
        }
        if ((tid & 31) == 0) {
            const size_t mb = ((size_t) t * n_splits + split) * kDsaQHeads + h;
            partial_lse[mb] = kNegInf;
            partial_max[mb] = kNegInf;
        }
        return;
    }

    const int split_len = (valid + n_splits - 1) / n_splits;
    const int sel_begin = split * split_len;
    const int sel_end = min(valid, sel_begin + split_len);

    const int tid = threadIdx.x;
    const int h = tid >> 5;
    const int lane = tid & 31;

    // Load this head's query fragment once.  Lanes cover dimensions lane*4..lane*4+3
    // in each 128-wide half.
    float qreg[8];
    {
        const uint16_t* qh = q_bf16 + ((size_t) t * kDsaQHeads + h) * kDsaHeadDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qreg[i] = bf16_bits_to_float(qh[lane * 4 + i]);
            qreg[4 + i] = bf16_bits_to_float(qh[kDsaIndexDim + lane * 4 + i]);
        }
    }

    __shared__ __align__(16) uint8_t kv_tile[kAttnTileRows][kDsaKvRowBytes];
    __shared__ float logits[kDsaQHeads][kAttnTileRows];
    __shared__ int row_ok[kAttnTileRows];

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m = kNegInf;    // log2-domain running max
    float denom = 0.0f;   // sum of exp2-domain probabilities

    for (int tile0 = sel_begin; tile0 < sel_end; tile0 += kAttnTileRows) {
        const int tile_count = min(kAttnTileRows, sel_end - tile0);

        if (tid < kAttnTileRows) {
            const int r = tid;
            const int sel_pos = tile0 + r;
            int rowid = -1;
            if (sel_pos < sel_end) rowid = flat_indices[(size_t) t * kDsaTopK + sel_pos];
            row_ok[r] = (rowid >= 0 && rowid < kv_row_count) ? rowid : -1;
        }

        // Copy/zero-fill the tile.  uint32 accesses satisfy the contract's 4-byte
        // row alignment; rows are 132 words long.
        for (int u = tid; u < kAttnTileRows * kWordsPerRow; u += kAttnThreads) {
            const int r = u / kWordsPerRow;
            const int c = u - r * kWordsPerRow;
            uint32_t value = 0u;
            if (r < tile_count) {
                const int sel_pos = tile0 + r;
                int rowid = -1;
                if (sel_pos < sel_end) rowid = flat_indices[(size_t) t * kDsaTopK + sel_pos];
                if (rowid >= 0 && rowid < kv_row_count) {
                    value = *reinterpret_cast<const uint32_t*>(kv_cache + (size_t) rowid * kDsaKvRowBytes + c * 4);
                }
            }
            *reinterpret_cast<uint32_t*>(kv_tile[r] + c * 4) = value;
        }
        __syncthreads();

        // One warp computes all 64 logits for its head.
        for (int n = 0; n < tile_count; ++n) {
            float z2 = kNegInf;
            if (row_ok[n] >= 0) {
                const uint8_t* row = kv_tile[n];
                const uint32_t k0w = *reinterpret_cast<const uint32_t*>(row + lane * 4);
                const uint32_t k1w = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
                float k0[4], k1[4];
                fp8x4_to_float(k0w, k0);
                fp8x4_to_float(k1w, k1);

                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    d0 = fmaf(qreg[i], k0[i], d0);
                    d1 = fmaf(qreg[4 + i], k1[i], d1);
                }
                d0 = warp_sum(d0);
                d1 = warp_sum(d1);
                const float sk0 = *reinterpret_cast<const float*>(row + 512);
                const float sk1 = *reinterpret_cast<const float*>(row + 516);
                z2 = (d0 * sk0 + d1 * sk1) * kAttnScaleLog2;
            }
            if (lane == 0) logits[h][n] = z2;
        }
        __syncthreads();

        // Online softmax tile reduction in base-2 domain.
        float tilemax = kNegInf;
        for (int n = lane; n < tile_count; n += 32) tilemax = fmaxf(tilemax, logits[h][n]);
        tilemax = warp_max(tilemax);
        const float m_new = fmaxf(m, tilemax);
        const float safe_m = (m_new == kNegInf) ? 0.0f : m_new;
        const float rescale = exp2f(m - safe_m);

        float psum = 0.0f;
        for (int n = lane; n < tile_count; n += 32) {
            const float z2 = logits[h][n];
            const float p = (z2 == kNegInf) ? 0.0f : exp2f(z2 - safe_m);
            logits[h][n] = p;
            psum += p;
        }
        psum = warp_sum(psum);
        __syncwarp();

        denom = denom * rescale + psum;
        m = m_new;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= rescale;

        // Probability-times-V.  p*scale is BF16-rounded before multiplication by
        // the FP8 V code, matching the Triton/reference numerics.
        for (int n = 0; n < tile_count; ++n) {
            const float p = logits[h][n];
            if (p == 0.0f) continue;
            const uint8_t* row = kv_tile[n];
            const float sv0 = *reinterpret_cast<const float*>(row + 520);
            const float sv1 = *reinterpret_cast<const float*>(row + 524);
            const float pv0 = bf16_round(p * sv0);
            const float pv1 = bf16_round(p * sv1);
            const uint32_t v0w = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
            const uint32_t v1w = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
            float v0[4], v1[4];
            fp8x4_to_float(v0w, v0);
            fp8x4_to_float(v1w, v1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] = fmaf(pv0, v0[i], acc[i]);
                acc[4 + i] = fmaf(pv1, v1[i], acc[4 + i]);
            }
        }
        __syncthreads();
    }

    // Write normalized fp32 partial plus natural-log side values.
    const size_t out_base = (((size_t) t * n_splits + split) * kDsaQHeads + h) * kDsaHeadDim;
    if (denom > 0.0f) {
        const float inv = 1.0f / denom;
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            partial_out[out_base + lane * 4 + rep] = acc[rep] * inv;
            partial_out[out_base + 128 + lane * 4 + rep] = acc[4 + rep] * inv;
        }
    } else {
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            partial_out[out_base + lane * 4 + rep] = 0.0f;
            partial_out[out_base + 128 + lane * 4 + rep] = 0.0f;
        }
    }
    if (lane == 0) {
        const size_t mb = ((size_t) t * n_splits + split) * kDsaQHeads + h;
        if (denom > 0.0f) {
            partial_lse[mb] = (m + log2f(denom)) * kLn2;
            partial_max[mb] = m * kLn2;
        } else {
            partial_lse[mb] = kNegInf;
            partial_max[mb] = kNegInf;
        }
    }
}

constexpr int kDsaKvRowBytesQ4 = 320;
constexpr int kWordsPerRowQ4 = kDsaKvRowBytesQ4 / 4;  // 80

__global__ void __launch_bounds__(kAttnThreads) dsa_attention_split_q4_kernel(
    const uint16_t* __restrict__ q_bf16, const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ flat_indices, const int32_t* __restrict__ valid_counts, int kv_row_count,
    int n_splits, float* __restrict__ partial_out, float* __restrict__ partial_lse,
    float* __restrict__ partial_max) {
    const int t = blockIdx.y;
    const int split = blockIdx.x;
    const int valid = min(valid_counts[t], kDsaTopK);
    if (valid <= 0) {
        const int tid = threadIdx.x;
        const int h = tid >> 5;
        const int lane = tid & 31;
        const size_t base = (((size_t) t * n_splits + split) * kDsaQHeads + h) * kDsaHeadDim;
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            partial_out[base + lane * 4 + rep] = 0.0f;
            partial_out[base + 128 + lane * 4 + rep] = 0.0f;
        }
        if ((tid & 31) == 0) {
            const size_t mb = ((size_t) t * n_splits + split) * kDsaQHeads + h;
            partial_lse[mb] = kNegInf;
            partial_max[mb] = kNegInf;
        }
        return;
    }

    const int split_len = (valid + n_splits - 1) / n_splits;
    const int sel_begin = split * split_len;
    const int sel_end = min(valid, sel_begin + split_len);

    const int tid = threadIdx.x;
    const int h = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;  // 0..7, 16-element scale group

    float qreg[8];
    {
        const uint16_t* qh = q_bf16 + ((size_t) t * kDsaQHeads + h) * kDsaHeadDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qreg[i] = bf16_bits_to_float(qh[lane * 4 + i]);
            qreg[4 + i] = bf16_bits_to_float(qh[kDsaIndexDim + lane * 4 + i]);
        }
    }

    __shared__ __align__(16) uint8_t kv_tile[kAttnTileRows][kDsaKvRowBytesQ4];
    __shared__ float logits[kDsaQHeads][kAttnTileRows];
    __shared__ int row_ok[kAttnTileRows];

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m = kNegInf;
    float denom = 0.0f;

    for (int tile0 = sel_begin; tile0 < sel_end; tile0 += kAttnTileRows) {
        const int tile_count = min(kAttnTileRows, sel_end - tile0);

        if (tid < kAttnTileRows) {
            const int r = tid;
            const int sel_pos = tile0 + r;
            int rowid = -1;
            if (sel_pos < sel_end) rowid = flat_indices[(size_t) t * kDsaTopK + sel_pos];
            row_ok[r] = (rowid >= 0 && rowid < kv_row_count) ? rowid : -1;
        }

        for (int u = tid; u < kAttnTileRows * kWordsPerRowQ4; u += kAttnThreads) {
            const int r = u / kWordsPerRowQ4;
            const int c = u - r * kWordsPerRowQ4;
            uint32_t value = 0u;
            if (r < tile_count) {
                const int sel_pos = tile0 + r;
                int rowid = -1;
                if (sel_pos < sel_end) rowid = flat_indices[(size_t) t * kDsaTopK + sel_pos];
                if (rowid >= 0 && rowid < kv_row_count) {
                    value = *reinterpret_cast<const uint32_t*>(kv_cache + (size_t) rowid * kDsaKvRowBytesQ4 + c * 4);
                }
            }
            *reinterpret_cast<uint32_t*>(kv_tile[r] + c * 4) = value;
        }
        __syncthreads();

        for (int n = 0; n < tile_count; ++n) {
            float z2 = kNegInf;
            if (row_ok[n] >= 0) {
                const uint8_t* row = kv_tile[n];
                const __half* sc = reinterpret_cast<const __half*>(row + 256);
                const float sk0 = __half2float(sc[grp]);
                const float sk1 = __half2float(sc[8 + grp]);
                const uint16_t k0p = *reinterpret_cast<const uint16_t*>(row + lane * 2);
                const uint16_t k1p = *reinterpret_cast<const uint16_t*>(row + 64 + lane * 2);

                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float kv0 = (float) ((int) ((k0p >> (4 * i)) & 0xFu) - 8);
                    const float kv1 = (float) ((int) ((k1p >> (4 * i)) & 0xFu) - 8);
                    d0 = fmaf(qreg[i], kv0, d0);
                    d1 = fmaf(qreg[4 + i], kv1, d1);
                }
                const float dot = warp_sum(d0 * sk0 + d1 * sk1);
                z2 = dot * kAttnScaleLog2;
            }
            if (lane == 0) logits[h][n] = z2;
        }
        __syncthreads();

        float tilemax = kNegInf;
        for (int n = lane; n < tile_count; n += 32) tilemax = fmaxf(tilemax, logits[h][n]);
        tilemax = warp_max(tilemax);
        const float m_new = fmaxf(m, tilemax);
        const float safe_m = (m_new == kNegInf) ? 0.0f : m_new;
        const float rescale = exp2f(m - safe_m);

        float psum = 0.0f;
        for (int n = lane; n < tile_count; n += 32) {
            const float z2 = logits[h][n];
            const float p = (z2 == kNegInf) ? 0.0f : exp2f(z2 - safe_m);
            logits[h][n] = p;
            psum += p;
        }
        psum = warp_sum(psum);
        __syncwarp();

        denom = denom * rescale + psum;
        m = m_new;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= rescale;

        for (int n = 0; n < tile_count; ++n) {
            const float p = logits[h][n];
            if (p == 0.0f) continue;
            const uint8_t* row = kv_tile[n];
            const __half* sc = reinterpret_cast<const __half*>(row + 256);
            const float pv0 = p * __half2float(sc[16 + grp]);
            const float pv1 = p * __half2float(sc[24 + grp]);
            const uint16_t v0p = *reinterpret_cast<const uint16_t*>(row + 128 + lane * 2);
            const uint16_t v1p = *reinterpret_cast<const uint16_t*>(row + 192 + lane * 2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] = fmaf(pv0, (float) ((int) ((v0p >> (4 * i)) & 0xFu) - 8), acc[i]);
                acc[4 + i] = fmaf(pv1, (float) ((int) ((v1p >> (4 * i)) & 0xFu) - 8), acc[4 + i]);
            }
        }
        __syncthreads();
    }

    const size_t out_base = (((size_t) t * n_splits + split) * kDsaQHeads + h) * kDsaHeadDim;
    if (denom > 0.0f) {
        const float inv = 1.0f / denom;
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            partial_out[out_base + lane * 4 + rep] = acc[rep] * inv;
            partial_out[out_base + 128 + lane * 4 + rep] = acc[4 + rep] * inv;
        }
    } else {
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            partial_out[out_base + lane * 4 + rep] = 0.0f;
            partial_out[out_base + 128 + lane * 4 + rep] = 0.0f;
        }
    }
    if (lane == 0) {
        const size_t mb = ((size_t) t * n_splits + split) * kDsaQHeads + h;
        if (denom > 0.0f) {
            partial_lse[mb] = (m + log2f(denom)) * kLn2;
            partial_max[mb] = m * kLn2;
        } else {
            partial_lse[mb] = kNegInf;
            partial_max[mb] = kNegInf;
        }
    }
}

// Merge normalized split partials in natural-log domain.  One block per
// (row,head), 256 threads for the 256 output dimensions.
__global__ void __launch_bounds__(256) dsa_attention_merge_kernel(
    const float* __restrict__ partial_out, const float* __restrict__ partial_lse,
    const float* __restrict__ partial_max, int n_splits, uint16_t* __restrict__ out_bf16,
    float* __restrict__ final_lse, float* __restrict__ final_max) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;

    float M = kNegInf;
    float denom = 0.0f;
    float acc = 0.0f;
    float maxlog = kNegInf;

    for (int s = 0; s < n_splits; ++s) {
        const size_t mb = ((size_t) t * n_splits + s) * kDsaQHeads + h;
        const float lse = partial_lse[mb];
        const float mx = partial_max[mb];
        const float part = partial_out[mb * kDsaHeadDim + d];
        const float newM = fmaxf(M, lse);
        const float safeM = (newM == kNegInf) ? 0.0f : newM;
        const float old_scale = expf(M - safeM);
        const float w = expf(lse - safeM);
        acc = acc * old_scale + w * part;
        denom = denom * old_scale + w;
        M = newM;
        maxlog = fmaxf(maxlog, mx);
    }

    const size_t out_idx = ((size_t) t * kDsaQHeads + h) * kDsaHeadDim + d;
    if (denom > 0.0f) {
        out_bf16[out_idx] = float_to_bf16_bits(acc / denom);
    } else {
        out_bf16[out_idx] = float_to_bf16_bits(0.0f);
    }
    if (d == 0) {
        const size_t mb = (size_t) t * kDsaQHeads + h;
        final_lse[mb] = denom > 0.0f ? M + logf(denom) : kPosInf;
        final_max[mb] = denom > 0.0f ? maxlog : kNegInf;
    }
}

// ---------------------------------------------------------------------------
// Host-side workspace/launch plumbing
// ---------------------------------------------------------------------------

inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

struct WorkspaceLayout {
    float* scores = nullptr;
    void* sel = nullptr;
    float* part_out = nullptr;
    float* part_lse = nullptr;
    float* part_max = nullptr;
    size_t total = 0;
};

inline WorkspaceLayout layout_workspace(void* base_ptr, int n_rows, int score_stride, int splits) {
    WorkspaceLayout lw;
    size_t off = 0;
    uint8_t* base = static_cast<uint8_t*>(base_ptr);

    lw.scores = reinterpret_cast<float*>(base + off);
    off = align256(off + (size_t) n_rows * score_stride * sizeof(float));

    lw.sel = base + off;
    off = align256(off + (size_t) n_rows * kDsaSelStateStride);

    lw.part_out = reinterpret_cast<float*>(base + off);
    off = align256(off + (size_t) n_rows * splits * kDsaQHeads * kDsaHeadDim * sizeof(float));

    lw.part_lse = reinterpret_cast<float*>(base + off);
    off = align256(off + (size_t) n_rows * splits * kDsaQHeads * sizeof(float));

    lw.part_max = reinterpret_cast<float*>(base + off);
    off = align256(off + (size_t) n_rows * splits * kDsaQHeads * sizeof(float));
    lw.total = off;
    return lw;
}

inline cudaError_t launch_error() { return cudaGetLastError(); }

}  // namespace

size_t dsa_decode_workspace_bytes(int n_rows, int score_stride, int attention_splits) {
    if (n_rows <= 0 || score_stride <= 0 || attention_splits <= 0) return 0;
    size_t off = 0;
    off = align256(off + (size_t) n_rows * score_stride * sizeof(float));
    off = align256(off + (size_t) n_rows * kDsaSelStateStride);
    off = align256(off + (size_t) n_rows * attention_splits * kDsaQHeads * kDsaHeadDim * sizeof(float));
    off = align256(off + (size_t) n_rows * attention_splits * kDsaQHeads * sizeof(float));
    off = align256(off + (size_t) n_rows * attention_splits * kDsaQHeads * sizeof(float));
    return off;
}

cudaError_t dsa_decode(const DsaDecodeParams& p, cudaStream_t stream) {
    if (p.n_rows <= 0) return cudaSuccess;
    if (!p.q8 || !p.wfold || !p.indexer_cache || !p.indexer_block_table || !p.q_bf16 || !p.kv_cache ||
        !p.kv_block_table || !p.end_lengths || !p.token_to_request || !p.topk_positions || !p.flat_indices ||
        !p.valid_counts || !p.attn_out_bf16 || !p.lse || !p.max_logits || !p.workspace) {
        return cudaErrorInvalidValue;
    }
    if (p.idx_block_table_stride <= 0 || p.kv_block_table_stride <= 0 || p.kv_page_tokens <= 0 ||
        p.kv_block_stride_rows <= 0 || p.kv_row_count <= 0 || p.max_seq_len <= 0 || p.score_stride < p.max_seq_len ||
        (p.score_stride & 3) != 0 || p.attention_splits < 1 || p.attention_splits > 16) {
        return cudaErrorInvalidValue;
    }
    const int need_idx_pages = (p.max_seq_len + 63) / 64;
    const int need_kv_pages = (p.max_seq_len + p.kv_page_tokens - 1) / p.kv_page_tokens;
    if (p.idx_block_table_stride < need_idx_pages || p.kv_block_table_stride < need_kv_pages ||
        p.kv_block_stride_rows < p.kv_page_tokens) {
        return cudaErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(p.workspace) & 15u) != 0) return cudaErrorInvalidValue;

    const int splits = p.attention_splits;
    const size_t need = layout_workspace(p.workspace, p.n_rows, p.score_stride, splits).total;
    if (p.workspace_bytes < need) return cudaErrorInvalidValue;
    const WorkspaceLayout lw = layout_workspace(p.workspace, p.n_rows, p.score_stride, splits);
    cudaError_t err = cudaSuccess;

    if (p.max_seq_len <= kDsaTopK && p.debug_scores == nullptr) {
        // Exact short-circuit: all positions [0, end) fit inside top-2048 without scoring/radix-select.
        dsa_identity_remap_kernel<<<dim3((unsigned) p.n_rows), 32, 0, stream>>>(
            p.end_lengths, p.kv_block_table, p.kv_block_table_stride, p.kv_page_tokens, p.kv_block_stride_rows,
            p.token_to_request, p.topk_positions, p.flat_indices, p.valid_counts);
        err = launch_error();
        if (err != cudaSuccess) return err;
    } else {
        // 1. Dense causal indexer logits.
        int score_blocks = std::min(192, std::max(1, (p.max_seq_len + kScorerWarps - 1) / kScorerWarps));
        dsa_indexer_score_kernel<<<dim3((unsigned) score_blocks, (unsigned) p.n_rows), kScorerThreads, 0, stream>>>(
            p.q8, p.wfold, p.indexer_cache, p.indexer_block_table, p.idx_block_table_stride, p.end_lengths,
            p.token_to_request, lw.scores, p.score_stride);
        err = launch_error();
        if (err != cudaSuccess) return err;
        if (p.debug_scores != nullptr) {
            err = cudaMemcpyAsync(p.debug_scores, lw.scores, (size_t) p.n_rows * p.score_stride * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) return err;
        }

        // 2. Exact radix selection over positions [0,end).
        if (p.use_multi_select) {
            dsa_sel_init_kernel<<<dim3(1, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(
                p.end_lengths, p.topk_positions, lw.sel);
            err = launch_error();
            if (err != cudaSuccess) return err;
            dsa_sel_hist_pass_kernel<21, 2048><<<dim3(kSelMultiBlocks, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(
                lw.scores, p.score_stride, lw.sel);
            dsa_sel_pick_bin_kernel<21, 2048, true><<<dim3(1, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(lw.sel);
            dsa_sel_hist_pass_kernel<10, 2048><<<dim3(kSelMultiBlocks, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(
                lw.scores, p.score_stride, lw.sel);
            dsa_sel_pick_bin_kernel<10, 2048, true><<<dim3(1, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(lw.sel);
            dsa_sel_hist_pass_kernel<0, 1024><<<dim3(kSelMultiBlocks, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(
                lw.scores, p.score_stride, lw.sel);
            dsa_sel_pick_bin_kernel<0, 1024, false><<<dim3(1, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(lw.sel);
            dsa_sel_count_kernel<<<dim3(kSelMultiBlocks, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(
                lw.scores, p.score_stride, lw.sel);
            dsa_sel_prefix_kernel<<<dim3(1, (unsigned) p.n_rows), 64, 0, stream>>>(lw.sel);
            dsa_sel_emit_kernel<<<dim3(kSelMultiBlocks, (unsigned) p.n_rows), kSelMultiThreads, 0, stream>>>(
                lw.scores, p.score_stride, p.topk_positions, lw.sel);
        } else {
            dsa_select_single_kernel<<<dim3((unsigned) p.n_rows), kSelSingleThreads, 0, stream>>>(
                lw.scores, p.score_stride, p.end_lengths, p.topk_positions);
        }
        err = launch_error();
        if (err != cudaSuccess) return err;

        // 3. Position-to-flat-row remap with stable prefix compaction.
        dsa_remap_kernel<<<dim3((unsigned) p.n_rows), 32, 0, stream>>>(
            p.topk_positions, p.kv_block_table, p.kv_block_table_stride, p.kv_page_tokens, p.kv_block_stride_rows,
            p.token_to_request, p.flat_indices, p.valid_counts);
        err = launch_error();
        if (err != cudaSuccess) return err;
    }

    // 4/5. Split sparse attention and natural-log merge.
    if (p.kv_q4) {
        dsa_attention_split_q4_kernel<<<dim3((unsigned) splits, (unsigned) p.n_rows), kAttnThreads, 0, stream>>>(
            p.q_bf16, p.kv_cache, p.flat_indices, p.valid_counts, p.kv_row_count, splits, lw.part_out, lw.part_lse,
            lw.part_max);
    } else {
        dsa_attention_split_kernel<<<dim3((unsigned) splits, (unsigned) p.n_rows), kAttnThreads, 0, stream>>>(
            p.q_bf16, p.kv_cache, p.flat_indices, p.valid_counts, p.kv_row_count, splits, lw.part_out, lw.part_lse,
            lw.part_max);
    }
    err = launch_error();
    if (err != cudaSuccess) return err;

    dsa_attention_merge_kernel<<<dim3((unsigned) p.n_rows, kDsaQHeads), kDsaHeadDim, 0, stream>>>(
        lw.part_out, lw.part_lse, lw.part_max, splits, p.attn_out_bf16, p.lse, p.max_logits);
    return launch_error();
}
