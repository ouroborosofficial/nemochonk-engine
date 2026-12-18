// include/basalt/models/nemochonk/wide_residual.hpp - the wide-residual read/write coefficients of the three-stream
// residual, as host reference math.  This is the exact contract of SPEC-GRAPH section 4 that the Tier-2 kernels
// (lane K4) implement on the GPU; the host copy exists so the graph skeleton and every parity oracle share one
// spelling of it.
//
// The math (per token row, per stream s of S = 3 streams of width H = 3072, laid out stream-major in a [T, 9216]
// bf16 tensor, stream s occupying columns [s*3072, (s+1)*3072)):
//
//   READ:   alpha[s] = bf16(sigmoid(read_logit[s]))               (unnormalized: they do not sum to 1; the reference
//                                                                  kernel casts the fp32 sigmoid to the BF16 stream
//                                                                  dtype before the multiply - wide_residual.py)
//           mix      = sum_s alpha[s] * streams[s]                (fp32 accumulation of exact products)
//           mixb     = bf16(mix)                                  (rounded once: the reference RMSNorm reads
//                                                                  `mix.to(weight.dtype)` before the variance)
//           out      = RMSNorm(mixb)                              (fp32, then cast to bf16)
//
//   WRITE:  w[s]     = 2 * sigmoid(write_logit[s])                (range (0, 2))
//           r[s]     = 1 - max_forget * sigmoid(-retention_logit[s])   (range (0.9, 1.0) with max_forget = 0.1)
//           streams'[s] = streams[s] * r[s] + update * w[s]       (fp32 fused multiply-add, rounded to bf16 HERE,
//                                                                  per write; the SAME update vector goes to all
//                                                                  three streams, scaled per stream)
//
// Read-after-write ordering: a fused write+read reads the POST-WRITE values, so chaining reproduces exact
// sequential semantics in graph order (72 sublayer writes over the 40 blocks).  Two pending updates (the MoE
// shared+routed pair) are summed first, then written once.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::models::nemochonk {

constexpr int kStreams = 3;            // residual.stream_count; the graph is written for exactly three
constexpr float kMaxForget = 0.1f;     // residual.max_forget: a write erases at most 10% of a stream

struct ReadCoefs {
    float alpha[kStreams] = {0, 0, 0};
};

struct WriteCoefs {
    float w[kStreams] = {0, 0, 0};     // 2 * sigmoid(write_logit[s])
    float r[kStreams] = {0, 0, 0};     // 1 - max_forget * sigmoid(-retention_logit[s])
};

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/// Round-to-nearest-even fp32 -> bf16 -> fp32 round trip on the host, the exact value a BF16 stream-dtype
/// cast produces in the reference kernel.
inline float bf16_round_host(float x) {
    uint32_t bits = 0;
    static_assert(sizeof bits == sizeof x);
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return x;   // NaN passes through
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &bits, 4);
    return x;
}

/// The read coefficients of one connection's read_logit[3] (fp32; the checkpoint stores bf16, widened at load).
/// The reference fused kernel casts the fp32 sigmoid factor to the stream dtype before the multiply
/// (`factor.to(x.dtype)` with x BF16, wide_residual.py), so the coefficient the read multiplies by is the
/// BF16-rounded sigmoid, widened back to fp32 exactly.  The kernels consume that value.
inline ReadCoefs read_coefs(const float read_logit[kStreams]) {
    ReadCoefs c;
    for (int s = 0; s < kStreams; ++s) c.alpha[s] = bf16_round_host(sigmoidf(read_logit[s]));
    return c;
}

/// The write coefficients of one connection's write_logit[3] and retention_logit[3], max_forget hardcoded into
/// the formula as the graph contract fixes it.  The reference kernel keeps both coefficients in fp32 (no stream
/// dtype cast, unlike the read) and forms the retention as one fused multiply-add
/// (`tl.fma(sigmoid(-retention), -max_forget, 1.0)`, wide_residual.py), so the product is not rounded separately.
inline WriteCoefs write_coefs(const float write_logit[kStreams], const float retention_logit[kStreams],
                              float max_forget = kMaxForget) {
    WriteCoefs c;
    for (int s = 0; s < kStreams; ++s) {
        c.w[s] = 2.0f * sigmoidf(write_logit[s]);
        c.r[s] = std::fma(sigmoidf(-retention_logit[s]), -max_forget, 1.0f);
    }
    return c;
}

/// RMSNorm in fp32, no mean subtraction, no bias: out = x * rsqrt(mean(x^2) + eps) * weight.  Every sublayer input
/// is produced this way from its connection's read mix; the two indexer LayerNorms (biased, mean-centering,
/// eps 1e-6) are the only other norms of the model.
inline void rms_norm_host(const float* x, const float* weight, float* out, int n, float eps) {
    double sq = 0;
    for (int i = 0; i < n; ++i) sq += (double) x[i] * x[i];
    const float inv = (float) (1.0 / std::sqrt(sq / n + (double) eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * weight[i];
}

}  // namespace basalt::models::nemochonk
