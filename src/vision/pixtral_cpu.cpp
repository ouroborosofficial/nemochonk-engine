// src/vision/pixtral_cpu.cpp - the CPU reference of the Pixtral patch-merge tower.
#include "basalt/vision/pixtral.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "cpu_pool.hpp"
#include "gemm_cpu.hpp"

namespace basalt::vision {

namespace {

inline float f32_of_bf16(uint16_t v) {
    const uint32_t bits = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

template <class Fn>
void parallel_for(int threads, int n, Fn&& fn) {
    vision_parallel_for(n, threads, std::forward<Fn>(fn));
}

float gelu_tanh(float x) {
    const float inner = 0.79788456080286535588f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

void rms_norm_bf16w(const float* x, const uint16_t* w, float* y, int rows, int cols, float eps, int threads) {
    parallel_for(threads, rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* xr = x + (size_t) r * cols;
            float* yr = y + (size_t) r * cols;
            double sq = 0;
            for (int i = 0; i < cols; ++i) sq += (double) xr[i] * xr[i];
            const float inv = 1.0f / sqrtf((float) (sq / cols) + eps);
            for (int i = 0; i < cols; ++i) yr[i] = xr[i] * inv * f32_of_bf16(w[i]);
        }
    });
}

void rope_2d(float* q, float* k, int n, int gx, int heads, int dim, float theta, int threads) {
    const int pairs = dim / 2;
    std::vector<float> freq((size_t) pairs);
    for (int i = 0; i < pairs; ++i) freq[(size_t) i] = powf(theta, -2.0f * (float) i / (float) dim);
    parallel_for(threads, n, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const int py = t / gx, px = t % gx;
            for (int part = 0; part < 2; ++part) {
                float* row = (part == 0 ? q : k) + (size_t) t * heads * dim;
                for (int hd = 0; hd < heads; ++hd) {
                    float* v = row + hd * dim;
                    for (int j = 0; j < pairs; ++j) {
                        const float angle = j < pairs / 2 ? (float) py * freq[(size_t) 2 * j]
                                                          : (float) px * freq[(size_t) (2 * (j - pairs / 2) + 1)];
                        const float c = cosf(angle), s = sinf(angle);
                        const float a = v[2 * j], b = v[2 * j + 1];
                        v[2 * j] = a * c - b * s;
                        v[2 * j + 1] = a * s + b * c;
                    }
                }
            }
        }
    });
}

// Full bidirectional attention of n rows, q/k/v [n][heads * dim].  kh becomes [heads][n][dim], vt
// [heads][dim][n]; the score pass blocks 64 queries at a time.
void attend_pixtral(const float* q, const float* k, const float* v, int n, int heads, int dim,
                    std::vector<float>& kh, std::vector<float>& vt, float* out, int threads) {
    const int QB = 64, nqb = (n + QB - 1) / QB, width = heads * dim;
    parallel_for(threads, heads, [&](int h0, int h1) {
        for (int hd = h0; hd < h1; ++hd)
            for (int t = 0; t < n; ++t) {
                std::memcpy(&kh[((size_t) hd * n + t) * dim], k + (size_t) t * width + hd * dim,
                            (size_t) dim * sizeof(float));
                for (int i = 0; i < dim; ++i)
                    vt[((size_t) hd * dim + i) * n + t] = v[(size_t) t * width + hd * dim + i];
            }
    });
    const float scale = 1.0f / sqrtf((float) dim);
    parallel_for(threads, heads * nqb, [&](int a0, int a1) {
        const size_t qd_need = (size_t) QB * dim;
        const size_t sc_need = (size_t) QB * n;
        thread_local std::vector<float> qc, sc, oc;
        if (qc.size() < qd_need) qc.resize(qd_need);
        if (sc.size() < sc_need) sc.resize(sc_need);
        if (oc.size() < qd_need) oc.resize(qd_need);
        for (int a = a0; a < a1; ++a) {
            const int hd = a / nqb, q0 = (a % nqb) * QB, rows = std::min(QB, n - q0);
            for (int r = 0; r < rows; ++r)
                std::memcpy(&qc[(size_t) r * dim], q + (size_t) (q0 + r) * width + hd * dim,
                            (size_t) dim * sizeof(float));
            gemm_f32w(qc.data(), &kh[(size_t) hd * n * dim], sc.data(), rows, n, dim, 1);
            for (int r = 0; r < rows; ++r) {
                float* s = &sc[(size_t) r * n];
                float mx = -INFINITY;
                for (int u = 0; u < n; ++u) {
                    s[u] *= scale;
                    mx = std::max(mx, s[u]);
                }
                float sum = 0;
                for (int u = 0; u < n; ++u) {
                    s[u] = expf(s[u] - mx);
                    sum += s[u];
                }
                const float inv = 1.0f / sum;
                for (int u = 0; u < n; ++u) s[u] *= inv;
            }
            gemm_f32w(sc.data(), &vt[(size_t) hd * dim * n], oc.data(), rows, dim, n, 1);
            for (int r = 0; r < rows; ++r)
                std::memcpy(out + (size_t) (q0 + r) * width + hd * dim, &oc[(size_t) r * dim],
                            (size_t) dim * sizeof(float));
        }
    });
}

void add_rows(float* x, const float* y, size_t count, int threads) {
    parallel_for(threads, (int) std::min<size_t>(count, (size_t) INT32_MAX), [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) x[(size_t) i] += y[(size_t) i];
    });
}

bool tensor(const Mmproj& mp, const std::string& name, int64_t elems, const uint16_t*& out, std::string& err) {
    const TensorRef* t = mp.need(name, 30, elems, err);
    if (!t) return false;
    out = (const uint16_t*) t->data;
    return true;
}

}  // namespace

bool PixtralCpuEncoder::init(const Mmproj& mp, int threads, bool round_bf16, std::string& err) {
    mp_ = nullptr;
    layers_.clear();
    patch_w_ = ln_pre_ = pre_mm_ = merge_w_ = adapter_in_ = adapter_out_ = nullptr;
    const Hparams& h = mp.hp();
    if (mp.projector() != kPixtralProjector || h.embd != 2048 || h.ffn != 6144 || h.layers != 30 || h.heads != 16 ||
        h.patch != 14 || h.merge != 2 || h.proj <= 0 || h.embd / h.heads != 128) {
        err = "unexpected Pixtral projector hyper-parameters";
        return false;
    }
    threads_ = threads > 0 ? threads : (int) std::max(1u, std::thread::hardware_concurrency());
    round_ = round_bf16;
    const int64_t E = h.embd, F = h.ffn, P = h.proj;
    const int64_t pv = 3ll * h.patch * h.patch;
    if (!tensor(mp, "vision_encoder.patch_conv.weight", E * pv, patch_w_, err) ||
        !tensor(mp, "vision_encoder.ln_pre.weight", E, ln_pre_, err) ||
        !tensor(mp, "pre_mm_projector_norm.weight", E, pre_mm_, err) ||
        !tensor(mp, "patch_merger.merging_layer.weight", E * 4 * E, merge_w_, err) ||
        !tensor(mp, "vision_language_adapter.w_in.weight", P * E, adapter_in_, err) ||
        !tensor(mp, "vision_language_adapter.w_out.weight", P * P, adapter_out_, err))
        return false;
    layers_.resize((size_t) h.layers);
    for (int l = 0; l < h.layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        Layer& y = layers_[(size_t) l];
        if (!tensor(mp, p + "attention_norm.weight", E, y.an, err) ||
            !tensor(mp, p + "ffn_norm.weight", E, y.fn, err) ||
            !tensor(mp, p + "attention.wq.weight", E * E, y.wq, err) ||
            !tensor(mp, p + "attention.wk.weight", E * E, y.wk, err) ||
            !tensor(mp, p + "attention.wv.weight", E * E, y.wv, err) ||
            !tensor(mp, p + "attention.wo.weight", E * E, y.wo, err) ||
            !tensor(mp, p + "feed_forward.w1.weight", F * E, y.w1, err) ||
            !tensor(mp, p + "feed_forward.w2.weight", E * F, y.w2, err) ||
            !tensor(mp, p + "feed_forward.w3.weight", F * E, y.w3, err))
            return false;
    }
    mp_ = &mp;
    return true;
}

bool PixtralCpuEncoder::encode(const std::vector<float>& patches, const PixtralPlan& plan, std::vector<float>& out,
                               const PixtralTapFn& tap) {
    if (mp_ == nullptr) return false;
    const Hparams& hp = mp_->hp();
    const int E = hp.embd, F = hp.ffn, H = hp.heads, D = E / H, P = hp.proj;
    const int gx = plan.gx, gy = plan.gy;
    if (gx <= 0 || gy <= 0 || (gx & 1) || (gy & 1) || gx * hp.patch != plan.canvas.w || gy * hp.patch != plan.canvas.h)
        return false;
    const int n = gx * gy;
    const int PV = 3 * hp.patch * hp.patch;
    if ((int64_t) patches.size() != (int64_t) n * PV) return false;
    const int T = threads_;

    std::vector<float> x((size_t) n * E), h((size_t) n * E), q((size_t) n * E), k((size_t) n * E),
        v((size_t) n * E), att((size_t) n * E), tmp((size_t) n * E);
    std::vector<float> gate((size_t) n * F), up((size_t) n * F), attk((size_t) H * n * D), attv((size_t) H * D * n);

    gemm_bf16w(patches.data(), patch_w_, x.data(), n, E, PV, T, round_);
    rms_norm_bf16w(x.data(), ln_pre_, x.data(), n, E, hp.eps, T);
    if (tap) tap("embed", x.data(), x.size());

    const float theta = hp.rope_theta > 0.f ? hp.rope_theta : 10000.0f;
    for (int l = 0; l < hp.layers; ++l) {
        const Layer& y = layers_[(size_t) l];
        rms_norm_bf16w(x.data(), y.an, h.data(), n, E, hp.eps, T);
        gemm_bf16w(h.data(), y.wq, q.data(), n, E, E, T, round_);
        gemm_bf16w(h.data(), y.wk, k.data(), n, E, E, T, round_);
        gemm_bf16w(h.data(), y.wv, v.data(), n, E, E, T, round_);
        rope_2d(q.data(), k.data(), n, gx, H, D, theta, T);
        attend_pixtral(q.data(), k.data(), v.data(), n, H, D, attk, attv, att.data(), T);
        gemm_bf16w(att.data(), y.wo, tmp.data(), n, E, E, T, round_);
        add_rows(x.data(), tmp.data(), x.size(), T);
        if (tap) tap("ffn_inp." + std::to_string(l), x.data(), x.size());

        rms_norm_bf16w(x.data(), y.fn, h.data(), n, E, hp.eps, T);
        gemm_bf16w(h.data(), y.w1, gate.data(), n, F, E, T, round_);
        gemm_bf16w(h.data(), y.w3, up.data(), n, F, E, T, round_);
        parallel_for(T, n * F, [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                const float g = gate[(size_t) i];
                gate[(size_t) i] = (g / (1.0f + expf(-g))) * up[(size_t) i];
            }
        });
        gemm_bf16w(gate.data(), y.w2, tmp.data(), n, E, F, T, round_);
        add_rows(x.data(), tmp.data(), x.size(), T);
        if (tap) tap("layer_out." + std::to_string(l), x.data(), x.size());
    }

    rms_norm_bf16w(x.data(), pre_mm_, h.data(), n, E, hp.eps, T);
    if (tap) tap("post_ln", h.data(), h.size());
    const int m = n / 4;
    std::vector<float> merged_in((size_t) m * 4 * E);
    parallel_for(T, m, [&](int r0, int r1) {
        const int ow = gx / 2;
        for (int r = r0; r < r1; ++r) {
            const int my = r / ow, mx = r % ow;
            for (int j = 0; j < 4; ++j) {
                const int py = 2 * my + j / 2, px = 2 * mx + j % 2;
                const float* src = h.data() + (size_t) (py * gx + px) * E;
                for (int c = 0; c < E; ++c)
                    merged_in[(size_t) r * 4 * E + (size_t) c * 4 + j] = src[c];
            }
        }
    });
    std::vector<float> mid((size_t) m * E);
    gemm_bf16w(merged_in.data(), merge_w_, mid.data(), m, E, 4 * E, T, round_);
    std::vector<float> adapt((size_t) m * P);
    gemm_bf16w(mid.data(), adapter_in_, adapt.data(), m, P, E, T, round_);
    parallel_for(T, m * P, [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) adapt[(size_t) i] = gelu_tanh(adapt[(size_t) i]);
    });
    out.resize((size_t) m * P);
    gemm_bf16w(adapt.data(), adapter_out_, out.data(), m, P, P, T, round_);
    if (tap) tap("out", out.data(), out.size());
    return true;
}

}  // namespace basalt::vision
