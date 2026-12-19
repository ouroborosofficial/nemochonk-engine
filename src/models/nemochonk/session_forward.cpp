// src/models/nemochonk/session_forward.cpp - width-one forward pass for NemoChonk.
//
// Supports both the lossless BF16 + MXFP4 pack (bit-exact with the validated oracle) and
// quantized GGUF packs (Q8_0/Q6_K dense projections + Q3_K/Q2_K/IQ3_XXS/etc. routed experts via
// Basalt's native iq_mmvq CUDA kernels).  On MoE blocks, the shortcut router and latent projection
// launch at block entry before the mixer so cold-expert RAM->VRAM DMAs overlap the GDP/DSA mixer
// and shared expert with bit-identical math.
#include "models/nemochonk/session.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/nemochonk/cpu_moe.hpp"
#include "models/nemochonk/expert_stream.h"
#include "models/nemochonk/kernels/lane_api.hpp"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"

#include "kernels/dsa_decode.h"
#include "kernels/gdp_decode.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace basalt::models::nemochonk {

namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeBf16 = 30;
constexpr int kTypeMxfp4 = 39;

// Exact BF16 vector/matrix lookup (norms, biases, router gate, tiny tables).
const DevTensor* weight_at(const NemoModel& m, int block, const char* suffix, int64_t rows, int64_t cols,
                           std::string& err) {
    const DevTensor* t = m.tensor(block, suffix);
    const int64_t want = rows * (cols > 0 ? cols : 1) * 2;
    if (t == nullptr || t->ptr == nullptr || t->type != kTypeBf16 || (int64_t) t->bytes != want) {
        err = std::string("blk.") + std::to_string(block) + "." + suffix + ": expected a resident BF16 tensor of " +
              std::to_string(want) + " bytes";
        return nullptr;
    }
    return t;
}

// 2D dense projection lookup: accepts BF16 (30) or quantized Q8_0 (8) / Q6_K (14).
const DevTensor* weight_proj(const NemoModel& m, int block, const char* suffix, int64_t rows, int64_t cols,
                             std::string& err) {
    const DevTensor* t = m.tensor(block, suffix);
    if (t == nullptr || t->ptr == nullptr) {
        err = std::string("blk.") + std::to_string(block) + "." + suffix + ": missing resident projection";
        return nullptr;
    }
    const uint64_t rb = ggml_row_bytes(t->type, (int) cols);
    const bool ok_type = (t->type == kTypeBf16 || t->type == kTypeQ8_0 || t->type == kTypeQ6_K);
    if (!ok_type || rb == 0 || t->bytes != (uint64_t) rows * rb) {
        err = std::string("blk.") + std::to_string(block) + "." + suffix + ": unexpected type " +
              std::to_string(t->type) + " or byte size " + std::to_string(t->bytes);
        return nullptr;
    }
    return t;
}

// Runs a 2D projection from a BF16 activation vector x_bf16[cols].
// When w is quantized and x_q8_ready is false, quantizes x_bf16 -> x_q8_1 first and sets x_q8_ready = true
// so sibling projections sharing the same input (e.g. GDP wq/wk/wv/wo_gate) quantize x only once.
inline void proj_bf16_in(const DevTensor* w, const uint16_t* x_bf16, uint8_t* x_q8_1, bool& x_q8_ready,
                         float* tmp_f32, float* out_f32, uint16_t* out_bf16, int rows, int cols, cudaStream_t stream) {
    if (w->type == kTypeBf16) {
        k6_bf16_gemv_launch(w->ptr, x_bf16, out_f32, out_bf16, rows, cols, stream);
        return;
    }
    if (!x_q8_ready) {
        nk::bf16_to_q8_1(x_bf16, x_q8_1, cols, stream);
        x_q8_ready = true;
    }
    if (w->type == kTypeQ8_0) {
        nk::q8_0_gemv(w->ptr, x_q8_1, out_f32, out_bf16, rows, cols, stream);
        return;
    }
    float* dst_f32 = out_f32 != nullptr ? out_f32 : tmp_f32;
    basalt::kernels::iq_mmvq(w->type, w->ptr, x_q8_1, dst_f32, cols, rows, 1, stream);
    if (out_bf16 != nullptr) {
        nk::f32_to_bf16(dst_f32, out_bf16, rows, stream);
    }
}

// Runs a 2D projection from an fp32 activation vector x_f32[cols].
inline void proj_f32_in(const DevTensor* w, const float* x_f32, uint8_t* x_q8_1, float* tmp_f32,
                        float* out_f32, uint16_t* out_bf16, int rows, int cols, cudaStream_t stream) {
    if (w->type == kTypeBf16) {
        nk::gemv_f32input((const uint16_t*) w->ptr, x_f32, out_f32, out_bf16, rows, cols, stream);
        return;
    }
    basalt::kernels::quantize_q8_1_rows(x_f32, 1, cols, x_q8_1, stream);
    if (w->type == kTypeQ8_0) {
        nk::q8_0_gemv(w->ptr, x_q8_1, out_f32, out_bf16, rows, cols, stream);
        return;
    }
    float* dst_f32 = out_f32 != nullptr ? out_f32 : tmp_f32;
    basalt::kernels::iq_mmvq(w->type, w->ptr, x_q8_1, dst_f32, cols, rows, 1, stream);
    if (out_bf16 != nullptr) {
        nk::f32_to_bf16(dst_f32, out_bf16, rows, stream);
    }
}

}  // namespace

bool NemoSession::forward_token(int32_t token, int64_t pos, bool need_head, std::string& err) {
    const Geometry& g = m_.geo();
    const int H = g.n_embd;
    const TensorRef* embd = m_.pack().find("token_embd.weight");
    if (embd == nullptr || embd->type != kTypeBf16 || embd->bytes != (uint64_t) g.n_vocab * H * 2) {
        err = "token_embd.weight is not the resident-file BF16 [vocab,hidden] table the forward pass expects";
        return false;
    }
    if (token < 0 || token >= g.n_vocab) {
        err = "token id " + std::to_string(token) + " is outside the vocabulary";
        return false;
    }
    const uint64_t row_bytes = (uint64_t) H * 2;
    if (!platform::pread_all(m_.embd_fd(), embd_host_, row_bytes, embd->offset + (uint64_t) token * row_bytes)) {
        err = "cannot read the embedding row of token " + std::to_string(token);
        return false;
    }
    if (cudaMemcpyAsync(embd_row_, embd_host_, row_bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "the embedding row upload failed";
        return false;
    }
    return forward_embedding(embd_row_, pos, need_head, err);
}

bool NemoSession::forward_embedding(const uint16_t* row, int64_t pos, bool need_head, std::string& err) {
    const Geometry& g = m_.geo();
    const int H = g.n_embd;

    static const bool kProf = []() {
        const char* v = std::getenv("BASALT_PROFILE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    static struct ProfAcc {
        double embd = 0, router_launch = 0, gdp = 0, dsa = 0, dense_ffn = 0, moe_ffn = 0, head = 0;
        int tokens = 0;
        void report() {
            if (tokens <= 0) return;
            const double inv = 1000.0 / tokens;
            const double sum = (embd + router_launch + gdp + dsa + dense_ffn + moe_ffn + head) * inv;
            std::fprintf(stderr,
                         "basalt profile: avg over %d tok (%.2f ms/tok): embd=%.2f router=%.2f gdp=%.2f dsa=%.2f dense_ffn=%.2f moe_ffn=%.2f head=%.2f\n",
                         tokens, sum, embd * inv, router_launch * inv, gdp * inv, dsa * inv,
                         dense_ffn * inv, moe_ffn * inv, head * inv);
            std::fflush(stderr);
        }
    } prof;
    auto prof_stamp = [&]() -> double {
        if (!kProf) return 0.0;
        (void) cudaStreamSynchronize(stream_);
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t0 = prof_stamp();

    nk::replicate_embedding(row, streams_, H, stream_);
    if (kProf) { double t1 = prof_stamp(); prof.embd += t1 - t0; t0 = t1; }

    const bool dumping = !m_.diag_dump().empty();

    // 2. The 40 blocks in graph order.
    for (int b = 0; b < g.n_blocks; ++b) {
        const Block& block = g.topo.blocks[(size_t) b];
        const NemoModel::ConnectionCoefs& cc = m_.coefs()[(size_t) b];

        const DevTensor* att_norm = weight_at(m_, b, "attention_norm.weight", H, 0, err);
        if (att_norm == nullptr) return false;
        nk::wide_read(streams_, cc.att_read, (const uint16_t*) att_norm->ptr, nullptr, nullptr, x_mix_, H,
                      g.rms_eps, stream_, x_q8_1_);

        if (block.is_moe()) {
            // Shortcut readout of pre-mixer stream state + immediate router & latent launch so
            // the router D2H copyback and cold-expert RAM->VRAM DMAs overlap the mixer + shared expert.
            const DevTensor* sc_norm = weight_at(m_, b, "shortcut_moe_pre_norm.weight", H, 0, err);
            if (sc_norm == nullptr) return false;
            nk::wide_read(streams_, cc.shortcut_read, (const uint16_t*) sc_norm->ptr, nullptr, nullptr, x_short_, H,
                          g.rms_eps, stream_, x_short_q8_1_);
            if (!launch_moe_router_and_latent(block, err)) return false;
            if (kProf) { double t1 = prof_stamp(); prof.router_launch += t1 - t0; t0 = t1; }
        }

        if (block.is_dsa()) {
            if (!run_dsa(block, pos, err)) return false;
            nk::wide_write(streams_, y_attn_, nullptr, cc.att_write, H, stream_);
            if (kProf) { double t1 = prof_stamp(); prof.dsa += t1 - t0; t0 = t1; }
        } else {
            if (!run_gdp(block, err)) return false;
            nk::wide_write(streams_, y_attn_, nullptr, cc.att_write, H, stream_);
            if (kProf) { double t1 = prof_stamp(); prof.gdp += t1 - t0; t0 = t1; }
        }
        if (dumping) dump_streams(pos, 2 * b);

        if (!block.has_ffn()) continue;
        const DevTensor* ffn_norm = weight_at(m_, b, "ffn_norm.weight", H, 0, err);
        if (ffn_norm == nullptr) return false;
        nk::wide_read(streams_, cc.ffn_read, (const uint16_t*) ffn_norm->ptr, nullptr, nullptr, x_ffn_, H,
                      g.rms_eps, stream_, x_q8_1_);
        const uint16_t* ffn_update = nullptr;
        const uint16_t* ffn_extra = nullptr;
        if (!run_ffn(block, ffn_update, ffn_extra, err)) return false;
        nk::wide_write(streams_, ffn_update, ffn_extra, cc.ffn_write, H, stream_);
        if (kProf) {
            double t1 = prof_stamp();
            if (block.is_moe()) prof.moe_ffn += t1 - t0;
            else prof.dense_ffn += t1 - t0;
            t0 = t1;
        }
        if (dumping) dump_streams(pos, 2 * b + 1);
    }

    // 3. Dedicated final readout and output norm (fused with q8_1 quantize for quantized LM head).
    const DevTensor* out_norm = m_.tensor("output_norm.weight");
    if (out_norm == nullptr || out_norm->type != kTypeBf16 || out_norm->bytes != (uint64_t) H * 2) {
        err = "output_norm.weight is not the resident BF16 [hidden] vector";
        return false;
    }
    nk::wide_read(streams_, m_.final_readout(), (const uint16_t*) out_norm->ptr, nullptr, nullptr, x_final_, H,
                  g.rms_eps, stream_, need_head ? x_q8_1_ : nullptr);

    // 4. Untied LM head (BF16 or Q8_0/Q6_K).
    if (need_head) {
        const DevTensor* head = m_.tensor("output.weight");
        if (head == nullptr || head->ptr == nullptr) {
            err = "output.weight is missing";
            return false;
        }
        if (head->type == kTypeBf16 && head->bytes == (uint64_t) g.n_vocab * H * 2) {
            k7_bf16_widen_launch(x_final_, x_final_f32_, H, stream_);
            k7_head_gemv_launch(head->ptr, x_final_f32_, nullptr, logits_, (int) g.n_vocab, H, stream_);
        } else if (head->type == kTypeQ8_0 &&
                   head->bytes == (uint64_t) g.n_vocab * ggml_row_bytes(head->type, H)) {
            nk::q8_0_gemv(head->ptr, x_q8_1_, logits_, nullptr, (int) g.n_vocab, H, stream_);
        } else if (head->type == kTypeQ6_K &&
                   head->bytes == (uint64_t) g.n_vocab * ggml_row_bytes(head->type, H)) {
            basalt::kernels::iq_mmvq(head->type, head->ptr, x_q8_1_, logits_, H, (int) g.n_vocab, 1, stream_);
        } else {
            err = "output.weight has unsupported type " + std::to_string(head->type);
            return false;
        }
        if (dumping) dump_logits(pos);

        // Optional fast GPU logits capture (BASALT_LOGITS_OUT=<file>) for held-out KL quality gates.
        static const char* const kLogitsOut = std::getenv("BASALT_LOGITS_OUT");
        if (kLogitsOut != nullptr && kLogitsOut[0] != '\0') {
            static std::mutex lg_mu;
            static FILE* lg_fp = nullptr;
            std::vector<float> host((size_t) g.n_vocab);
            if (cudaMemcpyAsync(host.data(), logits_, (size_t) g.n_vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_) == cudaSuccess &&
                cudaStreamSynchronize(stream_) == cudaSuccess) {
                std::lock_guard<std::mutex> lk(lg_mu);
                if (lg_fp == nullptr) lg_fp = std::fopen(kLogitsOut, "ab");
                if (lg_fp != nullptr) {
                    (void) std::fwrite(host.data(), sizeof(float), host.size(), lg_fp);
                    std::fflush(lg_fp);
                }
            }
        }
    }

    if (kProf && need_head) {
        double t1 = prof_stamp();
        prof.head += t1 - t0;
        prof.tokens++;
        if (prof.tokens == 32 || prof.tokens == 64 || prof.tokens == 128) prof.report();
    }
    pos_ = pos + 1;
    return true;
}

bool NemoSession::run_gdp(const Block& block, std::string& err) {
    const int b = block.index;
    const int ord = gdp_ordinal_[(size_t) b];
    if (ord < 0) {
        err = "internal: block " + std::to_string(b) + " is not a GDP block";
        return false;
    }
    const DevTensor* wq = weight_proj(m_, b, "attention.wq.weight", 3072, 3072, err);
    const DevTensor* wk = weight_proj(m_, b, "attention.wk.weight", 9216, 3072, err);
    const DevTensor* wv = weight_proj(m_, b, "attention.wv.weight", 4608, 3072, err);
    const DevTensor* wgate = weight_proj(m_, b, "attention.wo_gate.weight", 1536, 3072, err);
    const DevTensor* wdecay = weight_at(m_, b, "attention.w_decay.weight", 24, 3072, err);
    const DevTensor* wbeta = weight_at(m_, b, "attention.w_beta.weight", 72, 3072, err);
    const DevTensor* wo = weight_proj(m_, b, "attention.wo.weight", 3072, 1536, err);
    const DevTensor* onorm = weight_at(m_, b, "attention.o_norm.weight", 1536, 0, err);
    if (wq == nullptr || wk == nullptr || wv == nullptr || wgate == nullptr || wdecay == nullptr ||
        wbeta == nullptr || wo == nullptr || onorm == nullptr)
        return false;

    if (wq->type == kTypeQ8_0 && wk->type == kTypeQ8_0 && wv->type == kTypeQ8_0 && wgate->type == kTypeQ8_0) {
        // x_q8_1_ was already produced by wide_read(att_norm).
        nk::q8_0_gemv_multi4_bf16(wq->ptr, gdp_raw_qkv_, 3072,
                                  wk->ptr, gdp_raw_qkv_ + 3072, 9216,
                                  wv->ptr, gdp_raw_qkv_ + 12288, 4608,
                                  wgate->ptr, gdp_gate_, 1536,
                                  x_q8_1_, 3072, stream_);
    } else {
        bool x_q8_ready = true;
        proj_bf16_in(wq, x_mix_, x_q8_1_, x_q8_ready, dense_tmp_f32_, nullptr, gdp_raw_qkv_, 3072, 3072, stream_);
        proj_bf16_in(wk, x_mix_, x_q8_1_, x_q8_ready, dense_tmp_f32_, nullptr, gdp_raw_qkv_ + 3072, 9216, 3072, stream_);
        proj_bf16_in(wv, x_mix_, x_q8_1_, x_q8_ready, dense_tmp_f32_, nullptr, gdp_raw_qkv_ + 12288, 4608, 3072, stream_);
        proj_bf16_in(wgate, x_mix_, x_q8_1_, x_q8_ready, dense_tmp_f32_, nullptr, gdp_gate_, 1536, 3072, stream_);
    }
    nk::bf16_gemv_pair((const uint16_t*) wdecay->ptr, gdp_decay_logits_, 24,
                       (const uint16_t*) wbeta->ptr, gdp_beta_logits_, 72,
                       x_mix_, 3072, stream_);

    float* state = gdp_state_ + (size_t) ord * (24ull * 64 * 128);
    uint16_t* conv_state = gdp_conv_state_ + (size_t) ord * (16896ull * 3);
    gdp_lane::launch_gdp_decode_step_fused(gdp_raw_qkv_, gdp_decay_logits_, gdp_beta_logits_, m_.gdp_a_log(ord),
                                           m_.gdp_dt_bias(ord), (const std::uint16_t*) m_.gdp_conv_weights(ord),
                                           conv_state, nullptr, state, gdp_rec_out_, nullptr, stream_);
    if (wo->type == kTypeQ8_0) {
        gdp_lane::launch_gdp_output_norm_step(gdp_rec_out_, gdp_gate_, (const std::uint16_t*) onorm->ptr, nullptr,
                                              nullptr, stream_, x_q8_1_);
        nk::q8_0_gemv(wo->ptr, x_q8_1_, nullptr, y_attn_, 3072, 1536, stream_);
    } else {
        gdp_lane::launch_gdp_output_norm_step(gdp_rec_out_, gdp_gate_, (const std::uint16_t*) onorm->ptr, gdp_normed_,
                                              nullptr, stream_);
        bool o_q8_ready = false;
        proj_bf16_in(wo, gdp_normed_, x_q8_1_, o_q8_ready, dense_tmp_f32_, nullptr, y_attn_, 3072, 1536, stream_);
    }
    return true;
}

bool NemoSession::run_dsa(const Block& block, int64_t pos, std::string& err) {
    const int b = block.index;
    const int ord = dsa_ordinal_[(size_t) b];
    if (ord < 0) {
        err = "internal: block " + std::to_string(b) + " is not a DSA block";
        return false;
    }
    const DevTensor* wq = weight_proj(m_, b, "attention.wq.weight", 4096, 3072, err);
    const DevTensor* wk = weight_proj(m_, b, "attention.wk.weight", 256, 3072, err);
    const DevTensor* wv = weight_proj(m_, b, "attention.wv.weight", 256, 3072, err);
    const DevTensor* wo = weight_proj(m_, b, "attention.wo.weight", 3072, 4096, err);
    const DevTensor* qin_w = weight_at(m_, b, "attention.indexer.q_input_norm.weight", 3072, 0, err);
    const DevTensor* qin_b = weight_at(m_, b, "attention.indexer.q_input_norm.bias", 3072, 0, err);
    const DevTensor* wq_b = weight_proj(m_, b, "attention.indexer.wq_b.weight", 512, 3072, err);
    const DevTensor* idx_wk = weight_at(m_, b, "attention.indexer.wk.weight", 128, 3072, err);
    const DevTensor* idx_wp = weight_at(m_, b, "attention.indexer.weights_proj.weight", 4, 3072, err);
    const DevTensor* kn_w = weight_at(m_, b, "attention.indexer.k_norm.weight", 128, 0, err);
    const DevTensor* kn_b = weight_at(m_, b, "attention.indexer.k_norm.bias", 128, 0, err);
    if (wq == nullptr || wk == nullptr || wv == nullptr || wo == nullptr || qin_w == nullptr || qin_b == nullptr ||
        wq_b == nullptr || idx_wk == nullptr || idx_wp == nullptr || kn_w == nullptr || kn_b == nullptr)
        return false;

    if (wq->type == kTypeQ8_0 && wk->type == kTypeQ8_0 && wv->type == kTypeQ8_0) {
        // x_q8_1_ was already produced by wide_read(att_norm).
        nk::q8_0_gemv_multi3_bf16(wq->ptr, dsa_qkv_, 4096,
                                  wk->ptr, dsa_qkv_ + 4096, 256,
                                  wv->ptr, dsa_qkv_ + 4352, 256,
                                  x_q8_1_, 3072, stream_);
    } else {
        bool x_q8_ready = true;
        proj_bf16_in(wq, x_mix_, x_q8_1_, x_q8_ready, dense_tmp_f32_, nullptr, dsa_qkv_, 4096, 3072, stream_);
        proj_bf16_in(wk, x_mix_, x_q8_1_, x_q8_ready, dense_tmp_f32_, nullptr, dsa_qkv_ + 4096, 256, 3072, stream_);
        proj_bf16_in(wv, x_mix_, x_q8_1_, x_q8_ready, dense_tmp_f32_, nullptr, dsa_qkv_ + 4352, 256, 3072, stream_);
    }

    // Always populate indexer K cache so contexts growing past 2048 have exact keys for all positions,
    // but skip current-token indexer Q projection + quantization when pos + 1 <= 2048 (all positions
    // [0..pos] fit unconditionally inside top-2048, bit-exact!).
    const bool need_indexer_q = (pos + 1 > 2048);
    if (need_indexer_q) {
        nk::layernorm_biased(x_mix_, (const uint16_t*) qin_w->ptr, (const uint16_t*) qin_b->ptr, dsa_xq_, 3072,
                             m_.geo().idx_norm_eps, stream_);
        bool qin_q8_ready = false;
        proj_bf16_in(wq_b, dsa_xq_, x_q8_1_, qin_q8_ready, dense_tmp_f32_, nullptr, dsa_qi_, 512, 3072, stream_);
        nk::bf16_gemv_pair((const uint16_t*) idx_wk->ptr, dsa_kw_, 128,
                           (const uint16_t*) idx_wp->ptr, dsa_kw_ + 128, 4,
                           x_mix_, 3072, stream_);
    } else {
        nk::bf16_gemv_pair((const uint16_t*) idx_wk->ptr, dsa_kw_, 128,
                           (const uint16_t*) idx_wp->ptr, dsa_kw_ + 128, 0,
                           x_mix_, 3072, stream_);
    }

    const bool kv_q4 = (m_.cache_format() == CacheFormat::Q4);
    const uint64_t row_bytes = kv_row_bytes(m_.cache_format());
    uint8_t* layer_indexer = indexer_cache_ + (size_t) ord * n_pages_ * kDsaIndexPageBytes;
    uint8_t* layer_kv = kv_cache_ + (size_t) ord * ctx_ * row_bytes;
    nk::indexer_k_write(dsa_kw_, (const uint16_t*) kn_w->ptr, (const uint16_t*) kn_b->ptr, layer_indexer, pos,
                        stream_);
    if (need_indexer_q) {
        nk::indexer_q_quant(dsa_qi_, dsa_kw_ + 128, dsa_q8_, dsa_wfold_, stream_);
    }
    if (kv_q4) {
        nk::main_kv_write_q4(dsa_qkv_ + 4096, dsa_qkv_ + 4352, layer_kv + pos * row_bytes, stream_);
    } else {
        nk::main_kv_write_fp8(dsa_qkv_ + 4096, dsa_qkv_ + 4352, layer_kv + pos * row_bytes, stream_);
    }

    nk::set_i32(end_length_, (int32_t) (pos + 1), stream_);

    DsaDecodeParams p;
    p.q8 = dsa_q8_;
    p.wfold = dsa_wfold_;
    p.indexer_cache = layer_indexer;
    p.indexer_block_table = block_table_;
    p.idx_block_table_stride = n_pages_;
    p.q_bf16 = (const uint16_t*) dsa_qkv_;
    p.kv_cache = layer_kv;
    p.kv_block_table = block_table_;
    p.kv_block_table_stride = n_pages_;
    p.kv_page_tokens = 64;
    p.kv_block_stride_rows = 64;
    p.kv_row_count = (int) ctx_;
    p.end_lengths = end_length_;
    p.token_to_request = token_to_request_;
    p.n_rows = 1;
    p.max_seq_len = (int) (pos + 1);
    p.score_stride = (int) ((pos + 4) & ~3);
    p.topk_positions = dsa_topk_;
    p.flat_indices = dsa_flat_;
    p.valid_counts = dsa_valid_;
    p.attn_out_bf16 = (uint16_t*) dsa_attn_;
    p.lse = dsa_lse_;
    p.max_logits = dsa_max_logit_;
    p.debug_scores = nullptr;
    p.workspace = dsa_workspace_;
    p.workspace_bytes = dsa_workspace_bytes_;
    p.attention_splits = (pos < 256) ? 1 : (pos < 1024) ? 4 : (pos < 2048) ? 8 : 16;
    p.use_multi_select = (pos >= 16384);
    p.kv_q4 = kv_q4;
    const cudaError_t e = dsa_decode(p, stream_);
    if (e != cudaSuccess) {
        err = std::string("the DSA decode step of block ") + std::to_string(b) + " refused its parameters: " +
              cudaGetErrorString(e);
        return false;
    }
    if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1' && b == 4 && pos >= 19 && pos <= 23) {
        cudaStreamSynchronize(stream_);
        uint16_t q0 = 0, k0 = 0, v0 = 0, a0 = 0;
        cudaMemcpy(&q0, dsa_qkv_, 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(&k0, dsa_qkv_ + 4096, 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(&v0, dsa_qkv_ + 4352, 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(&a0, dsa_attn_, 2, cudaMemcpyDeviceToHost);
        std::vector<uint8_t> kvr((size_t) (pos + 1) * row_bytes);
        cudaMemcpy(kvr.data(), layer_kv, kvr.size(), cudaMemcpyDeviceToHost);
        int bad_pos = -1;
        for (int64_t pp = 0; pp <= pos; ++pp) {
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(kvr.data() + (size_t) pp * row_bytes + 256);
            for (int j = 0; j < 32; ++j) {
                if ((sc[j] & 0x7c00u) == 0x7c00u) { bad_pos = (int) pp; break; }
            }
            if (bad_pos >= 0) break;
        }
        auto b2f = [](uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; };
        basalt::log::info("basalt mtpdbg",
                          "T=1 blk 4 pos=%lld: q0=%.4f k0=%.4f v0=%.4f attn0=%.4f bad_kv_pos=%d",
                          (long long) pos, b2f(q0), b2f(k0), b2f(v0), b2f(a0), bad_pos);
    }

    bool o_q8_ready = false;
    proj_bf16_in(wo, dsa_attn_, x_q8_1_, o_q8_ready, dense_tmp_f32_, nullptr, y_attn_, 3072, 4096, stream_);
    return true;
}

bool NemoSession::launch_moe_router_and_latent(const Block& block, std::string& err) {
    const Geometry& g = m_.geo();
    const int b = block.index;
    const DevTensor* gate = weight_at(m_, b, "gate.weight", 512, 3072, err);
    const DevTensor* down = weight_proj(m_, b, "routed_expert_down_proj.weight", 768, 3072, err);
    const DevTensor* biases = m_.tensor(b, "router_biases");
    if (gate == nullptr || down == nullptr) return false;
    if (biases == nullptr || biases->type != kTypeF32 || biases->bytes != (uint64_t) g.n_expert * 4) {
        err = "blk." + std::to_string(b) + ".router_biases is not the resident F32 [512] table the router expects";
        return false;
    }
    if (g.n_used > 16) {
        err = "internal: n_used beyond host staging";
        return false;
    }

    // Launch router + top-10 + latent down-projection at block entry, record router_done_event_, and
    // kick off async D2H copy on control_stream_ BEFORE queueing the mixer.  In hybrid CPU+GPU mode
    // we also copy the 3 KB fp32 latent[768] so the AVX-512 CPU pool can evaluate cold RAM misses
    // completely in parallel with the GPU mixer + shared expert + VRAM-hit experts!
    nk::bf16_gemv_f32_fast((const uint16_t*) gate->ptr, x_short_, router_logits_, g.n_expert, g.n_embd, stream_);
    k5_router_launch(router_logits_, (const float*) biases->ptr, 1, g.n_expert, g.n_used, g.n_expert,
                     g.expert_weights_scale, router_ids_, router_weights_, stream_);

    // Latent down-projection (fp32 output, never BF16-rounded) + fused q8_1 prep + expert_sum_ zeroing!
    // x_short_q8_1_ was already produced by wide_read(shortcut_moe_pre_norm), preserving x_q8_1_ for mixer.
    const ExpertLayer& el = m_.pack().experts[(size_t) b];
    const bool need_q8_latent = (el.gu_type != kTypeMxfp4 || el.d_type != kTypeMxfp4);
    if (down->type == kTypeQ8_0) {
        nk::q8_0_gemv(down->ptr, x_short_q8_1_, latent_, nullptr, g.n_latent, g.n_embd, stream_);
        if (need_q8_latent) {
            basalt::kernels::quantize_q8_1_rows(latent_, 1, g.n_latent, latent_q8_1_, stream_);
        }
        if (cudaMemsetAsync(expert_sum_, 0, (size_t) g.n_latent * 4, stream_) != cudaSuccess) {
            err = "the expert accumulation clear could not be queued";
            return false;
        }
    } else {
        bool sc_q8_ready = true;
        proj_bf16_in(down, x_short_, x_short_q8_1_, sc_q8_ready, dense_tmp_f32_, latent_, nullptr, g.n_latent, g.n_embd, stream_);
        if (need_q8_latent) {
            basalt::kernels::quantize_q8_1_rows(latent_, 1, g.n_latent, latent_q8_1_, stream_);
        }
        if (cudaMemsetAsync(expert_sum_, 0, (size_t) g.n_latent * 4, stream_) != cudaSuccess) {
            err = "the expert accumulation clear could not be queued";
            return false;
        }
    }
    const bool want_cpu_latent = (m_.cpu_moe_pool() != nullptr && m_.expert_stream() != nullptr &&
                                  m_.expert_stream()->is_zero_nvme() &&
                                  NemoCpuMoePool::supports(el.gu_type, el.d_type));
    if (cudaEventRecord(router_done_event_, stream_) != cudaSuccess ||
        cudaStreamWaitEvent(control_stream_, router_done_event_, 0) != cudaSuccess ||
        cudaMemcpyAsync(router_ids_host_, router_ids_, (size_t) g.n_used * 4, cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
        cudaMemcpyAsync(router_weights_host_, router_weights_, (size_t) g.n_used * 4, cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
        (want_cpu_latent && cudaMemcpyAsync(latent_host_, latent_, (size_t) g.n_latent * sizeof(float),
                                            cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess) ||
        cudaEventRecord(router_copy_done_event_, control_stream_) != cudaSuccess) {
        err = "the router selection async copyback could not be queued";
        return false;
    }
    (void) cudaStreamQuery(control_stream_);   // WDDM kick so router + D2H start immediately
    return true;
}

bool NemoSession::run_ffn(const Block& block, const uint16_t*& update, const uint16_t*& extra,
                          std::string& err) {
    const Geometry& g = m_.geo();
    const int b = block.index;
    if (block.ffn == FfnType::Dense) {
        const DevTensor* w1 = weight_proj(m_, b, "ffn.ffn.w1.weight", 12288, 3072, err);
        const DevTensor* w2 = weight_proj(m_, b, "ffn.ffn.w2.weight", 3072, 12288, err);
        if (w1 == nullptr || w2 == nullptr) return false;
        if (w1->type == kTypeBf16 && w2->type == kTypeBf16) {
            k6_dense_ffn_launch(w1->ptr, w2->ptr, x_ffn_, ffn_h_pre_, ffn_h_bf16_, ffn_act_pre_, ffn_act_bf16_,
                                ffn_y_pre_, y_ffn_, 3072, 12288, 3072, stream_);
        } else if (w1->type == kTypeQ8_0 && w2->type == kTypeQ8_0) {
            nk::q8_0_gemv_relu2_q8_1(w1->ptr, x_q8_1_, moe_h_q8_1_, 12288, 3072, g.activation_clamp, stream_);
            nk::q8_0_gemv(w2->ptr, moe_h_q8_1_, nullptr, y_ffn_, 3072, 12288, stream_);
        } else {
            bool x_q8_ready = true;   // produced by wide_read(ffn_norm)
            proj_bf16_in(w1, x_ffn_, x_q8_1_, x_q8_ready, dense_tmp_f32_, ffn_h_pre_, nullptr, 12288, 3072, stream_);
            nk::relu2_quantize_q8_1(ffn_h_pre_, x_q8_1_, 12288, g.activation_clamp, stream_);
            if (w2->type == kTypeQ8_0) {
                nk::q8_0_gemv(w2->ptr, x_q8_1_, nullptr, y_ffn_, 3072, 12288, stream_);
            } else {
                basalt::kernels::iq_mmvq(w2->type, w2->ptr, x_q8_1_, ffn_y_pre_, 12288, 3072, 1, stream_);
                nk::f32_to_bf16(ffn_y_pre_, y_ffn_, 3072, stream_);
            }
        }
        update = y_ffn_;
        extra = nullptr;
        return true;
    }

    ExpertStream* expert_stream = m_.expert_stream();
    const bool use_stream = (expert_stream != nullptr && expert_stream->enabled());
    const ExpertLayer& el = m_.pack().experts[(size_t) b];
    const bool use_k2_mxfp4 = (el.gu_type == kTypeMxfp4 && el.d_type == kTypeMxfp4);
    const bool use_exl3 = basalt::kernels::cpu::exl3_supported(el.gu_type) && el.gu_type == el.d_type;
    NemoCpuMoePool* cpu_pool = m_.cpu_moe_pool();
    const bool use_cpu_hybrid = (use_stream && expert_stream->is_zero_nvme() && cpu_pool != nullptr &&
                                 !use_k2_mxfp4 && g.n_used <= 10 &&
                                 NemoCpuMoePool::supports(el.gu_type, el.d_type));

    // Queue shared_experts FIRST on stream_ when in hybrid CPU+GPU mode so the GPU has the entire
    // mixer + shared_experts (~250 us) queued and running BEFORE the host even waits for router D2H
    // or runs cold misses on the CPU!
    auto queue_shared_expert = [&]() -> bool {
        const DevTensor* sw1 = weight_proj(m_, b, "shared_experts.w1.weight", 4096, 3072, err);
        const DevTensor* sw2 = weight_proj(m_, b, "shared_experts.w2.weight", 3072, 4096, err);
        if (sw1 == nullptr || sw2 == nullptr) return false;
        if (sw1->type == kTypeBf16 && sw2->type == kTypeBf16) {
            k6_dense_ffn_launch(sw1->ptr, sw2->ptr, x_ffn_, ffn_h_pre_, ffn_h_bf16_, ffn_act_pre_, ffn_act_bf16_,
                                ffn_y_pre_, y_shared_, 3072, 4096, 3072, stream_);
        } else {
            bool x_q8_ready = true;   // produced by wide_read(ffn_norm)
            proj_bf16_in(sw1, x_ffn_, x_q8_1_, x_q8_ready, dense_tmp_f32_, ffn_h_pre_, nullptr, 4096, 3072, stream_);
            nk::relu2_quantize_q8_1(ffn_h_pre_, x_q8_1_, 4096, g.activation_clamp, stream_);
            if (sw2->type == kTypeQ8_0) {
                nk::q8_0_gemv(sw2->ptr, x_q8_1_, nullptr, y_shared_, 3072, 4096, stream_);
            } else {
                basalt::kernels::iq_mmvq(sw2->type, sw2->ptr, x_q8_1_, ffn_y_pre_, 4096, 3072, 1, stream_);
                nk::f32_to_bf16(ffn_y_pre_, y_shared_, 3072, stream_);
            }
        }
        return true;
    };

    if (use_cpu_hybrid) {
        if (!queue_shared_expert()) return false;
    }

    if (cudaEventSynchronize(router_copy_done_event_) != cudaSuccess) {
        err = "the router selection copyback failed";
        return false;
    }

    const DevTensor* rnorm = weight_at(m_, b, "routed_expert_norm.weight", 768, 0, err);
    const DevTensor* up = weight_proj(m_, b, "routed_expert_up_proj.weight", 3072, 768, err);
    if (rnorm == nullptr || up == nullptr) return false;

    int32_t* ids_host = router_ids_host_;
    float* weights_host = router_weights_host_;

    // Optional offline calibration trace (BASALT_IMATRIX_OUT=<file>).
    static const char* const kImatrixPath = std::getenv("BASALT_IMATRIX_OUT");
    if (kImatrixPath != nullptr && kImatrixPath[0] != '\0') {
        static std::mutex im_mu;
        static FILE* im_fp = nullptr;
        float lat_host[768];
        if (cudaMemcpyAsync(lat_host, latent_, (size_t) g.n_latent * sizeof(float), cudaMemcpyDeviceToHost, stream_) == cudaSuccess &&
            cudaStreamSynchronize(stream_) == cudaSuccess) {
            std::lock_guard<std::mutex> lk(im_mu);
            if (im_fp == nullptr) im_fp = std::fopen(kImatrixPath, "ab");
            if (im_fp != nullptr) {
                const int32_t blk_i32 = b;
                (void) std::fwrite(&blk_i32, sizeof(int32_t), 1, im_fp);
                (void) std::fwrite(ids_host, sizeof(int32_t), (size_t) g.n_used, im_fp);
                (void) std::fwrite(weights_host, sizeof(float), (size_t) g.n_used, im_fp);
                (void) std::fwrite(lat_host, sizeof(float), (size_t) g.n_latent, im_fp);
                if (b == g.topo.moe_blocks.back()) std::fflush(im_fp);
            }
        }
    }

    if (use_cpu_hybrid) {
        static const bool kBgPromote = []() {
            const char* v = std::getenv("BASALT_HYBRID_PROMOTE");
            return v == nullptr || v[0] == '\0' || v[0] != '0';
        }();
        ExpertStream::HybridPlan plan;
        {
            std::unique_lock<std::mutex> lane(expert_stream->gate());
            if (!expert_stream->lookup_hybrid(b, ids_host, g.n_used, plan, kBgPromote, err)) return false;

            // 1. Immediately queue all ready VRAM hits on GPU stream_ (zero PCIe wait!).
            if (plan.n_gpu > 0) {
                basalt::kernels::Relu2ExpertBatch hit_b{};
                hit_b.count = 0;
                for (int k = 0; k < plan.n_gpu; ++k) {
                    const uint8_t* blob = expert_stream->device_blob(plan.gpu_refs[k], stream_, err);
                    if (blob == nullptr) return false;
                    hit_b.ptr[hit_b.count] = blob;
                    hit_b.weight[hit_b.count] = weights_host[plan.gpu_idx[k]];
                    hit_b.count++;
                }
                const bool hit_ok = use_exl3
                    ? basalt::kernels::exl3_moe_relu2_batch(el.gu_type, el.blob_bytes, hit_b, latent_, exl3_scratch_,
                                                            expert_sum_, g.n_latent, g.n_ff_exp, g.activation_clamp,
                                                            stream_)
                    : basalt::kernels::iq_moe_relu2_batch(el.gu_type, el.d_type, hit_b, latent_q8_1_, moe_h_q8_1_,
                                                          expert_sum_, g.n_latent, g.n_ff_exp, g.activation_clamp,
                                                          stream_);
                if (!hit_ok) {
                    err = "hybrid GPU hit batch failed";
                    return false;
                }
                for (int k = 0; k < plan.n_gpu; ++k) {
                    if (!expert_stream->note_use(plan.gpu_refs[k], stream_, err)) return false;
                }
            }
        }

        // 2. Evaluate cold RAM misses on 16-core AVX-512 CPU pool in parallel with GPU!
        const float* cpu_add_dev = nullptr;
        if (plan.n_cpu > 0) {
            CpuExpertJob cjobs[16];
            for (int k = 0; k < plan.n_cpu; ++k) {
                cjobs[k].blob = plan.cpu_blobs[k];
                cjobs[k].weight = weights_host[plan.cpu_idx[k]];
            }
            float* cpu_sum_slot = cpu_sum_host_ + (size_t) b * g.n_latent;
            if (!cpu_pool->run(el.gu_type, el.d_type, cjobs, plan.n_cpu, latent_host_, cpu_sum_slot,
                               g.n_latent, g.n_ff_exp, g.activation_clamp)) {
                err = "hybrid CPU MoE evaluation failed";
                return false;
            }
            if (cudaMemcpyAsync(cpu_expert_sum_, cpu_sum_slot, (size_t) g.n_latent * sizeof(float),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                err = "hybrid CPU MoE sum upload failed";
                return false;
            }
            cpu_add_dev = cpu_expert_sum_;
        }

        // 3. Fused RMSNorm(expert_sum + cpu_expert_sum) + Q8_1 quantize -> up_proj.
        // When plan.n_gpu == 0, expert_sum_ was NOT written this layer; read cpu_add_dev directly!
        const float* norm_in = (plan.n_gpu > 0) ? expert_sum_ : cpu_add_dev;
        const float* norm_add = (plan.n_gpu > 0) ? cpu_add_dev : nullptr;
        if (up->type == kTypeQ8_0) {
            nk::rmsnorm_f32(norm_in, (const uint16_t*) rnorm->ptr, nullptr, nullptr, g.n_latent, g.rms_eps,
                            stream_, x_q8_1_, norm_add);
            nk::q8_0_gemv(up->ptr, x_q8_1_, nullptr, y_routed_, g.n_embd, g.n_latent, stream_);
        } else {
            nk::rmsnorm_f32(norm_in, (const uint16_t*) rnorm->ptr, latent_normed_, nullptr, g.n_latent, g.rms_eps,
                            stream_, nullptr, norm_add);
            proj_f32_in(up, latent_normed_, x_q8_1_, dense_tmp_f32_, nullptr, y_routed_, g.n_embd, g.n_latent, stream_);
        }
        update = y_routed_;
        extra = y_shared_;
        return true;
    }

    ExpertStream::Prepared prepared;
    std::unique_lock<std::mutex> lane;
    if (use_stream) {
        lane = std::unique_lock<std::mutex>(expert_stream->gate());
        if (!expert_stream->prepare(b, router_ids_host_, g.n_used, prepared, err)) return false;
    }

    // Shared expert queued immediately on stream_ while copy_stream_ DMAs any cold misses in parallel.
    if (!queue_shared_expert()) return false;

    const uint64_t up_bytes = use_k2_mxfp4 ? 0 : (uint64_t) g.n_ff_exp * ggml_row_bytes(el.gu_type, g.n_latent);

    auto run_one_expert = [&](const uint8_t* blob, float* y_out) {
        if (use_k2_mxfp4) {
            k2_expert_ffn_launch(blob, latent_, expert_h_, y_out, nullptr, K2_ACT_FP32, K2_IMPL_DIRECT, stream_);
        } else {
            basalt::kernels::iq_mmvq(el.gu_type, blob, latent_q8_1_, expert_h_, g.n_latent, g.n_ff_exp, 1, stream_);
            nk::relu2_quantize_q8_1(expert_h_, x_q8_1_, g.n_ff_exp, g.activation_clamp, stream_);
            basalt::kernels::iq_mmvq(el.d_type, blob + up_bytes, x_q8_1_, y_out, g.n_ff_exp, g.n_latent, 1, stream_);
        }
    };

    if (use_stream) {
        // Fast batched GGUF path: launch all ready hits in ONE 2-kernel batch (up+relu2+q8_1, down+accum),
        // then all filling misses in ONE 2-kernel batch after their DMA events (40 launches/layer -> 2-4!).
        const bool can_batch = !use_k2_mxfp4 && g.n_used <= 10;
        bool batched_ok = false;
        if (can_batch) {
            basalt::kernels::Relu2ExpertBatch hit_b{}, miss_b{};
            std::vector<int> hit_idx, miss_idx;
            hit_idx.reserve((size_t) g.n_used);
            miss_idx.reserve((size_t) g.n_used);
            for (int order_index : prepared.order) {
                if (!prepared.refs[(size_t) order_index].filling) hit_idx.push_back(order_index);
                else miss_idx.push_back(order_index);
            }
            auto run_batch = [&](const std::vector<int>& idxs,
                                 basalt::kernels::Relu2ExpertBatch& batch) -> bool {
                if (idxs.empty()) return true;
                batch.count = 0;
                for (int idx : idxs) {
                    const ExpertStream::Ref& ref = prepared.refs[(size_t) idx];
                    const uint8_t* blob = expert_stream->device_blob(ref, stream_, err);
                    if (blob == nullptr) return false;
                    batch.ptr[batch.count] = blob;
                    batch.weight[batch.count] = weights_host[idx];
                    batch.count++;
                }
                if (use_exl3
                        ? !basalt::kernels::exl3_moe_relu2_batch(el.gu_type, el.blob_bytes, batch, latent_,
                                                                 exl3_scratch_, expert_sum_, g.n_latent, g.n_ff_exp,
                                                                 g.activation_clamp, stream_)
                        : !basalt::kernels::iq_moe_relu2_batch(el.gu_type, el.d_type, batch, latent_q8_1_, moe_h_q8_1_,
                                                               expert_sum_, g.n_latent, g.n_ff_exp, g.activation_clamp,
                                                               stream_)) {
                    return false;
                }
                for (int idx : idxs) {
                    if (!expert_stream->note_use(prepared.refs[(size_t) idx], stream_, err)) return false;
                }
                return true;
            };
            if (run_batch(hit_idx, hit_b) && run_batch(miss_idx, miss_b)) {
                batched_ok = true;
            } else if (!err.empty()) {
                return false;
            }
        }
        if (!batched_ok) {
            if (use_exl3) {
                // the iq per-expert path cannot read type 166: count-1 batches, weight-scaled into expert_sum_
                for (int order_index : prepared.order) {
                    const ExpertStream::Ref& ref = prepared.refs[(size_t) order_index];
                    const uint8_t* blob = expert_stream->device_blob(ref, stream_, err);
                    if (blob == nullptr) return false;
                    basalt::kernels::Relu2ExpertBatch one{};
                    one.ptr[0] = blob;
                    one.weight[0] = weights_host[order_index];
                    one.count = 1;
                    if (!basalt::kernels::exl3_moe_relu2_batch(el.gu_type, el.blob_bytes, one, latent_, exl3_scratch_,
                                                               expert_sum_, g.n_latent, g.n_ff_exp, g.activation_clamp,
                                                               stream_)) {
                        err = "EXL3 per-expert fallback batch failed";
                        return false;
                    }
                    if (!expert_stream->note_use(ref, stream_, err)) return false;
                }
            } else {
            for (int order_index : prepared.order) {
                const ExpertStream::Ref& ref = prepared.refs[(size_t) order_index];
                const uint8_t* blob = expert_stream->device_blob(ref, stream_, err);
                if (blob == nullptr) return false;
                float* y = expert_y_all_ + (size_t) order_index * g.n_latent;
                run_one_expert(blob, y);
                if (!expert_stream->note_use(ref, stream_, err)) return false;
            }
            for (int i = 0; i < g.n_used; ++i) {
                nk::accumulate_fp32(expert_sum_, expert_y_all_ + (size_t) i * g.n_latent, weights_host[i], g.n_latent,
                                    stream_);
            }
            }
        }
    } else {
        for (int i = 0; i < g.n_used; ++i) {
            if (!stream_expert(block, ids_host[i], err)) return false;
            if (use_exl3) {
                basalt::kernels::Relu2ExpertBatch one{};
                one.ptr[0] = expert_blob_dev_;
                one.weight[0] = weights_host[i];
                one.count = 1;
                if (!basalt::kernels::exl3_moe_relu2_batch(el.gu_type, el.blob_bytes, one, latent_, exl3_scratch_,
                                                           expert_sum_, g.n_latent, g.n_ff_exp, g.activation_clamp,
                                                           stream_)) {
                    err = "EXL3 streamed expert batch failed";
                    return false;
                }
            } else {
                run_one_expert(expert_blob_dev_, expert_y_);
                nk::accumulate_fp32(expert_sum_, expert_y_, weights_host[i], g.n_latent, stream_);
            }
        }
    }

    if (up->type == kTypeQ8_0) {
        nk::rmsnorm_f32(expert_sum_, (const uint16_t*) rnorm->ptr, nullptr, nullptr, g.n_latent, g.rms_eps,
                        stream_, x_q8_1_);
        nk::q8_0_gemv(up->ptr, x_q8_1_, nullptr, y_routed_, g.n_embd, g.n_latent, stream_);
    } else {
        nk::rmsnorm_f32(expert_sum_, (const uint16_t*) rnorm->ptr, latent_normed_, nullptr, g.n_latent, g.rms_eps,
                        stream_);
        proj_f32_in(up, latent_normed_, x_q8_1_, dense_tmp_f32_, nullptr, y_routed_, g.n_embd, g.n_latent, stream_);
    }
    update = y_routed_;
    extra = y_shared_;
    return true;
}

bool NemoSession::finish_moe_routed(const Block&, std::string&) { return true; }

bool NemoSession::stream_expert(const Block& block, int expert, std::string& err) {
    uint64_t offset = 0;
    if (!m_.expert_blob_offset(block.index, expert, offset)) {
        err = "expert " + std::to_string(expert) + " of block " + std::to_string(block.index) + " is outside the pack";
        return false;
    }
    const uint64_t bytes = m_.pack().experts[(size_t) block.index].blob_bytes;
    if (!platform::pread_all(m_.experts_fd(), expert_host_stage_, (size_t) bytes, offset)) {
        err = "cannot read expert " + std::to_string(expert) + " of block " + std::to_string(block.index) +
              " from the pack";
        return false;
    }
    if (cudaMemcpy(expert_blob_dev_, expert_host_stage_, (size_t) bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "the expert blob upload failed";
        return false;
    }
    return true;
}

void NemoSession::dump_streams(int64_t pos, int block) {
    const size_t bytes = (size_t) kStreams * m_.geo().n_embd * 2;
    std::vector<uint8_t> host(bytes);
    if (cudaMemcpy(host.data(), streams_, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    const std::string path = m_.diag_dump() + "/streams." + std::to_string(pos) + "." + std::to_string(block) + ".bin";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        (void) std::fwrite(host.data(), 1, bytes, f);
        (void) std::fclose(f);
    }
}

void NemoSession::dump_logits(int64_t pos) {
    const size_t bytes = (size_t) m_.geo().n_vocab * sizeof(float);
    std::vector<float> host((size_t) m_.geo().n_vocab);
    if (cudaMemcpy(host.data(), logits_, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    const std::string path = m_.diag_dump() + "/logits." + std::to_string(pos) + ".bin";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        (void) std::fwrite(host.data(), sizeof(float), host.size(), f);
        (void) std::fclose(f);
    }
}

bool NemoSession::ensure_prefill_workspace(std::string& err) {
    if (pf_work_ != nullptr) return true;
    const Geometry& g = m_.geo();
    const size_t H = (size_t) g.n_embd;
    const size_t kQ8 = 36;  // sizeof(block_q8_1)
    auto align256 = [](size_t n) { return (n + 255ull) & ~255ull; };

    for (int try_b : {kPrefillMaxB, 512, 256, 128, 64}) {
        const size_t B = (size_t) try_b;
        size_t total = 0;
        auto plan = [&](size_t bytes) -> size_t {
            size_t off = total;
            total += align256(bytes);
            return off;
        };
        const size_t o_streams = plan(B * (size_t) kStreams * H * 2);
        const size_t o_embd = plan(B * H * 2);
        const size_t o_x_mix = plan(B * H * 2);
        const size_t o_x_short = plan(B * H * 2);
        const size_t o_x_ffn = plan(B * H * 2);
        const size_t o_y_attn = plan(B * H * 2);
        const size_t o_y_shared = plan(B * H * 2);
        const size_t o_y_routed = plan(B * H * 2);
        const size_t o_x_q8 = plan(B * (12288ull / 32) * kQ8);
        const size_t o_x_short_q8 = plan(B * (H / 32) * kQ8);
        const size_t o_gdp_qkv = plan(B * 16896ull * 2);
        const size_t o_gdp_gate = plan(B * 1536ull * 2);
        const size_t o_gdp_decay = plan(B * 24ull * 2);
        const size_t o_gdp_beta = plan(B * 72ull * 2);
        const size_t o_gdp_rec = plan(B * 1536ull * 2);
        const size_t o_gdp_normed = plan(B * 1536ull * 2);
        const size_t o_dsa_qkv = plan(B * 4608ull * 2);
        const size_t o_dsa_qi = plan(B * 512ull * 2);
        const size_t o_dsa_kw = plan(B * 132ull * 2);
        const size_t o_dsa_attn = plan(B * 4096ull * 2);
        const size_t o_dsa_q8 = plan(B * 32ull * 128);
        const size_t o_dsa_wfold = plan(B * 32ull * 4);
        const size_t o_end_lengths = plan(B * 4);
        const size_t o_tok_to_req = plan(B * 4);
        constexpr size_t kDsaSub = 64;
        const size_t o_dsa_topk = plan(kDsaSub * 2048ull * 4);
        const size_t o_dsa_flat = plan(kDsaSub * 2048ull * 4);
        const size_t o_dsa_valid = plan(kDsaSub * 4);
        const size_t o_dsa_lse = plan(kDsaSub * 16ull * 4);
        const size_t o_dsa_max_logit = plan(kDsaSub * 16ull * 4);
        const size_t dsa_ws_bytes = (try_b >= 128) ? (16ull << 20) : (8ull << 20);
        const size_t o_dsa_work = plan(dsa_ws_bytes);
        const size_t o_router_logits = plan(B * (size_t) g.n_expert * 4);
        const size_t o_router_ids = plan(B * (size_t) g.n_used * 4);
        const size_t o_router_weights = plan(B * (size_t) g.n_used * 4);
        const size_t o_latent = plan(B * (size_t) g.n_latent * 4);
        const size_t o_latent_q8 = plan(B * ((size_t) g.n_latent / 32) * kQ8);
        const size_t o_expert_sum = plan(B * (size_t) g.n_latent * 4);
        const size_t o_ffn_h = plan(B * 12288ull * 4);
        const size_t o_e_in_q8 = plan(B * ((size_t) g.n_latent / 32) * kQ8);
        const size_t o_e_h = plan(B * (size_t) g.n_ff_exp * 4);
        const size_t o_e_h_q8 = plan(std::max<size_t>(B, 80) * ((size_t) g.n_ff_exp / 32) * kQ8);
        const size_t o_e_y = plan(B * (size_t) g.n_latent * 4);
        const size_t o_e_tok_ids = plan(B * (size_t) g.n_used * 4);
        const size_t o_e_weights = plan(B * (size_t) g.n_used * 4);

        namespace mmq = basalt::prefill::mmq;
        const size_t mmq_xq_bytes = std::max(mmq::q8_bytes((int64_t) B, 12288),
                                             mmq::q8_bytes((int64_t) kMmqGroupRows, 4096));
        const size_t o_mmq_in = plan(B * 4096ull * 4);
        const size_t o_mmq_xq = plan(mmq_xq_bytes);
        const size_t o_mmq_h = plan((size_t) kMmqGroupRows * (size_t) g.n_ff_exp * 4);
        const size_t o_mmq_y = plan((size_t) kMmqGroupRows * (size_t) g.n_latent * 4);
        const size_t o_mmq_ident = plan((size_t) kMmqGroupRows * 4);
        const size_t o_mmq_ptrs_up = plan((size_t) kMmqMetaRing * kMmqGroupExp * sizeof(const void*));
        const size_t o_mmq_ptrs_dn = plan((size_t) kMmqMetaRing * kMmqGroupExp * sizeof(const void*));
        const size_t o_mmq_bounds = plan((size_t) kMmqMetaRing * (kMmqGroupExp + 1) * 4);
        const size_t o_mmq_tok = plan((size_t) kMmqMetaRing * kMmqGroupRows * 4);
        const size_t o_mmq_w = plan((size_t) kMmqMetaRing * kMmqGroupRows * 4);

        // EXL3 packs: the grouped non-gated kernels' scratch and the device group-count int, only when the pack
        // carries type-166 experts (the mmq expert buffers stay allocated either way: the dense mmq path shares them).
        bool pack_exl3 = false;
        for (const auto& elx : m_.pack().experts) {
            if (basalt::kernels::cpu::exl3_supported(elx.gu_type)) { pack_exl3 = true; break; }
        }
        const size_t o_exl3_scratch = pack_exl3 ? plan(basalt::kernels::exl3_relu2_scratch_bytes(kMmqGroupRows, g.n_latent, g.n_ff_exp)) : 0;
        const size_t o_exl3_ng = pack_exl3 ? plan(256) : 0;

        if (cudaMalloc(&pf_work_, total) != cudaSuccess) {
            (void) cudaGetLastError();
            pf_work_ = nullptr;
            continue;
        }
        auto ptr_at = [&](size_t off) { return pf_work_ + off; };
        pf_streams_ = reinterpret_cast<uint16_t*>(ptr_at(o_streams));
        pf_embd_ = reinterpret_cast<uint16_t*>(ptr_at(o_embd));
        pf_x_mix_ = reinterpret_cast<uint16_t*>(ptr_at(o_x_mix));
        pf_x_short_ = reinterpret_cast<uint16_t*>(ptr_at(o_x_short));
        pf_x_ffn_ = reinterpret_cast<uint16_t*>(ptr_at(o_x_ffn));
        pf_y_attn_ = reinterpret_cast<uint16_t*>(ptr_at(o_y_attn));
        pf_y_shared_ = reinterpret_cast<uint16_t*>(ptr_at(o_y_shared));
        pf_y_routed_ = reinterpret_cast<uint16_t*>(ptr_at(o_y_routed));
        pf_x_q8_ = ptr_at(o_x_q8);
        pf_x_short_q8_ = ptr_at(o_x_short_q8);
        pf_gdp_qkv_ = reinterpret_cast<uint16_t*>(ptr_at(o_gdp_qkv));
        pf_gdp_gate_ = reinterpret_cast<uint16_t*>(ptr_at(o_gdp_gate));
        pf_gdp_decay_ = reinterpret_cast<uint16_t*>(ptr_at(o_gdp_decay));
        pf_gdp_beta_ = reinterpret_cast<uint16_t*>(ptr_at(o_gdp_beta));
        pf_gdp_rec_ = reinterpret_cast<uint16_t*>(ptr_at(o_gdp_rec));
        pf_gdp_normed_ = reinterpret_cast<uint16_t*>(ptr_at(o_gdp_normed));
        pf_dsa_qkv_ = reinterpret_cast<uint16_t*>(ptr_at(o_dsa_qkv));
        pf_dsa_qi_ = reinterpret_cast<uint16_t*>(ptr_at(o_dsa_qi));
        pf_dsa_kw_ = reinterpret_cast<uint16_t*>(ptr_at(o_dsa_kw));
        pf_dsa_attn_ = reinterpret_cast<uint16_t*>(ptr_at(o_dsa_attn));
        pf_dsa_q8_ = ptr_at(o_dsa_q8);
        pf_dsa_wfold_ = reinterpret_cast<float*>(ptr_at(o_dsa_wfold));
        pf_end_lengths_ = reinterpret_cast<int32_t*>(ptr_at(o_end_lengths));
        pf_tok_to_req_ = reinterpret_cast<int32_t*>(ptr_at(o_tok_to_req));
        pf_dsa_topk_ = reinterpret_cast<int32_t*>(ptr_at(o_dsa_topk));
        pf_dsa_flat_ = reinterpret_cast<int32_t*>(ptr_at(o_dsa_flat));
        pf_dsa_valid_ = reinterpret_cast<int32_t*>(ptr_at(o_dsa_valid));
        pf_dsa_lse_ = reinterpret_cast<float*>(ptr_at(o_dsa_lse));
        pf_dsa_max_logit_ = reinterpret_cast<float*>(ptr_at(o_dsa_max_logit));
        pf_dsa_work_ = ptr_at(o_dsa_work);
        pf_dsa_work_bytes_ = dsa_ws_bytes;
        pf_router_logits_ = reinterpret_cast<float*>(ptr_at(o_router_logits));
        pf_router_ids_ = reinterpret_cast<int32_t*>(ptr_at(o_router_ids));
        pf_router_weights_ = reinterpret_cast<float*>(ptr_at(o_router_weights));
        pf_latent_ = reinterpret_cast<float*>(ptr_at(o_latent));
        pf_latent_q8_ = ptr_at(o_latent_q8);
        pf_expert_sum_ = reinterpret_cast<float*>(ptr_at(o_expert_sum));
        pf_ffn_h_ = reinterpret_cast<float*>(ptr_at(o_ffn_h));
        pf_e_in_q8_ = ptr_at(o_e_in_q8);
        pf_e_h_ = reinterpret_cast<float*>(ptr_at(o_e_h));
        pf_e_h_q8_ = ptr_at(o_e_h_q8);
        pf_e_y_ = reinterpret_cast<float*>(ptr_at(o_e_y));
        pf_e_tok_ids_ = reinterpret_cast<int32_t*>(ptr_at(o_e_tok_ids));
        pf_e_weights_ = reinterpret_cast<float*>(ptr_at(o_e_weights));
        pf_mmq_in_f32_ = reinterpret_cast<float*>(ptr_at(o_mmq_in));
        pf_mmq_xq_ = ptr_at(o_mmq_xq);
        pf_mmq_h_ = reinterpret_cast<float*>(ptr_at(o_mmq_h));
        pf_mmq_y_ = reinterpret_cast<float*>(ptr_at(o_mmq_y));
        pf_mmq_ident_ = reinterpret_cast<int32_t*>(ptr_at(o_mmq_ident));
        pf_mmq_ptrs_up_dev_ = reinterpret_cast<const void**>(ptr_at(o_mmq_ptrs_up));
        pf_mmq_ptrs_dn_dev_ = reinterpret_cast<const void**>(ptr_at(o_mmq_ptrs_dn));
        pf_mmq_bounds_dev_ = reinterpret_cast<int32_t*>(ptr_at(o_mmq_bounds));
        pf_mmq_tok_dev_ = reinterpret_cast<int32_t*>(ptr_at(o_mmq_tok));
        pf_mmq_w_dev_ = reinterpret_cast<float*>(ptr_at(o_mmq_w));
        pf_exl3_scratch_ = pack_exl3 ? ptr_at(o_exl3_scratch) : nullptr;
        pf_exl3_ng_ = pack_exl3 ? reinterpret_cast<int32_t*>(ptr_at(o_exl3_ng)) : nullptr;

        size_t htot = 0;
        auto hplan = [&](size_t bytes) -> size_t {
            size_t off = htot;
            htot += align256(bytes);
            return off;
        };
        const size_t ho_embd = hplan((size_t) kPfEmbdRing * B * H * 2);
        const size_t ho_rids = hplan(B * (size_t) g.n_used * 4);
        const size_t ho_rw = hplan(B * (size_t) g.n_used * 4);
        const size_t ho_etok = hplan((size_t) kPfEtokRing * B * (size_t) g.n_used * 4);
        const size_t ho_ew = hplan((size_t) kPfEtokRing * B * (size_t) g.n_used * 4);
        const size_t ho_m_pu = hplan((size_t) kMmqMetaRing * kMmqGroupExp * sizeof(const void*));
        const size_t ho_m_pd = hplan((size_t) kMmqMetaRing * kMmqGroupExp * sizeof(const void*));
        const size_t ho_m_b = hplan((size_t) kMmqMetaRing * (kMmqGroupExp + 1) * 4);
        const size_t ho_m_t = hplan((size_t) kMmqMetaRing * kMmqGroupRows * 4);
        const size_t ho_m_w = hplan((size_t) kMmqMetaRing * kMmqGroupRows * 4);
        const size_t ho_exl3_ng = hplan((size_t) kMmqMetaRing * 256);
        if (cudaMallocHost(&pf_host_pin_, htot) != cudaSuccess) {
            (void) cudaFree(pf_work_);
            pf_work_ = nullptr;
            pf_host_pin_ = nullptr;
            err = "cannot allocate pinned host staging for batched prefill";
            return false;
        }
        pf_embd_host_ = reinterpret_cast<uint16_t*>(pf_host_pin_ + ho_embd);
        pf_router_ids_host_ = reinterpret_cast<int32_t*>(pf_host_pin_ + ho_rids);
        pf_router_weights_host_ = reinterpret_cast<float*>(pf_host_pin_ + ho_rw);
        pf_e_tok_host_ = reinterpret_cast<int32_t*>(pf_host_pin_ + ho_etok);
        pf_e_w_host_ = reinterpret_cast<float*>(pf_host_pin_ + ho_ew);
        pf_mmq_ptrs_up_host_ = reinterpret_cast<const void**>(pf_host_pin_ + ho_m_pu);
        pf_mmq_ptrs_dn_host_ = reinterpret_cast<const void**>(pf_host_pin_ + ho_m_pd);
        pf_mmq_bounds_host_ = reinterpret_cast<int32_t*>(pf_host_pin_ + ho_m_b);
        pf_mmq_tok_host_ = reinterpret_cast<int32_t*>(pf_host_pin_ + ho_m_t);
        pf_mmq_w_host_ = reinterpret_cast<float*>(pf_host_pin_ + ho_m_w);
        pf_exl3_ng_host_ = reinterpret_cast<int32_t*>(pf_host_pin_ + ho_exl3_ng);

        // Initialize identity dst index table [0..kMmqGroupRows-1] and MMQ context once.
        std::vector<int32_t> ident((size_t) kMmqGroupRows);
        for (int i = 0; i < kMmqGroupRows; ++i) ident[(size_t) i] = i;
        (void) cudaMemcpy(pf_mmq_ident_, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice);
        const int first_moe = g.topo.moe_blocks.front();
        const ExpertLayer& probe_el = m_.pack().experts[(size_t) first_moe];
        pf_mmq_ok_ = mmq::built() &&
                     mmq::supported(kTypeQ8_0) && mmq::fits(kTypeQ8_0, 3072) &&
                     mmq::supported(probe_el.gu_type) && mmq::fits(probe_el.gu_type, g.n_ff_exp) &&
                     mmq::supported(probe_el.d_type) && mmq::fits(probe_el.d_type, g.n_latent);
        if (pf_mmq_ok_) {
            pf_mmq_ctx_ = std::make_unique<mmq::Context>();
            mmq::load(kTypeQ8_0, 3072, false);
            mmq::load(probe_el.gu_type, g.n_ff_exp, true);
            mmq::load(probe_el.d_type, g.n_latent, true);
        }
        pf_work_off_ = total;
        pf_max_b_ = try_b;
        return true;
    }
    err = "out of GPU memory allocating batched prefill workspace";
    return false;
}

bool NemoSession::prefill_batch_chunk(const int32_t* tokens, int64_t pos0, int B, bool paced, std::string& err,
                                      const float* const* embed_rows) {
    const Geometry& g = m_.geo();
    const int H = g.n_embd;
    static const bool kPfProf = []() {
        const char* v = std::getenv("BASALT_PREFILL_PROF");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    auto pf_now = [&]() -> double {
        if (!kPfProf) return 0.0;
        (void) cudaStreamSynchronize(stream_);
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_embd = 0, t_dense = 0, t_gdp = 0, t_dsa = 0, t_moe_prep = 0, t_moe_comp = 0;
    long long n_uniq_tot = 0, n_miss_tot = 0;
    double ts = pf_now();
    const TensorRef* embd = m_.pack().find("token_embd.weight");
    if (embd == nullptr || embd->type != kTypeBf16 || embd->bytes != (uint64_t) g.n_vocab * H * 2) {
        err = "token_embd.weight is missing from the pack";
        return false;
    }

    // 1. Read B embedding rows from host pack -> single H2D upload -> replicate to 3 streams.
    const uint64_t row_bytes = (uint64_t) H * 2;
    const int embd_slot = (pf_embd_ring_++) & (kPfEmbdRing - 1);
    uint16_t* embd_host = pf_embd_host_ + (size_t) embd_slot * (size_t) pf_max_b_ * H;
    for (int t = 0; t < B; ++t) {
        if (tokens[t] < 0 || (uint64_t) tokens[t] >= g.n_vocab) {
            err = "token id " + std::to_string(tokens[t]) + " is outside the vocabulary";
            return false;
        }
        uint16_t* dst = embd_host + (size_t) t * H;
        if (embed_rows != nullptr && embed_rows[t] != nullptr) {
            const float* src = embed_rows[t];
            for (int c = 0; c < H; ++c) dst[c] = kernels::bf16_from_f32(src[c]);
            continue;
        }
        if (!platform::pread_all(m_.embd_fd(), dst, (size_t) row_bytes,
                                 embd->offset + (uint64_t) tokens[t] * row_bytes)) {
            err = "cannot read embedding row of token " + std::to_string(tokens[t]);
            return false;
        }
    }
    if (cudaMemcpyAsync(pf_embd_, embd_host, (size_t) B * row_bytes, cudaMemcpyHostToDevice, stream_) !=
        cudaSuccess) {
        err = "batched embedding upload failed";
        return false;
    }
    nk::replicate_embedding_batch(pf_embd_, pf_streams_, B, H, stream_);
    if (kPfProf) { double tn = pf_now(); t_embd += tn - ts; ts = tn; }

    ExpertStream* expert_stream = m_.expert_stream();
    const bool kv_q4 = (m_.cache_format() == CacheFormat::Q4);
    const uint64_t kv_rb = kv_row_bytes(m_.cache_format());
    const int n_moe = std::max(1, (int) g.topo.moe_blocks.size());
    const int dyn_per_layer = std::max(1, expert_stream->dyn_slots() / n_moe);
    const int max_e_batch = std::max(1, std::min(dyn_per_layer, 64));

    // Scratch arrays reused across MoE layers for grouping B*10 routed assignments by expert id.
    std::array<int, 512> exp_cnt{};
    std::array<int, 512> exp_off{};
    std::array<int, 512> exp_cur{};
    std::vector<int32_t> uniq_experts;
    uniq_experts.reserve(256);

    namespace mmq = basalt::prefill::mmq;
    static const bool kAllowMmq = []() {
        const char* v = std::getenv("BASALT_PREFILL_MMQ");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    const bool use_mmq = kAllowMmq && pf_mmq_ok_ && pf_mmq_ctx_ != nullptr && B >= 8;
    int mmq_ring = 0;

    auto mmq_prep_bf16 = [&](const uint16_t* x_bf16, int cols) {
        nk::bf16_to_f32(x_bf16, pf_mmq_in_f32_, B * cols, stream_);
        mmq::quantize(pf_mmq_in_f32_, nullptr, pf_mmq_xq_, kTypeQ8_0, cols, cols, B, stream_);
    };
    auto mmq_dense_f32 = [&](const void* w_q8, int rows, int cols, float* dst_f32) {
        mmq::Product p;
        p.w = w_q8;
        p.type = kTypeQ8_0;
        p.w_rows = rows;
        p.w_cols = cols;
        p.n = 1;
        p.xq = pf_mmq_xq_;
        p.total_rows = B;
        p.max_rows = B;
        p.dst = dst_f32;
        p.ld_dst = rows;
        pf_mmq_ctx_->run(p, stream_);
    };
    auto mmq_dense_bf16 = [&](const void* w_q8, int rows, int cols, uint16_t* dst_bf16) {
        mmq_dense_f32(w_q8, rows, cols, pf_ffn_h_);
        nk::f32_to_bf16(pf_ffn_h_, dst_bf16, B * rows, stream_);
    };

    // 2. All 40 blocks in graph order. When the chunk reads beside running decode windows (vLLM-style
    // chunked-prefill pacing), every kPace blocks it first waits its share of the step budget: the windows'
    // rounds find the card free at most a couple of nemochonk blocks (~60 ms at B=1024) apart instead of
    // once per whole chunk (>1 s), which is what starved concurrent decode to ~0.5 tok/s before.
    constexpr int kPace = 2;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (paced && b % kPace == 0) {
            const int i = b / kPace;
            // bound the launch queue to two slices: without this the stream ahead of the decode windows
            // holds minutes of queued kernels, their rounds never complete, credit never arrives and the
            // credit wait itself becomes the deadlock it was meant to prevent.
            if (i >= 2) (void) cudaEventSynchronize(pf_pace_ev_[i % 2]);
            model::beside_take(((int64_t) B * std::min(kPace, g.n_blocks - b) + g.n_blocks - 1) / g.n_blocks);
        }
        if (paced && (b % kPace == kPace - 1 || b + 1 == g.n_blocks))
            (void) cudaEventRecord(pf_pace_ev_[(b / kPace) % 2], stream_);
        const Block& block = g.topo.blocks[(size_t) b];
        const NemoModel::ConnectionCoefs& cc = m_.coefs()[(size_t) b];

        const DevTensor* att_norm = weight_at(m_, b, "attention_norm.weight", H, 0, err);
        if (att_norm == nullptr) return false;
        nk::wide_read_batch(pf_streams_, cc.att_read, (const uint16_t*) att_norm->ptr, pf_x_mix_,
                            use_mmq ? nullptr : pf_x_q8_, B, H, g.rms_eps, stream_);

        if (block.is_moe()) {
            const DevTensor* sc_norm = weight_at(m_, b, "shortcut_moe_pre_norm.weight", H, 0, err);
            const DevTensor* gate = weight_at(m_, b, "gate.weight", g.n_expert, H, err);
            const DevTensor* down = weight_proj(m_, b, "routed_expert_down_proj.weight", g.n_latent, H, err);
            const DevTensor* biases = m_.tensor(b, "router_biases");
            if (sc_norm == nullptr || gate == nullptr || down == nullptr || biases == nullptr) return false;
            nk::wide_read_batch(pf_streams_, cc.shortcut_read, (const uint16_t*) sc_norm->ptr, pf_x_short_,
                                use_mmq ? nullptr : pf_x_short_q8_, B, H, g.rms_eps, stream_);
            nk::bf16_gemm_batch((const uint16_t*) gate->ptr, pf_x_short_, pf_router_logits_, nullptr, B, g.n_expert, H,
                                0, stream_);
            k5_router_launch(pf_router_logits_, (const float*) biases->ptr, B, g.n_expert, g.n_used, g.n_expert,
                             g.expert_weights_scale, pf_router_ids_, pf_router_weights_, stream_);
            if (cudaEventRecord(router_done_event_, stream_) != cudaSuccess ||
                cudaStreamWaitEvent(control_stream_, router_done_event_, 0) != cudaSuccess ||
                cudaMemcpyAsync(pf_router_ids_host_, pf_router_ids_, (size_t) B * g.n_used * 4,
                                cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
                cudaMemcpyAsync(pf_router_weights_host_, pf_router_weights_, (size_t) B * g.n_used * 4,
                                cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
                cudaEventRecord(router_copy_done_event_, control_stream_) != cudaSuccess) {
                err = "batched router async copyback failed";
                return false;
            }
            if (use_mmq) {
                mmq_prep_bf16(pf_x_short_, H);
                mmq_dense_f32(down->ptr, g.n_latent, H, pf_latent_);
            } else {
                nk::q8_0_gemm_batch(down->ptr, pf_x_short_q8_, pf_latent_, nullptr, B, g.n_latent, H, 0, stream_);
                basalt::kernels::quantize_q8_1_rows(pf_latent_, B, g.n_latent, pf_latent_q8_, stream_);
            }
            if (cudaMemsetAsync(pf_expert_sum_, 0, (size_t) B * g.n_latent * 4, stream_) != cudaSuccess) {
                err = "batched expert_sum clear failed";
                return false;
            }
        }

        // Mixer: DSA or GDP.
        if (block.is_dsa()) {
            const int ord = dsa_ordinal_[(size_t) b];
            const DevTensor* wq = weight_proj(m_, b, "attention.wq.weight", 4096, 3072, err);
            const DevTensor* wk = weight_proj(m_, b, "attention.wk.weight", 256, 3072, err);
            const DevTensor* wv = weight_proj(m_, b, "attention.wv.weight", 256, 3072, err);
            const DevTensor* wo = weight_proj(m_, b, "attention.wo.weight", 3072, 4096, err);
            const DevTensor* qin_w = weight_at(m_, b, "attention.indexer.q_input_norm.weight", 3072, 0, err);
            const DevTensor* qin_b = weight_at(m_, b, "attention.indexer.q_input_norm.bias", 3072, 0, err);
            const DevTensor* wq_b = weight_proj(m_, b, "attention.indexer.wq_b.weight", 512, 3072, err);
            const DevTensor* idx_wk = weight_at(m_, b, "attention.indexer.wk.weight", 128, 3072, err);
            const DevTensor* idx_wp = weight_at(m_, b, "attention.indexer.weights_proj.weight", 4, 3072, err);
            const DevTensor* kn_w = weight_at(m_, b, "attention.indexer.k_norm.weight", 128, 0, err);
            const DevTensor* kn_b = weight_at(m_, b, "attention.indexer.k_norm.bias", 128, 0, err);
            if (!wq || !wk || !wv || !wo || !qin_w || !qin_b || !wq_b || !idx_wk || !idx_wp || !kn_w || !kn_b)
                return false;

            uint16_t* pf_dsa_q = pf_dsa_qkv_;
            uint16_t* pf_dsa_km = pf_dsa_qkv_ + (size_t) B * 4096;
            uint16_t* pf_dsa_vm = pf_dsa_qkv_ + (size_t) B * 4352;
            if (use_mmq) {
                mmq_prep_bf16(pf_x_mix_, 3072);
                mmq_dense_bf16(wq->ptr, 4096, 3072, pf_dsa_q);
                mmq_dense_bf16(wk->ptr, 256, 3072, pf_dsa_km);
                mmq_dense_bf16(wv->ptr, 256, 3072, pf_dsa_vm);
                nk::layernorm_biased_batch(pf_x_mix_, (const uint16_t*) qin_w->ptr, (const uint16_t*) qin_b->ptr,
                                           pf_y_attn_, nullptr, B, 3072, g.idx_norm_eps, stream_);
                mmq_prep_bf16(pf_y_attn_, 3072);
                mmq_dense_bf16(wq_b->ptr, 512, 3072, pf_dsa_qi_);
            } else {
                nk::q8_0_gemm_multi3_bf16_batch(wq->ptr, 4096, wk->ptr, 256, wv->ptr, 256,
                                                pf_x_q8_, pf_dsa_q, pf_dsa_km, pf_dsa_vm, B, 3072, stream_);
                nk::layernorm_biased_batch(pf_x_mix_, (const uint16_t*) qin_w->ptr, (const uint16_t*) qin_b->ptr,
                                           pf_y_attn_, pf_x_q8_, B, 3072, g.idx_norm_eps, stream_);
                nk::q8_0_gemm_batch(wq_b->ptr, pf_x_q8_, nullptr, pf_dsa_qi_, B, 512, 3072, 0, stream_);
            }

            uint16_t* pf_dsa_k = pf_dsa_kw_;                        // [B][128]
            uint16_t* pf_dsa_w = pf_dsa_kw_ + (size_t) B * 128;     // [B][4]
            nk::bf16_gemm_batch((const uint16_t*) idx_wk->ptr, pf_x_mix_, nullptr, pf_dsa_k, B, 128, 3072, 0, stream_);
            nk::bf16_gemm_batch((const uint16_t*) idx_wp->ptr, pf_x_mix_, nullptr, pf_dsa_w, B, 4, 3072, 0, stream_);
            if (kPfProf) { double tn = pf_now(); t_dense += tn - ts; ts = tn; }

            uint8_t* layer_indexer = indexer_cache_ + (size_t) ord * n_pages_ * kDsaIndexPageBytes;
            uint8_t* layer_kv = kv_cache_ + (size_t) ord * ctx_ * kv_rb;
            nk::dsa_prefill_prep_batch(pf_dsa_km, pf_dsa_vm, pf_dsa_qi_, pf_dsa_k, pf_dsa_w,
                                       (const uint16_t*) kn_w->ptr, (const uint16_t*) kn_b->ptr,
                                       layer_indexer, layer_kv, kv_rb, kv_q4,
                                       pf_dsa_q8_, pf_dsa_wfold_, pf_end_lengths_, pf_tok_to_req_, pos0, B, stream_);

            // Run batched dsa_decode across the largest sub-batch (<= 64) whose workspace fits pf_dsa_work_.
            const int max_end = (int) (pos0 + B);
            const int sub_stride = (max_end + 3) & ~3;
            int sub_cap = 64;
            while (sub_cap > 1 && dsa_decode_workspace_bytes(sub_cap, sub_stride, 16) > pf_dsa_work_bytes_) {
                sub_cap >>= 1;
            }
            for (int t0 = 0; t0 < B; t0 += sub_cap) {
                const int nr = std::min(sub_cap, B - t0);
                const int cur_max = (int) (pos0 + t0 + nr);
                const int cur_stride = (cur_max + 3) & ~3;
                const bool use_pf_ws = (dsa_decode_workspace_bytes(nr, cur_stride, 16) <= pf_dsa_work_bytes_);
                DsaDecodeParams p;
                p.q8 = pf_dsa_q8_ + (size_t) t0 * (32 * 128);
                p.wfold = pf_dsa_wfold_ + (size_t) t0 * 32;
                p.indexer_cache = layer_indexer;
                p.indexer_block_table = block_table_;
                p.idx_block_table_stride = n_pages_;
                p.q_bf16 = pf_dsa_q + (size_t) t0 * 4096;
                p.kv_cache = layer_kv;
                p.kv_block_table = block_table_;
                p.kv_block_table_stride = n_pages_;
                p.kv_page_tokens = 64;
                p.kv_block_stride_rows = 64;
                p.kv_row_count = (int) ctx_;
                p.end_lengths = pf_end_lengths_ + t0;
                p.token_to_request = pf_tok_to_req_ + t0;
                p.n_rows = nr;
                p.max_seq_len = cur_max;
                p.score_stride = cur_stride;
                p.topk_positions = pf_dsa_topk_;
                p.flat_indices = pf_dsa_flat_;
                p.valid_counts = pf_dsa_valid_;
                p.attn_out_bf16 = pf_dsa_attn_ + (size_t) t0 * 4096;
                p.lse = pf_dsa_lse_;
                p.max_logits = pf_dsa_max_logit_;
                p.debug_scores = nullptr;
                p.workspace = use_pf_ws ? pf_dsa_work_ : dsa_workspace_;
                p.workspace_bytes = use_pf_ws ? pf_dsa_work_bytes_ : dsa_workspace_bytes_;
                p.attention_splits = 16;
                p.use_multi_select = true;
                p.kv_q4 = kv_q4;
                const cudaError_t e = dsa_decode(p, stream_);
                if (e != cudaSuccess) {
                    err = std::string("batched DSA decode failed: ") + cudaGetErrorString(e);
                    return false;
                }
            }
            if (kPfProf) { double tn = pf_now(); t_dsa += tn - ts; ts = tn; }
            if (use_mmq) {
                mmq_prep_bf16(pf_dsa_attn_, 4096);
                mmq_dense_bf16(wo->ptr, 3072, 4096, pf_y_attn_);
            } else {
                nk::bf16_to_q8_1(pf_dsa_attn_, pf_x_q8_, B * 4096, stream_);
                nk::q8_0_gemm_batch(wo->ptr, pf_x_q8_, nullptr, pf_y_attn_, B, 3072, 4096, 0, stream_);
            }
            if (kPfProf) { double tn = pf_now(); t_dense += tn - ts; ts = tn; }
        } else {
            const int ord = gdp_ordinal_[(size_t) b];
            const DevTensor* wq = weight_proj(m_, b, "attention.wq.weight", 3072, 3072, err);
            const DevTensor* wk = weight_proj(m_, b, "attention.wk.weight", 9216, 3072, err);
            const DevTensor* wv = weight_proj(m_, b, "attention.wv.weight", 4608, 3072, err);
            const DevTensor* wgate = weight_proj(m_, b, "attention.wo_gate.weight", 1536, 3072, err);
            const DevTensor* wdecay = weight_at(m_, b, "attention.w_decay.weight", 24, 3072, err);
            const DevTensor* wbeta = weight_at(m_, b, "attention.w_beta.weight", 72, 3072, err);
            const DevTensor* wo = weight_proj(m_, b, "attention.wo.weight", 3072, 1536, err);
            const DevTensor* onorm = weight_at(m_, b, "attention.o_norm.weight", 1536, 0, err);
            if (!wq || !wk || !wv || !wgate || !wdecay || !wbeta || !wo || !onorm) return false;

            if (use_mmq) {
                mmq_prep_bf16(pf_x_mix_, 3072);
                mmq_dense_f32(wq->ptr, 3072, 3072, pf_ffn_h_);
                nk::f32_to_bf16_strided(pf_ffn_h_, pf_gdp_qkv_, B, 3072, 16896, 0, stream_);
                mmq_dense_f32(wk->ptr, 9216, 3072, pf_ffn_h_);
                nk::f32_to_bf16_strided(pf_ffn_h_, pf_gdp_qkv_, B, 9216, 16896, 3072, stream_);
                mmq_dense_f32(wv->ptr, 4608, 3072, pf_ffn_h_);
                nk::f32_to_bf16_strided(pf_ffn_h_, pf_gdp_qkv_, B, 4608, 16896, 12288, stream_);
                mmq_dense_bf16(wgate->ptr, 1536, 3072, pf_gdp_gate_);
            } else {
                nk::q8_0_gemm_multi4_bf16_batch(wq->ptr, 3072, wk->ptr, 9216, wv->ptr, 4608, wgate->ptr, 1536,
                                                pf_x_q8_, pf_gdp_qkv_, pf_gdp_gate_, B, 3072, stream_);
            }
            nk::bf16_gemm_batch((const uint16_t*) wdecay->ptr, pf_x_mix_, nullptr, pf_gdp_decay_, B, 24, 3072, 0,
                                stream_);
            nk::bf16_gemm_batch((const uint16_t*) wbeta->ptr, pf_x_mix_, nullptr, pf_gdp_beta_, B, 72, 3072, 0,
                                stream_);
            if (kPfProf) { double tn = pf_now(); t_dense += tn - ts; ts = tn; }

            float* state = gdp_state_ + (size_t) ord * (24ull * 64 * 128);
            uint16_t* conv_state = gdp_conv_state_ + (size_t) ord * (16896ull * 3);
            gdp_lane::launch_gdp_prefill_fused(pf_gdp_qkv_, pf_gdp_decay_, pf_gdp_beta_, m_.gdp_a_log(ord),
                                               m_.gdp_dt_bias(ord), (const uint16_t*) m_.gdp_conv_weights(ord),
                                               conv_state, state, pf_gdp_rec_, B, stream_);
            gdp_lane::launch_gdp_output_norm_batch(pf_gdp_rec_, pf_gdp_gate_, (const uint16_t*) onorm->ptr,
                                                   pf_gdp_normed_, B, stream_);
            if (kPfProf) { double tn = pf_now(); t_gdp += tn - ts; ts = tn; }
            if (use_mmq) {
                mmq_prep_bf16(pf_gdp_normed_, 1536);
                mmq_dense_bf16(wo->ptr, 3072, 1536, pf_y_attn_);
            } else {
                nk::bf16_to_q8_1(pf_gdp_normed_, pf_x_q8_, B * 1536, stream_);
                nk::q8_0_gemm_batch(wo->ptr, pf_x_q8_, nullptr, pf_y_attn_, B, 3072, 1536, 0, stream_);
            }
            if (kPfProf) { double tn = pf_now(); t_dense += tn - ts; ts = tn; }
        }
        nk::wide_write_batch(pf_streams_, pf_y_attn_, nullptr, cc.att_write, B, H, stream_);

        if (!block.has_ffn()) continue;
        const DevTensor* ffn_norm = weight_at(m_, b, "ffn_norm.weight", H, 0, err);
        if (ffn_norm == nullptr) return false;
        nk::wide_read_batch(pf_streams_, cc.ffn_read, (const uint16_t*) ffn_norm->ptr, pf_x_ffn_,
                            use_mmq ? nullptr : pf_x_q8_, B, H, g.rms_eps, stream_);

        if (block.ffn == FfnType::Dense) {
            const DevTensor* w1 = weight_proj(m_, b, "ffn.ffn.w1.weight", 12288, 3072, err);
            const DevTensor* w2 = weight_proj(m_, b, "ffn.ffn.w2.weight", 3072, 12288, err);
            if (!w1 || !w2) return false;
            if (use_mmq) {
                mmq_prep_bf16(pf_x_ffn_, 3072);
                mmq_dense_f32(w1->ptr, 12288, 3072, pf_ffn_h_);
                nk::relu2_f32_inplace(pf_ffn_h_, B * 12288, g.activation_clamp, stream_);
                mmq::quantize(pf_ffn_h_, nullptr, pf_mmq_xq_, kTypeQ8_0, 12288, 12288, B, stream_);
                mmq_dense_f32(w2->ptr, 3072, 12288, pf_mmq_in_f32_);
                nk::f32_to_bf16(pf_mmq_in_f32_, pf_y_shared_, B * 3072, stream_);
            } else {
                nk::q8_0_gemm_batch(w1->ptr, pf_x_q8_, pf_ffn_h_, nullptr, B, 12288, 3072, 0, stream_);
                nk::relu2_quantize_q8_1(pf_ffn_h_, pf_x_q8_, B * 12288, g.activation_clamp, stream_);
                nk::q8_0_gemm_batch(w2->ptr, pf_x_q8_, nullptr, pf_y_shared_, B, 3072, 12288, 0, stream_);
            }
            nk::wide_write_batch(pf_streams_, pf_y_shared_, nullptr, cc.ffn_write, B, H, stream_);
            if (kPfProf) { double tn = pf_now(); t_dense += tn - ts; ts = tn; }
            continue;
        }

        // MoE FFN: queue batched shared expert first, then sync router D2H and execute expert-grouped routed MoE.
        const DevTensor* sw1 = weight_proj(m_, b, "shared_experts.w1.weight", 4096, 3072, err);
        const DevTensor* sw2 = weight_proj(m_, b, "shared_experts.w2.weight", 3072, 4096, err);
        const DevTensor* rnorm = weight_at(m_, b, "routed_expert_norm.weight", g.n_latent, 0, err);
        const DevTensor* up = weight_proj(m_, b, "routed_expert_up_proj.weight", H, g.n_latent, err);
        if (!sw1 || !sw2 || !rnorm || !up) return false;

        if (use_mmq) {
            mmq_prep_bf16(pf_x_ffn_, 3072);
            mmq_dense_f32(sw1->ptr, 4096, 3072, pf_ffn_h_);
            nk::relu2_f32_inplace(pf_ffn_h_, B * 4096, g.activation_clamp, stream_);
            mmq::quantize(pf_ffn_h_, nullptr, pf_mmq_xq_, kTypeQ8_0, 4096, 4096, B, stream_);
            mmq_dense_f32(sw2->ptr, 3072, 4096, pf_mmq_in_f32_);
            nk::f32_to_bf16(pf_mmq_in_f32_, pf_y_shared_, B * 3072, stream_);
        } else {
            nk::q8_0_gemm_batch(sw1->ptr, pf_x_q8_, pf_ffn_h_, nullptr, B, 4096, 3072, 0, stream_);
            nk::relu2_quantize_q8_1(pf_ffn_h_, pf_x_q8_, B * 4096, g.activation_clamp, stream_);
            nk::q8_0_gemm_batch(sw2->ptr, pf_x_q8_, nullptr, pf_y_shared_, B, 3072, 4096, 0, stream_);
        }
        if (kPfProf) { double tn = pf_now(); t_dense += tn - ts; ts = tn; }

        if (cudaEventSynchronize(router_copy_done_event_) != cudaSuccess) {
            err = "batched router copyback sync failed";
            return false;
        }

        // Group B * n_used routed pairs by expert_id so every unique expert is fetched and weight-decoded ONCE.
        exp_cnt.fill(0);
        const int total_pairs = B * g.n_used;
        for (int idx = 0; idx < total_pairs; ++idx) {
            const int e = pf_router_ids_host_[idx];
            if (e >= 0 && e < g.n_expert) exp_cnt[(size_t) e]++;
        }
        uniq_experts.clear();
        int running = 0;
        for (int e = 0; e < g.n_expert; ++e) {
            if (exp_cnt[(size_t) e] > 0) {
                exp_off[(size_t) e] = running;
                exp_cur[(size_t) e] = running;
                running += exp_cnt[(size_t) e];
                uniq_experts.push_back(e);
            }
        }
        const int etok_slot = (pf_etok_ring_++) & (kPfEtokRing - 1);
        int32_t* etok_host = pf_e_tok_host_ + (size_t) etok_slot * (size_t) pf_max_b_ * g.n_used;
        float* ew_host = pf_e_w_host_ + (size_t) etok_slot * (size_t) pf_max_b_ * g.n_used;
        for (int t = 0; t < B; ++t) {
            for (int k = 0; k < g.n_used; ++k) {
                const int idx = t * g.n_used + k;
                const int e = pf_router_ids_host_[idx];
                if (e >= 0 && e < g.n_expert) {
                    const int dst = exp_cur[(size_t) e]++;
                    etok_host[dst] = t;
                    ew_host[dst] = pf_router_weights_host_[idx];
                }
            }
        }
        if (!use_mmq) {
            if (cudaMemcpyAsync(pf_e_tok_ids_, etok_host, (size_t) running * 4, cudaMemcpyHostToDevice, stream_) !=
                    cudaSuccess ||
                cudaMemcpyAsync(pf_e_weights_, ew_host, (size_t) running * 4, cudaMemcpyHostToDevice, stream_) !=
                    cudaSuccess) {
                err = "batched expert assignment upload failed";
                return false;
            }
        }

        const ExpertLayer& el = m_.pack().experts[(size_t) b];
        const uint64_t up_bytes = (uint64_t) g.n_ff_exp * ggml_row_bytes(el.gu_type, g.n_latent);
        const bool use_exl3 = pf_exl3_scratch_ != nullptr && basalt::kernels::cpu::exl3_supported(el.gu_type) &&
                              el.gu_type == el.d_type;

        std::unique_lock<std::mutex> lane(expert_stream->gate());
        const int n_uniq = (int) uniq_experts.size();
        n_uniq_tot += n_uniq;
        for (int start = 0; start < n_uniq; start += max_e_batch) {
            const int cnt_b = std::min(max_e_batch, n_uniq - start);
            ExpertStream::Prepared prepared;
            double tp0 = kPfProf ? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0.0;
            if (!expert_stream->prepare(b, uniq_experts.data() + start, cnt_b, prepared, err)) return false;
            if (kPfProf) {
                t_moe_prep += std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - tp0;
                for (const auto& rr : prepared.refs) if (rr.filling) n_miss_tot++;
            }

            auto exl3_flush_groups = [&](const std::vector<int>& ois) -> bool {
                // EXL3 grouped experts: the same ring-slotted, group-chunked shape as the mmq flush, one launch
                // sequence per chunk; rows written unweighted to pf_mmq_y_ and scatter-accumulated per token.
                int pos_i = 0;
                const int n_ois = (int) ois.size();
                while (pos_i < n_ois) {
                    const int slot = mmq_ring;
                    mmq_ring = (mmq_ring + 1) & (kMmqMetaRing - 1);
                    const void** h_pu = pf_mmq_ptrs_up_host_ + (size_t) slot * kMmqGroupExp;
                    int32_t* h_bd = pf_mmq_bounds_host_ + (size_t) slot * (kMmqGroupExp + 1);
                    int32_t* h_tk = pf_mmq_tok_host_ + (size_t) slot * kMmqGroupRows;
                    float* h_wt = pf_mmq_w_host_ + (size_t) slot * kMmqGroupRows;
                    int32_t* h_ng = pf_exl3_ng_host_ + (size_t) slot * 64;
                    const void** d_pu = pf_mmq_ptrs_up_dev_ + (size_t) slot * kMmqGroupExp;
                    int32_t* d_bd = pf_mmq_bounds_dev_ + (size_t) slot * (kMmqGroupExp + 1);
                    int32_t* d_tk = pf_mmq_tok_dev_ + (size_t) slot * kMmqGroupRows;
                    float* d_wt = pf_mmq_w_dev_ + (size_t) slot * kMmqGroupRows;

                    int gn = 0;
                    int gr = 0;
                    h_bd[0] = 0;
                    while (pos_i < n_ois && gn < kMmqGroupExp) {
                        const int oi = ois[(size_t) pos_i];
                        const int e = uniq_experts[(size_t) (start + oi)];
                        const int m = exp_cnt[(size_t) e];
                        if (gn > 0 && gr + m > kMmqGroupRows) break;
                        const ExpertStream::Ref& ref = prepared.refs[(size_t) oi];
                        const uint8_t* blob = expert_stream->device_blob(ref, stream_, err);
                        if (blob == nullptr) return false;
                        h_pu[gn] = blob;
                        const int off = exp_off[(size_t) e];
                        std::memcpy(h_tk + gr, etok_host + off, (size_t) m * 4);
                        std::memcpy(h_wt + gr, ew_host + off, (size_t) m * 4);
                        gr += m;
                        gn++;
                        h_bd[gn] = gr;
                        pos_i++;
                    }
                    h_ng[0] = gn;
                    if (cudaMemcpyAsync((void*) d_pu, h_pu, (size_t) gn * sizeof(const void*), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                        cudaMemcpyAsync(d_bd, h_bd, (size_t) (gn + 1) * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                        cudaMemcpyAsync(d_tk, h_tk, (size_t) gr * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                        cudaMemcpyAsync(d_wt, h_wt, (size_t) gr * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                        cudaMemcpyAsync(pf_exl3_ng_, h_ng, 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                        err = "EXL3 MoE metadata H2D upload failed";
                        return false;
                    }
                    if (!basalt::kernels::exl3_moe_relu2_grouped(el.gu_type, (size_t) el.blob_bytes,
                                                                 (const unsigned long long*) d_pu, d_bd, pf_exl3_ng_,
                                                                 d_tk, gr, pf_latent_, pf_exl3_scratch_, pf_mmq_y_,
                                                                 g.n_latent, g.n_ff_exp, g.activation_clamp, stream_)) {
                        err = "EXL3 grouped MoE chunk failed";
                        return false;
                    }
                    nk::scatter_accumulate_fp32_atomic(pf_expert_sum_, pf_mmq_y_, d_tk, d_wt, gr, g.n_latent, stream_);
                }
                return true;
            };
            if (use_exl3) {
                std::vector<int> hit_ois, miss_ois;
                hit_ois.reserve((size_t) cnt_b);
                miss_ois.reserve((size_t) cnt_b);
                for (int oi : prepared.order) {
                    if (!prepared.refs[(size_t) oi].filling) hit_ois.push_back(oi);
                    else miss_ois.push_back(oi);
                }
                if (!exl3_flush_groups(hit_ois) || !exl3_flush_groups(miss_ois)) return false;
                for (int oi : prepared.order) {
                    if (!expert_stream->note_use(prepared.refs[(size_t) oi], stream_, err)) return false;
                }
            } else if (use_mmq) {
                // Execute hits first in batched INT8 Tensor-Core MMQ groups while misses DMA on copy_stream,
                // then execute misses in batched MMQ groups.
                auto flush_mmq_group = [&](const std::vector<int>& ois) -> bool {
                    int pos_i = 0;
                    const int n_ois = (int) ois.size();
                    while (pos_i < n_ois) {
                        const int slot = mmq_ring;
                        mmq_ring = (mmq_ring + 1) & (kMmqMetaRing - 1);
                        const void** h_pu = pf_mmq_ptrs_up_host_ + (size_t) slot * kMmqGroupExp;
                        const void** h_pd = pf_mmq_ptrs_dn_host_ + (size_t) slot * kMmqGroupExp;
                        int32_t* h_bd = pf_mmq_bounds_host_ + (size_t) slot * (kMmqGroupExp + 1);
                        int32_t* h_tk = pf_mmq_tok_host_ + (size_t) slot * kMmqGroupRows;
                        float* h_wt = pf_mmq_w_host_ + (size_t) slot * kMmqGroupRows;

                        const void** d_pu = pf_mmq_ptrs_up_dev_ + (size_t) slot * kMmqGroupExp;
                        const void** d_pd = pf_mmq_ptrs_dn_dev_ + (size_t) slot * kMmqGroupExp;
                        int32_t* d_bd = pf_mmq_bounds_dev_ + (size_t) slot * (kMmqGroupExp + 1);
                        int32_t* d_tk = pf_mmq_tok_dev_ + (size_t) slot * kMmqGroupRows;
                        float* d_wt = pf_mmq_w_dev_ + (size_t) slot * kMmqGroupRows;

                        int gn = 0;
                        int gr = 0;
                        int max_m = 0;
                        h_bd[0] = 0;
                        while (pos_i < n_ois && gn < kMmqGroupExp) {
                            const int oi = ois[(size_t) pos_i];
                            const int e = uniq_experts[(size_t) (start + oi)];
                            const int m = exp_cnt[(size_t) e];
                            if (gn > 0 && gr + m > kMmqGroupRows) break;
                            const ExpertStream::Ref& ref = prepared.refs[(size_t) oi];
                            const uint8_t* blob = expert_stream->device_blob(ref, stream_, err);
                            if (blob == nullptr) return false;
                            h_pu[gn] = blob;
                            h_pd[gn] = blob + up_bytes;
                            const int off = exp_off[(size_t) e];
                            std::memcpy(h_tk + gr, etok_host + off, (size_t) m * 4);
                            std::memcpy(h_wt + gr, ew_host + off, (size_t) m * 4);
                            gr += m;
                            if (m > max_m) max_m = m;
                            gn++;
                            h_bd[gn] = gr;
                            pos_i++;
                        }
                        if (cudaMemcpyAsync(d_pu, h_pu, (size_t) gn * sizeof(const void*), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                            cudaMemcpyAsync(d_pd, h_pd, (size_t) gn * sizeof(const void*), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                            cudaMemcpyAsync(d_bd, h_bd, (size_t) (gn + 1) * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                            cudaMemcpyAsync(d_tk, h_tk, (size_t) gr * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                            cudaMemcpyAsync(d_wt, h_wt, (size_t) gr * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                            err = "MMQ MoE metadata H2D upload failed";
                            return false;
                        }
                        mmq::quantize(pf_latent_, d_tk, pf_mmq_xq_, el.gu_type, g.n_latent, g.n_latent, gr, stream_);
                        mmq::Product p_up;
                        p_up.type = el.gu_type;
                        p_up.w_rows = g.n_ff_exp;
                        p_up.w_cols = g.n_latent;
                        p_up.n = gn;
                        p_up.xq = pf_mmq_xq_;
                        p_up.bounds = d_bd;
                        p_up.ids = pf_mmq_ident_;
                        p_up.total_rows = gr;
                        p_up.max_rows = max_m;
                        p_up.dst = pf_mmq_h_;
                        p_up.ld_dst = g.n_ff_exp;
                        p_up.w_ptrs = d_pu;
                        pf_mmq_ctx_->run(p_up, stream_);

                        nk::relu2_f32_inplace(pf_mmq_h_, gr * g.n_ff_exp, g.activation_clamp, stream_);
                        mmq::quantize(pf_mmq_h_, nullptr, pf_mmq_xq_, el.d_type, g.n_ff_exp, g.n_ff_exp, gr, stream_);

                        mmq::Product p_dn;
                        p_dn.type = el.d_type;
                        p_dn.w_rows = g.n_latent;
                        p_dn.w_cols = g.n_ff_exp;
                        p_dn.n = gn;
                        p_dn.xq = pf_mmq_xq_;
                        p_dn.bounds = d_bd;
                        p_dn.ids = pf_mmq_ident_;
                        p_dn.total_rows = gr;
                        p_dn.max_rows = max_m;
                        p_dn.dst = pf_mmq_y_;
                        p_dn.ld_dst = g.n_latent;
                        p_dn.w_ptrs = d_pd;
                        pf_mmq_ctx_->run(p_dn, stream_);

                        nk::scatter_accumulate_fp32_atomic(pf_expert_sum_, pf_mmq_y_, d_tk, d_wt, gr, g.n_latent, stream_);
                    }
                    return true;
                };

                std::vector<int> hit_ois, miss_ois;
                hit_ois.reserve((size_t) cnt_b);
                miss_ois.reserve((size_t) cnt_b);
                for (int oi : prepared.order) {
                    if (!prepared.refs[(size_t) oi].filling) hit_ois.push_back(oi);
                    else miss_ois.push_back(oi);
                }
                if (!flush_mmq_group(hit_ois) || !flush_mmq_group(miss_ois)) return false;
                for (int oi : prepared.order) {
                    if (!expert_stream->note_use(prepared.refs[(size_t) oi], stream_, err)) return false;
                }
            } else {
                for (int oi : prepared.order) {
                    const int e = uniq_experts[(size_t) (start + oi)];
                    const int m = exp_cnt[(size_t) e];
                    const int off = exp_off[(size_t) e];
                    const ExpertStream::Ref& ref = prepared.refs[(size_t) oi];
                    const uint8_t* blob = expert_stream->device_blob(ref, stream_, err);
                    if (blob == nullptr) return false;

                    nk::gather_q8_1_rows(pf_latent_q8_, pf_e_tok_ids_ + off, pf_e_in_q8_, m, g.n_latent >> 5, stream_);
                    basalt::kernels::iq_mmvq(el.gu_type, blob, pf_e_in_q8_, pf_e_h_, g.n_latent, g.n_ff_exp, m, stream_);
                    nk::relu2_quantize_q8_1(pf_e_h_, pf_e_h_q8_, m * g.n_ff_exp, g.activation_clamp, stream_);
                    basalt::kernels::iq_mmvq(el.d_type, blob + up_bytes, pf_e_h_q8_, pf_e_y_, g.n_ff_exp, g.n_latent, m,
                                             stream_);
                    nk::scatter_accumulate_fp32(pf_expert_sum_, pf_e_y_, pf_e_tok_ids_ + off, pf_e_weights_ + off, m,
                                                g.n_latent, stream_);
                    if (!expert_stream->note_use(ref, stream_, err)) return false;
                }
            }
        }
        lane.unlock();
        if (kPfProf) { double tn = pf_now(); t_moe_comp += tn - ts; ts = tn; }

        nk::rmsnorm_f32_batch(pf_expert_sum_, (const uint16_t*) rnorm->ptr, pf_x_q8_, B, g.n_latent, g.rms_eps,
                              stream_);
        nk::q8_0_gemm_batch(up->ptr, pf_x_q8_, nullptr, pf_y_routed_, B, H, g.n_latent, 0, stream_);
        nk::wide_write_batch(pf_streams_, pf_y_routed_, pf_y_shared_, cc.ffn_write, B, H, stream_);
        if (kPfProf) { double tn = pf_now(); t_dense += tn - ts; ts = tn; }
    }

    if (kPfProf) {
        const double tot = t_embd + t_dense + t_gdp + t_dsa + t_moe_comp;
        basalt::log::info("basalt pfprof",
                          "B=%d pos=%lld total=%.1fms (%.1f tok/s) | embd=%.1f dense=%.1f gdp=%.1f dsa=%.1f moe=%.1f (prep_cpu=%.1f) | uniq=%.1f/L miss=%.1f/L",
                          B, (long long) pos0, tot * 1e3, B / std::max(tot, 1e-6),
                          t_embd * 1e3, t_dense * 1e3, t_gdp * 1e3, t_dsa * 1e3,
                          t_moe_comp * 1e3, t_moe_prep * 1e3,
                          (double) n_uniq_tot / 28.0, (double) n_miss_tot / 28.0);
    }
    if (m_.mtp_ready()) {
        if (!ensure_spec_workspace(err)) return false;
        const DevTensor* out_norm = m_.tensor("output_norm.weight");
        if (out_norm == nullptr || out_norm->type != kTypeBf16) {
            err = "MTP prefill sync: output_norm.weight missing";
            return false;
        }
        nk::wide_read_batch(pf_streams_, m_.final_readout(), (const uint16_t*) out_norm->ptr,
                            mtp_pf_h_, nullptr, B, H, g.rms_eps, stream_);
        if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1') {
            cudaStreamSynchronize(stream_);
            uint16_t h0 = 0, s0 = 0;
            cudaMemcpy(&h0, mtp_pf_h_, 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(&s0, pf_streams_, 2, cudaMemcpyDeviceToHost);
            auto b2f = [](uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; };
            basalt::log::info("basalt mtpdbg", "prefill_batch B=%d pos0=%lld: pf_s0=%.4f mtp_h0=%.4f",
                              B, (long long) pos0, b2f(s0), b2f(h0));
        }
        if (!mtp_sync_prefill(tokens, mtp_pf_h_, pos0, B, err)) return false;
    }
    pos_ = pos0 + B;
    return true;
}

}  // namespace basalt::models::nemochonk
