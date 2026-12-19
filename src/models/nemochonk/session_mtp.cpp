// src/models/nemochonk/session_mtp.cpp - batched T=2..8 speculative verification, GDP rollback,
// and native 1-layer repeated MTP drafter (MistralLarge5MTP) for NemoChonk.
#include "models/nemochonk/session.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/nemochonk/cpu_moe.hpp"
#include "models/nemochonk/expert_stream.h"
#include "models/nemochonk/kernels/dsa_decode.h"
#include "models/nemochonk/kernels/gdp_decode.h"
#include "models/nemochonk/kernels/lane_api.hpp"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <mutex>
#include <vector>

namespace basalt::models::nemochonk {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBf16 = 30;

const DevTensor* weight_at(const NemoModel& m, int block, const char* suffix, int64_t rows, int64_t cols,
                           std::string& err) {
    const DevTensor* t = m.tensor(block, suffix);
    const int64_t want = rows * (cols > 0 ? cols : 1) * 2;
    if (t == nullptr || t->ptr == nullptr || t->type != kTypeBf16 || (int64_t) t->bytes != want) {
        err = std::string("blk.") + std::to_string(block) + "." + suffix + ": missing BF16 tensor";
        return nullptr;
    }
    return t;
}

const DevTensor* weight_proj(const NemoModel& m, int block, const char* suffix, int64_t rows, int64_t cols,
                             std::string& err) {
    const DevTensor* t = m.tensor(block, suffix);
    if (t == nullptr || t->ptr == nullptr) {
        err = std::string("blk.") + std::to_string(block) + "." + suffix + ": missing projection";
        return nullptr;
    }
    const uint64_t rb = ggml_row_bytes(t->type, (int) cols);
    if (rb == 0 || t->bytes != (uint64_t) rows * rb) {
        err = std::string("blk.") + std::to_string(block) + "." + suffix + ": unexpected size";
        return nullptr;
    }
    return t;
}

const DevTensor* mtp_w(const NemoModel& m, const char* name, std::string& err) {
    const DevTensor* t = m.mtp_tensor(name);
    if (t == nullptr || t->ptr == nullptr) {
        err = std::string("MTP tensor missing: ") + name;
        return nullptr;
    }
    return t;
}

}  // namespace

bool NemoSession::ensure_spec_workspace(std::string& err) {
    if (spec_ws_ready_) return true;
    if (!ensure_prefill_workspace(err)) return false;

    const Geometry& g = m_.geo();
    const size_t n_gdp = g.topo.gdp_blocks.size();
    const int W = kMaxSpecWindow;
    const int B = kMaxBatchTokens;
    auto alloc_dev = [&](void** p, size_t bytes, const char* what) -> bool {
        if (cudaMalloc(p, bytes) != cudaSuccess) {
            err = std::string("out of VRAM for ") + what;
            return false;
        }
        allocations_.push_back(*p);
        return true;
    };

    if (!alloc_dev((void**) &spec_gdp_state_bak_, n_gdp * kGdpStateBytes, "spec GDP state backup")) return false;
    if (!alloc_dev((void**) &spec_gdp_conv_bak_, n_gdp * kGdpConvBytes, "spec GDP conv backup")) return false;
    if (!alloc_dev((void**) &spec_gdp_qkv_save_, n_gdp * (size_t) W * 16896ull * 2, "spec GDP qkv save")) return false;
    if (!alloc_dev((void**) &spec_gdp_decay_save_, n_gdp * (size_t) W * 24ull * 2, "spec GDP decay save")) return false;
    if (!alloc_dev((void**) &spec_gdp_beta_save_, n_gdp * (size_t) W * 72ull * 2, "spec GDP beta save")) return false;
    if (!alloc_dev((void**) &spec_logits_, (size_t) B * (size_t) g.n_vocab * sizeof(float), "spec logits")) return false;
    if (!alloc_dev((void**) &spec_x_final_, (size_t) B * (size_t) g.n_embd * 2, "spec x_final")) return false;
    if (!alloc_dev((void**) &spec_x_final_q8_, (size_t) B * (size_t) (g.n_embd / 32) * 36, "spec x_final_q8")) return false;
    if (!alloc_dev((void**) &spec_cpu_sum_dev_, (size_t) B * (size_t) g.n_latent * sizeof(float), "spec cpu sum")) return false;
    if (!alloc_dev((void**) &spec_picks_dev_, (size_t) B * sizeof(int32_t), "spec picks")) return false;
    if (!alloc_dev((void**) &spec_exl3_scratch_, basalt::kernels::exl3_relu2_scratch_bytes(
                       basalt::kernels::Relu2ExpertGroupBatch::kMaxPairs, g.n_latent, g.n_ff_exp),
                   "spec EXL3 expert scratch")) return false;

    if (cudaHostAlloc((void**) &spec_latents_host_, (size_t) B * (size_t) g.n_latent * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &spec_cpu_sum_host_, (size_t) kSpecH2DRing * (size_t) B * (size_t) g.n_latent * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &spec_picks_host_, (size_t) B * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        err = "out of pinned host memory for spec staging";
        return false;
    }

    if (m_.mtp_ready()) {
        const size_t max_b = (size_t) std::max(pf_max_b_, W);
        if (!alloc_dev((void**) &mtp_pending_h_, (size_t) g.n_embd * 2, "MTP pending hidden")) return false;
        if (!alloc_dev((void**) &mtp_pf_h_, max_b * (size_t) g.n_embd * 2, "MTP prefill hidden")) return false;
        if (!alloc_dev((void**) &mtp_cat_, (size_t) W * 6144ull * 2, "MTP concat")) return false;
        if (!alloc_dev((void**) &mtp_cat_q8_, (size_t) W * (6144ull / 32) * 36, "MTP concat q8")) return false;
        if (!alloc_dev((void**) &mtp_x_, (size_t) W * 3072ull * 2, "MTP x")) return false;
        if (!alloc_dev((void**) &mtp_res_, (size_t) W * 3072ull * 2, "MTP res")) return false;
        if (!alloc_dev((void**) &mtp_out_, (size_t) W * 3072ull * 2, "MTP out")) return false;
        if (!alloc_dev((void**) &mtp_cur_h_, 3072ull * 2, "MTP cur_h")) return false;
        if (!alloc_dev((void**) &mtp_out_q8_, (3072ull / 32) * 36, "MTP out q8")) return false;
        if (!alloc_dev((void**) &mtp_draft_id_dev_, sizeof(int32_t), "MTP draft id")) return false;
        if (!alloc_dev((void**) &mtp_draft_prob_dev_, sizeof(float), "MTP draft prob")) return false;
        if (cudaHostAlloc((void**) &mtp_draft_id_host_, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &mtp_draft_prob_host_, sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "out of pinned host memory for MTP draft result";
            return false;
        }
    }

    spec_ws_ready_ = true;
    return true;
}

bool NemoSession::verify_batch_window(const int32_t* tokens, int64_t pos0, int T, std::string& err) {
    if (T < 2 || T > kMaxSpecWindow) {
        err = "verify_batch_window: T out of range";
        return false;
    }
    model::DecodeRequest req{};
    req.tokens = tokens;
    req.n_tokens = T;
    req.pos = pos0;
    NemoSession* self = this;
    return forward_multi_batch(&self, &req, 1, err);
}

bool NemoSession::forward_multi_batch(NemoSession* const* sess, const model::DecodeRequest* reqs,
                                      int n_sess, std::string& err) {
    if (sess == nullptr || reqs == nullptr || n_sess < 1 || n_sess > kMaxBatchTokens) {
        err = "forward_multi_batch: invalid session count";
        return false;
    }
    int off[kMaxBatchTokens]{};
    int T = 0;
    for (int s = 0; s < n_sess; ++s) {
        if (sess[s] == nullptr || reqs[s].tokens == nullptr || reqs[s].n_tokens < 1 ||
            reqs[s].n_tokens > kMaxSpecWindow) {
            err = "forward_multi_batch: malformed request";
            return false;
        }
        off[s] = T;
        T += reqs[s].n_tokens;
    }
    if (T < 2 || T > kMaxBatchTokens) {
        err = "forward_multi_batch: total tokens out of range";
        return false;
    }
    if (!ensure_spec_workspace(err)) return false;
    for (int s = 1; s < n_sess; ++s) {
        if (reqs[s].n_tokens > 1 || m_.mtp_ready()) {
            if (!sess[s]->ensure_spec_workspace(err)) return false;
        }
    }

    const Geometry& g = m_.geo();
    const int H = g.n_embd;
    const size_t n_gdp = g.topo.gdp_blocks.size();
    const TensorRef* embd = m_.pack().find("token_embd.weight");
    if (embd == nullptr || embd->type != kTypeBf16 || embd->bytes != (uint64_t) g.n_vocab * H * 2) {
        err = "token_embd.weight is missing from the pack";
        return false;
    }

    // 0. Chain peer sessions' streams onto leader stream_ so their KV/GDP state writes are visible.
    for (int s = 1; s < n_sess; ++s) {
        if (cudaEventRecord(sess[s]->router_done_event_, sess[s]->stream_) != cudaSuccess ||
            cudaStreamWaitEvent(stream_, sess[s]->router_done_event_, 0) != cudaSuccess) {
            err = "multi-batch stream sync in failed";
            return false;
        }
    }

    // 1. Snapshot GDP state + conv state for any session verifying T_s > 1 (for exact rollback if keep < T_s).
    for (int s = 0; s < n_sess; ++s) {
        if (reqs[s].n_tokens > 1) {
            if (cudaMemcpyAsync(sess[s]->spec_gdp_state_bak_, sess[s]->gdp_state_, n_gdp * kGdpStateBytes,
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(sess[s]->spec_gdp_conv_bak_, sess[s]->gdp_conv_state_, n_gdp * kGdpConvBytes,
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                err = "spec GDP state backup failed";
                return false;
            }
        }
    }

    // 2. Read all T embedding rows across all sessions -> H2D -> replicate to 3 wide-residual streams.
    const uint64_t row_bytes = (uint64_t) H * 2;
    const int embd_slot = (pf_embd_ring_++) & (kPfEmbdRing - 1);
    uint16_t* embd_host = pf_embd_host_ + (size_t) embd_slot * (size_t) pf_max_b_ * H;
    int row_idx = 0;
    for (int s = 0; s < n_sess; ++s) {
        for (int t = 0; t < reqs[s].n_tokens; ++t) {
            const int32_t tok = reqs[s].tokens[t];
            if (tok < 0 || (uint64_t) tok >= g.n_vocab) {
                err = "token id out of range";
                return false;
            }
            if (!platform::pread_all(m_.embd_fd(), embd_host + (size_t) row_idx * H, (size_t) row_bytes,
                                     embd->offset + (uint64_t) tok * row_bytes)) {
                err = "cannot read embedding row";
                return false;
            }
            ++row_idx;
        }
    }
    if (cudaMemcpyAsync(pf_embd_, embd_host, (size_t) T * row_bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "spec embedding upload failed";
        return false;
    }
    nk::replicate_embedding_batch(pf_embd_, pf_streams_, T, H, stream_);

    ExpertStream* expert_stream = m_.expert_stream();
    NemoCpuMoePool* cpu_pool = m_.cpu_moe_pool();
    const bool kv_q4 = (m_.cache_format() == CacheFormat::Q4);
    const uint64_t kv_rb = kv_row_bytes(m_.cache_format());

    static const bool kProf = []() {
        const char* v = std::getenv("BASALT_SPEC_PROF");
        return v != nullptr && v[0] == '1';
    }();
    using Clk = std::chrono::steady_clock;
    const auto t_win0 = kProf ? Clk::now() : Clk::time_point{};
    double ms_rsyc = 0.0, ms_gmoe = 0.0, ms_cmoe = 0.0, ms_tail = 0.0;
    int prof_ngpu = 0, prof_ncpu = 0;

    std::array<int, 512> exp_cnt{};
    std::array<int, 512> exp_off{};
    std::array<int, 512> exp_cur{};
    std::vector<int32_t> uniq_experts;
    uniq_experts.reserve(64);

    // 3. All 40 blocks in graph order, reading dense Q8_0 weights ONCE across all T tokens.
    for (int b = 0; b < g.n_blocks; ++b) {
        const Block& block = g.topo.blocks[(size_t) b];
        const NemoModel::ConnectionCoefs& cc = m_.coefs()[(size_t) b];

        const DevTensor* att_norm = weight_at(m_, b, "attention_norm.weight", H, 0, err);
        if (!att_norm) return false;
        nk::wide_read_batch(pf_streams_, cc.att_read, (const uint16_t*) att_norm->ptr, pf_x_mix_,
                            pf_x_q8_, T, H, g.rms_eps, stream_);

        static const bool kSpecCpuMoe = []() {
            const char* v = std::getenv("BASALT_SPEC_CPU_MOE");
            return !(v != nullptr && v[0] == '0' && v[1] == '\0');
        }();
        const bool use_hybrid_cpu = kSpecCpuMoe && block.is_moe() && expert_stream != nullptr &&
                                    expert_stream->is_zero_nvme() && cpu_pool != nullptr;

        if (block.is_moe()) {
            const DevTensor* sc_norm = weight_at(m_, b, "shortcut_moe_pre_norm.weight", H, 0, err);
            const DevTensor* gate = weight_at(m_, b, "gate.weight", g.n_expert, H, err);
            const DevTensor* down = weight_proj(m_, b, "routed_expert_down_proj.weight", g.n_latent, H, err);
            const DevTensor* biases = m_.tensor(b, "router_biases");
            if (!sc_norm || !gate || !down || !biases) return false;
            nk::wide_read_batch(pf_streams_, cc.shortcut_read, (const uint16_t*) sc_norm->ptr, pf_x_short_,
                                pf_x_short_q8_, T, H, g.rms_eps, stream_);
            nk::bf16_gemm_batch((const uint16_t*) gate->ptr, pf_x_short_, pf_router_logits_, nullptr, T, g.n_expert, H,
                                0, stream_);
            k5_router_launch(pf_router_logits_, (const float*) biases->ptr, T, g.n_expert, g.n_used, g.n_expert,
                             g.expert_weights_scale, pf_router_ids_, pf_router_weights_, stream_);
            nk::q8_0_gemm_batch(down->ptr, pf_x_short_q8_, pf_latent_, nullptr, T, g.n_latent, H, 0, stream_);
            basalt::kernels::quantize_q8_1_rows(pf_latent_, T, g.n_latent, pf_latent_q8_, stream_);
            if (cudaEventRecord(router_done_event_, stream_) != cudaSuccess ||
                cudaStreamWaitEvent(control_stream_, router_done_event_, 0) != cudaSuccess ||
                cudaMemcpyAsync(pf_router_ids_host_, pf_router_ids_, (size_t) T * g.n_used * 4,
                                cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
                cudaMemcpyAsync(pf_router_weights_host_, pf_router_weights_, (size_t) T * g.n_used * 4,
                                cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess) {
                err = "spec router async copyback failed";
                return false;
            }
            if (use_hybrid_cpu) {
                if (cudaMemcpyAsync(spec_latents_host_, pf_latent_, (size_t) T * g.n_latent * 4,
                                    cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess) {
                    err = "spec latent async copyback failed";
                    return false;
                }
            }
            if (cudaEventRecord(router_copy_done_event_, control_stream_) != cudaSuccess) {
                err = "spec router event record failed";
                return false;
            }
            (void) cudaStreamQuery(control_stream_);   // WDDM kick
            if (cudaMemsetAsync(pf_expert_sum_, 0, (size_t) T * g.n_latent * 4, stream_) != cudaSuccess) {
                err = "spec expert_sum clear failed";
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

            uint16_t* q_main = pf_dsa_qkv_;
            uint16_t* k_main = q_main + (size_t) T * 4096;
            uint16_t* v_main = k_main + (size_t) T * 256;
            uint16_t* ki_buf = pf_dsa_kw_;
            uint16_t* wp_buf = ki_buf + (size_t) T * 128;

            nk::q8_0_gemm_multi3_bf16_batch(wq->ptr, 4096, wk->ptr, 256, wv->ptr, 256,
                                            pf_x_q8_, q_main, k_main, v_main, T, 3072, stream_);
            bool need_indexer = false;
            for (int s = 0; s < n_sess; ++s) {
                if (reqs[s].pos + reqs[s].n_tokens > kDsaTopK) { need_indexer = true; break; }
            }
            if (need_indexer) {
                nk::layernorm_biased_batch(pf_x_mix_, (const uint16_t*) qin_w->ptr, (const uint16_t*) qin_b->ptr,
                                           nullptr, pf_x_q8_, T, 3072, g.idx_norm_eps, stream_);
                nk::q8_0_gemm_batch(wq_b->ptr, pf_x_q8_, nullptr, pf_dsa_qi_, T, 512, 3072, 0, stream_);
                nk::bf16_gemm_batch((const uint16_t*) idx_wp->ptr, pf_x_mix_, nullptr, wp_buf, T, 4, 3072, 0, stream_);
            }
            nk::bf16_gemm_batch((const uint16_t*) idx_wk->ptr, pf_x_mix_, nullptr, ki_buf, T, 128, 3072, 0, stream_);

            for (int s = 0; s < n_sess; ++s) {
                NemoSession* ss = sess[s];
                const int o = off[s];
                const int Ti = reqs[s].n_tokens;
                const int64_t pos_s = reqs[s].pos;
                uint8_t* layer_idx = ss->indexer_cache_ + (size_t) ord * (size_t) ss->n_pages_ * kDsaIndexPageBytes;
                uint8_t* layer_kv = ss->kv_cache_ + (size_t) ord * (size_t) ss->ctx_ * kv_rb;
                nk::dsa_prefill_prep_batch(k_main + (size_t) o * 256, v_main + (size_t) o * 256,
                                           pf_dsa_qi_ + (size_t) o * 512, ki_buf + (size_t) o * 128,
                                           wp_buf + (size_t) o * 4,
                                           (const uint16_t*) kn_w->ptr, (const uint16_t*) kn_b->ptr,
                                           layer_idx, layer_kv, kv_rb, kv_q4,
                                           pf_dsa_q8_, pf_dsa_wfold_, pf_end_lengths_, pf_tok_to_req_,
                                           pos_s, Ti, stream_);

                const int64_t end_len = pos_s + Ti;
                const int cur_stride = (int) ((end_len + 3) & ~3ll);
                const int attn_splits = end_len <= 128 ? 1 : (end_len <= 512 ? 4 : (end_len <= 1536 ? 8 : 16));
                DsaDecodeParams p{};
                p.q8 = pf_dsa_q8_;
                p.wfold = pf_dsa_wfold_;
                p.indexer_cache = layer_idx;
                p.indexer_block_table = ss->block_table_;
                p.idx_block_table_stride = ss->n_pages_;
                p.q_bf16 = q_main + (size_t) o * 4096;
                p.kv_cache = layer_kv;
                p.kv_block_table = ss->block_table_;
                p.kv_block_table_stride = ss->n_pages_;
                p.kv_page_tokens = kDsaIndexPageTokens;
                p.kv_block_stride_rows = kDsaIndexPageTokens;
                p.kv_row_count = (int) ss->ctx_;
                p.end_lengths = pf_end_lengths_;
                p.token_to_request = pf_tok_to_req_;
                p.n_rows = Ti;
                p.max_seq_len = (int) end_len;
                p.score_stride = cur_stride;
                p.topk_positions = pf_dsa_topk_;
                p.flat_indices = pf_dsa_flat_;
                p.valid_counts = pf_dsa_valid_;
                p.attn_out_bf16 = pf_dsa_attn_ + (size_t) o * 4096;
                p.lse = pf_dsa_lse_;
                p.max_logits = pf_dsa_max_logit_;
                p.workspace = pf_dsa_work_;
                p.workspace_bytes = pf_dsa_work_bytes_;
                p.attention_splits = attn_splits;
                p.use_multi_select = (end_len >= 16384);
                p.kv_q4 = kv_q4;
                if (cudaError_t e = dsa_decode(p, stream_); e != cudaSuccess) {
                    err = std::string("spec/batch DSA decode failed: ") + cudaGetErrorString(e);
                    return false;
                }
            }
            nk::bf16_to_q8_1(pf_dsa_attn_, pf_x_q8_, T * 4096, stream_);
            nk::q8_0_gemm_batch(wo->ptr, pf_x_q8_, nullptr, pf_y_attn_, T, 3072, 4096, 0, stream_);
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

            uint16_t* qkv_buf = (n_sess == 1 && reqs[0].n_tokens > 1)
                                    ? (spec_gdp_qkv_save_ + (size_t) ord * (size_t) kMaxSpecWindow * 16896ull)
                                    : pf_gdp_qkv_;
            uint16_t* dec_buf = (n_sess == 1 && reqs[0].n_tokens > 1)
                                    ? (spec_gdp_decay_save_ + (size_t) ord * (size_t) kMaxSpecWindow * 24ull)
                                    : pf_gdp_decay_;
            uint16_t* bet_buf = (n_sess == 1 && reqs[0].n_tokens > 1)
                                    ? (spec_gdp_beta_save_ + (size_t) ord * (size_t) kMaxSpecWindow * 72ull)
                                    : pf_gdp_beta_;

            nk::q8_0_gemm_multi4_bf16_batch(wq->ptr, 3072, wk->ptr, 9216, wv->ptr, 4608, wgate->ptr, 1536,
                                            pf_x_q8_, qkv_buf, pf_gdp_gate_, T, 3072, stream_);
            nk::bf16_gemm_batch((const uint16_t*) wdecay->ptr, pf_x_mix_, nullptr, dec_buf, T, 24, 3072, 0, stream_);
            nk::bf16_gemm_batch((const uint16_t*) wbeta->ptr, pf_x_mix_, nullptr, bet_buf, T, 72, 3072, 0, stream_);

            for (int s = 0; s < n_sess; ++s) {
                NemoSession* ss = sess[s];
                const int o = off[s];
                const int Ti = reqs[s].n_tokens;
                uint16_t* qkv_s = qkv_buf + (size_t) o * 16896ull;
                uint16_t* dec_s = dec_buf + (size_t) o * 24ull;
                uint16_t* bet_s = bet_buf + (size_t) o * 72ull;
                if (n_sess > 1 && Ti > 1) {
                    uint16_t* dq = ss->spec_gdp_qkv_save_ + (size_t) ord * (size_t) kMaxSpecWindow * 16896ull;
                    uint16_t* dd = ss->spec_gdp_decay_save_ + (size_t) ord * (size_t) kMaxSpecWindow * 24ull;
                    uint16_t* db = ss->spec_gdp_beta_save_ + (size_t) ord * (size_t) kMaxSpecWindow * 72ull;
                    if (cudaMemcpyAsync(dq, qkv_s, (size_t) Ti * 16896ull * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                        cudaMemcpyAsync(dd, dec_s, (size_t) Ti * 24ull * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                        cudaMemcpyAsync(db, bet_s, (size_t) Ti * 72ull * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                        err = "multi-batch GDP rollback save failed";
                        return false;
                    }
                }
                float* state = ss->gdp_state_ + (size_t) ord * (24ull * 64 * 128);
                uint16_t* conv_state = ss->gdp_conv_state_ + (size_t) ord * (16896ull * 3);
                gdp_lane::launch_gdp_prefill_fused(qkv_s, dec_s, bet_s, m_.gdp_a_log(ord), m_.gdp_dt_bias(ord),
                                                   (const uint16_t*) m_.gdp_conv_weights(ord),
                                                   conv_state, state, pf_gdp_rec_ + (size_t) o * 1536ull, Ti, stream_);
            }
            gdp_lane::launch_gdp_output_norm_batch(pf_gdp_rec_, pf_gdp_gate_, (const uint16_t*) onorm->ptr,
                                                   pf_gdp_normed_, T, stream_);
            nk::bf16_to_q8_1(pf_gdp_normed_, pf_x_q8_, T * 1536, stream_);
            nk::q8_0_gemm_batch(wo->ptr, pf_x_q8_, nullptr, pf_y_attn_, T, 3072, 1536, 0, stream_);
        }
        nk::wide_write_batch(pf_streams_, pf_y_attn_, nullptr, cc.att_write, T, H, stream_);

        if (!block.has_ffn()) continue;
        const DevTensor* ffn_norm = weight_at(m_, b, "ffn_norm.weight", H, 0, err);
        if (!ffn_norm) return false;
        nk::wide_read_batch(pf_streams_, cc.ffn_read, (const uint16_t*) ffn_norm->ptr, pf_x_ffn_,
                            pf_x_q8_, T, H, g.rms_eps, stream_);

        if (block.ffn == FfnType::Dense) {
            const DevTensor* w1 = weight_proj(m_, b, "ffn.ffn.w1.weight", 12288, 3072, err);
            const DevTensor* w2 = weight_proj(m_, b, "ffn.ffn.w2.weight", 3072, 12288, err);
            if (!w1 || !w2) return false;
            nk::q8_0_gemm_batch(w1->ptr, pf_x_q8_, pf_ffn_h_, nullptr, T, 12288, 3072, 0, stream_);
            nk::relu2_quantize_q8_1(pf_ffn_h_, pf_x_q8_, T * 12288, g.activation_clamp, stream_);
            nk::q8_0_gemm_batch(w2->ptr, pf_x_q8_, nullptr, pf_y_shared_, T, 3072, 12288, 0, stream_);
            nk::wide_write_batch(pf_streams_, pf_y_shared_, nullptr, cc.ffn_write, T, H, stream_);
            if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1' && b < 5) {
                cudaStreamSynchronize(stream_);
                uint16_t s0 = 0, a0 = 0, sh0 = 0;
                cudaMemcpy(&s0, pf_streams_, 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(&a0, pf_y_attn_, 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(&sh0, pf_y_shared_, 2, cudaMemcpyDeviceToHost);
                auto b2f = [](uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; };
                basalt::log::info("basalt mtpdbg", "blk %d (dense): stream0=%.4f attn0=%.4f sh0=%.4f",
                                  b, b2f(s0), b2f(a0), b2f(sh0));
            }
            continue;
        }

        // MoE FFN: queue shared_experts FIRST so GPU stays busy while CPU syncs router + runs cold experts!
        const DevTensor* sw1 = weight_proj(m_, b, "shared_experts.w1.weight", 4096, 3072, err);
        const DevTensor* sw2 = weight_proj(m_, b, "shared_experts.w2.weight", 3072, 4096, err);
        const DevTensor* rnorm = weight_at(m_, b, "routed_expert_norm.weight", g.n_latent, 0, err);
        const DevTensor* up = weight_proj(m_, b, "routed_expert_up_proj.weight", H, g.n_latent, err);
        if (!sw1 || !sw2 || !rnorm || !up) return false;

        nk::q8_0_gemm_batch(sw1->ptr, pf_x_q8_, pf_ffn_h_, nullptr, T, 4096, 3072, 0, stream_);
        nk::relu2_quantize_q8_1(pf_ffn_h_, pf_x_q8_, T * 4096, g.activation_clamp, stream_);
        nk::q8_0_gemm_batch(sw2->ptr, pf_x_q8_, nullptr, pf_y_shared_, T, 3072, 4096, 0, stream_);
        if (cudaMemsetAsync(pf_expert_sum_, 0, (size_t) T * g.n_latent * sizeof(float), stream_) != cudaSuccess) {
            err = "spec expert sum zeroing failed";
            return false;
        }

        const auto t_rs0 = kProf ? Clk::now() : Clk::time_point{};
        if (cudaEventSynchronize(router_copy_done_event_) != cudaSuccess) {
            err = "spec router copyback sync failed";
            return false;
        }
        if (kProf) ms_rsyc += std::chrono::duration<double, std::milli>(Clk::now() - t_rs0).count();

        exp_cnt.fill(0);
        const int total_pairs = T * g.n_used;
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
        for (int t = 0; t < T; ++t) {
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
        const ExpertLayer& el = m_.pack().experts[(size_t) b];
        const uint64_t up_bytes = (uint64_t) g.n_ff_exp * ggml_row_bytes(el.gu_type, g.n_latent);
        const bool use_exl3 = basalt::kernels::cpu::exl3_supported(el.gu_type) && el.gu_type == el.d_type;
        const int n_uniq = (int) uniq_experts.size();

        auto run_gpu_grouped = [&](const int* idx_list, const ExpertStream::Ref* refs, int n_items) -> bool {
            if (n_items <= 0) return true;
            // Chunk into <=80 experts & <=80 pairs per grouped launch (1 launch for T<=8, 1-2 for T<=16).
            int pos_gi = 0;
            bool grouped_ok = true;
            while (pos_gi < n_items) {
                basalt::kernels::Relu2ExpertGroupBatch gb{};
                int gp = 0;
                const int start_gi = pos_gi;
                while (pos_gi < n_items && gb.n_experts < basalt::kernels::Relu2ExpertGroupBatch::kMaxExperts) {
                    const int oi = idx_list[pos_gi];
                    const int e = uniq_experts[(size_t) oi];
                    const int m = exp_cnt[(size_t) e];
                    const int off_e = exp_off[(size_t) e];
                    if (m > basalt::kernels::Relu2ExpertGroupBatch::kMaxPairs) { grouped_ok = false; break; }
                    if (gp + m > basalt::kernels::Relu2ExpertGroupBatch::kMaxPairs) break;
                    const uint8_t* blob = expert_stream->device_blob(refs[pos_gi], stream_, err);
                    if (blob == nullptr) return false;
                    const int ei = gb.n_experts++;
                    gb.ptr[ei] = blob;
                    gb.start[ei] = (uint8_t) gp;
                    for (int u = 0; u < m; ++u) {
                        gb.tok[gp] = (uint8_t) etok_host[off_e + u];
                        gb.weight[gp] = ew_host[off_e + u];
                        ++gp;
                    }
                    ++pos_gi;
                }
                if (!grouped_ok || gb.n_experts == 0) { grouped_ok = false; break; }
                gb.start[gb.n_experts] = (uint8_t) gp;
                const bool gb_ok = use_exl3
                    ? basalt::kernels::exl3_moe_relu2_gb(el.gu_type, (size_t) el.blob_bytes, gb, pf_latent_,
                                                         spec_exl3_scratch_, pf_expert_sum_, g.n_latent, g.n_ff_exp,
                                                         g.activation_clamp, stream_)
                    : basalt::kernels::iq_moe_relu2_grouped(el.gu_type, el.d_type, gb, pf_latent_q8_,
                                                            pf_e_h_q8_, pf_expert_sum_,
                                                            g.n_latent, g.n_ff_exp, g.activation_clamp, stream_);
                if (!gb_ok) {
                    if (start_gi == 0) { grouped_ok = false; break; }
                    err = "grouped GPU MoE chunk failed";
                    return false;
                }
            }
            if (grouped_ok) {
                for (int gi = 0; gi < n_items; ++gi) {
                    if (!expert_stream->note_use(refs[gi], stream_, err)) return false;
                }
                return true;
            }
            // Fallback for unsupported quant types or >80 pairs.  The iq per-expert path cannot read type 166,
            // and the grouped shape above covers every geometry a verify window routes: reaching it with EXL3 is
            // a chunking defect, not a supported fallback.
            if (use_exl3) {
                err = "EXL3 verify expert chunking fell through to the unsupported per-expert path";
                return false;
            }
            if (cudaMemcpyAsync(pf_e_tok_ids_, etok_host, (size_t) running * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(pf_e_weights_, ew_host, (size_t) running * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                err = "spec expert assignment upload failed";
                return false;
            }
            for (int gi = 0; gi < n_items; ++gi) {
                const int oi = idx_list[gi];
                const int e = uniq_experts[(size_t) oi];
                const int m = exp_cnt[(size_t) e];
                const int off = exp_off[(size_t) e];
                const uint8_t* blob = expert_stream->device_blob(refs[gi], stream_, err);
                if (blob == nullptr) return false;
                nk::gather_q8_1_rows(pf_latent_q8_, pf_e_tok_ids_ + off, pf_e_in_q8_, m, g.n_latent >> 5, stream_);
                basalt::kernels::iq_mmvq(el.gu_type, blob, pf_e_in_q8_, pf_e_h_, g.n_latent, g.n_ff_exp, m, stream_);
                nk::relu2_quantize_q8_1(pf_e_h_, pf_e_h_q8_, m * g.n_ff_exp, g.activation_clamp, stream_);
                basalt::kernels::iq_mmvq(el.d_type, blob + up_bytes, pf_e_h_q8_, pf_e_y_, g.n_ff_exp, g.n_latent, m, stream_);
                nk::scatter_accumulate_fp32(pf_expert_sum_, pf_e_y_, pf_e_tok_ids_ + off, pf_e_weights_ + off, m,
                                            g.n_latent, stream_);
                if (!expert_stream->note_use(refs[gi], stream_, err)) return false;
            }
            return true;
        };

        if (use_hybrid_cpu && n_uniq <= ExpertStream::HybridPlan::kMaxReq &&
            NemoCpuMoePool::supports(el.gu_type, el.d_type)) {
            static const bool kBgPromote = []() {
                const char* v = std::getenv("BASALT_HYBRID_PROMOTE");
                return !(v != nullptr && v[0] == '0' && v[1] == '\0');
            }();
            ExpertStream::HybridPlan hl;
            {
                const auto t_gm0 = kProf ? Clk::now() : Clk::time_point{};
                std::lock_guard<std::mutex> lane(expert_stream->gate());
                if (!expert_stream->lookup_hybrid(b, uniq_experts.data(), n_uniq, hl, kBgPromote, err)) return false;
                if (!run_gpu_grouped(hl.gpu_idx, hl.gpu_refs, hl.n_gpu)) return false;
                if (kProf) ms_gmoe += std::chrono::duration<double, std::milli>(Clk::now() - t_gm0).count();
            }
            if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1' && b == 3) {
                cudaStreamSynchronize(stream_);
                float g_es0 = 0.0f, ey0 = 0.0f, eh0 = 0.0f;
                cudaMemcpy(&g_es0, pf_expert_sum_, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&ey0, pf_e_y_, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&eh0, pf_e_h_, 4, cudaMemcpyDeviceToHost);
                basalt::log::info("basalt mtpdbg",
                                  "blk 3 AFTER GPU (n_gpu=%d n_cpu=%d): lat0=%.4f eh0=%.4f ey0=%.4f esum0=%.4f",
                                  hl.n_gpu, hl.n_cpu, spec_latents_host_[0], eh0, ey0, g_es0);
            }
            (void) cudaStreamQuery(stream_);   // kick WDDM before CPU work!

            // Build batched CPU jobs for all cold RAM misses and evaluate on CCD0 AVX-512!
            CpuBatchExpertJob cjobs[ExpertStream::HybridPlan::kMaxReq];
            int n_cjobs = 0;
            for (int ci = 0; ci < hl.n_cpu; ++ci) {
                const uint8_t* host_blob = hl.cpu_blobs[ci];
                if (host_blob == nullptr) continue;
                const int oi = hl.cpu_idx[ci];
                const int e = uniq_experts[(size_t) oi];
                const int m = exp_cnt[(size_t) e];
                const int off_e = exp_off[(size_t) e];
                if (n_cjobs < ExpertStream::HybridPlan::kMaxReq && m <= CpuBatchExpertJob::kMaxTok) {
                    CpuBatchExpertJob& cj = cjobs[n_cjobs++];
                    cj.blob = host_blob;
                    cj.n_tok = m;
                    for (int u = 0; u < m; ++u) {
                        cj.tok_idx[u] = etok_host[off_e + u];
                        cj.weight[u] = ew_host[off_e + u];
                    }
                }
            }
            if (n_cjobs > 0) {
                const auto t_cm0 = kProf ? Clk::now() : Clk::time_point{};
                prof_ngpu += hl.n_gpu;
                prof_ncpu += n_cjobs;
                const int cpu_slot = (spec_cpu_ring_++) & (kSpecH2DRing - 1);
                float* cpu_sum_slot = spec_cpu_sum_host_ + (size_t) cpu_slot * (size_t) kMaxBatchTokens * g.n_latent;
                if (!cpu_pool->run_batch(el.gu_type, el.d_type, cjobs, n_cjobs,
                                         spec_latents_host_, cpu_sum_slot,
                                         T, g.n_latent, g.n_ff_exp, g.activation_clamp)) {
                    err = "spec hybrid CPU MoE batch failed";
                    return false;
                }
                if (kProf) ms_cmoe += std::chrono::duration<double, std::milli>(Clk::now() - t_cm0).count();
                if (cudaMemcpyAsync(spec_cpu_sum_dev_, cpu_sum_slot, (size_t) T * g.n_latent * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    err = "spec CPU sum H2D upload failed";
                    return false;
                }
                nk::add_f32_inplace(pf_expert_sum_, spec_cpu_sum_dev_, T * g.n_latent, stream_);
                if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1' && b == 3) {
                    cudaStreamSynchronize(stream_);
                    float c_es0 = 0.0f;
                    cudaMemcpy(&c_es0, pf_expert_sum_, 4, cudaMemcpyDeviceToHost);
                    basalt::log::info("basalt mtpdbg",
                                      "blk 3 AFTER CPU (n_cjobs=%d): cpu_sum0=%.4f esum0=%.4f",
                                      n_cjobs, cpu_sum_slot[0], c_es0);
                }
            }
        } else {
            // Fallback: standard GPU expert_stream prepare (e.g. BASALT_SPEC_CPU_MOE=0).
            const auto t_gm0 = kProf ? Clk::now() : Clk::time_point{};
            std::lock_guard<std::mutex> lane(expert_stream->gate());
            ExpertStream::Prepared prepared;
            if (!expert_stream->prepare(b, uniq_experts.data(), n_uniq, prepared, err)) return false;
            prof_ngpu += n_uniq;
            ExpertStream::Ref ordered_refs[80];
            const int n_ord = (int) prepared.order.size();
            if (n_ord <= 80) {
                for (int gi = 0; gi < n_ord; ++gi) ordered_refs[gi] = prepared.refs[(size_t) prepared.order[(size_t) gi]];
                if (!run_gpu_grouped(prepared.order.data(), ordered_refs, n_ord)) return false;
            } else {
                if (cudaMemcpyAsync(pf_e_tok_ids_, etok_host, (size_t) running * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                    cudaMemcpyAsync(pf_e_weights_, ew_host, (size_t) running * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    err = "spec expert assignment upload failed";
                    return false;
                }
                for (int oi : prepared.order) {
                    const int e = uniq_experts[(size_t) oi];
                    const int m = exp_cnt[(size_t) e];
                    const int off = exp_off[(size_t) e];
                    const ExpertStream::Ref& ref = prepared.refs[(size_t) oi];
                    const uint8_t* blob = expert_stream->device_blob(ref, stream_, err);
                    if (blob == nullptr) return false;
                    nk::gather_q8_1_rows(pf_latent_q8_, pf_e_tok_ids_ + off, pf_e_in_q8_, m, g.n_latent >> 5, stream_);
                    basalt::kernels::iq_mmvq(el.gu_type, blob, pf_e_in_q8_, pf_e_h_, g.n_latent, g.n_ff_exp, m, stream_);
                    nk::relu2_quantize_q8_1(pf_e_h_, pf_e_h_q8_, m * g.n_ff_exp, g.activation_clamp, stream_);
                    basalt::kernels::iq_mmvq(el.d_type, blob + up_bytes, pf_e_h_q8_, pf_e_y_, g.n_ff_exp, g.n_latent, m, stream_);
                    nk::scatter_accumulate_fp32(pf_expert_sum_, pf_e_y_, pf_e_tok_ids_ + off, pf_e_weights_ + off, m,
                                                g.n_latent, stream_);
                    if (!expert_stream->note_use(ref, stream_, err)) return false;
                }
            }
            if (kProf) ms_gmoe += std::chrono::duration<double, std::milli>(Clk::now() - t_gm0).count();
        }

        nk::rmsnorm_f32_batch(pf_expert_sum_, (const uint16_t*) rnorm->ptr, pf_latent_q8_, T, g.n_latent,
                              g.rms_eps, stream_);
        nk::q8_0_gemm_batch(up->ptr, pf_latent_q8_, nullptr, pf_y_routed_, T, H, g.n_latent, 0, stream_);
        nk::wide_write_batch(pf_streams_, pf_y_shared_, pf_y_routed_, cc.ffn_write, T, H, stream_);
        if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1' && b < 5) {
            cudaStreamSynchronize(stream_);
            uint16_t s0 = 0, a0 = 0, sh0 = 0, r0 = 0, s1 = 0, a1 = 0;
            float es0 = 0.0f;
            cudaMemcpy(&s0, pf_streams_, 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(&a0, pf_y_attn_, 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(&sh0, pf_y_shared_, 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(&r0, pf_y_routed_, 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(&es0, pf_expert_sum_, 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(&s1, pf_streams_ + (size_t) kStreams * H, 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(&a1, pf_y_attn_ + H, 2, cudaMemcpyDeviceToHost);
            auto b2f = [](uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; };
            basalt::log::info("basalt mtpdbg",
                              "blk %d: s0=%.4f a0=%.4f sh0=%.4f rt0=%.4f es0=%.4f | r1: s1=%.4f a1=%.4f",
                              b, b2f(s0), b2f(a0), b2f(sh0), b2f(r0), es0, b2f(s1), b2f(a1));
        }
    }

    // 4. Final readout + batched LM head across all T rows (reads 0.85 GB output.weight ONCE!).
    const DevTensor* out_norm = m_.tensor("output_norm.weight");
    const DevTensor* out_w = m_.tensor("output.weight");
    if (out_norm == nullptr || out_w == nullptr || out_w->type != kTypeQ8_0) {
        err = "spec verify requires Q8_0 output.weight and output_norm.weight";
        return false;
    }
    nk::wide_read_batch(pf_streams_, m_.final_readout(), (const uint16_t*) out_norm->ptr,
                        spec_x_final_, spec_x_final_q8_, T, H, g.rms_eps, stream_);
    nk::q8_0_gemm_batch(out_w->ptr, spec_x_final_q8_, spec_logits_, nullptr, T, (int) g.n_vocab, H, 0, stream_);

    // Copy each session's final streams (and MTP x_final / spec_logits slices for peers) back.
    for (int s = 0; s < n_sess; ++s) {
        NemoSession* ss = sess[s];
        const int o = off[s];
        const int Ti = reqs[s].n_tokens;
        if (cudaMemcpyAsync(ss->streams_, pf_streams_ + (size_t) (o + Ti - 1) * kStreams * H,
                            (size_t) kStreams * H * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            err = "multi-batch streams copyback failed";
            return false;
        }
        if (s > 0 && m_.mtp_ready() && ss->spec_x_final_ != nullptr) {
            if (cudaMemcpyAsync(ss->spec_x_final_, spec_x_final_ + (size_t) o * H,
                                (size_t) Ti * H * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                err = "multi-batch x_final copyback failed";
                return false;
            }
        }
        if (s > 0 && ss->spec_logits_ != nullptr) {
            if (cudaMemcpyAsync(ss->spec_logits_, spec_logits_ + (size_t) o * (size_t) g.n_vocab,
                                (size_t) Ti * (size_t) g.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                err = "multi-batch logits copyback failed";
                return false;
            }
        }
        if (s > 0 && ss->pf_streams_ != nullptr) {
            // rollback_kept reads rows [0,Ti) of the session's OWN pf_streams_; the multi-batch
            // compute wrote them at [off,off+Ti) of the leader's.  Copy the slice across.
            if (cudaMemcpyAsync(ss->pf_streams_, pf_streams_ + (size_t) o * kStreams * H,
                                (size_t) Ti * kStreams * H * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                err = "multi-batch pf_streams copyback failed";
                return false;
            }
        }
        ss->pos_ = reqs[s].pos + Ti;
    }
    for (int s = 1; s < n_sess; ++s) {
        if (cudaEventRecord(sess[s]->router_done_event_, stream_) != cudaSuccess ||
            cudaStreamWaitEvent(sess[s]->stream_, sess[s]->router_done_event_, 0) != cudaSuccess) {
            err = "multi-batch stream sync out failed";
            return false;
        }
    }
    if (kProf) {
        const auto t_tl0 = Clk::now();
        cudaStreamSynchronize(stream_);
        ms_tail = std::chrono::duration<double, std::milli>(Clk::now() - t_tl0).count();
        const double ms_tot = std::chrono::duration<double, std::milli>(Clk::now() - t_win0).count();
        basalt::log::info("basalt specprof",
                          "batch n=%d T=%d: total=%.2f ms (rsyc=%.2f gmoe=%.2f cmoe=%.2f tail=%.2f | gpu=%d cpu=%d)",
                          n_sess, T, ms_tot, ms_rsyc, ms_gmoe, ms_cmoe, ms_tail, prof_ngpu, prof_ncpu);
    }
    return true;
}

bool NemoSession::rollback_kept(int keep, std::string& err) {
    if (last_win_T_ <= 1 || keep < 1 || keep > last_win_T_) {
        last_win_kept_ = keep;
        return true;
    }
    const Geometry& g = m_.geo();
    const int H = g.n_embd;
    const size_t n_gdp = g.topo.gdp_blocks.size();

    if (keep < last_win_T_) {
        // Restore streams_ from the kept row's post-block-39 wide-residual state.
        if (cudaMemcpyAsync(streams_, pf_streams_ + (size_t) (keep - 1) * kStreams * H,
                            (size_t) kStreams * H * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            err = "rollback streams copy failed";
            return false;
        }
        // Restore pre-window GDP state + replay exact `keep` steps using saved qkv/decay/beta (< 0.15 ms!).
        if (cudaMemcpyAsync(gdp_state_, spec_gdp_state_bak_, n_gdp * kGdpStateBytes,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(gdp_conv_state_, spec_gdp_conv_bak_, n_gdp * kGdpConvBytes,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            err = "rollback GDP restore failed";
            return false;
        }
        for (size_t ord = 0; ord < n_gdp; ++ord) {
            const uint16_t* qkv_s = spec_gdp_qkv_save_ + ord * (size_t) kMaxSpecWindow * 16896ull;
            const uint16_t* dec_s = spec_gdp_decay_save_ + ord * (size_t) kMaxSpecWindow * 24ull;
            const uint16_t* bet_s = spec_gdp_beta_save_ + ord * (size_t) kMaxSpecWindow * 72ull;
            float* state = gdp_state_ + ord * (24ull * 64 * 128);
            uint16_t* conv_state = gdp_conv_state_ + ord * (16896ull * 3);
            gdp_lane::launch_gdp_prefill_fused(qkv_s, dec_s, bet_s, m_.gdp_a_log((int) ord), m_.gdp_dt_bias((int) ord),
                                               (const uint16_t*) m_.gdp_conv_weights((int) ord),
                                               conv_state, state, pf_gdp_rec_, keep, stream_);
        }
        pos_ = last_win_pos_ + keep;
        last_win_T_ = keep;
    }
    last_win_kept_ = keep;
    return true;
}

model::Result NemoSession::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (sessions == nullptr || kept == nullptr || n < 1) return {};
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<NemoSession*>(sessions[i]);
        if (s == nullptr) return {model::Status::Error, "nemochonk: foreign session in decode_kept"};
        core::OnDevice here(s->m_.device());
        std::string err;
        if (!s->rollback_kept(kept[i], err)) return {model::Status::Error, "nemochonk: " + err};
    }
    return {};
}

bool NemoSession::mtp_forward_batch(const int32_t* tokens, const uint16_t* prev_h_bf16, int64_t pos0, int B,
                                    bool need_logits, int32_t* out_id, float* out_prob, std::string& err) {
    if (!m_.mtp_ready() || B < 1 || B > kMaxSpecWindow) {
        err = "mtp_forward_batch: invalid state or B";
        return false;
    }
    if (!ensure_spec_workspace(err)) return false;

    const Geometry& g = m_.geo();
    const int H = g.n_embd;   // 3072
    const TensorRef* embd = m_.pack().find("token_embd.weight");
    if (embd == nullptr) {
        err = "MTP: token_embd.weight missing";
        return false;
    }

    // Lookup all MTP dense weights.
    const DevTensor* norm_e = mtp_w(m_, "mtp_norm_e.weight", err);
    const DevTensor* norm_h = mtp_w(m_, "mtp_norm_h.weight", err);
    const DevTensor* mtp_lin = mtp_w(m_, "mtp_linear.weight", err);
    const DevTensor* mtp_norm = mtp_w(m_, "mtp_norm.weight", err);
    const DevTensor* att_norm = mtp_w(m_, "blk.0.attention_norm.weight", err);
    const DevTensor* ffn_norm = mtp_w(m_, "blk.0.ffn_norm.weight", err);
    const DevTensor* sc_norm = mtp_w(m_, "blk.0.shortcut_moe_pre_norm.weight", err);
    const DevTensor* wq = mtp_w(m_, "blk.0.attention.wq.weight", err);
    const DevTensor* wk = mtp_w(m_, "blk.0.attention.wk.weight", err);
    const DevTensor* wv = mtp_w(m_, "blk.0.attention.wv.weight", err);
    const DevTensor* wo = mtp_w(m_, "blk.0.attention.wo.weight", err);
    const DevTensor* qin_w = mtp_w(m_, "blk.0.attention.indexer.q_input_norm.weight", err);
    const DevTensor* qin_b = mtp_w(m_, "blk.0.attention.indexer.q_input_norm.bias", err);
    const DevTensor* wq_b = mtp_w(m_, "blk.0.attention.indexer.wq_b.weight", err);
    const DevTensor* idx_wk = mtp_w(m_, "blk.0.attention.indexer.wk.weight", err);
    const DevTensor* idx_wp = mtp_w(m_, "blk.0.attention.indexer.weights_proj.weight", err);
    const DevTensor* kn_w = mtp_w(m_, "blk.0.attention.indexer.k_norm.weight", err);
    const DevTensor* kn_b = mtp_w(m_, "blk.0.attention.indexer.k_norm.bias", err);
    const DevTensor* gate = mtp_w(m_, "blk.0.gate.weight", err);
    const DevTensor* biases = mtp_w(m_, "blk.0.router_biases", err);
    const DevTensor* down = mtp_w(m_, "blk.0.routed_expert_down_proj.weight", err);
    const DevTensor* rnorm = mtp_w(m_, "blk.0.routed_expert_norm.weight", err);
    const DevTensor* up = mtp_w(m_, "blk.0.routed_expert_up_proj.weight", err);
    const DevTensor* sw1 = mtp_w(m_, "blk.0.shared_experts.w1.weight", err);
    const DevTensor* sw2 = mtp_w(m_, "blk.0.shared_experts.w2.weight", err);
    if (!norm_e || !norm_h || !mtp_lin || !mtp_norm || !att_norm || !ffn_norm || !sc_norm ||
        !wq || !wk || !wv || !wo || !qin_w || !qin_b || !wq_b || !idx_wk || !idx_wp || !kn_w || !kn_b ||
        !gate || !biases || !down || !rnorm || !up || !sw1 || !sw2)
        return false;

    // 1. Read B token embeddings -> H2D.
    const uint64_t row_bytes = (uint64_t) H * 2;
    const int embd_slot = (pf_embd_ring_++) & (kPfEmbdRing - 1);
    uint16_t* embd_host = pf_embd_host_ + (size_t) embd_slot * (size_t) pf_max_b_ * H;
    for (int t = 0; t < B; ++t) {
        if (tokens[t] < 0 || (uint64_t) tokens[t] >= g.n_vocab) {
            err = "MTP token id out of range";
            return false;
        }
        if (!platform::pread_all(m_.embd_fd(), embd_host + (size_t) t * H, (size_t) row_bytes,
                                 embd->offset + (uint64_t) tokens[t] * row_bytes)) {
            err = "MTP cannot read embedding row";
            return false;
        }
    }
    if (cudaMemcpyAsync(pf_embd_, embd_host, (size_t) B * row_bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "MTP embedding upload failed";
        return false;
    }

    // 2. norm_e(embd) | norm_h(prev_h) -> mtp_cat_[B, 6144] -> mtp_linear -> mtp_x_[B, 3072].
    nk::rmsnorm_bf16_batch(pf_embd_, (const uint16_t*) norm_e->ptr, mtp_cat_, nullptr, B, H, g.rms_eps, stream_, 6144, 0);
    nk::rmsnorm_bf16_batch(prev_h_bf16, (const uint16_t*) norm_h->ptr, mtp_cat_, nullptr, B, H, g.rms_eps, stream_, 6144, H);
    nk::bf16_to_q8_1(mtp_cat_, mtp_cat_q8_, B * 6144, stream_);
    if (B == 1) {
        nk::q8_0_gemv(mtp_lin->ptr, mtp_cat_q8_, nullptr, mtp_x_, H, 6144, stream_);
    } else {
        nk::q8_0_gemm_batch(mtp_lin->ptr, mtp_cat_q8_, nullptr, mtp_x_, B, H, 6144, 0, stream_);
    }

    // 3. Shortcut MoE router + latent launched FIRST from pre-attention residual mtp_x_ so CPU MXFP4 overlaps GPU DSA!
    nk::rmsnorm_bf16_batch(mtp_x_, (const uint16_t*) sc_norm->ptr, pf_x_short_, pf_x_short_q8_, B, H, g.rms_eps, stream_);
    if (B == 1) {
        nk::bf16_gemv_f32_fast((const uint16_t*) gate->ptr, pf_x_short_, pf_router_logits_, g.n_expert, H, stream_);
        nk::q8_0_gemv(down->ptr, pf_x_short_q8_, pf_latent_, nullptr, g.n_latent, H, stream_);
    } else {
        nk::bf16_gemm_batch((const uint16_t*) gate->ptr, pf_x_short_, pf_router_logits_, nullptr, B, g.n_expert, H, 0, stream_);
        nk::q8_0_gemm_batch(down->ptr, pf_x_short_q8_, pf_latent_, nullptr, B, g.n_latent, H, 0, stream_);
    }
    k5_router_launch(pf_router_logits_, (const float*) biases->ptr, B, g.n_expert, g.n_used, g.n_expert,
                     g.expert_weights_scale, pf_router_ids_, pf_router_weights_, stream_);
    if (cudaEventRecord(router_done_event_, stream_) != cudaSuccess ||
        cudaStreamWaitEvent(control_stream_, router_done_event_, 0) != cudaSuccess ||
        cudaMemcpyAsync(pf_router_ids_host_, pf_router_ids_, (size_t) B * g.n_used * 4,
                        cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
        cudaMemcpyAsync(pf_router_weights_host_, pf_router_weights_, (size_t) B * g.n_used * 4,
                        cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
        cudaMemcpyAsync(spec_latents_host_, pf_latent_, (size_t) B * g.n_latent * 4,
                        cudaMemcpyDeviceToHost, control_stream_) != cudaSuccess ||
        cudaEventRecord(router_copy_done_event_, control_stream_) != cudaSuccess) {
        err = "MTP router async copyback failed";
        return false;
    }
    (void) cudaStreamQuery(control_stream_);

    // 4. 1-layer SparseMQA DSA (writing mtp_indexer_cache_ & mtp_kv_cache_ at pos0 .. pos0+B-1).
    nk::rmsnorm_bf16_batch(mtp_x_, (const uint16_t*) att_norm->ptr, pf_x_mix_, pf_x_q8_, B, H, g.rms_eps, stream_);
    uint16_t* q_main = pf_dsa_qkv_;
    uint16_t* k_main = q_main + (size_t) B * 4096;
    uint16_t* v_main = k_main + (size_t) B * 256;
    uint16_t* ki_buf = pf_dsa_kw_;
    uint16_t* wp_buf = ki_buf + (size_t) B * 128;

    const bool need_indexer = (pos0 + B > kDsaTopK);
    if (B == 1) {
        nk::q8_0_gemv_multi3_bf16(wq->ptr, q_main, 4096, wk->ptr, k_main, 256, wv->ptr, v_main, 256,
                                  pf_x_q8_, H, stream_);
        if (need_indexer) {
            nk::layernorm_biased(pf_x_mix_, (const uint16_t*) qin_w->ptr, (const uint16_t*) qin_b->ptr,
                                 dsa_xq_, H, g.idx_norm_eps, stream_);
            nk::bf16_to_q8_1(dsa_xq_, pf_x_q8_, H, stream_);
            nk::q8_0_gemv(wq_b->ptr, pf_x_q8_, nullptr, pf_dsa_qi_, 512, H, stream_);
            nk::bf16_gemv_pair((const uint16_t*) idx_wk->ptr, ki_buf, 128,
                               (const uint16_t*) idx_wp->ptr, wp_buf, 4, pf_x_mix_, H, stream_);
        } else {
            k6_bf16_gemv_launch(idx_wk->ptr, pf_x_mix_, nullptr, ki_buf, 128, H, stream_);
        }
    } else {
        nk::q8_0_gemm_multi3_bf16_batch(wq->ptr, 4096, wk->ptr, 256, wv->ptr, 256,
                                        pf_x_q8_, q_main, k_main, v_main, B, H, stream_);
        if (need_indexer) {
            nk::layernorm_biased_batch(pf_x_mix_, (const uint16_t*) qin_w->ptr, (const uint16_t*) qin_b->ptr,
                                       nullptr, pf_x_q8_, B, H, g.idx_norm_eps, stream_);
            nk::q8_0_gemm_batch(wq_b->ptr, pf_x_q8_, nullptr, pf_dsa_qi_, B, 512, H, 0, stream_);
            nk::bf16_gemm_batch((const uint16_t*) idx_wp->ptr, pf_x_mix_, nullptr, wp_buf, B, 4, H, 0, stream_);
        }
        nk::bf16_gemm_batch((const uint16_t*) idx_wk->ptr, pf_x_mix_, nullptr, ki_buf, B, 128, H, 0, stream_);
    }

    const bool kv_q4 = (m_.cache_format() == CacheFormat::Q4);
    const uint64_t kv_rb = kv_row_bytes(m_.cache_format());
    nk::dsa_prefill_prep_batch(k_main, v_main, pf_dsa_qi_, ki_buf, wp_buf,
                               (const uint16_t*) kn_w->ptr, (const uint16_t*) kn_b->ptr,
                               mtp_indexer_cache_, mtp_kv_cache_, kv_rb, kv_q4,
                               pf_dsa_q8_, pf_dsa_wfold_, pf_end_lengths_, pf_tok_to_req_,
                               pos0, B, stream_);

    const int64_t end_len = pos0 + B;
    const int cur_stride = (int) ((end_len + 3) & ~3ll);
    const int attn_splits = end_len <= 128 ? 1 : (end_len <= 512 ? 4 : (end_len <= 1536 ? 8 : 16));
    DsaDecodeParams dp{};
    dp.q8 = pf_dsa_q8_;
    dp.wfold = pf_dsa_wfold_;
    dp.indexer_cache = mtp_indexer_cache_;
    dp.indexer_block_table = block_table_;
    dp.idx_block_table_stride = n_pages_;
    dp.q_bf16 = q_main;
    dp.kv_cache = mtp_kv_cache_;
    dp.kv_block_table = block_table_;
    dp.kv_block_table_stride = n_pages_;
    dp.kv_page_tokens = kDsaIndexPageTokens;
    dp.kv_block_stride_rows = kDsaIndexPageTokens;
    dp.kv_row_count = (int) ctx_;
    dp.end_lengths = pf_end_lengths_;
    dp.token_to_request = pf_tok_to_req_;
    dp.n_rows = B;
    dp.max_seq_len = (int) end_len;
    dp.score_stride = cur_stride;
    dp.topk_positions = pf_dsa_topk_;
    dp.flat_indices = pf_dsa_flat_;
    dp.valid_counts = pf_dsa_valid_;
    dp.attn_out_bf16 = pf_dsa_attn_;
    dp.lse = pf_dsa_lse_;
    dp.max_logits = pf_dsa_max_logit_;
    dp.workspace = pf_dsa_work_;
    dp.workspace_bytes = pf_dsa_work_bytes_;
    dp.attention_splits = attn_splits;
    dp.use_multi_select = (end_len >= 16384);
    dp.kv_q4 = kv_q4;
    if (cudaError_t pre_e = cudaGetLastError(); pre_e != cudaSuccess) {
        err = std::string("MTP pre-DSA kernel error (pos0=") + std::to_string(pos0) + ", B=" + std::to_string(B) +
              "): " + cudaGetErrorString(pre_e);
        return false;
    }
    if (cudaError_t e = dsa_decode(dp, stream_); e != cudaSuccess) {
        err = std::string("MTP DSA decode failed (pos0=") + std::to_string(pos0) + ", B=" + std::to_string(B) +
              ", end=" + std::to_string(end_len) + ", stride=" + std::to_string(cur_stride) +
              ", ws=" + std::to_string(pf_dsa_work_bytes_) + ", q8=" + std::to_string(dp.q8 != nullptr) +
              ", kv=" + std::to_string(dp.kv_cache != nullptr) + ", idx=" + std::to_string(dp.indexer_cache != nullptr) +
              "): " + cudaGetErrorString(e);
        return false;
    }
    nk::bf16_to_q8_1(pf_dsa_attn_, pf_x_q8_, B * 4096, stream_);
    if (B == 1) {
        nk::q8_0_gemv(wo->ptr, pf_x_q8_, nullptr, pf_y_attn_, H, 4096, stream_);
    } else {
        nk::q8_0_gemm_batch(wo->ptr, pf_x_q8_, nullptr, pf_y_attn_, B, H, 4096, 0, stream_);
    }

    // 5. Post-attention residual + ffn_norm + shared_experts (queued on GPU BEFORE CPU MXFP4 sync!).
    nk::bf16_add_rmsnorm_batch(mtp_x_, pf_y_attn_, nullptr, (const uint16_t*) ffn_norm->ptr,
                               mtp_res_, pf_x_ffn_, pf_x_q8_, B, H, g.rms_eps, stream_);
    if (B == 1) {
        nk::q8_0_gemv_relu2_q8_1(sw1->ptr, pf_x_q8_, pf_ffn_h_, 4096, H, g.activation_clamp, stream_);
        nk::q8_0_gemv(sw2->ptr, pf_ffn_h_, nullptr, pf_y_shared_, H, 4096, stream_);
    } else {
        nk::q8_0_gemm_batch(sw1->ptr, pf_x_q8_, pf_ffn_h_, nullptr, B, 4096, H, 0, stream_);
        nk::relu2_quantize_q8_1(pf_ffn_h_, pf_x_q8_, B * 4096, g.activation_clamp, stream_);
        nk::q8_0_gemm_batch(sw2->ptr, pf_x_q8_, nullptr, pf_y_shared_, B, H, 4096, 0, stream_);
    }
    if (m_.mtp_vram_ready()) {
        basalt::kernels::quantize_q8_1_rows(pf_latent_, B, g.n_latent, pf_latent_q8_, stream_);
    }
    (void) cudaStreamQuery(stream_);   // WDDM kick so GPU DSA + shared_experts run while CPU computes MXFP4!

    // 6. Wait for router+latent D2H -> hybrid GPU VRAM LRU + CCD0 AVX-512 MXFP4 routed experts!
    if (cudaEventSynchronize(router_copy_done_event_) != cudaSuccess) {
        err = "MTP router sync failed";
        return false;
    }
    NemoCpuMoePool* cpu_pool = m_.cpu_moe_pool();
    if (cpu_pool == nullptr) {
        err = "MTP requires NemoCpuMoePool";
        return false;
    }
    const ExpertLayer& mel = m_.pack().mtp_experts;
    const int mtp_cpu_slot = (spec_cpu_ring_++) & (kSpecH2DRing - 1);
    float* mtp_cpu_sum_slot = spec_cpu_sum_host_ + (size_t) mtp_cpu_slot * (size_t) kMaxBatchTokens * g.n_latent;

    // Deduplicate active experts across B tokens (for B=1, up to g.n_used = 10 experts).
    std::array<int, 512> map_idx;
    map_idx.fill(-1);
    int32_t uniq_exp[NemoModel::MtpHybridPlan::kMaxReq];
    struct MtpExpUse {
        int n_tok = 0;
        int tok_idx[CpuBatchExpertJob::kMaxTok]{};
        float weight[CpuBatchExpertJob::kMaxTok]{};
    };
    MtpExpUse uniq_use[NemoModel::MtpHybridPlan::kMaxReq];
    int n_uniq = 0;
    for (int t = 0; t < B; ++t) {
        for (int k = 0; k < g.n_used; ++k) {
            const int idx = t * g.n_used + k;
            const int e = pf_router_ids_host_[idx];
            if (e < 0 || e >= g.n_expert) continue;
            int ui = map_idx[(size_t) e];
            if (ui < 0) {
                if (n_uniq >= NemoModel::MtpHybridPlan::kMaxReq) continue;
                ui = n_uniq++;
                map_idx[(size_t) e] = ui;
                uniq_exp[ui] = e;
                uniq_use[ui].n_tok = 0;
            }
            if (uniq_use[ui].n_tok < CpuBatchExpertJob::kMaxTok) {
                const int u = uniq_use[ui].n_tok++;
                uniq_use[ui].tok_idx[u] = t;
                uniq_use[ui].weight[u] = pf_router_weights_host_[idx];
            }
        }
    }

    NemoModel::MtpHybridPlan plan{};
    m_.mtp_lookup_hybrid(uniq_exp, n_uniq, plan);

    if (plan.n_gpu > 0) {
        if (cudaMemsetAsync(spec_cpu_sum_dev_, 0, (size_t) B * g.n_latent * sizeof(float), stream_) != cudaSuccess) {
            err = "MTP spec_cpu_sum_dev_ zero failed";
            return false;
        }
        const bool mtp_exl3 = basalt::kernels::cpu::exl3_supported(mel.gu_type) && mel.gu_type == mel.d_type;
        auto flush_gb = [&](basalt::kernels::Relu2ExpertGroupBatch& gb, int& gp) -> bool {
            if (gb.n_experts == 0) return true;
            gb.start[gb.n_experts] = (uint8_t) gp;
            const bool ok = mtp_exl3
                ? basalt::kernels::exl3_moe_relu2_gb(mel.gu_type, (size_t) mel.blob_bytes, gb, pf_latent_,
                                                     spec_exl3_scratch_, spec_cpu_sum_dev_, g.n_latent, g.n_ff_exp,
                                                     g.activation_clamp, stream_)
                : basalt::kernels::iq_moe_relu2_grouped(mel.gu_type, mel.d_type, gb, pf_latent_q8_,
                                                        pf_e_h_q8_, spec_cpu_sum_dev_,
                                                        g.n_latent, g.n_ff_exp, g.activation_clamp, stream_);
            if (!ok) {
                err = "MTP grouped expert batch failed";
                return false;
            }
            gb.n_experts = 0;
            gp = 0;
            return true;
        };
        basalt::kernels::Relu2ExpertGroupBatch gb{};
        int gp = 0;
        for (int gi = 0; gi < plan.n_gpu; ++gi) {
            const int ui = plan.gpu_idx[gi];
            const MtpExpUse& use = uniq_use[ui];
            if (use.n_tok <= 0 || plan.gpu_ptrs[gi] == nullptr) continue;
            if (gb.n_experts >= basalt::kernels::Relu2ExpertGroupBatch::kMaxExperts ||
                gp + use.n_tok > basalt::kernels::Relu2ExpertGroupBatch::kMaxPairs) {
                if (!flush_gb(gb, gp)) return false;
            }
            const int ei = gb.n_experts++;
            gb.ptr[ei] = plan.gpu_ptrs[gi];
            gb.start[ei] = (uint8_t) gp;
            for (int u = 0; u < use.n_tok; ++u) {
                gb.tok[gp] = (uint8_t) use.tok_idx[u];
                gb.weight[gp] = use.weight[u];
                ++gp;
            }
        }
        if (!flush_gb(gb, gp)) return false;
        m_.mtp_note_use(plan.gpu_slots, plan.n_gpu, stream_);
        if (plan.n_cpu > 0) (void) cudaStreamQuery(stream_);   // overlap GPU MXFP4 with CPU cold misses!
    }

    if (plan.n_cpu > 0) {
        if (B == 1) {
            CpuExpertJob jobs[16];
            int nj = 0;
            for (int ci = 0; ci < plan.n_cpu; ++ci) {
                const int ui = plan.cpu_idx[ci];
                if (plan.cpu_blobs[ci] != nullptr && uniq_use[ui].n_tok > 0 && nj < 16) {
                    jobs[nj].blob = plan.cpu_blobs[ci];
                    jobs[nj].weight = uniq_use[ui].weight[0];
                    nj++;
                }
            }
            if (!cpu_pool->run(mel.gu_type, mel.d_type, jobs, nj, spec_latents_host_, mtp_cpu_sum_slot,
                               g.n_latent, g.n_ff_exp, g.activation_clamp)) {
                err = "MTP CPU MXFP4 run failed";
                return false;
            }
        } else {
            CpuBatchExpertJob cjobs[NemoModel::MtpHybridPlan::kMaxReq];
            int nj = 0;
            for (int ci = 0; ci < plan.n_cpu; ++ci) {
                const int ui = plan.cpu_idx[ci];
                const MtpExpUse& use = uniq_use[ui];
                if (plan.cpu_blobs[ci] == nullptr || use.n_tok <= 0) continue;
                cjobs[nj].blob = plan.cpu_blobs[ci];
                cjobs[nj].n_tok = use.n_tok;
                for (int u = 0; u < use.n_tok; ++u) {
                    cjobs[nj].tok_idx[u] = use.tok_idx[u];
                    cjobs[nj].weight[u] = use.weight[u];
                }
                ++nj;
            }
            if (!cpu_pool->run_batch(mel.gu_type, mel.d_type, cjobs, nj, spec_latents_host_, mtp_cpu_sum_slot,
                                     B, g.n_latent, g.n_ff_exp, g.activation_clamp)) {
                err = "MTP CPU MXFP4 batch failed";
                return false;
            }
        }

        if (plan.n_gpu == 0) {
            if (cudaMemcpyAsync(spec_cpu_sum_dev_, mtp_cpu_sum_slot, (size_t) B * g.n_latent * sizeof(float),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                err = "MTP CPU sum H2D failed";
                return false;
            }
        } else {
            if (cudaMemcpyAsync(pf_expert_sum_, mtp_cpu_sum_slot, (size_t) B * g.n_latent * sizeof(float),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                err = "MTP CPU sum H2D failed";
                return false;
            }
            nk::add_f32_inplace(spec_cpu_sum_dev_, pf_expert_sum_, B * g.n_latent, stream_);
        }
    } else if (plan.n_gpu == 0) {
        if (cudaMemsetAsync(spec_cpu_sum_dev_, 0, (size_t) B * g.n_latent * sizeof(float), stream_) != cudaSuccess) {
            err = "MTP zero spec_cpu_sum_dev_ failed";
            return false;
        }
    }

    // 7. Routed norm + up projection + final mtp_norm(residual + shared + routed).
    if (B == 1) {
        nk::rmsnorm_f32(spec_cpu_sum_dev_, (const uint16_t*) rnorm->ptr, nullptr, nullptr, g.n_latent,
                        g.rms_eps, stream_, pf_latent_q8_);
        nk::q8_0_gemv(up->ptr, pf_latent_q8_, nullptr, pf_y_routed_, H, g.n_latent, stream_);
    } else {
        nk::rmsnorm_f32_batch(spec_cpu_sum_dev_, (const uint16_t*) rnorm->ptr, pf_latent_q8_, B, g.n_latent,
                              g.rms_eps, stream_);
        nk::q8_0_gemm_batch(up->ptr, pf_latent_q8_, nullptr, pf_y_routed_, B, H, g.n_latent, 0, stream_);
    }
    nk::bf16_add_rmsnorm_batch(mtp_res_, pf_y_shared_, pf_y_routed_, (const uint16_t*) mtp_norm->ptr,
                               nullptr, mtp_out_, (need_logits && B == 1) ? mtp_out_q8_ : nullptr,
                               B, H, g.rms_eps, stream_);

    if (!need_logits) return true;

    // 8. Shared target LM head on the last row -> GPU argmax + softmax max probability!
    const uint16_t* last_h = mtp_out_ + (size_t) (B - 1) * H;
    if (cudaMemcpyAsync(mtp_cur_h_, last_h, (size_t) H * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
        err = "MTP cur_h copy failed";
        return false;
    }
    if (B > 1) {
        nk::bf16_to_q8_1(last_h, mtp_out_q8_, H, stream_);
    }
    const DevTensor* out_w = m_.tensor("output.weight");
    if (out_w == nullptr || out_w->type != kTypeQ8_0) {
        err = "MTP requires Q8_0 output.weight";
        return false;
    }
    nk::q8_0_gemv(out_w->ptr, mtp_out_q8_, logits_, nullptr, (int) g.n_vocab, H, stream_);
    nk::argmax_prob_f32(logits_, (int) g.n_vocab, mtp_draft_id_dev_, mtp_draft_prob_dev_, stream_);
    if (cudaMemcpyAsync(mtp_draft_id_host_, mtp_draft_id_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaMemcpyAsync(mtp_draft_prob_host_, mtp_draft_prob_dev_, sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        !finish_cuda("MTP draft step", err)) {
        return false;
    }
    if (out_id != nullptr) *out_id = *mtp_draft_id_host_;
    if (out_prob != nullptr) *out_prob = *mtp_draft_prob_host_;
    return true;
}

bool NemoSession::mtp_sync_prefill(const int32_t* tokens, const uint16_t* h_bf16, int64_t pos0, int B, std::string& err) {
    if (!m_.mtp_ready() || B <= 0) return true;
    if (!ensure_spec_workspace(err)) return false;
    const int H = m_.geo().n_embd;

    // Flush pending hidden from the previous prefill chunk if contiguous.
    if (mtp_pending_pos_ >= 0 && mtp_pending_pos_ == pos0 - 1) {
        if (!mtp_forward_batch(tokens, mtp_pending_h_, mtp_pending_pos_, 1, false, nullptr, nullptr, err))
            return false;
        mtp_pending_pos_ = -1;
    }

    // Populate MTP KV cache for positions [pos0 .. pos0 + B - 2] using shifted tokens[1 .. B - 1].
    const int n_internal = B - 1;
    int done = 0;
    while (done < n_internal) {
        const int sub = std::min(kMaxSpecWindow, n_internal - done);
        if (!mtp_forward_batch(tokens + done + 1, h_bf16 + (size_t) done * H, pos0 + done, sub,
                               false, nullptr, nullptr, err))
            return false;
        done += sub;
    }

    // Stash the chunk's final hidden state h_{pos0 + B - 1} until token_{pos0 + B} arrives.
    if (cudaMemcpyAsync(mtp_pending_h_, h_bf16 + (size_t) (B - 1) * H, (size_t) H * 2,
                        cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
        err = "MTP pending_h save failed";
        return false;
    }
    mtp_pending_pos_ = pos0 + B - 1;
    return true;
}

model::Result NemoSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    mtp_n_draft_ = 0;
    if (!m_.mtp_ready() || max_window() < 2 || n < 1) return {};
    core::OnDevice here(m_.device());
    std::string err;
    // Callers like `basalt generate` advance `pos` by `a + 1` and call draft_begin() directly without
    // calling decode_kept() or truncate() first. Roll back GDP state here so keep matches `pos - last_win_pos_`.
    if (last_win_pos_ >= 0 && last_win_T_ > 1 && pos >= last_win_pos_ + 1 && pos < last_win_pos_ + last_win_T_) {
        if (!rollback_kept((int) (pos - last_win_pos_), err)) {
            return {model::Status::Error, "nemochonk: " + err};
        }
    }
    if (last_win_pos_ < 0 || last_win_kept_ < 1 || last_win_pos_ + last_win_kept_ != pos) return {};

    const int want = std::min(n, max_window() - 1);

    // 1. If the last prefill token was waiting for the first window's token_0, flush it first.
    if (mtp_pending_pos_ >= 0 && mtp_pending_pos_ == last_win_pos_ - 1) {
        if (!mtp_forward_batch(&last_win_tokens_[0], mtp_pending_h_, mtp_pending_pos_, 1,
                               false, nullptr, nullptr, err)) {
            return {model::Status::Error, "nemochonk: " + err};
        }
        mtp_pending_pos_ = -1;
    }

    // 2. Step 0: feed the `keep` newly committed (next_tok, target_h) pairs into MTP -> draft_0.
    const int keep = last_win_kept_;
    int32_t shifted[kMaxSpecWindow];
    for (int j = 0; j < keep - 1; ++j) shifted[j] = last_win_tokens_[j + 1];
    shifted[keep - 1] = anchor;

    int32_t d0 = 0;
    float p0 = 0.0f;
    if (!mtp_forward_batch(shifted, spec_x_final_, last_win_pos_, keep, true, &d0, &p0, err)) {
        return {model::Status::Error, "nemochonk: " + err};
    }
    mtp_drafts_[0] = d0;
    mtp_confs_[0] = p0;
    mtp_n_draft_ = 1;
    if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1') {
        basalt::log::info("basalt mtpdbg", "draft0 pos=%lld keep=%d anchor=%d -> d0=%d p0=%.4f",
                          (long long) pos, keep, anchor, d0, p0);
    }

    // 3. Steps 1 .. want - 1: repeated 1-layer autoregressive MTP drafting with confidence early-stop.
    static const float kMinConf = []() {
        const char* v = std::getenv("BASALT_MTP_MIN_CONF");
        return (v && v[0]) ? (float) std::atof(v) : 0.25f;
    }();
    for (int s = 1; s < want; ++s) {
        if (mtp_confs_[s - 1] < kMinConf) break;
        const int64_t step_pos = pos - 1 + s;
        if (step_pos >= ctx_) break;
        int32_t ds = 0;
        float ps = 0.0f;
        const int32_t prev_tok = mtp_drafts_[s - 1];
        if (!mtp_forward_batch(&prev_tok, mtp_cur_h_, step_pos, 1, true, &ds, &ps, err)) {
            return {model::Status::Error, "nemochonk: " + err};
        }
        mtp_drafts_[s] = ds;
        mtp_confs_[s] = ps;
        mtp_n_draft_ = s + 1;
    }
    return {};
}

model::Result NemoSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    n = 0;
    if (mtp_n_draft_ <= 0 || max_n <= 0) return {};
    const int lim = std::min(mtp_n_draft_, max_n);
    for (int i = 0; i < lim; ++i) {
        if (need && !need(mtp_confs_, i, lim)) break;
        ids[i] = mtp_drafts_[i];
        if (conf) conf[i] = mtp_confs_[i];
        n = i + 1;
    }
    mtp_n_draft_ = 0;
    return {};
}

}  // namespace basalt::models::nemochonk
