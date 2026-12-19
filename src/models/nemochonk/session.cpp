// src/models/nemochonk/session.cpp - session lifetime, memory geometry, request plumbing and the
// sampler for the width-one NemoChonk forward path.  The block/math implementation is session_forward.cpp.
#include "models/nemochonk/session.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/platform/memory.hpp"
#include "models/nemochonk/expert_stream.h"
#include "models/nemochonk/kernels/lane_api.hpp"

#include "kernels/dsa_decode.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::nemochonk {

namespace {

constexpr size_t kWorkBytes = 2ull << 20;
constexpr int64_t kMaxPositionForIntTables = 0x7fffff00;   // the lane API uses int32 lengths/rows

bool exact_fixed_geometry(const Geometry& g, std::string& err) {
    auto bad = [&](const char* what, int64_t have, int64_t want) {
        err = std::string("nemochonk: ") + what + " is " + std::to_string(have) + "; the validated kernel lanes implement " +
              std::to_string(want);
        return false;
    };
    if (g.n_embd != 3072) return bad("hidden width", g.n_embd, 3072);
    if (g.streams != 3) return bad("wide-residual stream count", g.streams, 3);
    if (g.n_vocab != 262144) return bad("vocabulary", g.n_vocab, 262144);
    if (g.gdp_heads != 24 || g.gdp_key_dim != 128 || g.gdp_value_dim != 64 || g.gdp_householder != 3)
        return bad("GDP geometry", 0, 1);
    if (g.attn_heads != 16 || g.head_dim != 256 || g.idx_heads != 4 || g.idx_dim != 128 || g.idx_top_k != 2048)
        return bad("DSA geometry", 0, 1);
    if (g.n_expert != 512 || g.n_used != 10 || g.n_latent != 768 || g.n_ff_exp != 4096)
        return bad("latent-MoE geometry", 0, 1);
    if (g.topo.gdp_blocks.size() != 32 || g.topo.dsa_blocks.size() != 8 || g.topo.moe_blocks.size() != 28)
        return bad("hybrid topology", (int64_t) g.topo.blocks.size(), 40);
    return true;
}

}  // namespace

NemoSession::~NemoSession() {
    core::OnDevice here(m_.device());
    if (stream_ != nullptr) {
        (void) cudaStreamSynchronize(stream_);
        (void) cudaStreamDestroy(stream_);
    }
    if (control_stream_ != nullptr) {
        (void) cudaStreamSynchronize(control_stream_);
        (void) cudaStreamDestroy(control_stream_);
    }
    if (router_done_event_ != nullptr) (void) cudaEventDestroy(router_done_event_);
    for (cudaEvent_t& ev : pf_pace_ev_)
        if (ev != nullptr) (void) cudaEventDestroy(ev);
    if (router_copy_done_event_ != nullptr) (void) cudaEventDestroy(router_copy_done_event_);
    pf_mmq_ctx_.reset();
    for (auto it = allocations_.rbegin(); it != allocations_.rend(); ++it) cudaFree(*it);
    if (pf_work_ != nullptr) (void) cudaFree(pf_work_);
    if (pf_host_pin_ != nullptr) (void) cudaFreeHost(pf_host_pin_);
    if (router_host_pin_ != nullptr) (void) cudaFreeHost(router_host_pin_);
    if (embd_host_ != nullptr) (void) cudaFreeHost(embd_host_);
    if (spec_latents_host_ != nullptr) (void) cudaFreeHost(spec_latents_host_);
    if (spec_cpu_sum_host_ != nullptr) (void) cudaFreeHost(spec_cpu_sum_host_);
    if (spec_picks_host_ != nullptr) (void) cudaFreeHost(spec_picks_host_);
    if (mtp_draft_id_host_ != nullptr) (void) cudaFreeHost(mtp_draft_id_host_);
    if (mtp_draft_prob_host_ != nullptr) (void) cudaFreeHost(mtp_draft_prob_host_);
    if (expert_host_stage_ != nullptr) platform::free_aligned(expert_host_stage_);
}

bool NemoSession::init(std::string& err) {
    const Pack& pack = m_.pack();
    if (!exact_fixed_geometry(pack.geo, err)) return false;
    return build_forward_plan(pack.geo.topo, plan_, err,
                              [&](const std::string& name) { return pack.find(name) != nullptr; });
}

uint8_t* NemoSession::carve_workspace(size_t bytes) {
    const size_t at = (work_off_ + 255) & ~(size_t) 255;
    if (work_ == nullptr || bytes > kWorkBytes || at > kWorkBytes - bytes) return nullptr;
    work_off_ = at + bytes;
    return work_ + at;
}

bool NemoSession::init_device(std::string& err) {
    if (stream_ != nullptr) return true;
    if (m_.cache_format() != CacheFormat::Fp8 && m_.cache_format() != CacheFormat::Q4) {
        err = "--kv bf16 is not implemented by the width-one NemoChonk integration yet; use --kv fp8 or --kv q4";
        return false;
    }
    core::OnDevice here(m_.device());
    // BASALT_STREAM_FLAGS: the max-running slot lottery mitigation.  On WDDM the stock stream mix (a legacy-
    // synchronizing default stream_ per session) leaves one slot's channel serialized behind the expert-streaming
    // bulk DMA roughly three launches in four: that slot decodes at a third of the speed, prefill included, with
    // every kernel inflated 10-200x in the profiler while the GPU sits 98% busy.  Non-blocking high-priority
    // streams measured clean in every probe (solo and 4-way concurrent), so they are the default; the env var
    // overrides for experiments.  comma-separated tokens: `nonblock`, `hi`, `lo`; `stock` restores the old mix.
    static const unsigned stream_flags = [] {
        unsigned f = 1u | 2u;
        const char* v = std::getenv("BASALT_STREAM_FLAGS");
        if (v != nullptr) {
            f = 0;
            if (strstr(v, "stock") == nullptr) {
                if (strstr(v, "nonblock") != nullptr) f |= 1u;
                if (strstr(v, "hi") != nullptr) f |= 2u;
                if (strstr(v, "lo") != nullptr) f |= 4u;
            }
        }
        return f;
    }();
    int prio = 0;
    bool use_prio = false;
    if ((stream_flags & 6u) != 0) {
        int lo_p = 0, hi_p = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p) == cudaSuccess) {
            prio = (stream_flags & 2u) != 0 ? hi_p : lo_p;
            use_prio = true;
        }
    }
    const unsigned nb = (stream_flags & 1u) != 0 ? cudaStreamNonBlocking : 0u;
    cudaError_t e;
    if (use_prio) {
        e = cudaStreamCreateWithPriority(&stream_, nb, prio);
    } else if (nb != 0) {
        e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    } else {
        e = cudaStreamCreate(&stream_);
    }
    if (e != cudaSuccess) {
        err = std::string("cudaStreamCreate: ") + cudaGetErrorString(e);
        return false;
    }
    cudaError_t ce;
    if (use_prio) {
        ce = cudaStreamCreateWithPriority(&control_stream_, cudaStreamNonBlocking, prio);
    } else {
        ce = cudaStreamCreateWithFlags(&control_stream_, cudaStreamNonBlocking);
    }
    if (ce != cudaSuccess) {
        err = std::string("cudaStreamCreate router copyback stream: ") + cudaGetErrorString(ce);
        return false;
    }
    if (cudaError_t e = cudaEventCreateWithFlags(&router_done_event_, cudaEventDisableTiming); e != cudaSuccess) {
        err = std::string("cudaEventCreate router completion: ") + cudaGetErrorString(e);
        return false;
    }
    if (cudaError_t e = cudaEventCreateWithFlags(&router_copy_done_event_, cudaEventDisableTiming); e != cudaSuccess) {
        err = std::string("cudaEventCreate router copyback completion: ") + cudaGetErrorString(e);
        return false;
    }
    for (cudaEvent_t& ev : pf_pace_ev_) {
        if (cudaError_t e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); e != cudaSuccess) {
            err = std::string("cudaEventCreate prefill pace: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (cudaError_t e = cudaHostAlloc((void**) &router_host_pin_, 4096 + 40 * 768 * sizeof(float), cudaHostAllocDefault); e != cudaSuccess) {
        err = std::string("cudaHostAlloc router copyback staging: ") + cudaGetErrorString(e);
        return false;
    }
    router_ids_host_ = (int32_t*) router_host_pin_;
    router_weights_host_ = (float*) (router_host_pin_ + 64);
    latent_host_ = (float*) (router_host_pin_ + 128);
    cpu_sum_host_ = (float*) (router_host_pin_ + 4096);

    auto alloc = [&](void** p, size_t bytes, const char* what) {
        const cudaError_t e = cudaMalloc(p, bytes);
        if (e != cudaSuccess) {
            err = std::string("out of device memory for ") + what + " (" + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return false;
        }
        allocations_.push_back(*p);
        return true;
    };

    ctx_ = m_.context();
    if (ctx_ <= 0 || ctx_ > kMaxPositionForIntTables) {
        err = "context " + std::to_string(ctx_) + " is outside the width-one DSA lane's int32 table range";
        return false;
    }
    n_pages_ = (int) ((ctx_ + kDsaIndexPageTokens - 1) / kDsaIndexPageTokens);
    score_stride_ = (int) ((ctx_ + 3) & ~3ll);
    dsa_workspace_bytes_ = dsa_decode_workspace_bytes(1, score_stride_, 16);
    const Geometry& g = m_.geo();
    const size_t n_dsa = g.topo.dsa_blocks.size();
    indexer_bytes_ = (uint64_t) n_dsa * n_pages_ * kDsaIndexPageBytes;
    kv_bytes_ = (uint64_t) n_dsa * ctx_ * kv_row_bytes(m_.cache_format());

    gdp_ordinal_.assign((size_t) g.n_blocks, -1);
    dsa_ordinal_.assign((size_t) g.n_blocks, -1);
    for (size_t i = 0; i < g.topo.gdp_blocks.size(); ++i) gdp_ordinal_[(size_t) g.topo.gdp_blocks[i]] = (int) i;
    for (size_t i = 0; i < g.topo.dsa_blocks.size(); ++i) dsa_ordinal_[(size_t) g.topo.dsa_blocks[i]] = (int) i;

    max_expert_blob_bytes_ = 0;
    for (int block : g.topo.moe_blocks) {
        max_expert_blob_bytes_ = std::max(max_expert_blob_bytes_, m_.pack().experts[(size_t) block].blob_bytes);
    }
    if (max_expert_blob_bytes_ == 0) {
        err = "the pack has no valid MoE expert blobs";
        return false;
    }

    if (!alloc((void**) &streams_, (size_t) kStreams * g.n_embd * 2, "the wide-residual streams")) return false;
    if (!alloc((void**) &gdp_state_, (size_t) g.topo.gdp_blocks.size() * kGdpStateBytes, "the GDP recurrent state")) return false;
    if (!alloc((void**) &gdp_conv_state_, (size_t) g.topo.gdp_blocks.size() * kGdpConvBytes, "the GDP convolution state")) return false;
    if (!alloc((void**) &indexer_cache_, (size_t) indexer_bytes_, "the DSA indexer cache")) return false;
    if (!alloc((void**) &kv_cache_, (size_t) kv_bytes_, "the DSA FP8 KV cache")) return false;
    if (m_.mtp_ready()) {
        if (!alloc((void**) &mtp_indexer_cache_, (size_t) n_pages_ * kDsaIndexPageBytes, "the MTP indexer cache")) return false;
        if (!alloc((void**) &mtp_kv_cache_, (size_t) ctx_ * kv_row_bytes(m_.cache_format()), "the MTP KV cache")) return false;
    }
    if (!alloc((void**) &block_table_, (size_t) n_pages_ * sizeof(int32_t), "the cache block table")) return false;
    if (!alloc((void**) &token_to_request_, sizeof(int32_t), "the DSA request map")) return false;
    if (!alloc((void**) &end_length_, sizeof(int32_t), "the DSA causal end")) return false;
    if (!alloc(&dsa_workspace_, dsa_workspace_bytes_, "the DSA workspace")) return false;
    if (!alloc((void**) &work_, kWorkBytes, "the width-one activation workspace")) return false;
    if (!alloc((void**) &expert_blob_dev_, (size_t) max_expert_blob_bytes_, "the expert staging blob")) return false;
    if (!alloc((void**) &logits_, (size_t) g.n_vocab * sizeof(float), "the LM-head logits")) return false;

    auto carve = [&](size_t bytes, void** out, const char* what) {
        *out = carve_workspace(bytes);
        if (*out == nullptr) {
            err = std::string("the width-one activation workspace is too small for ") + what;
            return false;
        }
        return true;
    };
    if (!carve((size_t) g.n_embd * 2, (void**) &embd_row_, "the embedding row")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &x_mix_, "the mixer input")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &x_short_, "the MoE shortcut input")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &x_ffn_, "the FFN input")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &x_final_, "the final hidden")) return false;
    if (!carve((size_t) g.n_embd * 4, (void**) &x_final_f32_, "the widened final hidden")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &y_attn_, "the mixer output")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &y_ffn_, "the FFN output")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &y_shared_, "the shared-expert output")) return false;
    if (!carve((size_t) g.n_embd * 2, (void**) &y_routed_, "the routed-expert output")) return false;

    if (!carve(16896 * 2, (void**) &gdp_raw_qkv_, "the GDP projections")) return false;
    if (!carve(24 * 2, (void**) &gdp_decay_logits_, "the GDP decay logits")) return false;
    if (!carve(72 * 2, (void**) &gdp_beta_logits_, "the GDP beta logits")) return false;
    if (!carve(1536 * 2, (void**) &gdp_rec_out_, "the GDP recurrence output")) return false;
    if (!carve(1536 * 2, (void**) &gdp_gate_, "the GDP output gate")) return false;
    if (!carve(1536 * 2, (void**) &gdp_normed_, "the GDP normed output")) return false;

    if (!carve(4608 * 2, (void**) &dsa_qkv_, "the DSA projections")) return false;
    if (!carve(3072 * 2, (void**) &dsa_xq_, "the indexer input norm")) return false;
    if (!carve(512 * 2, (void**) &dsa_qi_, "the indexer query")) return false;
    if (!carve(132 * 2, (void**) &dsa_kw_, "the indexer key/head weights")) return false;
    if (!carve(32 * 128, (void**) &dsa_q8_, "the quantized indexer query")) return false;
    if (!carve(32 * 4, (void**) &dsa_wfold_, "the folded indexer weights")) return false;
    if (!carve(4096 * 2, (void**) &dsa_attn_, "the sparse-attention output")) return false;
    if (!carve(kDsaTopK * 4, (void**) &dsa_topk_, "the indexer top-k positions")) return false;
    if (!carve(kDsaTopK * 4, (void**) &dsa_flat_, "the flat sparse rows")) return false;
    if (!carve(4, (void**) &dsa_valid_, "the sparse-row count")) return false;
    if (!carve(4, (void**) &dsa_lse_, "the attention LSE")) return false;
    if (!carve(4, (void**) &dsa_max_logit_, "the attention max-logit")) return false;

    if (!carve(512 * 4, (void**) &router_logits_, "the router logits")) return false;
    if (!carve(10 * 4, (void**) &router_ids_, "the router ids")) return false;
    if (!carve(10 * 4, (void**) &router_weights_, "the router weights")) return false;
    if (!carve(768 * 4, (void**) &latent_, "the MoE latent")) return false;
    if (!carve(768 * 4, (void**) &expert_sum_, "the routed expert sum")) return false;
    if (!carve(768 * 4, (void**) &cpu_expert_sum_, "the hybrid CPU routed expert sum")) return false;
    if (!carve(4096 * 4, (void**) &expert_h_, "one expert activation")) return false;
    if (!carve(768 * 4, (void**) &expert_y_, "one expert output")) return false;
    if (!carve((size_t) g.n_used * 768 * 4, (void**) &expert_y_all_, "the independent expert outputs")) return false;
    if (!carve(768 * 4, (void**) &latent_normed_, "the normed routed output")) return false;
    if (!carve((12288 / 32) * 36, (void**) &x_q8_1_, "the q8_1 quantized activation buffer")) return false;
    if (!carve((3072 / 32) * 36, (void**) &x_short_q8_1_, "the q8_1 shortcut activation buffer")) return false;
    if (!carve((768 / 32) * 36, (void**) &latent_q8_1_, "the q8_1 quantized latent buffer")) return false;
    if (!carve((size_t) g.n_used * (4096 / 32) * 36, (void**) &moe_h_q8_1_, "the batched MoE q8_1 hidden buffer")) return false;
    if (!carve(basalt::kernels::exl3_relu2_scratch_bytes(g.n_used > 10 ? g.n_used : 10, g.n_latent, g.n_ff_exp),
               (void**) &exl3_scratch_, "the EXL3 MoE batch scratch")) return false;
    if (!carve(12288 * 4, (void**) &dense_tmp_f32_, "the dense fp32 output scratch")) return false;

    if (!carve(12288 * 4, (void**) &ffn_h_pre_, "the dense FFN hidden preactivation")) return false;
    if (!carve(12288 * 2, (void**) &ffn_h_bf16_, "the dense FFN hidden")) return false;
    if (!carve(12288 * 4, (void**) &ffn_act_pre_, "the dense FFN activation pre-rounding")) return false;
    if (!carve(12288 * 2, (void**) &ffn_act_bf16_, "the dense FFN activation")) return false;
    if (!carve(3072 * 4, (void**) &ffn_y_pre_, "the dense FFN output pre-rounding")) return false;
    if (!carve(4, (void**) &pick_dev_, "the sampled token")) return false;
    if (!carve((size_t) history_cap_ * 4, (void**) &history_dev_, "the sampler penalty history")) return false;

    if (cudaHostAlloc((void**) &embd_host_, (size_t) g.n_embd * 2, cudaHostAllocDefault) != cudaSuccess) {
        err = "out of pinned host memory for the embedding staging row";
        return false;
    }
    expert_host_stage_ = (uint8_t*) platform::alloc_aligned((size_t) max_expert_blob_bytes_, 4096);
    if (expert_host_stage_ == nullptr) {
        err = "out of host memory for the expert staging row";
        return false;
    }

    std::vector<int32_t> table((size_t) n_pages_);
    for (int i = 0; i < n_pages_; ++i) table[(size_t) i] = i;
    if (cudaMemcpy(block_table_, table.data(), table.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(token_to_request_, 0, 4) != cudaSuccess) {
        err = "the cache block-table initialization failed";
        return false;
    }
    if (cudaMemset(streams_, 0, (size_t) kStreams * g.n_embd * 2) != cudaSuccess ||
        cudaMemset(gdp_state_, 0, (size_t) g.topo.gdp_blocks.size() * kGdpStateBytes) != cudaSuccess ||
        cudaMemset(gdp_conv_state_, 0, (size_t) g.topo.gdp_blocks.size() * kGdpConvBytes) != cudaSuccess ||
        cudaMemset(indexer_cache_, 0, (size_t) indexer_bytes_) != cudaSuccess ||
        cudaMemset(kv_cache_, 0, (size_t) kv_bytes_) != cudaSuccess) {
        err = "the session state initialization failed";
        return false;
    }
    if (m_.mtp_ready()) {
        if (cudaMemset(mtp_indexer_cache_, 0, (size_t) n_pages_ * kDsaIndexPageBytes) != cudaSuccess ||
            cudaMemset(mtp_kv_cache_, 0, (size_t) ctx_ * kv_row_bytes(m_.cache_format())) != cudaSuccess) {
            err = "the MTP cache initialization failed";
            return false;
        }
    }

    for (int block : g.topo.moe_blocks) {
        const ExpertLayer& el = m_.pack().experts[(size_t) block];
        if (el.gu_type == 39 && el.d_type == 39 && el.blob_bytes != K2_EXPERT_BLOB_BYTES_CONST) {
            err = "the pack's MXFP4 expert blob size does not match the validated K2 kernel geometry";
            return false;
        }
    }

    if (!kernels::sampler_wide_reserve(g.n_vocab, stream_)) {
        basalt::log::warn("basalt nemochonk", "cannot reserve the wide sampler workspace; wide top-k sampling may refuse");
    }
    if (!finish_cuda("session initialization", err)) return false;
    pos_ = 0;
    return true;
}

bool NemoSession::finish_cuda(const char* what, std::string& err) {
    const cudaError_t e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) {
        err = std::string(what) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + ")";
        return false;
    }
    const cudaError_t launch = cudaGetLastError();
    if (launch != cudaSuccess) {
        err = std::string(what) + " kernel launch: " + cudaGetErrorString(launch) + " (code " +
              std::to_string((int) launch) + ")";
        return false;
    }
    return true;
}

bool NemoSession::reset_state(std::string& err) {
    core::OnDevice here(m_.device());
    const Geometry& g = m_.geo();
    if (cudaMemsetAsync(streams_, 0, (size_t) kStreams * g.n_embd * 2, stream_) != cudaSuccess ||
        cudaMemsetAsync(gdp_state_, 0, (size_t) g.topo.gdp_blocks.size() * kGdpStateBytes, stream_) != cudaSuccess ||
        cudaMemsetAsync(gdp_conv_state_, 0, (size_t) g.topo.gdp_blocks.size() * kGdpConvBytes, stream_) != cudaSuccess) {
        err = "the running-state reset could not be queued";
        return false;
    }
    // The DSA caches are not cleared: every causal read is bounded by end_length and positions are rewritten
    // before use, so bytes beyond the current end are unreachable.  This keeps a new conversation from paying a
    // full-context memset.  The recurrent/convolution state has no such length mask and is always zeroed.
    pos_ = 0;
    mtp_pending_pos_ = -1;
    mtp_n_draft_ = 0;
    last_win_pos_ = -1;
    last_win_T_ = 0;
    last_win_kept_ = 0;
    return true;
}

bool NemoSession::accept_position(int64_t pos, std::string& err) {
    if (pos == 0) return reset_state(err);
    if (pos < pos_ && last_win_pos_ >= 0 && last_win_T_ > 1 &&
        pos >= last_win_pos_ + 1 && pos < last_win_pos_ + last_win_T_) {
        return rollback_kept((int) (pos - last_win_pos_), err);
    }
    if (pos != pos_) {
        err = "the width-one session is sequential: request starts at position " + std::to_string(pos) +
              " but the next committed position is " + std::to_string(pos_) +
              " (rewind/KV-reuse checkpoints are not implemented in this integration)";
        return false;
    }
    return true;
}

bool NemoSession::sample_row(const model::DecodeRequest& r, int row, int32_t& token, std::string& err) {
    kernels::SamplerParams p;
    if (r.sampling != nullptr) p = *r.sampling;
    else {
        p.greedy = true;
        p.temperature = 0.0f;
    }
    if (bias_active_) p.logit_bias = bias_dev_;
    // This session drafts nothing: the shared sampler's speculative inputs are always absent.
    p.n_drawn = 0;
    p.drafts = nullptr;
    p.q_ids = nullptr;
    p.q_p = nullptr;
    p.q_n = 0;
    p.counter += (uint64_t) row;

    int hlen = 0;
    if (p.penalty_last_n > 0) {
        if (r.history == nullptr || r.history_len <= 0) {
            err = "the sampling penalties need the request's token history";
            return false;
        }
        hlen = std::min(r.history_len, history_cap_);
        const int32_t* src = r.history + (size_t) row * (size_t) r.history_len + (r.history_len - hlen);
        if (cudaMemcpyAsync(history_dev_, src, (size_t) hlen * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the sampler penalty-history upload failed";
            return false;
        }
    }
    const bool narrow = kernels::sampler_list_len(p.top_k, (int) m_.geo().n_vocab) <= kernels::kSamplerNarrowMax;
    if (!p.greedy && p.temperature > 0.0f && !narrow &&
        !kernels::sampler_wide_reserve((int) m_.geo().n_vocab, stream_)) {
        err = "out of device memory for the wide sampler";
        return false;
    }
    kernels::sample_tokens(logits_, 1, (int) m_.geo().n_vocab, hlen > 0 ? history_dev_ : nullptr, hlen, p,
                           pick_dev_, stream_);
    if (cudaMemcpyAsync(&token, pick_dev_, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        err = "the sampled-token copy could not be queued";
        return false;
    }
    return finish_cuda("sampling", err);
}

model::Result NemoSession::decode_window(const model::DecodeRequest& r) {
    if (r.tokens == nullptr || r.n_tokens < 1) return {model::Status::Refused, "nemochonk: an empty decode window"};
    if (r.pos < 0 || r.pos + r.n_tokens > ctx_) return {model::Status::Refused, "nemochonk: the decode window leaves the context"};
    std::string err;
    if (r.sampling != nullptr) {
        last_sp_ = *r.sampling;
        have_sp_ = true;
    }
    core::OnDevice here(m_.device());
    if (!accept_position(r.pos, err)) return {model::Status::Error, "nemochonk: " + err};

    // Fast batched speculative verify path for T = 2..kMaxSpecWindow (reads 4.51 GB dense Q8_0 + LM head ONCE!).
    if (r.n_tokens >= 2 && r.n_tokens <= kMaxSpecWindow && m_.spec() >= 2 &&
        m_.expert_stream() != nullptr && m_.expert_stream()->enabled()) {
        const int T = r.n_tokens;
        const DevTensor* probe_w = m_.tensor(0, "attention.wq.weight");
        const int first_moe = m_.geo().topo.moe_blocks.front();
        const ExpertLayer& probe_el = m_.pack().experts[(size_t) first_moe];
        if (probe_w != nullptr && probe_w->type == 8 && probe_el.gu_type != 39 && probe_el.d_type != 39) {
            if (!verify_batch_window(r.tokens, r.pos, T, err))
                return {model::Status::Error, "nemochonk: " + err};

            const int n_vocab = (int) m_.geo().n_vocab;
            kernels::SamplerParams p;
            if (r.sampling != nullptr) p = *r.sampling;
            else {
                p.greedy = true;
                p.temperature = 0.0f;
            }
            if (bias_active_) p.logit_bias = bias_dev_;
            p.n_drawn = 0;
            p.drafts = nullptr;
            p.q_ids = nullptr;
            p.q_p = nullptr;
            p.q_n = 0;
            const bool narrow = kernels::sampler_list_len(p.top_k, n_vocab) <= kernels::kSamplerNarrowMax;
            if (!p.greedy && p.temperature > 0.0f && !narrow &&
                !kernels::sampler_wide_reserve(n_vocab, stream_)) {
                return {model::Status::Error, "nemochonk: out of device memory for the wide sampler"};
            }
            const int hlen = (r.history != nullptr && r.history_len > 0) ? r.history_len : 0;
            if (hlen == 0) {
                kernels::sample_tokens(spec_logits_, T, n_vocab, nullptr, 0, p, spec_picks_dev_, stream_);
            } else {
                if (hlen > history_cap_) {
                    return {model::Status::Error, "nemochonk: penalty history exceeds buffer"};
                }
                for (int row = 0; row < T; ++row) {
                    kernels::SamplerParams pr = p;
                    pr.counter += (uint64_t) row;
                    if (cudaMemcpyAsync(history_dev_, r.history + (size_t) row * (size_t) hlen,
                                        (size_t) hlen * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                        return {model::Status::Error, "nemochonk: spec history upload failed"};
                    }
                    kernels::sample_tokens(spec_logits_ + (size_t) row * (size_t) n_vocab, 1, n_vocab,
                                           history_dev_, hlen, pr, spec_picks_dev_ + row, stream_);
                }
            }
            if (cudaMemcpyAsync(spec_picks_host_, spec_picks_dev_, (size_t) T * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: spec picks copyback failed"};
            }
            if (r.logits != nullptr) {
                if (cudaMemcpyAsync(r.logits, spec_logits_ + (size_t) (T - 1) * (size_t) n_vocab,
                                    (size_t) n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                    return {model::Status::Error, "nemochonk: spec logits copyback failed"};
                }
            }
            if (!finish_cuda("spec verify window", err)) return {model::Status::Error, "nemochonk: " + err};

            if (r.row_tokens != nullptr) {
                for (int i = 0; i < T; ++i) r.row_tokens[i] = spec_picks_host_[i];
            }
            if (r.next_token != nullptr) *r.next_token = spec_picks_host_[T - 1];
            if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1') {
                float lg[4]{};
                cudaMemcpy(lg, spec_logits_, sizeof(lg), cudaMemcpyDeviceToHost);
                basalt::log::info("basalt mtpdbg", "verify T=%d pos=%lld toks=[%d,%d] -> picks=[%d,%d] lg0=[%.3f,%.3f,%.3f,%.3f]",
                                  T, (long long) r.pos, r.tokens[0], r.tokens[1],
                                  spec_picks_host_[0], spec_picks_host_[1], lg[0], lg[1], lg[2], lg[3]);
            }

            last_win_pos_ = r.pos;
            last_win_spec_ = true;
            last_win_T_ = T;
            last_win_kept_ = T;
            for (int i = 0; i < T; ++i) last_win_tokens_[i] = r.tokens[i];
            return {};
        }
    }

    bool synced = false;
    std::vector<int32_t> picks((size_t) r.n_tokens, -1);
    for (int i = 0; i < r.n_tokens; ++i) {
        const bool last = i + 1 == r.n_tokens;
        const bool want_pick = r.row_tokens != nullptr || (last && r.next_token != nullptr);
        const bool want_logits = last && r.logits != nullptr;
        synced = false;
        if (!forward_token(r.tokens[i], r.pos + i, want_pick || want_logits, err))
            return {model::Status::Error, "nemochonk: " + err};
        if (m_.mtp_ready() && r.n_tokens == 1) {
            if (!ensure_spec_workspace(err)) return {model::Status::Error, "nemochonk: " + err};
            if (cudaMemcpyAsync(spec_x_final_, x_final_, (size_t) m_.geo().n_embd * 2,
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: failed to save x_final for MTP"};
            }
        }
        if (want_pick) {
            if (!sample_row(r, i, picks[(size_t) i], err)) return {model::Status::Error, "nemochonk: " + err};
            if (r.row_tokens != nullptr) r.row_tokens[i] = picks[(size_t) i];
            synced = true;
            if (const char* d = std::getenv("BASALT_MTP_DEBUG"); d && d[0] == '1') {
                float lg[4]{};
                cudaMemcpy(lg, logits_, sizeof(lg), cudaMemcpyDeviceToHost);
                basalt::log::info("basalt mtpdbg", "T=1 pos=%lld tok=%d -> pick=%d logits=[%.3f, %.3f, %.3f, %.3f]",
                                  (long long) (r.pos + i), r.tokens[i], picks[(size_t) i], lg[0], lg[1], lg[2], lg[3]);
            }
        }
        if (want_logits) {
            if (cudaMemcpyAsync(r.logits, logits_, (size_t) m_.geo().n_vocab * sizeof(float), cudaMemcpyDeviceToHost,
                                stream_) != cudaSuccess ||
                !finish_cuda("the logits copy", err))
                return {model::Status::Error, "nemochonk: " + (err.empty() ? "the logits copy could not be queued" : err)};
            synced = true;
        }
    }
    if (r.next_token != nullptr) *r.next_token = picks[(size_t) r.n_tokens - 1];
    if (!synced && !finish_cuda("decode window", err)) return {model::Status::Error, "nemochonk: " + err};
    last_win_pos_ = r.pos;
    // The per-token loop keeps only the final row's logits (logits_ is rewritten every row), so no
    // multi-row logits survive this path at all: spec=false maps row 0 (the only resamplable row of
    // a T=1 window) to logits_, and any later row of a wider window errors honestly instead of
    // reading stale rows.
    last_win_spec_ = false;
    last_win_T_ = r.n_tokens;
    last_win_kept_ = r.n_tokens;
    for (int i = 0; i < std::min(r.n_tokens, kMaxSpecWindow); ++i) last_win_tokens_[i] = r.tokens[i];
    return {};
}

model::Result NemoSession::decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) {
    if (sessions == nullptr || reqs == nullptr || n < 1) {
        return {model::Status::Refused, "nemochonk: malformed decode_batch"};
    }
    if (n == 1) {
        if (sessions[0] == nullptr) return {model::Status::Error, "nemochonk: null session in decode_batch"};
        return sessions[0]->decode_window(reqs[0]);
    }

    // True batched multi-session fast path: one dense-weight read across all rows of all sessions.
    int total_t = 0;
    bool fast = m_.spec() >= 2 && m_.expert_stream() != nullptr && m_.expert_stream()->enabled();
    std::vector<NemoSession*> ss((size_t) n, nullptr);
    for (int i = 0; i < n; ++i) {
        ss[(size_t) i] = dynamic_cast<NemoSession*>(sessions[i]);
        const model::DecodeRequest& r = reqs[i];
        if (ss[(size_t) i] == nullptr || r.tokens == nullptr || r.n_tokens < 1 || r.n_tokens > kMaxSpecWindow ||
            r.pos < 0 || r.pos + r.n_tokens > ss[(size_t) i]->ctx_) {
            fast = false;
            break;
        }
        total_t += r.n_tokens;
    }
    if (fast && total_t >= 2 && total_t <= kMaxBatchTokens) {
        const DevTensor* probe_w = m_.tensor(0, "attention.wq.weight");
        const int first_moe = m_.geo().topo.moe_blocks.front();
        const ExpertLayer& probe_el = m_.pack().experts[(size_t) first_moe];
        fast = probe_w != nullptr && probe_w->type == 8 && probe_el.gu_type != 39 && probe_el.d_type != 39;
    } else {
        fast = false;
    }
    if (!fast) {
        // Fallback: sequential per-session windows (foreign sessions, oversized rows, or spec unavailable).
        for (int i = 0; i < n; ++i) {
            if (sessions[i] == nullptr) return {model::Status::Error, "nemochonk: null session in decode_batch"};
            const model::Result r = sessions[i]->decode_window(reqs[i]);
            if (!r.ok()) return r;
        }
        return {};
    }

    std::string err;
    core::OnDevice here(m_.device());
    for (int i = 0; i < n; ++i) {
        if (!ss[(size_t) i]->accept_position(reqs[i].pos, err)) return {model::Status::Error, "nemochonk: " + err};
    }
    if (!forward_multi_batch(ss.data(), reqs, n, err)) return {model::Status::Error, "nemochonk: " + err};

    // Per-session sampling over the leader's spec_logits_ rows (they are contiguous per session).
    const int n_vocab = (int) m_.geo().n_vocab;
    int off = 0;
    for (int i = 0; i < n; ++i) {
        const model::DecodeRequest& r = reqs[i];
        const int Ti = r.n_tokens;
        kernels::SamplerParams p;
        if (r.sampling != nullptr) {
            p = *r.sampling;
            if (ss[(size_t) i] != nullptr) {
                ss[(size_t) i]->last_sp_ = *r.sampling;
                ss[(size_t) i]->have_sp_ = true;
            }
        }
        else {
            p.greedy = true;
            p.temperature = 0.0f;
        }
        if (ss[(size_t) i] != nullptr && ss[(size_t) i]->bias_active_) p.logit_bias = ss[(size_t) i]->bias_dev_;
        p.n_drawn = 0;
        p.drafts = nullptr;
        p.q_ids = nullptr;
        p.q_p = nullptr;
        p.q_n = 0;
        const bool narrow = kernels::sampler_list_len(p.top_k, n_vocab) <= kernels::kSamplerNarrowMax;
        if (!p.greedy && p.temperature > 0.0f && !narrow &&
            !kernels::sampler_wide_reserve(n_vocab, stream_)) {
            return {model::Status::Error, "nemochonk: out of device memory for the wide sampler"};
        }
        float* row_logits = spec_logits_ + (size_t) off * (size_t) n_vocab;
        const int hlen = (r.history != nullptr && r.history_len > 0) ? r.history_len : 0;
        if (hlen == 0) {
            kernels::sample_tokens(row_logits, Ti, n_vocab, nullptr, 0, p, spec_picks_dev_ + off, stream_);
        } else {
            if (hlen > history_cap_) return {model::Status::Error, "nemochonk: penalty history exceeds buffer"};
            for (int row = 0; row < Ti; ++row) {
                kernels::SamplerParams pr = p;
                pr.counter += (uint64_t) row;
                if (cudaMemcpyAsync(history_dev_, r.history + (size_t) row * (size_t) hlen,
                                    (size_t) hlen * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    return {model::Status::Error, "nemochonk: batch spec history upload failed"};
                }
                kernels::sample_tokens(row_logits + (size_t) row * (size_t) n_vocab, 1, n_vocab,
                                       history_dev_, hlen, pr, spec_picks_dev_ + off + row, stream_);
            }
        }
        off += Ti;
    }
    if (cudaMemcpyAsync(spec_picks_host_, spec_picks_dev_, (size_t) total_t * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: batch spec picks copyback failed"};
    }
    off = 0;
    for (int i = 0; i < n; ++i) {
        const model::DecodeRequest& r = reqs[i];
        const int Ti = r.n_tokens;
        if (r.logits != nullptr) {
            if (cudaMemcpyAsync(r.logits, spec_logits_ + (size_t) (off + Ti - 1) * (size_t) n_vocab,
                                (size_t) n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: batch spec logits copyback failed"};
            }
        }
        off += Ti;
    }
    // The window's rows all live in THIS (the leader's) spec_logits_; copy each other session's rows into
    // its own buffer so a later per-session copy_logits / resample_row (the grammar guards) reads the
    // right memory - rows are contiguous per session at the running offset, sized by kMaxBatchTokens in
    // every session, which forward_multi_batch has already allocated.
    off = 0;
    for (int i = 0; i < n; ++i) {
        const int Ti = reqs[i].n_tokens;
        NemoSession* s_i = ss[(size_t) i];
        if (s_i != this && s_i->spec_logits_ != nullptr) {
            if (cudaMemcpyAsync(s_i->spec_logits_, spec_logits_ + (size_t) off * (size_t) n_vocab,
                                (size_t) Ti * (size_t) n_vocab * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: the per-session logits copyback failed"};
            }
        }
        off += Ti;
    }
    if (!finish_cuda("batched multi-session window", err)) return {model::Status::Error, "nemochonk: " + err};

    off = 0;
    for (int i = 0; i < n; ++i) {
        const model::DecodeRequest& r = reqs[i];
        const int Ti = r.n_tokens;
        NemoSession* s_i = ss[(size_t) i];
        if (r.row_tokens != nullptr) {
            for (int t = 0; t < Ti; ++t) r.row_tokens[t] = spec_picks_host_[off + t];
        }
        if (r.next_token != nullptr) *r.next_token = spec_picks_host_[off + Ti - 1];
        s_i->last_win_pos_ = r.pos;
        s_i->last_win_spec_ = true;
        s_i->last_win_T_ = Ti;
        s_i->last_win_kept_ = Ti;
        for (int t = 0; t < Ti; ++t) s_i->last_win_tokens_[t] = r.tokens[t];
        off += Ti;
    }
    return {};
}

model::Result NemoSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.tokens == nullptr || r.n_tokens < 0) return {model::Status::Refused, "nemochonk: malformed prefill"};
    if (r.pos < 0 || r.pos + r.n_tokens > ctx_) return {model::Status::Refused, "nemochonk: the prompt leaves the context"};
    std::string err;
    core::OnDevice here(m_.device());
    if (!accept_position(r.pos, err)) return {model::Status::Error, "nemochonk: " + err};
    static const bool kLogitsAll = []() {
        const char* v = std::getenv("BASALT_LOGITS_ALL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    static const bool kSerialPrefill = []() {
        const char* v = std::getenv("BASALT_SERIAL_PREFILL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();

    const bool has_images = r.images != nullptr && r.n_images > 0;
    if ((r.images != nullptr) != (r.n_images > 0)) return {model::Status::Refused, "nemochonk: malformed image prefill"};
    if (has_images) {
        int64_t last_end = r.pos;
        for (int k = 0; k < r.n_images; ++k) {
            const model::PrefillImageSpan& sp = r.images[k];
            if (sp.rows == nullptr || sp.n_rows <= 0 || sp.pos < r.pos || sp.pos < last_end ||
                sp.pos + sp.n_rows > r.pos + r.n_tokens)
                return {model::Status::Refused, "nemochonk: malformed image prefill span"};
            last_end = sp.pos + sp.n_rows;
        }
    }
    const int embd_width = m_.geo().n_embd;
    auto image_row_at = [&](int64_t pos) -> const float* {
        if (!has_images) return nullptr;
        for (int k = 0; k < r.n_images; ++k) {
            const model::PrefillImageSpan& sp = r.images[k];
            if (pos >= sp.pos && pos < sp.pos + sp.n_rows)
                return sp.rows + (size_t) (pos - sp.pos) * (size_t) embd_width;
        }
        return nullptr;
    };
    auto image_rows_for = [&](int64_t pos0, int count, std::vector<const float*>& out) -> const float* const* {
        if (!has_images) return nullptr;
        out.assign((size_t) count, nullptr);
        bool any = false;
        for (int t = 0; t < count; ++t) {
            out[(size_t) t] = image_row_at(pos0 + t);
            any = any || out[(size_t) t] != nullptr;
        }
        return any ? out.data() : nullptr;
    };
    auto forward_one = [&](int32_t token, int64_t pos, const float* row, bool need_head, std::string& one_err) {
        if (row == nullptr) return forward_token(token, pos, need_head, one_err);
        for (int c = 0; c < embd_width; ++c)
            ((uint16_t*) embd_host_)[c] = basalt::kernels::bf16_from_f32(row[c]);
        if (cudaMemcpyAsync(embd_row_, embd_host_, (size_t) embd_width * 2, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            one_err = "the image embedding row upload failed";
            return false;
        }
        return forward_embedding(embd_row_, pos, need_head, one_err);
    };

    const bool can_batch = !kLogitsAll && !kSerialPrefill && m_.diag_dump().empty() &&
                           r.n_tokens >= 2 && m_.expert_stream() != nullptr && m_.expert_stream()->enabled();
    if (can_batch) {
        // Verify Q8_0 dense + non-MXFP4 GGUF experts on first block before taking fast path.
        const DevTensor* probe_w = m_.tensor(0, "attention.wq.weight");
        const int first_moe = m_.geo().topo.moe_blocks.front();
        const ExpertLayer& probe_el = m_.pack().experts[(size_t) first_moe];
        if (probe_w != nullptr && probe_w->type == 8 && probe_el.gu_type != 39 && probe_el.d_type != 39) {
            if (!ensure_prefill_workspace(err)) return {model::Status::Error, "nemochonk: " + err};
            static const int kEnvB = []() {
                const char* v = std::getenv("BASALT_PREFILL_B");
                int x = (v && v[0]) ? std::atoi(v) : 0;
                return (x >= 2 && x <= kPrefillMaxB) ? x : kPrefillMaxB;
            }();
            const int chunk_cap = std::min(pf_max_b_, kEnvB);
            std::vector<const float*> rowbuf;
            int done = 0;
            while (done < r.n_tokens) {
                if (r.stop && r.stop()) return {model::Status::Refused, "nemochonk: the prompt read was stopped"};
                const int b = std::min(chunk_cap, r.n_tokens - done);
                if (b == 1) {
                    if (!forward_one(r.tokens[done], r.pos + done, image_row_at(r.pos + done), false, err))
                        return {model::Status::Error, "nemochonk: " + err};
                    if (m_.mtp_ready() && !mtp_sync_prefill(r.tokens + done, x_final_, r.pos + done, 1, err))
                        return {model::Status::Error, "nemochonk: " + err};
                } else {
                    const float* const* embed_rows = image_rows_for(r.pos + done, b, rowbuf);
                    if (!prefill_batch_chunk(r.tokens + done, r.pos + done, b, r.beside, err, embed_rows))
                        return {model::Status::Error, "nemochonk: " + err};
                }
                done += b;
                if (r.progress) r.progress(done);
            }
            if (!finish_cuda("prefill", err)) return {model::Status::Error, "nemochonk: " + err};
            return {};
        }
    }

    for (int i = 0; i < r.n_tokens; ++i) {
        if (r.stop && r.stop()) return {model::Status::Refused, "nemochonk: the prompt read was stopped"};
        if (!forward_one(r.tokens[i], r.pos + i, image_row_at(r.pos + i), kLogitsAll, err))
            return {model::Status::Error, "nemochonk: " + err};
        if (m_.mtp_ready() && !mtp_sync_prefill(r.tokens + i, x_final_, r.pos + i, 1, err))
            return {model::Status::Error, "nemochonk: " + err};
        if (r.progress) r.progress(i + 1);
    }
    if (!finish_cuda("prefill", err)) return {model::Status::Error, "nemochonk: " + err};
    return {};
}

model::Result NemoSession::set_logit_bias(const float* bias) {
    if (bias == nullptr) {
        bias_active_ = false;
        return {};
    }
    const size_t n_vocab = (size_t) m_.geo().n_vocab;
    if (bias_dev_ == nullptr) {
        if (cudaMalloc((void**) &bias_dev_, n_vocab * 4) != cudaSuccess)
            return {model::Status::Error, "nemochonk: out of device memory for the session logit bias"};
        allocations_.push_back(bias_dev_);
    }
    // synchronous copy: the caller's host buffer is borrowed, and this runs at most once per request
    if (cudaMemcpy(bias_dev_, bias, n_vocab * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return {model::Status::Error, "nemochonk: the session logit-bias upload failed"};
    bias_active_ = true;
    return {};
}

model::Result NemoSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    // Redraw a row of the last window under the serve layer's constraint mask/bias (grammar or script
    // guards).  The draw reuses the request's sampling parameters verbatim - same seed and counter, so
    // the constrained redraw is the same Philox stream the unconstrained draw used - with only the
    // allow/bias narrowing applied.  Repetition penalties do not reapply (the constraint bias dominates
    // in every context the guards engage).
    const int n_vocab = (int) m_.geo().n_vocab;
    const float* src = nullptr;
    if (last_win_spec_ && row >= 0 && row < last_win_T_ && spec_logits_ != nullptr) {
        src = spec_logits_ + (size_t) row * (size_t) n_vocab;
    } else if (!last_win_spec_ && row == 0) {
        src = logits_;
    } else {
        return {model::Status::NotImplemented,
                "nemochonk: resample row out of range (row=" + std::to_string(row) +
                " T=" + std::to_string(last_win_T_) + " spec=" + std::to_string(last_win_spec_ ? 1 : 0) +
                " buf=" + std::to_string(spec_logits_ != nullptr ? 1 : 0) + ")"};
    }
    if (!have_sp_) return {model::Status::Error, "nemochonk: resample before any decode window"};
    core::OnDevice here(m_.device());
    std::string err;
    const size_t mask_words = ((size_t) n_vocab + 31) / 32;
    if (allow_mask != nullptr && resample_mask_dev_ == nullptr) {
        if (cudaMalloc((void**) &resample_mask_dev_, mask_words * 4) != cudaSuccess)
            return {model::Status::Error, "nemochonk: out of device memory for the resample mask"};
        allocations_.push_back(resample_mask_dev_);
    }
    if (bias != nullptr && resample_bias_dev_ == nullptr) {
        if (cudaMalloc((void**) &resample_bias_dev_, (size_t) n_vocab * 4) != cudaSuccess)
            return {model::Status::Error, "nemochonk: out of device memory for the resample bias"};
        allocations_.push_back(resample_bias_dev_);
    }
    if (allow_mask != nullptr &&
        cudaMemcpyAsync(resample_mask_dev_, allow_mask, mask_words * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemochonk: the resample mask upload failed"};
    if (bias != nullptr &&
        cudaMemcpyAsync(resample_bias_dev_, bias, (size_t) n_vocab * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemochonk: the resample bias upload failed"};

    kernels::SamplerParams p = last_sp_;
    p.n_drawn = 0;
    p.drafts = nullptr;
    p.q_ids = nullptr;
    p.q_p = nullptr;
    p.q_n = 0;
    p.counter += (uint64_t) row;
    p.logit_bias = bias != nullptr ? resample_bias_dev_ : nullptr;
    p.allow_mask = allow_mask != nullptr ? resample_mask_dev_ : nullptr;
    const bool narrow = kernels::sampler_list_len(p.top_k, n_vocab) <= kernels::kSamplerNarrowMax;
    if (!p.greedy && p.temperature > 0.0f && !narrow && !kernels::sampler_wide_reserve(n_vocab, stream_))
        return {model::Status::Error, "nemochonk: out of device memory for the wide sampler"};
    kernels::sample_tokens(src, 1, n_vocab, nullptr, 0, p, pick_dev_, stream_);
    if (cudaMemcpyAsync(&token, pick_dev_, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return {model::Status::Error, "nemochonk: the resampled-token copy could not be queued"};
    if (!finish_cuda("resample", err)) return {model::Status::Error, "nemochonk: " + err};
    return {};
}

model::Result NemoSession::copy_logits(int row, float* out) {
    if (out == nullptr) return {model::Status::Error, "nemochonk: null copy_logits buffer"};
    const int n_vocab = (int) m_.geo().n_vocab;
    const float* src = nullptr;
    if (last_win_spec_ && row >= 0 && row < last_win_T_ && spec_logits_ != nullptr) {
        src = spec_logits_ + (size_t) row * (size_t) n_vocab;
    } else if (!last_win_spec_ && row == 0) {
        src = logits_;
    } else {
        return {model::Status::NotImplemented, "nemochonk: copy_logits row out of range"};
    }
    core::OnDevice here(m_.device());
    if (cudaMemcpyAsync(out, src, (size_t) n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return {model::Status::Error, "nemochonk: the logits copy could not be queued"};
    std::string err;
    if (!finish_cuda("copy_logits", err)) return {model::Status::Error, "nemochonk: " + err};
    return {};
}

std::string NemoSession::info_words() const {
    const std::string kv = std::string("width=one kv=") + cache_format_name(m_.cache_format());
    const ExpertStream* stream = m_.expert_stream();
    if (stream != nullptr && stream->enabled()) {
        if (stream->is_zero_nvme()) {
            return kv + " experts=zero-nvme:" + std::to_string(stream->static_slots()) + "+" +
                   std::to_string(stream->dyn_slots());
        }
        return kv + " experts=vram-stream:" + std::to_string(stream->slots());
    }
    return kv + " experts=file-stream";
}

}  // namespace basalt::models::nemochonk
