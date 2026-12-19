// src/models/nemochonk/session.hpp - one conversation's state: the three residual streams, the
// per-layer recurrent and convolution state of the 32 GDP blocks, and the FP8 KV/indexer caches of
// the 8 DSA blocks.  The forward path is deliberately width-one and serial: prefill is the exact
// decode-step state transition repeated token by token.  That is the correctness-first integration
// contract against the torch oracle; batching, CUDA graphs, expert placement and prefetch are later
// optimizations behind the same seams.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemochonk/forward_plan.hpp"
#include "models/nemochonk/model.hpp"

#include <cuda_runtime.h>

#include "basalt/prefill/moe_mmq.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

class NemoSession final : public model::ModelSession {
public:
    explicit NemoSession(NemoModel& m) : m_(m) {}
    ~NemoSession() override;

    /// Validates the forward plan against the pack's tensor table.  Device memory is allocated in
    /// init_device(), after the model load has landed and its weights have been prepared.
    bool init(std::string& err);
    /// Allocates and initializes the per-session state and work buffers on the model's card.
    bool init_device(std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) override;
    model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    // Serving grid of a batch admission read beside decode windows: 4x the internal chunk width so a slice's credit
    // cost (one per row) spans at least two of the serving layer's 2048-token step budgets — with slices at or below
    // one budget the credit never depletes within a slice, the re-seed at each slice's start resets the deficit, and
    // the windows' rounds never run (decode starves for the whole read). The internal chunking stays kPrefillMaxB.
    int prefill_window_rows() const override { return 4 * kPrefillMaxB; }
    bool prefill_mixed_images() const override { return m_.vision_enabled(); }
    int prefill_mixed_chunk_rows() const override { return kPrefillMaxB; }
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    bool slot_logit_bias() const override { return true; }
    int max_window() const override { return m_.spec() >= 2 ? std::min(m_.spec(), kMaxSpecWindow) : 1; }
    bool copy_drafts() const override { return max_window() > 1; }
    int batch_rows() const override { return 8; }
    std::pair<int, int> routed_experts() const override {
        return {m_.geo().n_expert, m_.geo().n_used};
    }
    std::string info_words() const override;

    const ForwardPlan& forward_plan() const { return plan_; }
    const NemoModel& model() const { return m_; }
    uint64_t gdp_bytes() const { return gdp_state_bytes(m_.geo()); }
    int64_t position() const { return pos_; }

private:
    uint8_t* carve_workspace(size_t bytes);
    bool reset_state(std::string& err);
    bool accept_position(int64_t pos, std::string& err);
    bool forward_token(int32_t token, int64_t pos, bool need_head, std::string& err);
    bool forward_embedding(const uint16_t* row, int64_t pos, bool need_head, std::string& err);
    void release_vision_loan();
    bool ensure_prefill_workspace(std::string& err);
    bool prefill_batch_chunk(const int32_t* tokens, int64_t pos0, int B, bool paced, std::string& err,
                             const float* const* embed_rows = nullptr);
    bool ensure_spec_workspace(std::string& err);
    bool verify_batch_window(const int32_t* tokens, int64_t pos0, int T, std::string& err);
    bool forward_multi_batch(NemoSession* const* sess, const model::DecodeRequest* reqs, int n_sess, std::string& err);
    bool rollback_kept(int keep, std::string& err);
    bool mtp_forward_batch(const int32_t* tokens, const uint16_t* prev_h_bf16, int64_t pos0, int B,
                           bool need_logits, int32_t* out_id, float* out_prob, std::string& err);
    bool mtp_sync_prefill(const int32_t* tokens, const uint16_t* h_bf16, int64_t pos0, int B, std::string& err);
    bool run_gdp(const Block& block, std::string& err);
    bool run_dsa(const Block& block, int64_t pos, std::string& err);
    bool launch_moe_router_and_latent(const Block& block, std::string& err);
    bool finish_moe_routed(const Block& block, std::string& err);
    bool run_ffn(const Block& block, const uint16_t*& update, const uint16_t*& extra, std::string& err);
    bool stream_expert(const Block& block, int expert, std::string& err);
    bool sample_row(const model::DecodeRequest& r, int row, int32_t& token, std::string& err);
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    bool finish_cuda(const char* what, std::string& err);
    void dump_streams(int64_t pos, int block);
    void dump_logits(int64_t pos);

    NemoModel& m_;
    ForwardPlan plan_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t control_stream_ = nullptr;   // tiny router copybacks, kept off the compute stream
    cudaEvent_t router_done_event_ = nullptr;
    cudaEvent_t router_copy_done_event_ = nullptr;
    cudaEvent_t pf_pace_ev_[2] = {nullptr, nullptr};   // launch-depth throttle for paced (beside) prefill
    int64_t pos_ = 0;
    int64_t ctx_ = 0;
    int n_pages_ = 0;
    int score_stride_ = 0;
    size_t dsa_workspace_bytes_ = 0;
    uint64_t indexer_bytes_ = 0;
    uint64_t kv_bytes_ = 0;

    // Every device allocation made by init_device, so destruction cannot miss one.
    std::vector<void*> allocations_;
    std::vector<int> gdp_ordinal_;   // [block] -> GDP layer ordinal, -1 for DSA
    std::vector<int> dsa_ordinal_;   // [block] -> DSA layer ordinal, -1 for GDP

    // Persistent state.
    uint16_t* streams_ = nullptr;         // [3][3072] BF16
    float* gdp_state_ = nullptr;          // [32][24][64][128] fp32
    uint16_t* gdp_conv_state_ = nullptr;  // [32][16896][3] BF16 raw pre-conv history
    uint8_t* indexer_cache_ = nullptr;    // [8][n_pages][8448]
    uint8_t* kv_cache_ = nullptr;         // [8][ctx][528] flat rows
    int32_t* block_table_ = nullptr;      // one identity table, shared by indexer and KV views
    int32_t* token_to_request_ = nullptr; // [1] = 0
    int32_t* end_length_ = nullptr;       // [1], updated per token
    void* dsa_workspace_ = nullptr;

    // One small width-one activation workspace, carved at 256-byte alignment.
    uint8_t* work_ = nullptr;
    size_t work_off_ = 0;
    uint16_t* embd_row_ = nullptr;
    uint16_t* x_mix_ = nullptr;
    uint16_t* x_short_ = nullptr;
    uint16_t* x_ffn_ = nullptr;
    uint16_t* x_final_ = nullptr;
    float* x_final_f32_ = nullptr;
    uint16_t* y_attn_ = nullptr;
    uint16_t* y_ffn_ = nullptr;
    uint16_t* y_shared_ = nullptr;
    uint16_t* y_routed_ = nullptr;

    uint16_t* gdp_raw_qkv_ = nullptr;      // [16896]
    uint16_t* gdp_decay_logits_ = nullptr; // [24]
    uint16_t* gdp_beta_logits_ = nullptr;  // [72]
    uint16_t* gdp_rec_out_ = nullptr;      // [1536]
    uint16_t* gdp_gate_ = nullptr;         // [1536]
    uint16_t* gdp_normed_ = nullptr;       // [1536]

    uint16_t* dsa_qkv_ = nullptr;          // q[4096]|k[256]|v[256]
    uint16_t* dsa_xq_ = nullptr;           // q_input_norm output [3072]
    uint16_t* dsa_qi_ = nullptr;           // indexer q [4][128]
    uint16_t* dsa_kw_ = nullptr;           // indexer k [128] + head weights [4]
    uint8_t* dsa_q8_ = nullptr;            // padded [32][128]
    float* dsa_wfold_ = nullptr;           // padded [32]
    uint16_t* dsa_attn_ = nullptr;         // [16][256]
    int32_t* dsa_topk_ = nullptr;          // [2048]
    int32_t* dsa_flat_ = nullptr;          // [2048]
    int32_t* dsa_valid_ = nullptr;         // [1]
    float* dsa_lse_ = nullptr;             // [1]
    float* dsa_max_logit_ = nullptr;       // [1]

    float* router_logits_ = nullptr;       // [512] fp32
    int32_t* router_ids_ = nullptr;        // [10]
    float* router_weights_ = nullptr;      // [10]
    float* latent_ = nullptr;              // [768] fp32, deliberately unrounded
    float* expert_sum_ = nullptr;          // [768] fp32
    float* cpu_expert_sum_ = nullptr;      // [768] fp32 hybrid CPU cold-miss sum uploaded H2D
    float* expert_h_ = nullptr;            // [4096] fp32 activation
    float* expert_y_ = nullptr;            // [768] fp32 one expert output (the v1 fallback path)
    float* expert_y_all_ = nullptr;        // [10][768] fp32 independent expert outputs (the v2 reordered pipeline)
    float* latent_normed_ = nullptr;       // [768] fp32
    uint8_t* expert_blob_dev_ = nullptr;   // one max-sized staged blob
    uint64_t max_expert_blob_bytes_ = 0;

    // Native GGUF q8_1 activation buffers and fp32 scratch for iq_mmvq dense/expert projections.
    uint8_t* x_q8_1_ = nullptr;            // up to 12288/32 blocks x 36 B = 13,824 B
    uint8_t* x_short_q8_1_ = nullptr;      // 3072/32 blocks x 36 B = 3,456 B (fused shortcut wide_read)
    uint8_t* latent_q8_1_ = nullptr;       // 768/32 blocks x 36 B = 864 B (preserved across mixer overlap)
    uint8_t* moe_h_q8_1_ = nullptr;        // 10 * (4096/32) blocks x 36 B = 46,080 B (batched MoE hidden q8_1)
    uint8_t* exl3_scratch_ = nullptr;        // exl3_relu2_scratch_bytes(10, 768, 4096) EXL3 expert batch scratch
    float* dense_tmp_f32_ = nullptr;       // up to 12288 fp32 values

    float* ffn_h_pre_ = nullptr;           // up to [12288]
    uint16_t* ffn_h_bf16_ = nullptr;
    float* ffn_act_pre_ = nullptr;
    uint16_t* ffn_act_bf16_ = nullptr;
    float* ffn_y_pre_ = nullptr;

    float* logits_ = nullptr;              // [262144] fp32
    int32_t* pick_dev_ = nullptr;
    uint32_t* resample_mask_dev_ = nullptr;   // [(n_vocab+31)/32] allow-bitmask staging for resample_row
    float* resample_bias_dev_ = nullptr;      // [n_vocab] fp32 logit-bias staging for resample_row
    float* bias_dev_ = nullptr;               // [n_vocab] fp32 session logit bias installed by set_logit_bias
    bool bias_active_ = false;
    kernels::SamplerParams last_sp_;          // the last decode window's sampling (resample redraws it, constrained)
    bool have_sp_ = false;
    bool last_win_spec_ = false;   // the last window's row logits are in spec_logits_ (verify or batch), else logits_
    int32_t* history_dev_ = nullptr;
    int history_cap_ = 4096;

    // Host staging.  The router copyback is pinned so it does not pay the driver staging copy; the v1 expert blob
    // copy is pageable (the copy is synchronous either way), with alignment for the direct-read fallback.
    uint8_t* embd_host_ = nullptr;
    uint8_t* expert_host_stage_ = nullptr;
    uint8_t* router_host_pin_ = nullptr;
    int32_t* router_ids_host_ = nullptr;
    float* router_weights_host_ = nullptr;
    float* latent_host_ = nullptr;         // [768] fp32 pinned D2H latent for hybrid CPU MoE
    float* cpu_sum_host_ = nullptr;        // [768] fp32 pinned H2D CPU cold-miss sum

    // Lazy batched prefill workspace (up to B=1024, ~224 MiB device + ~7 MiB pinned host; gracefully falls back
    // to 512/256/128/64 if VRAM is tight), allocated lazily on first multi-token prefill. Larger chunks amortize
    // cold-expert PCIe streaming across more tokens: expert-unique count saturates at 512/layer while the token
    // count grows, so bytes-per-token streamed drops ~2x from B=256 to B=1024 (measured: prefill is ~91% MoE
    // expert streaming at a 100% miss rate, ~16.9 GB per 256-token chunk).
    static constexpr int kPrefillMaxB = 1024;
    static constexpr int kPfEmbdRing = 8;
    static constexpr int kPfEtokRing = 64;
    int pf_max_b_ = 0;
    int pf_embd_ring_ = 0;
    int pf_etok_ring_ = 0;
    uint8_t* pf_work_ = nullptr;
    size_t pf_work_off_ = 0;
    uint8_t* pf_host_pin_ = nullptr;
    uint16_t* pf_embd_host_ = nullptr;
    int32_t* pf_router_ids_host_ = nullptr;
    float* pf_router_weights_host_ = nullptr;
    int32_t* pf_e_tok_host_ = nullptr;
    float* pf_e_w_host_ = nullptr;

    uint16_t* pf_streams_ = nullptr;
    uint16_t* pf_embd_ = nullptr;
    uint16_t* pf_x_mix_ = nullptr;
    uint16_t* pf_x_short_ = nullptr;
    uint16_t* pf_x_ffn_ = nullptr;
    uint16_t* pf_y_attn_ = nullptr;
    uint16_t* pf_y_shared_ = nullptr;
    uint16_t* pf_y_routed_ = nullptr;
    uint8_t* pf_x_q8_ = nullptr;
    uint8_t* pf_x_short_q8_ = nullptr;
    uint16_t* pf_gdp_qkv_ = nullptr;
    uint16_t* pf_gdp_gate_ = nullptr;
    uint16_t* pf_gdp_decay_ = nullptr;
    uint16_t* pf_gdp_beta_ = nullptr;
    uint16_t* pf_gdp_rec_ = nullptr;
    uint16_t* pf_gdp_normed_ = nullptr;
    uint16_t* pf_dsa_qkv_ = nullptr;
    uint16_t* pf_dsa_qi_ = nullptr;
    uint16_t* pf_dsa_kw_ = nullptr;
    uint16_t* pf_dsa_attn_ = nullptr;
    uint8_t* pf_dsa_q8_ = nullptr;
    float* pf_dsa_wfold_ = nullptr;
    int32_t* pf_end_lengths_ = nullptr;
    int32_t* pf_tok_to_req_ = nullptr;
    int32_t* pf_dsa_topk_ = nullptr;
    int32_t* pf_dsa_flat_ = nullptr;
    int32_t* pf_dsa_valid_ = nullptr;
    float* pf_dsa_lse_ = nullptr;
    float* pf_dsa_max_logit_ = nullptr;
    void* pf_dsa_work_ = nullptr;
    size_t pf_dsa_work_bytes_ = 0;
    float* pf_router_logits_ = nullptr;
    int32_t* pf_router_ids_ = nullptr;
    float* pf_router_weights_ = nullptr;
    float* pf_latent_ = nullptr;
    uint8_t* pf_latent_q8_ = nullptr;
    float* pf_expert_sum_ = nullptr;
    uint8_t* pf_exl3_scratch_ = nullptr;   // EXL3 grouped expert scratch (EXL3 packs only)
    int32_t* pf_exl3_ng_ = nullptr;          // device group-count int for the EXL3 grouped plan
    float* pf_ffn_h_ = nullptr;
    uint8_t* pf_e_in_q8_ = nullptr;
    float* pf_e_h_ = nullptr;
    uint8_t* pf_e_h_q8_ = nullptr;
    float* pf_e_y_ = nullptr;
    int32_t* pf_e_tok_ids_ = nullptr;
    float* pf_e_weights_ = nullptr;

    // INT8 Tensor-Core MMQ prefill workspace (dense Q8_0 + batched Q3_K/Q2_K MoE).
    // Rows per grouped MMQ launch. Must be >= kPrefillMaxB: a single hot expert can serve every token
    // of a chunk (m <= B), and the gn==0 first-expert path of the group flush cannot split it. 512 was
    // safe only while kPrefillMaxB was 256; at B=1024 a hot expert overflew the pinned/host device rings.
    static constexpr int kMmqGroupRows = 1024;
    static constexpr int kMmqGroupExp = 64;
    static constexpr int kMmqMetaRing = 16;
    std::unique_ptr<basalt::prefill::mmq::Context> pf_mmq_ctx_;
    bool pf_mmq_ok_ = false;
    float* pf_mmq_in_f32_ = nullptr;
    uint8_t* pf_mmq_xq_ = nullptr;
    float* pf_mmq_h_ = nullptr;
    float* pf_mmq_y_ = nullptr;
    int32_t* pf_mmq_ident_ = nullptr;
    const void** pf_mmq_ptrs_up_dev_ = nullptr;
    const void** pf_mmq_ptrs_dn_dev_ = nullptr;
    int32_t* pf_mmq_bounds_dev_ = nullptr;
    int32_t* pf_mmq_tok_dev_ = nullptr;
    float* pf_mmq_w_dev_ = nullptr;
    const void** pf_mmq_ptrs_up_host_ = nullptr;
    const void** pf_mmq_ptrs_dn_host_ = nullptr;
    int32_t* pf_mmq_bounds_host_ = nullptr;
    int32_t* pf_mmq_tok_host_ = nullptr;
    float* pf_mmq_w_host_ = nullptr;
    int32_t* pf_exl3_ng_host_ = nullptr;     // pinned per-ring-slot group counts for the EXL3 grouped plan
    uint8_t* spec_exl3_scratch_ = nullptr;     // EXL3 verify-shape scratch (kMaxPairs rows)

    // ---- Speculative decoding (T=2..8 batched verify + GDP rollback + native 1-layer repeated MTP) ----
    static constexpr int kMaxSpecWindow = 8;
    static constexpr int kMaxBatchTokens = 32;
    static constexpr int kSpecH2DRing = 64;
    int spec_cpu_ring_ = 0;
    bool spec_ws_ready_ = false;
    float* spec_gdp_state_bak_ = nullptr;       // [32][24][64][128] fp32 (24 MiB)
    uint16_t* spec_gdp_conv_bak_ = nullptr;     // [32][16896][3] BF16 (3.1 MiB)
    uint16_t* spec_gdp_qkv_save_ = nullptr;     // [32][kMaxSpecWindow][16896] BF16 (8.6 MiB)
    uint16_t* spec_gdp_decay_save_ = nullptr;   // [32][kMaxSpecWindow][24] BF16
    uint16_t* spec_gdp_beta_save_ = nullptr;    // [32][kMaxSpecWindow][72] BF16
    float* spec_logits_ = nullptr;              // [kMaxSpecWindow][n_vocab] fp32 (8 MiB)
    uint16_t* spec_x_final_ = nullptr;          // [kMaxSpecWindow][3072] BF16 (target post-norm h for MTP)
    uint8_t* spec_x_final_q8_ = nullptr;        // [kMaxSpecWindow][3072/32] block_q8_1
    float* spec_cpu_sum_dev_ = nullptr;         // [kMaxSpecWindow][768] fp32
    int32_t* spec_picks_dev_ = nullptr;         // [kMaxSpecWindow]
    float* spec_latents_host_ = nullptr;        // [kMaxSpecWindow][768] fp32 pinned
    float* spec_cpu_sum_host_ = nullptr;        // [kMaxSpecWindow][768] fp32 pinned
    int32_t* spec_picks_host_ = nullptr;        // [kMaxSpecWindow] pinned

    // Last verify window tracking for decode_kept() + draft_begin() + copy_logits().
    int64_t last_win_pos_ = -1;
    int last_win_T_ = 0;
    int last_win_kept_ = 0;
    int32_t last_win_tokens_[kMaxSpecWindow]{};

    // Native 1-layer repeated MTP state (allocated when m_.mtp_ready()).
    uint8_t* mtp_indexer_cache_ = nullptr;      // [n_pages_][8448]
    uint8_t* mtp_kv_cache_ = nullptr;           // [ctx_][kv_row_bytes]
    uint16_t* mtp_pending_h_ = nullptr;         // [3072] BF16: last prefill token hidden waiting for next token
    uint16_t* mtp_pf_h_ = nullptr;              // [kPrefillMaxB][3072] BF16: target post-norm h during prefill
    int64_t mtp_pending_pos_ = -1;
    uint16_t* mtp_cat_ = nullptr;               // [kPrefillMaxB][6144] BF16
    uint8_t* mtp_cat_q8_ = nullptr;             // [kPrefillMaxB][6144/32] block_q8_1
    uint16_t* mtp_x_ = nullptr;                 // [kPrefillMaxB][3072] BF16
    uint16_t* mtp_res_ = nullptr;               // [kPrefillMaxB][3072] BF16
    uint16_t* mtp_out_ = nullptr;               // [kPrefillMaxB][3072] BF16
    uint16_t* mtp_cur_h_ = nullptr;             // [3072] BF16: feedback hidden between draft steps 0..K-1
    uint8_t* mtp_out_q8_ = nullptr;             // [3072/32] block_q8_1 for lm_head
    int32_t* mtp_draft_id_dev_ = nullptr;       // [1]
    float* mtp_draft_prob_dev_ = nullptr;       // [1]
    int32_t* mtp_draft_id_host_ = nullptr;      // [1] pinned
    float* mtp_draft_prob_host_ = nullptr;      // [1] pinned
    int32_t mtp_drafts_[kMaxSpecWindow]{};
    float mtp_confs_[kMaxSpecWindow]{};
    int mtp_n_draft_ = 0;

    // True while this session's image encoding holds the expert cache's dynamic VRAM loan.  images_done() reclaims it.
    bool vision_lent_ = false;
    std::unique_lock<std::mutex> vision_gate_;
};

}  // namespace basalt::models::nemochonk
