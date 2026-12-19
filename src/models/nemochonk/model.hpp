// src/models/nemochonk/model.hpp - a loaded NemoChonk pack: the dense tensors on the GPU, the experts section as a
// file range, and the topology of the 40-block wide-residual graph.  Tier-1 skeleton: the load structure, the memory
// plan and the graph wiring are real; the forward kernels are the Tier-2 lanes K1-K7 and the sessions refuse compute
// with NotImplemented until they land.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/nemochonk/wide_residual.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/pixtral.hpp"
#include "models/nemochonk/pack.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

// ---- cache and state geometry (the memory plan's and the session's shared arithmetic; SPEC-DSA/SPEC-GDP) ----

/// Bytes of one position of one DSA layer's main KV cache: fp8_ds_mla interleaves K[0:128]|K[128:256]|V[0:128]|V[128:256]
/// as e4m3 (512 bytes) with the four fp32 power-of-two scales [K0,K1,V0,V1] at bytes 512..527.  bf16 keeps the 512
/// values unrounded (1024 bytes).
constexpr uint64_t kKvRowFp8 = 528;
constexpr uint64_t kKvRowQ4 = 320;   // 256B per-16 int4 (K0|K1|V0|V1) + 32 x fp16 scales = 320B (40% smaller than fp8)
constexpr uint64_t kKvRowBf16 = 1024;
/// Bytes of one position of one DSA layer's indexer K cache: a 128-byte fp8 key plus its fp32 scale, written in
/// 64-token kernel pages (an 8192-byte token-major key plane, then a 256-byte scale plane; the per-position figure
/// the pages amortize to).  bf16: the unrounded 128 values.
constexpr uint64_t kIndexRowFp8 = 132;
constexpr uint64_t kIndexRowBf16 = 256;
/// One GDP layer's recurrent state per sequence: [24 heads, 64 values, 128 keys] fp32.
constexpr uint64_t kGdpStateBytes = 24ull * 64 * 128 * 4;          // 768 KiB
/// One GDP layer's convolution state per sequence: the raw pre-conv inputs of q (3072), k (9216) and v (4608)
/// channels, kernel width 4 - 1 positions kept, bf16.
constexpr uint64_t kGdpConvBytes = (3072ull + 9216 + 4608) * 3 * 2;  // 99 KiB

enum class CacheFormat : int { Fp8 = 0, Bf16 = 1, Q4 = 2 };

inline uint64_t kv_row_bytes(CacheFormat f) {
    if (f == CacheFormat::Q4) return kKvRowQ4;
    if (f == CacheFormat::Bf16) return kKvRowBf16;
    return kKvRowFp8;
}

inline const char* cache_format_name(CacheFormat f) {
    if (f == CacheFormat::Q4) return "q4";
    if (f == CacheFormat::Bf16) return "bf16";
    return "fp8";
}

/// Bytes of the attention caches of one position of context, over the model's DSA layers.
inline uint64_t kv_bytes_per_token(const Geometry& g, CacheFormat f) {
    const uint64_t layers = (uint64_t) g.topo.dsa_blocks.size();
    const uint64_t idx_row = (f == CacheFormat::Bf16) ? kIndexRowBf16 : kIndexRowFp8;
    return layers * (kv_row_bytes(f) + idx_row);
}

/// Bytes of the GDP recurrent+convolution state of one sequence (fixed with the context, unlike the KV).
inline uint64_t gdp_state_bytes(const Geometry& g) {
    return (uint64_t) g.topo.gdp_blocks.size() * (kGdpStateBytes + kGdpConvBytes);
}

class NemoSession;
class ExpertStream;
class NemoCpuMoePool;

/// The loaded model.  One card in the skeleton (the expert tier's peer machinery is a later tier's work).
class NemoModel final : public model::LoadedModel {
public:
    NemoModel();
    ~NemoModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    /// Device tensor `blk.<block>.<suffix>` or a global name; null when absent.
    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int block, const char* suffix) const {
        return tensor("blk." + std::to_string(block) + "." + suffix);
    }
    /// MTP device tensor from `mtp/gguf` (e.g. "mtp_linear.weight", "blk.0.attention.wq.weight"); null if absent.
    const DevTensor* mtp_tensor(const std::string& name) const;
    int spec() const { return spec_; }
    bool mtp_ready() const { return mtp_ready_; }
    const uint8_t* mtp_expert_blob(int expert) const;
    bool mtp_vram_ready() const { return mtp_vram_pool_ != nullptr && mtp_vram_slots_ > 0; }
    struct MtpHybridPlan {
        static constexpr int kMaxReq = 80;
        int n_gpu = 0;
        int n_cpu = 0;
        int gpu_idx[kMaxReq]{};
        int gpu_slots[kMaxReq]{};
        const uint8_t* gpu_ptrs[kMaxReq]{};
        int cpu_idx[kMaxReq]{};
        const uint8_t* cpu_blobs[kMaxReq]{};
    };
    void mtp_lookup_hybrid(const int32_t* experts, int count, MtpHybridPlan& out);
    void mtp_note_use(const int* slots, int n_slots, void* compute_stream);
    int device() const { return device_; }
    int experts_fd() const { return experts_fd_; }
    /// The dense tensor part file, held open for the per-token embedding row reads (token_embd.weight
    /// stays in the file) and small tensor spot reads.
    int embd_fd() const { return embd_fd_; }
    const std::string& path() const { return path_; }
    CacheFormat cache_format() const { return cache_format_; }
    const std::string& diag_dump() const { return diag_dump_; }

    /// One expert blob's absolute file offset in the file experts_fd() has open.  Expert bytes deliberately have
    /// no large committed host copy; v2 serves them from the mapped file/page cache and the v1 fallback reads this
    /// offset synchronously.
    bool expert_blob_offset(int block, int expert, uint64_t& offset) const;
    /// The model-wide v2 streaming tier, null when disabled or initialization fell back to v1.
    ExpertStream* expert_stream() { return expert_stream_.get(); }
    const ExpertStream* expert_stream() const { return expert_stream_.get(); }
    /// Model-wide AVX-512 CPU MoE pool for zero-PCIe cold-expert decode, null if disabled.
    NemoCpuMoePool* cpu_moe_pool() { return cpu_moe_pool_.get(); }
    /// Prepared per-GDP-layer tables, in the order of geo().topo.gdp_blocks: concatenated dim-first q|k|v conv
    /// weights, and fp32-widened A_log/dt_bias (the checkpoint tensors themselves are BF16 and remain untouched).
    const void* gdp_conv_weights(int ordinal) const;
    const float* gdp_a_log(int ordinal) const;
    const float* gdp_dt_bias(int ordinal) const;

    /// What the expert tier is told of this model's experts and flags: 28 tier layers (the MoE blocks in graph
    /// order), 512 experts of the latent geometry each.  The tier moves the blobs without reading them; the K2
    /// lane's non-gated up|down layout and relu2-clamp16 activation are what its kernels must implement where the
    /// shared tier kernels assume a gated SwiGLU expert (the documented integration point).
    core::ExpertTierSpec tier_spec() const;
    /// The KV floor shape (--kv-pool full|N) from the pack and the flags alone.
    core::KvFloorShape kv_floor_shape() const;
    /// The dry run of a start (memory_plan.hpp).
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

    // the wide-residual coefficients of every connection, computed on host from the fp32 logits at load
    // (include/basalt/models/nemochonk/wide_residual.hpp): per block the attention connection's and, when the
    // block carries an FFN, the ffn connection's, the MoE shortcut readout, and the final readout.
    struct ConnectionCoefs {
        ReadCoefs att_read;
        WriteCoefs att_write;
        ReadCoefs ffn_read;
        WriteCoefs ffn_write;
        ReadCoefs shortcut_read;   // MoE blocks only: read-only, there is no shortcut writer
    };
    const std::vector<ConnectionCoefs>& coefs() const { return coefs_; }
    const ReadCoefs& final_readout() const { return final_readout_; }

    /// The Pixtral projector and its streaming CUDA encoder.  `open_vision` keeps the projector file mapped (the
    /// encoder streams layer weights from that evictable mapping); `attach_vision` allocates the one device arena,
    /// and release_vision gives that arena back while the projector remains open for the next picture.
    bool open_vision(std::string& err);
    bool attach_vision(std::string& err);
    void release_vision();
    bool vision_attached() const { return vision_arena_ != nullptr; }
    bool vision_enabled() const { return vision_requested_; }
    size_t vision_workspace_bytes() const { return vision_workspace_bytes_; }
    uint64_t vram_reserve_bytes() const {
        return std::max<uint64_t>(1024ull << 20, (uint64_t) std::max(tiers_.vram_reserve_mib, 0) << 20);
    }
    const vision::Mmproj& vision_projector() const { return vision_mp_; }
    vision::PixtralCudaEncoder& vision_encoder() { return vision_enc_; }

private:
    /// Opens the pack and allocates every dense tensor, their reads queued in `reads`.
    bool load(core::LoadPlan& reads, std::string& err);
    /// Reads the connection logits (small fp32 tensors) back to the host and fills coefs_/final_readout_.
    bool fill_coefs(std::string& err);
    /// attach()'s weight preparation after the loader has placed the dense tensors: the DSA projections' effective
    /// scaled-BF16 conversion and the GDP small-table layout/dtype adaptation.
    bool prepare_weights(std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    std::map<std::string, DevTensor> mtp_dev_;
    uint8_t* mtp_experts_ram_ = nullptr;
    size_t mtp_experts_ram_bytes_ = 0;
    bool mtp_experts_pinned_ = false;
    uint8_t* mtp_vram_pool_ = nullptr;
    int mtp_vram_slots_ = 0;
    size_t mtp_vram_stride_ = 0;
    struct MtpCacheSlot {
        int owner = -1;
        uint64_t tick = 0;
        bool bg_filling = false;
        bool in_use = false;
        bool event_valid = false;
        void* event = nullptr;   // cudaEvent_t
    };
    std::vector<MtpCacheSlot> mtp_slots_;
    std::array<int, 512> mtp_slot_of_exp_{};
    uint64_t mtp_tick_ = 0;
    void* mtp_copy_stream_ = nullptr;      // cudaStream_t
    void* mtp_promo_event_ = nullptr;      // cudaEvent_t
    bool mtp_promo_inflight_ = false;
    uint64_t mtp_vram_hits_ = 0;
    uint64_t mtp_vram_lookups_ = 0;
    std::mutex mtp_lru_mu_;
    int mtp_fd_ = -1;
    int spec_ = 0;
    bool mtp_ready_ = false;
    std::string path_;
    int device_ = 0;
    model::GpuCards gpus_;
    int embd_fd_ = -1, experts_fd_ = -1;
    CacheFormat cache_format_ = CacheFormat::Fp8;
    model::LoadRequest tiers_;
    int64_t ctx_ = 0;
    std::vector<ConnectionCoefs> coefs_;
    ReadCoefs final_readout_;
    bool coefs_done_ = false;
    std::string diag_dump_;
    std::unique_ptr<ExpertStream> expert_stream_;
    std::unique_ptr<NemoCpuMoePool> cpu_moe_pool_;
    bool expert_stream_tried_ = false;
    void* gdp_conv_w_ = nullptr;      // [gdp layer][16896 channels][4 taps] BF16, concatenated q|k|v
    float* gdp_a_log_ = nullptr;      // [gdp layer][24] fp32
    float* gdp_dt_bias_ = nullptr;    // [gdp layer][24] fp32
    vision::Mmproj vision_mp_;
    vision::PixtralCudaEncoder vision_enc_;
    void* vision_arena_ = nullptr;
    size_t vision_workspace_bytes_ = 0;
    bool vision_open_ = false;
    bool vision_requested_ = false;
};

}  // namespace basalt::models::nemochonk
