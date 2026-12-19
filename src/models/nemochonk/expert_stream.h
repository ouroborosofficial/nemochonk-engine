// src/models/nemochonk/expert_stream.h - NemoChonk's routed-expert streaming tier.
//
// Two operating modes behind the same API:
//   1. Zero-NVMe Non-Duplicated VRAM + Cold-RAM tier (default for quantized packs <= 38 GiB):
//      At load time, the pack's experts section is read once sequentially.  Each MoE layer's hottest
//      experts (per `popularity`) are placed directly into immutable static VRAM (zero host RAM copy);
//      all remaining cold experts live in committed host RAM (zero NVMe file mapping).  A small
//      per-layer dynamic LRU cache in VRAM (default 24 slots/layer) catches temporally active cold
//      experts, streaming cold misses from DDR5 RAM -> pinned bounce ring -> VRAM via copy_stream.
//   2. File-backed mapped fallback (for oversized lossless packs that exceed spare host RAM).
#pragma once

#include "models/nemochonk/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

// Leave 1024 MiB free on Windows WDDM so desktop/DWM/browser VRAM (~600-900 MiB) never triggers
// silent WDDM VRAM demotion to shared system RAM (which causes a 3x-10x decode cliff).
constexpr uint64_t kExpertStreamAutoReserveBytes = 1024ull << 20;
// Pinned bounce ring depth for cold-miss RAM -> VRAM DMA (64 x ~2.2 MiB = ~142 MiB).
constexpr int kExpertStreamPinSlots = 64;
// Per-layer dynamic LRU VRAM slots reserved for temporally active cold experts in zero-NVMe mode
// (overridable via BASALT_DYN_SLOTS for benchmarking/tuning).
constexpr int kExpertStreamDynSlotsPerLayer = 80;

struct ExpertStreamParams {
    int device = 0;
    std::string path;                         // the part file containing the experts section
    uint64_t section_offset = 0;              // absolute file offset of the experts section
    uint64_t section_bytes = 0;
    const std::vector<ExpertLayer>* layers = nullptr;   // indexed by engine block, owned by the model
    const std::vector<int>* moe_blocks = nullptr;       // engine blocks in MoE-layer order
    const std::vector<int32_t>* popularity = nullptr;   // optional [n_moe * n_expert] hottest-first expert ids
    const uint8_t* resident_base = nullptr;             // optional pre-loaded host expert store
    int n_expert = 0;
    uint64_t blob_bytes = 0;                            // max blob bytes across MoE layers
    int requested_slots = 0;                  // <= 0: size from free VRAM; > 0: exact total diagnostic override
    int fixed_slots_per_layer = 0;            // --diag-tier-vram N; 0 means no fixed per-layer override
    int vram_reserve_mib = 0;                 // caller reserve, in addition to the tier's own safety reserve
    bool zero_nvme = false;                   // true: load into non-duplicated static VRAM + committed cold RAM
};

class ExpertStream final {
public:
    struct Ref {
        int expert = -1;
        int cache_slot = -1;
        const uint8_t* static_ptr = nullptr;  // non-null => immutable static VRAM hit (zero lock/event overhead)
        bool filling = false;                 // filling at prepare() time; hits queue without host waits
    };
    struct Prepared {
        std::vector<Ref> refs;                // in router emission order
        std::vector<int> order;               // execution order: ready hits first, then fills, stable within each
    };
    struct HybridPlan {
        static constexpr int kMaxReq = 256;
        // Ready VRAM hits (static or finished dynamic LRU slots) for immediate GPU execution.
        Ref gpu_refs[kMaxReq];
        int gpu_idx[kMaxReq];
        int n_gpu = 0;
        // RAM-resident cold misses for immediate CPU execution (zero PCIe stall!).
        const uint8_t* cpu_blobs[kMaxReq];
        int cpu_idx[kMaxReq];
        int n_cpu = 0;
    };

    ExpertStream();
    ~ExpertStream();
    ExpertStream(const ExpertStream&) = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    /// Opens the tier, allocates VRAM static/LRU cache + cold RAM (or mapped fallback), and starts copy workers.
    bool open(const ExpertStreamParams& p, std::string& err);
    void close();
    bool enabled() const;
    bool is_zero_nvme() const;

    std::mutex& gate();

    /// Looks up the selected experts, starts every miss's RAM->pinned->H2D pipeline, and returns the slot refs
    /// in router order plus a hit-first execution order.  The caller must hold gate().
    bool prepare(int block, const int32_t* experts, int count, Prepared& out, std::string& err);

    /// Zero-stall hybrid lookup for zero-NVMe decode: splits experts into immediately-ready VRAM hits
    /// (for GPU) and cold RAM misses (for CPU).  Optionally promotes at most 1 cold miss asynchronously
    /// into the dynamic LRU cache when copy_stream is idle, without blocking the current token.
    bool lookup_hybrid(int block, const int32_t* experts, int count, HybridPlan& out,
                       bool bg_promote, std::string& err);

    /// Returns the device blob pointer, chaining `stream` behind the slot event only for dynamic slots.
    const uint8_t* device_blob(const Ref& ref, cudaStream_t stream, std::string& err);

    /// Records the expert kernel just queued on `stream` as the dynamic slot's latest use.
    bool note_use(const Ref& ref, cudaStream_t stream, std::string& err);

    int slots() const;
    int static_slots() const;
    int dyn_slots() const;
    int pin_slots() const;
    uint64_t cache_bytes() const;
    uint64_t cold_ram_bytes() const;
    int slots_for_block(int block) const;

    /// Temporarily releases the whole dynamic-LRU device allocation while keeping the static experts, cold-RAM
    /// store, pinned ring and copy workers intact.  The cache contents are dropped (a cache is only a cache);
    /// reclaim_dynamic() allocates the same bytes again.  The caller uses this only between decode work.
    bool lend_dynamic(std::string& err);
    bool reclaim_dynamic(std::string& err);
    bool dynamic_lent() const;
    uint64_t dynamic_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::nemochonk
