// src/models/nemochonk/cpu_moe.hpp - low-latency AVX-512 spin-pool for NemoChonk cold routed experts
// and RAM-resident MXFP4 MTP experts.
//
// Evaluates RAM-resident GGUF ReLU^2 experts (up -> bf16(clamp*tanh(x/clamp)) -> relu^2 -> down)
// across physical CPU cores in parallel with GPU mixer / shared-expert / VRAM-hit compute,
// eliminating PCIe H2D stalls on cold expert misses during decode and T=2..8 speculative verify.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::nemochonk {

struct CpuExpertJob {
    const uint8_t* blob = nullptr;   // [up_bytes | down_bytes] in host RAM
    float weight = 0.0f;
};

struct CpuBatchExpertJob {
    static constexpr int kMaxTok = 16;
    const uint8_t* blob = nullptr;   // [up_bytes | down_bytes] in host RAM
    int n_tok = 0;                   // 1..kMaxTok tokens routed to this expert
    int tok_idx[kMaxTok]{};          // row index in [0, B)
    float weight[kMaxTok]{};         // router weight for each token
};

class NemoCpuMoePool final {
public:
    explicit NemoCpuMoePool(int n_workers = 0);
    ~NemoCpuMoePool();
    NemoCpuMoePool(const NemoCpuMoePool&) = delete;
    NemoCpuMoePool& operator=(const NemoCpuMoePool&) = delete;

    /// Returns true if ggml CPU dot products exist for (gu_type, d_type) with Q8_K or Q8_0 activations.
    static bool supports(int gu_type, int d_type);

    int workers() const { return n_workers_; }

    /// Evaluates `n_jobs` experts (1..kMaxJobs) on `latent[n_in]` and writes the weighted sum
    /// `sum_j weight[j] * down_j(relu2_clamp(up_j(latent)))` into `out_sum[n_in]`.
    bool run(int gu_type, int d_type,
             const CpuExpertJob* jobs, int n_jobs,
             const float* latent, float* out_sum,
             int n_in, int n_ff, float clamp);

    /// Evaluates `n_jobs` unique experts (1..kMaxBatchJobs) across `B` (1..kMaxBatchTok) tokens.
    /// Reads each expert's up/down weights ONCE across all tokens routed to it, writing
    /// `out_sum[B * n_in]` (zeroed and accumulated).
    bool run_batch(int gu_type, int d_type,
                   const CpuBatchExpertJob* jobs, int n_jobs,
                   const float* latents, float* out_sum,
                   int B, int n_in, int n_ff, float clamp);

private:
    static constexpr int kMaxJobs = 16;
    static constexpr int kMaxBatchTok = CpuBatchExpertJob::kMaxTok;
    static constexpr int kMaxBatchJobs = 160;
    static constexpr int kMaxBatchPairs = kMaxBatchTok * 10;   // <= 160 token-expert pairs
    static constexpr int kMaxIn = 1024;
    static constexpr int kMaxFF = 4096;
    // Q8_K: 292B/256 vals -> 768=876B, 4096=4672B. Q8_0: 34B/32 vals -> 768=816B, 4096=4352B.
    static constexpr size_t kActBufBytes = 2048;
    static constexpr size_t kHQuantBufBytes = 6144;

    void worker_main(int id);
    void drain_up(int slot);
    void drain_down(int slot);
    void drain_up_batch(int slot);
    void drain_down_batch(int slot);

    static constexpr int kPhaseSlots = 128;   // ~60 ms before slot reuse -> zero barrier stalls, zero wraparound

    struct alignas(64) PhaseSlot {
        std::atomic<int> next_task{0};
        std::atomic<int> done_tasks{0};
        std::atomic<int> active_workers{0};
        uint32_t epoch_tag = 0;
        int phase = 0;
        int total_tasks = 0;
    };

    int n_workers_ = 0;   // background workers (host thread also joins)
    std::vector<std::thread> threads_;

    // Active batch parameters (published before epoch_ bump, read-only during batch).
    int gu_type_ = -1;
    int d_type_ = -1;
    int gu_act_type_ = -1;
    int d_act_type_ = -1;
    int n_jobs_ = 0;
    int batch_B_ = 1;
    int n_in_ = 0;
    int n_ff_ = 0;
    size_t up_row_bytes_ = 0;
    size_t up_bytes_ = 0;
    size_t down_row_bytes_ = 0;
    float clamp_ = 16.0f;
    CpuExpertJob jobs_[kMaxJobs];
    CpuBatchExpertJob bjobs_[kMaxBatchJobs];
    int bjob_pair_off_[kMaxBatchJobs]{};
    float* out_sum_ = nullptr;

    // Pre-allocated aligned scratch (zero allocation in token path).
    alignas(64) uint8_t act_q_[kMaxBatchTok][kActBufBytes];
    alignas(64) uint8_t h_q_[kMaxBatchPairs][kHQuantBufBytes];

    // Lock-free epoch + per-slot work-stealing ring.
    alignas(64) std::atomic<uint32_t> epoch_{0};
    PhaseSlot slots_[kPhaseSlots];

    std::atomic<bool> quit_{false};
    std::atomic<int> sleepers_{0};
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
};

}  // namespace basalt::models::nemochonk
